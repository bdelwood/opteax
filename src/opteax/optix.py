r"""OptiX ray queries, scene lifecycle, and exact JAX triangle polishing.

closest_hit_index and any_hit run hardware float32 RT-core traversal; intersect then
solves each ray's winning triangle analytically in JAX for full precision and gradients.
"""

from __future__ import annotations

import atexit
import dataclasses
import math
import weakref
from collections.abc import Callable, Sequence
from functools import cache

import jax
import jax.numpy as jnp
from jax.core import Tracer
from jax.typing import DTypeLike

# JAX must initialize its CUDA context before the native OptiX module loads.
jax.devices()

from opteax import _optix_ffi

cache_capacity = _optix_ffi.cache_capacity
cache_size = _optix_ffi.cache_size
clear_cache = _optix_ffi.clear_cache
rebuild_count = _optix_ffi.rebuild_count

OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES = 1 << 4  # optix_types.h

handlers: dict[str, object] = _optix_ffi.handlers()
jax.ffi.register_ffi_target("opteax_build", handlers["build"], platform="CUDA")
jax.ffi.register_ffi_target("opteax_trace", handlers["trace"], platform="CUDA")
# Free cached BVHs and OptiX contexts while CUDA is still active.
atexit.register(_optix_ffi.shutdown)

# DLPack exports of seen scene buffers, keyed by (device, address). Holding an export
# pins the buffer so XLA cannot free, donate, or reuse its address while alive.
leases: dict[tuple[int, int], object] = {}


def address(array: jax.Array) -> tuple[int, int] | None:
    """Device id and raw buffer pointer of a concrete single-GPU array, else None."""
    if not isinstance(array, jax.Array) or isinstance(array, Tracer):
        return None
    # Sharded arrays report a Sharding rather than a single Device.
    device = array.device
    if not isinstance(device, jax.Device) or device.platform != "gpu":
        return None
    return device.id, array.unsafe_buffer_pointer()


def unlease(key: tuple[int, int]) -> None:
    """Release a buffer lease so its address can be reused."""
    _optix_ffi.unlease(*key)
    leases.pop(key, None)


def lease(array: jax.Array) -> None:
    """Pin a concrete GPU array by address until garbage collection."""
    key = address(array)
    if key is None or key in leases:
        return
    leases[key] = array.__dlpack__()
    _optix_ffi.lease(*key)
    weakref.finalize(array, unlease, key)


@dataclasses.dataclass(frozen=True)
class Scene:
    """Triangle mesh pytree paired with its GPU OptiX BVH token.

    Vertices stay in their original precision for float64 polishing and autodiff; edits
    to the leaves are detected automatically by the native cache, which rebuilds as needed.
    """

    token_id: jax.Array
    vertices: jax.Array
    faces: jax.Array
    allow_update: bool = False
    # Original leaf object identities set by mint; lost on any copy or pytree transform.
    minted: tuple[jax.Array, ...] | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        lease(self.vertices)
        lease(self.faces)


# Unflattening calls __init__/__post_init__, so rebuilt scenes are leased and not minted.
jax.tree_util.register_dataclass(Scene, ["token_id", "vertices", "faces"], ["allow_update"])


def unedited(scene: Scene) -> bool:
    """Return whether scene is the untouched object returned by build or refit."""
    leaves = (scene.token_id, scene.vertices, scene.faces)
    return scene.minted is not None and all(a is b for a, b in zip(scene.minted, leaves))


def mint(
    token_id: jax.Array, vertices: jax.Array, faces: jax.Array, allow_update: bool, proven: bool
) -> Scene:
    """Build a BVH (or refit token_id) and return a freshly minted Scene."""
    # Lease before the handler runs so the new BVH records these buffer addresses.
    lease(vertices)
    lease(faces)
    # Sequential vmap gives each mesh in a batch its own BVH and token.
    call = jax.ffi.ffi_call(
        "opteax_build",
        jax.ShapeDtypeStruct((1,), jnp.int32),
        has_side_effect=True,
        vmap_method="sequential",
    )
    token = call(
        *jax.lax.stop_gradient((token_id, vertices, faces)),
        allow_update=int(allow_update),
        proven=int(proven),
    )
    scene = Scene(token, vertices, faces, allow_update)
    object.__setattr__(scene, "minted", (token, vertices, faces))
    return scene


def as_vertices(vertices: jax.Array) -> jax.Array:
    """Validate and cast vertices to (V, 3) float32 or float64."""
    verts = jnp.asarray(vertices)
    if verts.dtype not in (jnp.float32, jnp.float64):
        verts = verts.astype(jnp.result_type(float))
    if verts.ndim != 2 or verts.shape[1] != 3:
        msg = f"vertices must have shape (V, 3), got {verts.shape}"
        raise ValueError(msg)
    return verts


def build(vertices: jax.Array, faces: jax.Array, *, allow_update: bool = False) -> Scene:
    """Build an OptiX triangle BVH on GPU (set allow_update=True to allow refit)."""
    tris = jnp.asarray(faces, dtype=jnp.int32)
    if tris.ndim != 2 or tris.shape[1] != 3:
        msg = f"faces must have shape (F, 3), got {tris.shape}"
        raise ValueError(msg)
    # A zero token names no existing BVH, forcing a fresh build.
    return mint(jnp.zeros((1,), jnp.int32), as_vertices(vertices), tris, allow_update, False)


def refit(scene: Scene, vertices: jax.Array) -> Scene:
    """Refit scene in place to moved vertices, rebuilding if evicted or non-updatable."""
    verts = as_vertices(vertices)
    if verts.shape != scene.vertices.shape:
        msg = f"refit vertices shape {verts.shape} != scene shape {scene.vertices.shape}"
        raise ValueError(msg)
    return mint(scene.token_id, verts, scene.faces, True, unedited(scene))


def release(scene: Scene) -> bool:
    """Evict cached BVH entries for scene early; subsequent queries rebuild transparently."""
    v_key, f_key = address(scene.vertices), address(scene.faces)
    v_ptr, f_ptr = (v_key[1] if v_key else 0), (f_key[1] if f_key else 0)
    # A vmapped batch of scenes stores one token per slice.
    return any(_optix_ffi.release(tok, v_ptr, f_ptr) for tok in scene.token_id.ravel().tolist())


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Hit:
    """Ray-triangle intersections from intersect, matching the broadcast ray batch shape."""

    hit: jax.Array
    face_idx: jax.Array
    t: jax.Array
    point: jax.Array
    normal: jax.Array
    barycentric: jax.Array


@cache
def make_query(
    dtype: DTypeLike, tmin: float, tmax: float, ray_flags: int, proven: bool
) -> Callable[..., jax.Array]:
    """Build a vmappable FFI ray query (bool for occlusion, int32 for closest face)."""

    @jax.custom_batching.custom_vmap
    def query(*operands: jax.Array) -> jax.Array:
        *mesh, origins, directions = operands
        batch_shape = origins.shape[:-1]
        num_rays = math.prod(batch_shape)
        hits = jax.ffi.ffi_call("opteax_trace", jax.ShapeDtypeStruct((num_rays,), dtype))(
            *mesh,
            origins.reshape((num_rays, 3)),
            directions.reshape((num_rays, 3)),
            tmin=tmin,
            tmax=tmax,
            ray_flags=ray_flags,
            proven=int(proven),
        )
        return hits.reshape(batch_shape)

    @query.def_vmap
    def query_vmap(
        axis_size: int, in_batched: Sequence[bool], *operands: jax.Array
    ) -> tuple[jax.Array, bool]:
        def bcast(x: jax.Array, flag: bool) -> jax.Array:
            return x if flag else jnp.broadcast_to(x, (axis_size, *x.shape))

        if not any(in_batched[:3]):
            # One scene with batched rays: fold the batch axis into the ray grid.
            rays = (bcast(x, f) for x, f in zip(operands[3:], in_batched[3:]))
            return query(*operands[:3], *rays), True
        # Batched scenes trace one slice at a time; a minted proof still holds per slice.
        batched = tuple(bcast(x, f) for x, f in zip(operands, in_batched))
        return jax.lax.map(lambda args: query(*args), batched), True

    return query


def prepare_rays(origins: jax.Array, directions: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Validate and broadcast origins and directions to a shared (..., 3) shape."""
    orig, direc = jnp.asarray(origins), jnp.asarray(directions)
    if orig.shape[-1:] != (3,) or direc.shape[-1:] != (3,):
        msg = f"origins and directions must have shape (..., 3), got {orig.shape}, {direc.shape}"
        raise ValueError(msg)
    return jnp.broadcast_arrays(orig, direc)


def run_query(
    dtype: DTypeLike,
    scene: Scene,
    origins: jax.Array,
    directions: jax.Array,
    tmin: float,
    tmax: float,
    cull_back_faces: bool,
) -> jax.Array:
    """Dispatch a ray batch to the native OptiX trace handler."""
    orig, direc = prepare_rays(origins, directions)
    ray_flags = OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES if cull_back_faces else 0
    query = make_query(dtype, float(tmin), float(tmax), ray_flags, unedited(scene))
    # Pass vertices in their native dtype; C++ narrows them only on build/compare.
    rays = (orig.astype(jnp.float32), direc.astype(jnp.float32))
    return query(*jax.lax.stop_gradient((scene.token_id, scene.vertices, scene.faces, *rays)))


def closest_hit_index(
    scene: Scene,
    origins: jax.Array,
    directions: jax.Array,
    *,
    tmin: float = 1e-6,
    tmax: float = 1e30,
    cull_back_faces: bool = False,
) -> jax.Array:
    """Return int32 index of the closest hit triangle per ray, or -1 on miss."""
    return run_query(jnp.int32, scene, origins, directions, tmin, tmax, cull_back_faces)


def any_hit(
    scene: Scene,
    origins: jax.Array,
    directions: jax.Array,
    *,
    tmin: float = 1e-6,
    tmax: float = 1e30,
    cull_back_faces: bool = False,
) -> jax.Array:
    """Return boolean occlusion mask per ray, terminating traversal at the first hit."""
    return run_query(jnp.bool_, scene, origins, directions, tmin, tmax, cull_back_faces)


def normalize(vec: jax.Array) -> jax.Array:
    """Normalize along the last axis, returning zero for zero-length vectors (AD-safe)."""
    len_sq = jnp.sum(vec * vec, axis=-1, keepdims=True)
    valid = len_sq > 0
    return jnp.where(valid, vec / jnp.sqrt(jnp.where(valid, len_sq, 1.0)), 0.0)


def vertex_normals(vertices: jax.Array, faces: jax.Array) -> jax.Array:
    r"""Compute area-weighted unit vertex normals ($\sum e_1 \times e_2$ per vertex)."""
    corners = vertices[faces]
    cross = jnp.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return normalize(jnp.zeros_like(vertices).at[faces].add(cross[:, None, :]))


def intersect(
    scene: Scene,
    origins: jax.Array,
    directions: jax.Array,
    *,
    tmin: float = 1e-6,
    tmax: float = 1e30,
    cull_back_faces: bool = False,
    smooth_normals: bool = False,
    normals: jax.Array | None = None,
) -> Hit:
    r"""Intersect rays with scene via RT-core selection and exact JAX Moller-Trumbore.

    Stage 1 runs $O(R \log F)$ float32 RT-core traversal; Stage 2 gathers each ray's
    winning triangle in promoted precision for full accuracy and reverse-mode gradients.
    Set smooth_normals=True for barycentric Phong interpolation using normals or vertex_normals.
    """
    orig, direc = prepare_rays(origins, directions)
    dtype = jnp.result_type(scene.vertices.dtype, orig.dtype, direc.dtype)
    verts, orig, direc = scene.vertices.astype(dtype), orig.astype(dtype), direc.astype(dtype)

    face_idx = closest_hit_index(
        scene, orig, direc, tmin=tmin, tmax=tmax, cull_back_faces=cull_back_faces
    )
    hit_mask = face_idx >= 0
    corners = scene.faces[jnp.where(hit_mask, face_idx, 0)]
    v0, v1, v2 = (verts[corners[..., k]] for k in range(3))

    e1, e2 = v1 - v0, v2 - v0
    h = jnp.cross(direc, e2)
    det = jnp.sum(e1 * h, axis=-1)
    # Guard denominator before jnp.where so reverse-mode AD never sees NaN on misses.
    valid_det = jnp.abs(det) > (1e-30 if dtype == jnp.float64 else 1e-12)
    inv_det = 1.0 / jnp.where(valid_det, det, 1.0)

    s = orig - v0
    u = jnp.sum(s * h, axis=-1) * inv_det
    q = jnp.cross(s, e1)
    v = jnp.sum(direc * q, axis=-1) * inv_det
    t = jnp.sum(e2 * q, axis=-1) * inv_det

    if smooth_normals:
        given = (
            vertex_normals(verts, scene.faces) if normals is None else jnp.asarray(normals)
        ).astype(dtype)
        n0, n1, n2 = (given[corners[..., k]] for k in range(3))
        raw_normal = (1.0 - u - v)[..., None] * n0 + u[..., None] * n1 + v[..., None] * n2
    else:
        raw_normal = jnp.cross(e1, e2)

    valid = hit_mask & valid_det
    kept = valid[..., None]
    return Hit(
        hit=valid,
        face_idx=jnp.where(valid, face_idx, jnp.int32(-1)),
        t=jnp.where(valid, t, jnp.inf),
        point=jnp.where(kept, orig + t[..., None] * direc, 0.0),
        normal=jnp.where(kept, normalize(raw_normal), 0.0),
        barycentric=jnp.where(kept, jnp.stack([u, v], axis=-1), 0.0),
    )
