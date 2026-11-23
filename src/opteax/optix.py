"""Initial JAX wrapper for OptiX RT-core ray queries and exact triangle polishing."""

from __future__ import annotations

import atexit
import dataclasses
import math

import jax
import jax.numpy as jnp

# JAX must initialize its CUDA context before the native OptiX module loads.
jax.devices()

from opteax import _optix_ffi

OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES = 1 << 4

handlers: dict[str, object] = _optix_ffi.handlers()
jax.ffi.register_ffi_target("opteax_build", handlers["build"], platform="CUDA")
jax.ffi.register_ffi_target("opteax_trace", handlers["trace"], platform="CUDA")
atexit.register(_optix_ffi.shutdown)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Scene:
    """Triangle mesh pytree paired with its GPU OptiX BVH token."""

    token_id: jax.Array
    vertices: jax.Array
    faces: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Hit:
    """Ray-triangle intersections from intersect."""

    hit: jax.Array
    face_idx: jax.Array
    t: jax.Array
    point: jax.Array
    normal: jax.Array
    barycentric: jax.Array


def build(vertices: jax.Array, faces: jax.Array) -> Scene:
    """Build an OptiX triangle BVH on GPU."""
    verts = jnp.asarray(vertices)
    tris = jnp.asarray(faces, dtype=jnp.int32)
    call = jax.ffi.ffi_call(
        "opteax_build",
        jax.ShapeDtypeStruct((1,), jnp.int32),
        has_side_effect=True,
    )
    token = call(*jax.lax.stop_gradient((verts.astype(jnp.float32), tris)))
    return Scene(token, verts, tris)


def run_query(
    dtype: jnp.dtype,
    scene: Scene,
    origins: jax.Array,
    directions: jax.Array,
    tmin: float,
    tmax: float,
    cull_back_faces: bool,
) -> jax.Array:
    """Dispatch a ray batch to the native OptiX trace handler."""
    orig, direc = jnp.broadcast_arrays(jnp.asarray(origins), jnp.asarray(directions))
    batch_shape = orig.shape[:-1]
    num_rays = math.prod(batch_shape)
    ray_flags = OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES if cull_back_faces else 0
    call = jax.ffi.ffi_call("opteax_trace", jax.ShapeDtypeStruct((num_rays,), dtype))
    hits = call(
        *jax.lax.stop_gradient(
            (
                scene.token_id,
                orig.astype(jnp.float32).reshape((num_rays, 3)),
                direc.astype(jnp.float32).reshape((num_rays, 3)),
            )
        ),
        tmin=float(tmin),
        tmax=float(tmax),
        ray_flags=ray_flags,
    )
    return hits.reshape(batch_shape)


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
    """Return boolean occlusion mask per ray."""
    return run_query(jnp.bool_, scene, origins, directions, tmin, tmax, cull_back_faces)


def intersect(
    scene: Scene,
    origins: jax.Array,
    directions: jax.Array,
    *,
    tmin: float = 1e-6,
    tmax: float = 1e30,
    cull_back_faces: bool = False,
) -> Hit:
    """Intersect rays via RT-core lookup and exact JAX Moller-Trumbore polishing."""
    orig, direc = jnp.broadcast_arrays(jnp.asarray(origins), jnp.asarray(directions))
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
    valid_det = jnp.abs(det) > (1e-30 if dtype == jnp.float64 else 1e-12)
    inv_det = 1.0 / jnp.where(valid_det, det, 1.0)

    s = orig - v0
    u = jnp.sum(s * h, axis=-1) * inv_det
    q = jnp.cross(s, e1)
    v = jnp.sum(direc * q, axis=-1) * inv_det
    t = jnp.sum(e2 * q, axis=-1) * inv_det

    raw_normal = jnp.cross(e1, e2)
    len_sq = jnp.sum(raw_normal * raw_normal, axis=-1, keepdims=True)
    unit_n = jnp.where(len_sq > 0, raw_normal / jnp.sqrt(jnp.where(len_sq > 0, len_sq, 1.0)), 0.0)

    valid = hit_mask & valid_det
    kept = valid[..., None]
    return Hit(
        hit=valid,
        face_idx=jnp.where(valid, face_idx, jnp.int32(-1)),
        t=jnp.where(valid, t, jnp.inf),
        point=jnp.where(kept, orig + t[..., None] * direc, 0.0),
        normal=jnp.where(kept, unit_n, 0.0),
        barycentric=jnp.where(kept, jnp.stack([u, v], axis=-1), 0.0),
    )
