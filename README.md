# opteax

[![CI status][ci-img]][ci-url]
[![PyPI version][pypi-img]][pypi-url]
[![Python versions][python-img]][pypi-url]
[![License][license-img]][license-url]

[ci-img]: https://img.shields.io/github/actions/workflow/status/bdelwood/opteax/ci.yml?branch=master&style=flat-square&label=CI
[ci-url]: https://github.com/bdelwood/opteax/actions/workflows/ci.yml
[pypi-img]: https://img.shields.io/pypi/v/opteax?style=flat-square&label=PyPI
[pypi-url]: https://pypi.org/project/opteax/
[python-img]: https://img.shields.io/pypi/pyversions/opteax?style=flat-square&label=Python
[license-img]: https://img.shields.io/badge/license-MIT-yellow?style=flat-square
[license-url]: https://github.com/bdelwood/opteax/blob/master/LICENSE

NVIDIA OptiX hardware RT-core ray tracing for JAX via XLA FFI.

## Problem

Differentiable ray-tracing workloads in JAX -- for optics, radiative transfer,
rendering, and geometry processing -- often need to trace large batches of rays
against detailed triangle meshes while retaining analytical gradients with
respect to ray origins, ray directions, and mesh vertices. In many scientific
applications, float64 path-length or intersection precision may also be needed.
Naive brute-force algorithms scale as $O(R \cdot F)$ and can quickly become
prohibitive as meshes grow, while existing GPU ray-tracing bindings typically
either lack an XLA FFI entry point compatible with `@jax.jit` and `jax.vmap` or
return only float32 hits.

## Approach

`opteax` splits ray-triangle intersection into two stages:

1. **RT-core candidate lookup ($O(R \log F)$, float32 via XLA FFI):** OptiX
   builds and caches a GPU acceleration structure (GAS) for the mesh and traces
   rays on hardware RT cores, returning either the closest triangle index
   (`closest_hit_index`, `-1` on miss) or a first-hit occlusion mask
   (`any_hit`).
2. **Exact gather and polish ($O(R)$, pure JAX):** `intersect` gathers only the
   winning triangle per ray and solves the intersection analytically in the
   inputs' promoted floating dtype. Because the discrete BVH lookup is
   gradient-stopped while the gathered vertices and rays stay live JAX tracers,
   autodiff propagates analytical derivatives without differentiating through
   the BVH.

The same BVH machinery also indexes custom axis-aligned bounding boxes (when
`faces` is omitted), enabling RT-core broad-phase overlap queries (`all_hits`)
for point location, neighbor search, and ray-box candidate culling.

## Benchmarks

Although JAX is fast and can be GPU-accelerated, `opteax` lets you leverage the ray tracing hardware too. To illustrate the scaling difference, compare `jax.jit(opteax.intersect)`
against a straightforward, memory-bounded brute-force Moller-Trumbore baseline written in pure JAX:

```python
@jax.jit
def pure_jax_intersect(vertices, faces, origins, directions, tmin=1e-6):
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    e1, e2 = v1 - v0, v2 - v0

    @jax.checkpoint
    def trace_one(o, d):
        h = jnp.cross(d[None, :], e2)
        det = jnp.sum(e1 * h, axis=-1)
        valid = jnp.abs(det) > 1e-15
        inv_det = 1.0 / jnp.where(valid, det, 1.0)
        s = o[None, :] - v0
        u = jnp.sum(s * h, axis=-1) * inv_det
        q = jnp.cross(s, e1)
        v = jnp.sum(d[None, :] * q, axis=-1) * inv_det
        t = jnp.sum(e2 * q, axis=-1) * inv_det
        hit = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t >= tmin)
        return jnp.min(jnp.where(hit, t, jnp.inf))

    return jax.lax.map(lambda r: trace_one(*r), (origins, directions), batch_size=64)
```

Warm float64 timings on a triangulated paraboloid (NVIDIA GeForce RTX 5070 Ti).
Note that `opteax.intersect` returns full hit points, normals, and barycentric
coordinates while the baseline computes only the closest distance $t$:

|   Faces |    Rays | `opteax.intersect` [ms] | Pure JAX [ms] | Speedup |
| ------: | ------: | ----------------------: | ------------: | ------: |
|   1,058 |   4,096 |                    0.07 |           2.2 |     29x |
|  10,082 |  10,000 |                    0.16 |          36.1 |    220x |
|  50,562 |  50,000 |                    0.14 |         509.8 |  3,697x |
| 100,352 | 100,000 |                    0.19 |       2,068.2 | 10,632x |

Even in small systems you get a speedup!

Reverse-mode autodiff (`jax.value_and_grad` of the summed hit distance $t$) shows an even larger gap, because `opteax` only differentiates through
the gathered winning triangle per ray while the pure-JAX baseline must backprop
through all $R \times F$ candidates:

|   Faces |    Rays | `opteax` ray AD [ms] | Pure JAX ray AD [ms] | Ray speedup | `opteax` vertex AD [ms] | Pure JAX vertex AD [ms] | Vertex speedup |
| ------: | ------: | -------------------: | -------------------: | ----------: | ----------------------: | ----------------------: | -------------: |
|   1,058 |   4,096 |                 0.09 |                  5.5 |         59x |                    0.42 |                     8.3 |            20x |
|  10,082 |  10,000 |                 0.08 |                 96.8 |      1,145x |                    0.49 |                   127.7 |           260x |
|  50,562 |  50,000 |                 0.16 |              1,921.9 |     12,003x |                    0.52 |                 2,910.8 |         5,594x |
| 100,352 | 100,000 |                 0.31 |              8,164.3 |     26,636x |                    0.58 |                11,637.6 |        20,090x |

## Installation

Prebuilt wheels target Linux `x86_64` with CUDA 13 and require an NVIDIA RTX GPU
with an R590+ driver (OptiX 9.1):

```bash
uv pip install opteax
```

For local development (requires `nvcc` to build the native extension and an
NVIDIA RTX GPU to run tests):

```bash
git clone https://github.com/bdelwood/opteax.git
cd opteax
just sync
just test
```

## Usage

```python
import jax
import jax.numpy as jnp
import opteax

jax.config.update("jax_enable_x64", True)

scene = opteax.build(vertices, faces)
hit = jax.jit(opteax.intersect, static_argnames="smooth_normals")(
    scene, origins, directions, smooth_normals=True
)
occluded = jax.jit(opteax.any_hit)(scene, origins, directions)
```

For shape optimization, `opteax.build` (or `opteax.refit` when
`allow_update=True` and topology is fixed) can be called directly inside
`jax.grad`:

```python
def loss(vertices):
    scene = opteax.build(vertices, faces)
    hit = opteax.intersect(scene, origins, directions)
    return jnp.sum(jnp.where(hit.hit, hit.point[:, 2], 0.0))

grad_vertices = jax.jit(jax.grad(loss))(vertices)
```

### Bounding-box overlap queries

Passing bounding boxes to `opteax.build` without `faces` (shaped `(N, 2, 3)` or
`(N, 6)` for `(min_xyz, max_xyz)`) builds a custom-AABB BVH for broad-phase
point containment, neighbor search, or ray-segment culling with `all_hits`:

```python
boxes = jnp.array(
    [
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        [[0.5, 0.0, 0.0], [2.0, 1.0, 1.0]],
    ]
)
scene = opteax.build(boxes)

# Point-in-box overlap (rechecked at input precision by default; exact=False skips the recheck)
points = jnp.array([[0.75, 0.5, 0.5]])
indices, counts = jax.jit(opteax.all_hits, static_argnames="max_hits")(
    scene, points, max_hits=4
)

# Ray-segment overlap in [tmin, tmax]
seg_indices, seg_counts = jax.jit(opteax.all_hits, static_argnames="max_hits")(
    scene, origins, directions, max_hits=8, tmin=0.0, tmax=1.0
)
```

Each query returns up to `max_hits` matching box indices (padded with `-1`)
alongside the total hit count; if `counts > max_hits`, retry with the reported
capacity (or pass `max_hits=0` to count first).

## Acknowledgements

Inspired by [johnviljoen/spineax](https://github.com/johnviljoen/spineax) (JAX
wrapper around cuDSS).
