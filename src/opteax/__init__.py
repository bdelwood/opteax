"""opteax: NVIDIA OptiX RT-core ray tracing for JAX via the XLA FFI."""

from opteax.optix import (
    Hit,
    Scene,
    all_hits,
    any_hit,
    build,
    cache_capacity,
    cache_size,
    clear_cache,
    closest_hit_index,
    intersect,
    rebuild_count,
    refit,
    release,
    vertex_normals,
)

try:
    from opteax._version import version as __version__
except ImportError:  # a source tree that was never built
    __version__ = "0.0.0+unknown"

__all__ = [
    "Hit",
    "Scene",
    "__version__",
    "all_hits",
    "any_hit",
    "build",
    "cache_capacity",
    "cache_size",
    "clear_cache",
    "closest_hit_index",
    "intersect",
    "rebuild_count",
    "refit",
    "release",
    "vertex_normals",
]
