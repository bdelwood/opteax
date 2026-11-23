"""opteax: NVIDIA OptiX RT-core ray tracing for JAX via XLA FFI."""

from opteax.optix import Hit, Scene, any_hit, build, closest_hit_index, intersect

__all__ = ["Hit", "Scene", "any_hit", "build", "closest_hit_index", "intersect"]
