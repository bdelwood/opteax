// OptiX device programs, compiled to OptiX-IR and linked into one pipeline.
// Hardware RT cores traverse the float32 triangle BVH and invoke closest-hit or miss;
// exact float64 polishing and autodiff run afterwards in JAX.

#include <optix.h>

#include "params.h"

// Placed in warp-broadcast constant memory; C linkage preserves the symbol name expected
// by the OptiX pipeline so each launch populates it automatically.
extern "C" {
__constant__ opteax::LaunchParams params;
}

// Ray-generation entry point, invoked once per ray across the 1-D launch grid.
extern "C" __global__ void __raygen__trace() {
    const uint32_t idx = optixGetLaunchIndex().x;

    // Single 32-bit payload register, initialized to zero rather than kMiss so occlusion
    // queries (which disable closest-hit) leave zero intact on a hit while miss writes kMiss.
    unsigned int payload = 0u;

    // Hardware RT-core traversal with zero ray time (no motion blur), full visibility mask,
    // disabled any-hit to stay on the fixed-function fast path, and single-entry SBT indices.
    optixTrace(params.handle, params.origins[idx], params.directions[idx], params.tmin, params.tmax,
               0.0f, OptixVisibilityMask(255), params.ray_flags | OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0,
               1, 0, payload);

    // Uniform across all warps since the query mode is fixed for the entire launch.
    if (params.hit_any) {
        params.hit_any[idx] = payload != opteax::kMiss;
    } else {
        // kMiss (0xFFFFFFFFu) wraps to -1 as int32_t.
        params.hit_face[idx] = static_cast<int32_t>(payload);
    }
}

// Invoked on the nearest hit in [tmin, tmax] unless disabled; records the triangle index.
extern "C" __global__ void __closesthit__trace() { optixSetPayload_0(optixGetPrimitiveIndex()); }

// Invoked when the ray exits the BVH without hitting any triangle in [tmin, tmax].
extern "C" __global__ void __miss__trace() { optixSetPayload_0(opteax::kMiss); }
