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

// Single-axis ray-slab clip using exact IEEE-754 division (unaffected by --use_fast_math).
static __forceinline__ __device__ bool slab(float o, float d, float lo, float hi, float& t0,
                                            float& t1) {
    if (d == 0.0f) return o >= lo && o <= hi;
    const float a = __fdiv_rn(lo - o, d);
    const float b = __fdiv_rn(hi - o, d);
    t0 = fmaxf(t0, fminf(a, b));
    t1 = fminf(t1, fmaxf(a, b));
    return t0 <= t1;
}

// Invoked for every custom AABB leaf visited during traversal. Collects primitive indices
// directly via payload p0 without calling optixReportIntersection so tmax never shrinks
// and every overlapping box is visited without any-hit dispatch overhead.
extern "C" __global__ void __intersection__aabb() {
    const uint32_t prim = optixGetPrimitiveIndex();
    const OptixAabb box = params.aabbs[prim];
    const float3 o = optixGetWorldRayOrigin();
    bool hit;
    if (!params.directions) {
        hit = o.x >= box.minX && o.x <= box.maxX && o.y >= box.minY && o.y <= box.maxY &&
              o.z >= box.minZ && o.z <= box.maxZ;
    } else {
        const float3 d = optixGetWorldRayDirection();
        float t0 = optixGetRayTmin();
        float t1 = optixGetRayTmax();
        hit = slab(o.x, d.x, box.minX, box.maxX, t0, t1) &&
              slab(o.y, d.y, box.minY, box.maxY, t0, t1) &&
              slab(o.z, d.z, box.minZ, box.maxZ, t0, t1);
    }
    if (!hit) return;
    const uint32_t count = optixGetPayload_0();
    if (count < params.max_hits) {
        const size_t base = static_cast<size_t>(optixGetLaunchIndex().x) * params.max_hits;
        params.all_indices[base + count] = static_cast<int32_t>(prim);
    }
    optixSetPayload_0(count + 1u);
}

// Ray-generation entry point for all-overlapping AABB queries (point or ray segment).
extern "C" __global__ void __raygen__all_aabbs() {
    const uint32_t idx = optixGetLaunchIndex().x;
    const bool point = !params.directions;
    const float3 o = params.origins[idx];
    const float3 d = point ? make_float3(1.0f, 1.0f, 1.0f) : params.directions[idx];
    const float tmin = point ? 0.0f : params.tmin;
    const float tmax = point ? 0.0f : params.tmax;

    unsigned int count = 0u;
    if (tmin <= tmax) {
        // Degenerate zero-direction rays reduce to a point-in-box query at o.
        const bool zero_dir = !point && d.x == 0.0f && d.y == 0.0f && d.z == 0.0f;
        optixTrace(params.handle, o, zero_dir ? make_float3(1.0f, 1.0f, 1.0f) : d,
                   zero_dir ? 0.0f : tmin, zero_dir ? 0.0f : tmax, 0.0f, OptixVisibilityMask(255),
                   OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0,
                   count);
    }
    params.hit_counts[idx] = static_cast<int32_t>(count);
    const size_t base = static_cast<size_t>(idx) * params.max_hits;
    for (uint32_t i = count; i < params.max_hits; ++i) params.all_indices[base + i] = -1;
}
