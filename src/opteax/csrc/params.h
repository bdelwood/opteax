// Shared host/device ABI between optix_ffi.cpp and shaders.cu.

#pragma once

#include <optix_types.h>
#include <vector_types.h>
#include <cstdint>

namespace opteax {

// Miss sentinel for OptiX payload register 0. Casting 0xFFFFFFFFu to int32_t yields -1,
// matching the Python face_idx miss convention without a branch in raygen.
constexpr uint32_t kMiss = 0xFFFFFFFFu;

// Copied into GPU constant memory before each OptiX launch. Triangle queries use
// hit_face or hit_any; custom-AABB all-hits queries use aabbs, all_indices, hit_counts,
// and max_hits (with directions == nullptr for point-in-AABB queries).
struct LaunchParams {
    OptixTraversableHandle handle;
    const float3* origins;
    const float3* directions;
    int32_t* hit_face;
    uint8_t* hit_any;
    const OptixAabb* aabbs;
    int32_t* all_indices;
    int32_t* hit_counts;
    float tmin;
    float tmax;
    uint32_t ray_flags;
    uint32_t max_hits;
};

}  // namespace opteax
