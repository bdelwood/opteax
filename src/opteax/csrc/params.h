// Shared host/device ABI between optix_ffi.cpp and shaders.cu.

#pragma once

#include <optix_types.h>
#include <vector_types.h>
#include <cstdint>

namespace opteax {

constexpr uint32_t kMiss = 0xFFFFFFFFu;

struct LaunchParams {
    OptixTraversableHandle handle;
    const float3* origins;
    const float3* directions;
    int32_t* hit_face;
    float tmin;
    float tmax;
    uint32_t ray_flags;
};

}  // namespace opteax
