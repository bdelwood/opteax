// Mesh preparation kernel, compiled to PTX and loaded via the CUDA driver API so the
// extension needs no CMake CUDA language linkage.
//
// In one pass, fills or compares a BVH's private float32/int32 geometry copies, narrowing
// float64 vertices and bounds-checking face indices when filling. C linkage keeps the
// symbol unmangled for driver lookup, and mode flags use 32-bit unsigned integers to match
// the untyped driver launch ABI. Pass zero words to skip either array.
extern "C" __global__ void prepare(const void* vertices, const int* faces, float* kept_vertices,
                                   int* kept_faces, int* flag, unsigned int vertex_words,
                                   unsigned int face_words, unsigned int wide,
                                   unsigned int compare_vertices, unsigned int compare_faces) {
    // Global 1-D thread index across 256-thread blocks so lanes in a 32-thread warp access
    // contiguous memory addresses (coalesced loads and stores).
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Accumulate locally so each thread writes to global memory at most once.
    bool raise = false;

    // Guard tail threads in the final partial block and skip vertices when zero words.
    if (idx < vertex_words) {
        // Uniform across every warp (no divergence) while narrowing float64 to float32.
        const float value = wide ? static_cast<float>(static_cast<const double*>(vertices)[idx])
                                 : static_cast<const float*>(vertices)[idx];
        if (!compare_vertices) {
            kept_vertices[idx] = value;
        } else {
            // Compare raw IEEE-754 bit patterns so NaN matches NaN and signed zeros differ.
            raise |= __float_as_uint(value) != __float_as_uint(kept_vertices[idx]);
        }
    }

    // Reuse the same launch grid to process one face-index entry per thread.
    if (idx < face_words) {
        const int index = faces[idx];
        if (!compare_faces) {
            kept_faces[idx] = index;
            // Reject out-of-range indices before OptiX reads the buffer unchecked; faces
            // are only filled alongside vertices, so vertex_words / 3 is the vertex count.
            raise |= index < 0 || static_cast<unsigned int>(index) >= vertex_words / 3;
        } else {
            raise |= index != kept_faces[idx];
        }
    }

    // Benign race: every writer stores the same constant 1 into a pre-zeroed 32-bit word,
    // and aligned 32-bit global stores are atomic in CUDA, so no atomicOr is needed.
    if (raise) *flag = 1;
}

// Narrow one float64 or float32 AABB bound to float32 using directed rounding (rd for mins,
// ru for maxes) so float32 OptixAabb boxes are a conservative superset of float64 boxes.
static __forceinline__ __device__ float aabb_bound(const void* aabbs, unsigned int idx,
                                                   unsigned int wide, bool upper) {
    if (!wide) return static_cast<const float*>(aabbs)[idx];
    const double raw = static_cast<const double*>(aabbs)[idx];
    return upper ? __double2float_ru(raw) : __double2float_rd(raw);
}

// Fills or bitwise-compares a custom-AABB GAS's private float32 OptixAabb buffer.
// Zero-volume point boxes (min == max on all 3 axes) are widened by 1 ULP in maxX so
// OptiX's BVH builder does not discard them as degenerate primitives.
extern "C" __global__ void prepare_aabbs(const void* aabbs, float* kept_aabbs, int* flag,
                                         unsigned int words, unsigned int wide,
                                         unsigned int compare) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= words) return;
    const unsigned int lane = idx % 6u;
    float value = aabb_bound(aabbs, idx, wide, lane >= 3u);
    if (lane == 3u && value == aabb_bound(aabbs, idx - 3u, wide, false) &&
        aabb_bound(aabbs, idx - 2u, wide, false) == aabb_bound(aabbs, idx + 1u, wide, true) &&
        aabb_bound(aabbs, idx - 1u, wide, false) == aabb_bound(aabbs, idx + 2u, wide, true)) {
        value = nextafterf(value, __int_as_float(0x7f800000));
    }
    if (!compare) {
        kept_aabbs[idx] = value;
    } else if (__float_as_uint(value) != __float_as_uint(kept_aabbs[idx])) {
        *flag = 1;
    }
}
