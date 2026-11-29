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
