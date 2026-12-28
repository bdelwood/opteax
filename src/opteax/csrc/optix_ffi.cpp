// XLA FFI handlers and nanobind controls for OptiX RT-core ray tracing.
//
// Each CUDA device owns a lazy Runtime (OptiX pipeline, SBT, launch buffers, and
// completion event). A process-wide LRU Cache stores triangle GAS entries keyed by
// tokens or Python-leased buffer addresses. Cache::mu never waits on the GPU; evicted
// or transient Gas objects are always destroyed outside both Cache::mu and Runtime::mu.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include "nanobind/nanobind.h"
#include "xla/ffi/api/ffi.h"

#include "kernels_ptx.h"
#include "params.h"
#include "shaders_ir.h"

namespace ffi = xla::ffi;
namespace nb = nanobind;

namespace opteax {
namespace {

static_assert(sizeof(bool) == sizeof(uint8_t), "PRED buffers hold one byte per ray");

CUdeviceptr dptr(const void* p) { return reinterpret_cast<CUdeviceptr>(p); }

ffi::Error failed(const char* api, const char* text) {
    return ffi::Error::Internal(std::string("opteax ") + api + " error: " + (text ? text : "?"));
}
ffi::Error status(ffi::Error err) { return err; }
ffi::Error status(cudaError_t code) {
    return code == cudaSuccess ? ffi::Error::Success() : failed("CUDA", cudaGetErrorString(code));
}
ffi::Error status(CUresult code) {
    const char* text = nullptr;
    cuGetErrorString(code, &text);
    return code == CUDA_SUCCESS ? ffi::Error::Success() : failed("CUDA driver", text);
}
ffi::Error status(OptixResult code) {
    return code == OPTIX_SUCCESS ? ffi::Error::Success() : failed("OptiX", optixGetErrorName(code));
}

// Early-return wrapper for CUDA runtime, CUDA driver, OptiX, and XLA FFI calls.
#define TRY(call)                                                                                  \
    do {                                                                                           \
        if (ffi::Error err_ = status(call); err_.failure()) return err_;                           \
    } while (0)

// Temporarily activates device for cleanup paths invoked from arbitrary Python threads.
struct DeviceScope {
    int prev = -1;
    explicit DeviceScope(int device) {
        cudaGetDevice(&prev);
        cudaSetDevice(device);
    }
    ~DeviceScope() {
        if (prev >= 0) cudaSetDevice(prev);
    }
};

// Synchronously reads one int32 scalar from device memory after prior stream work completes.
ffi::Error read_i32(cudaStream_t stream, const void* src, int32_t* out) {
    TRY(cudaMemcpyAsync(out, src, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    return status(cudaStreamSynchronize(stream));
}

// Per-device OptiX and CUDA state. done chains every GPU op enqueued through this
// runtime so params, flag, and the pipeline are never overwritten by overlapping
// streams (on XLA's single per-device stream, cudaStreamWaitEvent is a no-op).
struct Runtime {
    std::mutex mu;
    int device = 0;
    cudaEvent_t done = nullptr;
    OptixDeviceContext context = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup groups[6] = {};  // 0..2: tri (rg,ms,hg); 3..5: aabb (rg,ms,hg)
    OptixPipeline pipeline = nullptr;
    OptixShaderBindingTable sbt = {};
    OptixShaderBindingTable aabb_sbt = {};
    void* sbt_records = nullptr;
    void* params = nullptr;
    CUmodule kernels = nullptr;
    CUfunction prepare = nullptr;
    CUfunction prepare_aabbs = nullptr;
    // Device int32 raised by kernels.cu:prepare on mismatch or out-of-range face index.
    void* flag = nullptr;

    // Runs work() on stream after prior enqueued ops finish, then updates done.
    template <typename Fn>
    ffi::Error enqueue(cudaStream_t stream, Fn&& work) {
        TRY(cudaStreamWaitEvent(stream, done, 0));
        TRY(work());
        return status(cudaEventRecord(done, stream));
    }

    ~Runtime() {
        DeviceScope scope(device);
        if (done) {
            cudaEventSynchronize(done);
            cudaEventDestroy(done);
        }
        if (kernels) cuModuleUnload(kernels);
        cudaFree(flag);
        cudaFree(params);
        cudaFree(sbt_records);
        if (pipeline) optixPipelineDestroy(pipeline);
        for (OptixProgramGroup g : groups) {
            if (g) optixProgramGroupDestroy(g);
        }
        if (module) optixModuleDestroy(module);
        if (context) optixDeviceContextDestroy(context);
    }
};

// Builds the OptiX pipeline, SBT, and CUDA prepare kernel on the current device.
// Partial allocations are freed by ~Runtime if any step fails.
ffi::Error create_runtime(int device, std::unique_ptr<Runtime>* out) {
    static const OptixResult loaded = optixInit();
    TRY(loaded);
    auto rt = std::make_unique<Runtime>();
    rt->device = device;

    OptixDeviceContextOptions ctx_opts = {};
    ctx_opts.logCallbackLevel = 2;  // fatal and error only
    ctx_opts.logCallbackFunction = [](unsigned int, const char* tag, const char* msg, void*) {
        std::fprintf(stderr, "[opteax/%s] %s\n", tag, msg);
    };
    TRY(optixDeviceContextCreate(nullptr, &ctx_opts, &rt->context));

    char log[4096] = "";
    size_t log_size = sizeof(log);
    const auto logged = [&](OptixResult code) {
        log_size = sizeof(log);
        if (code == OPTIX_SUCCESS) return ffi::Error::Success();
        const std::string text = std::string(optixGetErrorName(code)) + "\n" + log;
        return failed("OptiX", text.c_str());
    };

    OptixModuleCompileOptions mod_opts = {};
    mod_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    OptixPipelineCompileOptions pipe_opts = {};
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipe_opts.numPayloadValues = 1;    // p0: primitive index or kMiss
    pipe_opts.numAttributeValues = 2;  // hardware triangle barycentrics (u, v)
    pipe_opts.pipelineLaunchParamsVariableName = "params";
    pipe_opts.pipelineLaunchParamsSizeInBytes = sizeof(LaunchParams);
    pipe_opts.usesPrimitiveTypeFlags =
        OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
    TRY(logged(optixModuleCreate(rt->context, &mod_opts, &pipe_opts,
                                 reinterpret_cast<const char*>(kShadersIr), kShadersIr_size, log,
                                 &log_size, &rt->module)));

    OptixProgramGroupDesc descs[6] = {};
    descs[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[0].raygen = {rt->module, "__raygen__trace"};
    descs[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    descs[1].miss = {rt->module, "__miss__trace"};
    descs[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[2].hitgroup.moduleCH = rt->module;
    descs[2].hitgroup.entryFunctionNameCH = "__closesthit__trace";
    descs[3].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[3].raygen = {rt->module, "__raygen__all_aabbs"};
    descs[4].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;  // null miss: leave payload count intact
    descs[5].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[5].hitgroup.moduleIS = rt->module;
    descs[5].hitgroup.entryFunctionNameIS = "__intersection__aabb";
    OptixProgramGroupOptions group_opts = {};
    TRY(logged(
        optixProgramGroupCreate(rt->context, descs, 6, &group_opts, log, &log_size, rt->groups)));

    // Default OptiX stack sizes suffice for maxTraceDepth=1 with no callables or motion.
    OptixPipelineLinkOptions link_opts = {};
    link_opts.maxTraceDepth = 1;
    TRY(logged(optixPipelineCreate(rt->context, &pipe_opts, &link_opts, rt->groups, 6, log,
                                   &log_size, &rt->pipeline)));

    // Pack header-only SBT records (all shader inputs live in constant LaunchParams).
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
        char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    } records[6] = {};
    for (int i = 0; i < 6; ++i) TRY(optixSbtRecordPackHeader(rt->groups[i], &records[i]));
    TRY(cudaMalloc(&rt->sbt_records, sizeof(records)));
    TRY(cudaMemcpy(rt->sbt_records, records, sizeof(records), cudaMemcpyHostToDevice));
    const auto bind_sbt = [&](OptixShaderBindingTable& table, int offset) {
        const CUdeviceptr base = dptr(rt->sbt_records) + offset * sizeof(Record);
        table.raygenRecord = base;
        table.missRecordBase = base + sizeof(Record);
        table.missRecordStrideInBytes = sizeof(Record);
        table.missRecordCount = 1;
        table.hitgroupRecordBase = base + 2 * sizeof(Record);
        table.hitgroupRecordStrideInBytes = sizeof(Record);
        table.hitgroupRecordCount = 1;
    };
    bind_sbt(rt->sbt, 0);
    bind_sbt(rt->aabb_sbt, 3);

    // cuModuleLoadData requires NUL-terminated PTX text.
    const std::string ptx(reinterpret_cast<const char*>(kKernelsPtx), kKernelsPtx_size);
    TRY(cuModuleLoadData(&rt->kernels, ptx.c_str()));
    TRY(cuModuleGetFunction(&rt->prepare, rt->kernels, "prepare"));
    TRY(cuModuleGetFunction(&rt->prepare_aabbs, rt->kernels, "prepare_aabbs"));
    TRY(cudaEventCreateWithFlags(&rt->done, cudaEventDisableTiming));
    TRY(cudaMalloc(&rt->params, sizeof(LaunchParams)));
    TRY(cudaMalloc(&rt->flag, sizeof(int32_t)));
    *out = std::move(rt);
    return ffi::Error::Success();
}

// Intentionally leaked so static destructors never race with CUDA teardown;
// Python calls shutdown() via atexit while CUDA is still active.
std::mutex runtimes_mu;
// NOLINTNEXTLINE(bugprone-throwing-static-initialization)
auto& runtimes = *new std::map<int, std::unique_ptr<Runtime>>();

ffi::Error current_runtime(Runtime** out) {
    int device = 0;
    TRY(cudaGetDevice(&device));
    std::scoped_lock lock(runtimes_mu);
    auto& rt = runtimes[device];
    if (!rt) TRY(create_runtime(device, &rt));
    *out = rt.get();
    return ffi::Error::Success();
}

// Validated view of caller geometry (triangles or custom AABBs; float64 when wide).
struct Mesh {
    const void* vertices = nullptr;  // (V, 3) vertices or (N, 6) aabbs when aabb is true
    const int32_t* faces = nullptr;  // (F, 3) face indices, nullptr when aabb is true
    bool wide = false;
    bool aabb = false;
    int64_t num_vertices = 0;  // V for triangles, N for aabbs
    int64_t num_faces = 0;     // F for triangles, 0 for aabbs
};

ffi::Error mesh_of(ffi::AnyBuffer& vertices, ffi::Buffer<ffi::S32>& faces, Mesh* mesh) {
    if (vertices.element_type() != ffi::F32 && vertices.element_type() != ffi::F64) {
        return ffi::Error::InvalidArgument("opteax vertices must be float32 or float64");
    }
    mesh->vertices = vertices.untyped_data();
    mesh->faces = faces.typed_data();
    mesh->wide = vertices.element_type() == ffi::F64;
    mesh->num_vertices = static_cast<int64_t>(vertices.element_count() / 3);
    mesh->num_faces = static_cast<int64_t>(faces.element_count() / 3);
    // kernels.cu:prepare indexes words in 32-bit unsigned int.
    if (mesh->num_vertices < 3 || mesh->num_faces < 1 ||
        std::max(mesh->num_vertices, mesh->num_faces) >= (int64_t{1} << 32) / 3) {
        return ffi::Error::InvalidArgument(
            "opteax needs at least 3 vertices and 1 face, and fewer than 2^32 / 3 of each");
    }
    return ffi::Error::Success();
}

ffi::Error aabbs_of(ffi::AnyBuffer& aabbs, Mesh* mesh) {
    if (aabbs.element_type() != ffi::F32 && aabbs.element_type() != ffi::F64) {
        return ffi::Error::InvalidArgument("opteax aabbs must be float32 or float64");
    }
    mesh->vertices = aabbs.untyped_data();
    mesh->wide = aabbs.element_type() == ffi::F64;
    mesh->aabb = true;
    mesh->num_vertices = static_cast<int64_t>(aabbs.element_count() / 6);
    // kernels.cu:prepare_aabbs indexes words in 32-bit unsigned int.
    if (mesh->num_vertices >= (int64_t{1} << 32) / 6) {
        return ffi::Error::InvalidArgument("opteax supports fewer than 2^32 / 6 AABBs");
    }
    return ffi::Error::Success();
}

// Cached OptiX GAS together with the float32/int32 copies it was built from.
// token and source are protected by Cache::mu; geometry/build state by rt->mu.
struct Gas {
    Runtime* rt = nullptr;
    int32_t token = 0;
    // Caller's leased (vertices, faces) or (aabbs, nullptr) device pointers.
    const void* source[2] = {};
    OptixTraversableHandle handle = 0;
    void* buffer = nullptr;
    size_t bytes = 0;
    void* kept_vertices = nullptr;  // float3 vertices or OptixAabb array when aabb is true
    void* kept_faces = nullptr;
    int64_t num_vertices = 0;
    int64_t num_faces = 0;
    bool aabb = false;
    bool updatable = false;
    // True when an unproven scene rebuilt under an evicted token; callers must verify
    // geometry rather than trusting the token alone.
    bool claimed = false;

    [[nodiscard]] bool fits(const Mesh& m) const {
        return aabb == m.aabb && num_vertices == m.num_vertices && num_faces == m.num_faces;
    }

    ~Gas() {
        DeviceScope scope(rt->device);
        // In-flight builds or traces may still read these buffers.
        cudaEventSynchronize(rt->done);
        cudaFree(buffer);
        cudaFree(kept_vertices);
        cudaFree(kept_faces);
    }
};

// Process-wide LRU cache of GAS entries (MRU at index 0) and Python-leased buffers.
// A DLPack lease prevents XLA/CUDA from freeing or reusing that address while alive,
// so a pointer match proves buffer identity without GPU comparison.
struct Cache {
    using Entries = std::vector<std::shared_ptr<Gas>>;

    std::mutex mu;
    Entries entries;
    std::set<std::pair<int, const void*>> leases;
    int32_t next_token = 1;
    std::atomic<int64_t> rebuilds{0};

    static size_t capacity() {
        const char* env = std::getenv("OPTEAX_BVH_CACHE");
        const long val = env ? std::strtol(env, nullptr, 10) : 0;
        return val > 0 ? val : 32;
    }

    const void* leased_ptr(int device, const void* p) const {
        return leases.count({device, p}) != 0 ? p : nullptr;
    }

    // Moves entries matching drop into dropped (destroyed by caller outside locks).
    template <typename Pred>
    void take(Pred drop, Entries* dropped) {
        const auto kept = std::stable_partition(entries.begin(), entries.end(),
                                                [&](const auto& g) { return !drop(g); });
        for (auto it = kept; it != entries.end(); ++it) dropped->push_back(std::move(*it));
        entries.erase(kept, entries.end());
    }

    // Looks up by token (> 0), or by leased buffers when token == 0 (refittable
    // matches any updatable same-size GAS sharing the leased faces buffer).
    std::shared_ptr<Gas> find(const Runtime* rt, int32_t token, const Mesh& m,
                              bool refittable = false) {
        std::scoped_lock lock(mu);
        const auto it = std::find_if(entries.begin(), entries.end(), [&](const auto& g) {
            if (g->rt != rt || g->aabb != m.aabb) return false;
            if (token > 0) return g->token == token;
            if (g->aabb) return !refittable && g->source[0] == m.vertices;
            if (g->source[1] != m.faces) return false;
            return refittable ? g->updatable && g->fits(m) : g->source[0] == m.vertices;
        });
        if (it == entries.end()) return nullptr;
        std::rotate(entries.begin(), it, it + 1);
        return entries.front();
    }

    // Inserts gas at MRU under token (or a fresh token if <= 0), displacing any
    // previous entry with the same identity and trimming to capacity().
    int32_t put(const std::shared_ptr<Gas>& gas, int32_t token, const Mesh& m, Entries* dropped) {
        std::scoped_lock lock(mu);
        gas->token = token > 0 ? token : next_token++;
        take(
            [&](const auto& g) { return g == gas || (g->token == gas->token && g->rt == gas->rt); },
            dropped);
        entries.insert(entries.begin(), gas);
        while (entries.size() > capacity()) {
            dropped->push_back(std::move(entries.back()));
            entries.pop_back();
        }
        const int dev = gas->rt->device;
        gas->source[0] = leased_ptr(dev, m.vertices);
        gas->source[1] = m.aabb ? nullptr : leased_ptr(dev, m.faces);
        return gas->token;
    }

    bool same_faces(const Gas& gas, const Mesh& m) {
        std::scoped_lock lock(mu);
        return gas.source[1] == m.faces;
    }

    bool leased(const Runtime* rt, const Mesh& m) {
        std::scoped_lock lock(mu);
        return leased_ptr(rt->device, m.vertices) && (m.aabb || leased_ptr(rt->device, m.faces));
    }

    void unlease(int device, const void* array) {
        std::scoped_lock lock(mu);
        leases.erase({device, array});
        for (auto& g : entries) {
            if (g->rt->device == device) std::replace(g->source, g->source + 2, array, {});
        }
    }

    // Evicts entries matching token or leased (vertices, faces), or all if all zero.
    size_t release(int32_t token, const void* vertices, const void* faces) {
        Entries dropped;  // destroyed after mu unlocks
        std::scoped_lock lock(mu);
        const bool all = token == 0 && vertices == nullptr && faces == nullptr;
        take(
            [&](const auto& g) {
                const bool sourced =
                    vertices != nullptr && g->source[0] == vertices && g->source[1] == faces;
                return all || (token > 0 && g->token == token) || sourced;
            },
            &dropped);
        return dropped.size();
    }
};

// NOLINTNEXTLINE(bugprone-throwing-static-initialization)
auto& cache = *new Cache();

enum class Words { skip, fill, compare };

// Launches kernels.cu:prepare (or prepare_aabbs) on mesh against gas's kept copies. When
// flagged is non-null, reads back the error/mismatch flag (blocks on stream). Caller holds rt->mu.
ffi::Error prepare(Runtime* rt, cudaStream_t stream, const Mesh& mesh, const Gas& gas,
                   Words vertices, Words faces, bool* flagged) {
    const unsigned int block = 256;
    const unsigned int wide = mesh.wide;
    const unsigned int cmp_v = vertices == Words::compare;
    if (mesh.aabb) {
        const auto words = static_cast<unsigned int>(6 * mesh.num_vertices);
        const void* args[] = {&mesh.vertices, &gas.kept_vertices, &rt->flag, &words, &wide, &cmp_v};
        const unsigned int blocks = (words + block - 1) / block;
        TRY(rt->enqueue(stream, [&] {
            if (flagged != nullptr) TRY(cudaMemsetAsync(rt->flag, 0, sizeof(int32_t), stream));
            return status(cuLaunchKernel(rt->prepare_aabbs, blocks, 1, 1, block, 1, 1, 0, stream,
                                         const_cast<void**>(args), nullptr));
        }));
    } else {
        const auto v_words =
            static_cast<unsigned int>(vertices == Words::skip ? 0 : 3 * mesh.num_vertices);
        const auto f_words =
            static_cast<unsigned int>(faces == Words::skip ? 0 : 3 * mesh.num_faces);
        const unsigned int cmp_f = faces == Words::compare;
        const void* args[] = {&mesh.vertices, &mesh.faces, &gas.kept_vertices, &gas.kept_faces,
                              &rt->flag,      &v_words,    &f_words,           &wide,
                              &cmp_v,         &cmp_f};
        const unsigned int blocks = (std::max(v_words, f_words) + block - 1) / block;
        TRY(rt->enqueue(stream, [&] {
            if (flagged != nullptr) TRY(cudaMemsetAsync(rt->flag, 0, sizeof(int32_t), stream));
            return status(cuLaunchKernel(rt->prepare, blocks, 1, 1, block, 1, 1, 0, stream,
                                         const_cast<void**>(args), nullptr));
        }));
    }
    if (flagged == nullptr) return ffi::Error::Success();
    int32_t flag = 0;
    TRY(read_i32(stream, rt->flag, &flag));
    *flagged = flag != 0;
    return ffi::Error::Success();
}

// Downloads faces after prepare() rejects an out-of-range index to report [min, max].
ffi::Error index_error(const Mesh& mesh) {
    std::vector<int32_t> faces(3 * mesh.num_faces);
    TRY(cudaMemcpy(faces.data(), mesh.faces, faces.size() * sizeof(int32_t),
                   cudaMemcpyDeviceToHost));
    const auto [lo, hi] = std::minmax_element(faces.begin(), faces.end());
    return ffi::Error::InvalidArgument(
        "opteax face indices span [" + std::to_string(*lo) + ", " + std::to_string(*hi) +
        "] but the mesh has " + std::to_string(mesh.num_vertices) + " vertices, indexed from 0");
}

// Builds a new GAS into *gas, or refits *gas in place when non-null. OptiX reads
// only kept_vertices/kept_faces. On refit with faces_differ set, checks topology
// equality; if *faces_differ comes back true, the refit was skipped and kept_vertices
// was already overwritten, so the caller must evict *gas. Caller holds rt->mu.
ffi::Error accel_build(Runtime* rt, cudaStream_t stream, const Mesh& mesh, bool updatable,
                       std::shared_ptr<Gas>* gas, bool* faces_differ = nullptr) {
    const bool update = *gas != nullptr;
    auto built = update ? *gas : std::make_shared<Gas>();
    if (!update) {
        built->rt = rt;
        built->aabb = mesh.aabb;
        built->num_vertices = mesh.num_vertices;
        built->num_faces = mesh.num_faces;
        built->updatable = updatable;
        const size_t geom_floats = (mesh.aabb ? 6 : 3) * static_cast<size_t>(mesh.num_vertices);
        TRY(cudaMalloc(&built->kept_vertices, geom_floats * sizeof(float)));
        if (!mesh.aabb) {
            TRY(cudaMalloc(&built->kept_faces, 3 * mesh.num_faces * sizeof(int32_t)));
        }
    }

    bool flagged = false;
    Words face_op = mesh.aabb ? Words::skip : Words::fill;
    if (update) face_op = faces_differ != nullptr ? Words::compare : Words::skip;
    TRY(prepare(rt, stream, mesh, *built, Words::fill, face_op,
                face_op == Words::skip ? nullptr : &flagged));
    if (flagged && !update) return index_error(mesh);
    if (faces_differ != nullptr) *faces_differ = flagged;
    if (flagged) return ffi::Error::Success();

    CUdeviceptr d_geom = dptr(built->kept_vertices);
    unsigned int geom_flags = mesh.aabb ? OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL
                                        : OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    OptixBuildInput input = {};
    if (mesh.aabb) {
        input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
        input.customPrimitiveArray.aabbBuffers = &d_geom;
        input.customPrimitiveArray.numPrimitives = static_cast<unsigned int>(mesh.num_vertices);
        input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
        input.customPrimitiveArray.flags = &geom_flags;
        input.customPrimitiveArray.numSbtRecords = 1;
    } else {
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
        input.triangleArray.numVertices = static_cast<unsigned int>(mesh.num_vertices);
        input.triangleArray.vertexBuffers = &d_geom;
        input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        input.triangleArray.indexStrideInBytes = 3 * sizeof(int32_t);
        input.triangleArray.numIndexTriplets = static_cast<unsigned int>(mesh.num_faces);
        input.triangleArray.indexBuffer = dptr(built->kept_faces);
        input.triangleArray.flags = &geom_flags;
        input.triangleArray.numSbtRecords = 1;
    }

    OptixAccelBuildOptions opts = {};
    opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    if (built->updatable) opts.buildFlags |= OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    opts.operation = update ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    TRY(optixAccelComputeMemoryUsage(rt->context, &opts, &input, 1, &sizes));
    if (!update) {
        built->bytes = sizes.outputSizeInBytes;
        TRY(cudaMalloc(&built->buffer, built->bytes));
    }

    const size_t temp_bytes = update ? sizes.tempUpdateSizeInBytes : sizes.tempSizeInBytes;
    TRY(rt->enqueue(stream, [&] {
        void* temp = nullptr;
        TRY(cudaMallocAsync(&temp, temp_bytes, stream));
        const OptixResult res =
            optixAccelBuild(rt->context, stream, &opts, &input, 1, dptr(temp), temp_bytes,
                            dptr(built->buffer), built->bytes, &built->handle, nullptr, 0);
        cudaFreeAsync(temp, stream);
        return status(res);
    }));
    *gas = std::move(built);
    return ffi::Error::Success();
}

// Shared build/refit path for triangle and custom-AABB GAS entries.
ffi::Error build_gas(Runtime* rt, cudaStream_t stream, const Mesh& mesh, const int32_t* token_in,
                     int32_t* token_out, bool allow_update, bool proven) {
    int32_t token = 0;
    TRY(read_i32(stream, token_in, &token));

    Cache::Entries dropped;  // destroyed after rt->mu releases
    std::shared_ptr<Gas> gas;
    std::scoped_lock lock(rt->mu);
    if (token > 0) gas = cache.find(rt, token, mesh);
    if (gas && !(gas->updatable && gas->fits(mesh))) gas = nullptr;
    const bool compare =
        !mesh.aabb && gas && (!proven || gas->claimed) && !cache.same_faces(*gas, mesh);
    if (!gas && token != 0 && !mesh.aabb) gas = cache.find(rt, 0, mesh, /*refittable=*/true);
    if (gas) {
        bool differ = false;
        TRY(accel_build(rt, stream, mesh, true, &gas, compare ? &differ : nullptr));
        if (differ) {
            cache.release(gas->token, nullptr, nullptr);
            dropped.push_back(gas);
            gas.reset();
        }
    }
    if (!gas) {
        if (token != 0) ++cache.rebuilds;
        TRY(accel_build(rt, stream, mesh, allow_update, &gas));
    }
    gas->claimed = false;
    token = cache.put(gas, 0, mesh, &dropped);
    // CUDA stages pageable host sources before returning, so &token is safe here.
    return status(
        cudaMemcpyAsync(token_out, &token, sizeof(token), cudaMemcpyHostToDevice, stream));
}

// Shared cache lookup and transparent rebuild path for trace handlers. Caller holds lock
// on rt->mu and keeps dropped/gas alive until lock releases.
ffi::Error resolve_gas(Runtime* rt, cudaStream_t stream, const Mesh& mesh, const int32_t* token_in,
                       bool proven, std::unique_lock<std::mutex>& lock, Cache::Entries* dropped,
                       std::shared_ptr<Gas>* out) {
    auto gas = cache.find(rt, 0, mesh);
    if (!gas) {
        int32_t token = 0;
        // Release rt->mu while blocking on the stream so other handlers can proceed.
        lock.unlock();
        TRY(read_i32(stream, token_in, &token));
        lock.lock();
        if (token > 0) gas = cache.find(rt, token, mesh);
        // A proven scene's token is only taken if not merely provisionally claimed.
        const bool taken = gas && !(proven && gas->claimed);
        if (gas && !gas->fits(mesh)) gas = nullptr;
        if (gas && (!proven || gas->claimed)) {
            bool differs = false;
            const Words face_cmp = mesh.aabb ? Words::skip : Words::compare;
            TRY(prepare(rt, stream, mesh, *gas, Words::compare, face_cmp, &differs));
            if (differs) gas = nullptr;
        }
        if (gas) {
            gas->claimed = gas->claimed && !proven;
            cache.put(gas, gas->token, mesh, dropped);
        } else {
            ++cache.rebuilds;
            TRY(accel_build(rt, stream, mesh, false, &gas));
            if (token > 0 && !taken) {
                gas->claimed = !proven;
                cache.put(gas, token, mesh, dropped);
            } else if (cache.leased(rt, mesh)) {
                cache.put(gas, 0, mesh, dropped);
            }
        }
    }
    *out = std::move(gas);
    return ffi::Error::Success();
}

// XLA FFI handler: builds a triangle GAS, or refits an updatable GAS when token_in > 0.
ffi::Error Build(cudaStream_t stream, ffi::Buffer<ffi::S32> token_in, ffi::AnyBuffer vertices,
                 ffi::Buffer<ffi::S32> faces, ffi::ResultBuffer<ffi::S32> token_out,
                 int64_t allow_update, int64_t proven) {
    Runtime* rt = nullptr;
    TRY(current_runtime(&rt));
    Mesh mesh;
    TRY(mesh_of(vertices, faces, &mesh));
    return build_gas(rt, stream, mesh, token_in.typed_data(), token_out->typed_data(),
                     allow_update != 0, proven != 0);
}

// XLA FFI handler: builds a custom-AABB GAS, or refits an updatable GAS when token_in > 0.
ffi::Error BuildAabbs(cudaStream_t stream, ffi::Buffer<ffi::S32> token_in, ffi::AnyBuffer aabbs,
                      ffi::ResultBuffer<ffi::S32> token_out, int64_t allow_update, int64_t proven) {
    Mesh mesh;
    TRY(aabbs_of(aabbs, &mesh));
    if (mesh.num_vertices == 0) {
        return status(cudaMemsetAsync(token_out->typed_data(), 0, sizeof(int32_t), stream));
    }
    Runtime* rt = nullptr;
    TRY(current_runtime(&rt));
    return build_gas(rt, stream, mesh, token_in.typed_data(), token_out->typed_data(),
                     allow_update != 0, proven != 0);
}

// XLA FFI handler: traces rays against a triangle GAS. Writes PRED (any_hit) or S32
// (closest face index, -1 on miss).
ffi::Error Trace(cudaStream_t stream, ffi::Buffer<ffi::S32> token_in, ffi::AnyBuffer vertices,
                 ffi::Buffer<ffi::S32> faces, ffi::Buffer<ffi::F32> origins,
                 ffi::Buffer<ffi::F32> directions, ffi::Result<ffi::AnyBuffer> out, double tmin,
                 double tmax, int64_t ray_flags, int64_t proven) {
    const auto num_rays = static_cast<unsigned int>(out->element_count());
    if (num_rays == 0) return ffi::Error::Success();
    Runtime* rt = nullptr;
    TRY(current_runtime(&rt));
    Mesh mesh;
    TRY(mesh_of(vertices, faces, &mesh));

    // Order matters: lock unlocks before transient gas or dropped run ~Gas.
    Cache::Entries dropped;
    std::shared_ptr<Gas> gas;
    std::unique_lock<std::mutex> lock(rt->mu);
    TRY(resolve_gas(rt, stream, mesh, token_in.typed_data(), proven != 0, lock, &dropped, &gas));

    LaunchParams params = {};
    params.handle = gas->handle;
    params.origins = reinterpret_cast<const float3*>(origins.typed_data());
    params.directions = reinterpret_cast<const float3*>(directions.typed_data());
    params.tmin = static_cast<float>(tmin);
    params.tmax = static_cast<float>(tmax);
    params.ray_flags = static_cast<uint32_t>(ray_flags);
    if (out->element_type() == ffi::PRED) {
        params.hit_any = static_cast<uint8_t*>(out->untyped_data());
        params.ray_flags |=
            OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT;
    } else {
        params.hit_face = static_cast<int32_t*>(out->untyped_data());
    }
    return rt->enqueue(stream, [&] {
        TRY(cudaMemcpyAsync(rt->params, &params, sizeof(params), cudaMemcpyHostToDevice, stream));
        return status(optixLaunch(rt->pipeline, stream, dptr(rt->params), sizeof(params), &rt->sbt,
                                  num_rays, 1, 1));
    });
}

// XLA FFI handler: collects all overlapping AABB indices (up to max_hits) and true overlap
// counts per query. Empty directions selects point-in-AABB mode; otherwise ray-segment mode.
ffi::Error TraceAabbs(cudaStream_t stream, ffi::Buffer<ffi::S32> token_in, ffi::AnyBuffer aabbs,
                      ffi::Buffer<ffi::F32> origins, ffi::Buffer<ffi::F32> directions,
                      ffi::ResultBuffer<ffi::S32> indices, ffi::ResultBuffer<ffi::S32> counts,
                      double tmin, double tmax, int64_t proven) {
    const auto num_rays = static_cast<unsigned int>(counts->element_count());
    if (num_rays == 0) return ffi::Error::Success();
    Mesh mesh;
    TRY(aabbs_of(aabbs, &mesh));
    if (mesh.num_vertices == 0) {
        if (indices->element_count() > 0) {
            TRY(cudaMemsetAsync(indices->typed_data(), 0xFF,
                                indices->element_count() * sizeof(int32_t), stream));
        }
        return status(cudaMemsetAsync(counts->typed_data(), 0, num_rays * sizeof(int32_t), stream));
    }
    Runtime* rt = nullptr;
    TRY(current_runtime(&rt));

    Cache::Entries dropped;
    std::shared_ptr<Gas> gas;
    std::unique_lock<std::mutex> lock(rt->mu);
    TRY(resolve_gas(rt, stream, mesh, token_in.typed_data(), proven != 0, lock, &dropped, &gas));

    const auto max_hits = static_cast<uint32_t>(indices->element_count() / num_rays);
    LaunchParams params = {};
    params.handle = gas->handle;
    params.origins = reinterpret_cast<const float3*>(origins.typed_data());
    params.directions = directions.element_count() > 0
                            ? reinterpret_cast<const float3*>(directions.typed_data())
                            : nullptr;
    params.aabbs = static_cast<const OptixAabb*>(gas->kept_vertices);
    params.all_indices = max_hits > 0 ? indices->typed_data() : nullptr;
    params.hit_counts = counts->typed_data();
    params.tmin = static_cast<float>(tmin);
    params.tmax = static_cast<float>(tmax);
    params.max_hits = max_hits;
    return rt->enqueue(stream, [&] {
        TRY(cudaMemcpyAsync(rt->params, &params, sizeof(params), cudaMemcpyHostToDevice, stream));
        return status(optixLaunch(rt->pipeline, stream, dptr(rt->params), sizeof(params),
                                  &rt->aabb_sbt, num_rays, 1, 1));
    });
}

XLA_FFI_DEFINE_HANDLER(kBuild, Build,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<cudaStream_t>>()
                           .Arg<ffi::Buffer<ffi::S32>>()
                           .Arg<ffi::AnyBuffer>()
                           .Arg<ffi::Buffer<ffi::S32>>()
                           .Ret<ffi::Buffer<ffi::S32>>()
                           .Attr<int64_t>("allow_update")
                           .Attr<int64_t>("proven"));

XLA_FFI_DEFINE_HANDLER(kBuildAabbs, BuildAabbs,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<cudaStream_t>>()
                           .Arg<ffi::Buffer<ffi::S32>>()
                           .Arg<ffi::AnyBuffer>()
                           .Ret<ffi::Buffer<ffi::S32>>()
                           .Attr<int64_t>("allow_update")
                           .Attr<int64_t>("proven"));

XLA_FFI_DEFINE_HANDLER(kTrace, Trace,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<cudaStream_t>>()
                           .Arg<ffi::Buffer<ffi::S32>>()
                           .Arg<ffi::AnyBuffer>()
                           .Arg<ffi::Buffer<ffi::S32>>()
                           .Arg<ffi::Buffer<ffi::F32>>()
                           .Arg<ffi::Buffer<ffi::F32>>()
                           .Ret<ffi::AnyBuffer>()
                           .Attr<double>("tmin")
                           .Attr<double>("tmax")
                           .Attr<int64_t>("ray_flags")
                           .Attr<int64_t>("proven"));

XLA_FFI_DEFINE_HANDLER(kTraceAabbs, TraceAabbs,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<cudaStream_t>>()
                           .Arg<ffi::Buffer<ffi::S32>>()
                           .Arg<ffi::AnyBuffer>()
                           .Arg<ffi::Buffer<ffi::F32>>()
                           .Arg<ffi::Buffer<ffi::F32>>()
                           .Ret<ffi::Buffer<ffi::S32>>()
                           .Ret<ffi::Buffer<ffi::S32>>()
                           .Attr<double>("tmin")
                           .Attr<double>("tmax")
                           .Attr<int64_t>("proven"));

}  // namespace
}  // namespace opteax

NB_MODULE(_optix_ffi, m) {
    using namespace opteax;
    const auto at = [](uintptr_t addr) { return reinterpret_cast<const void*>(addr); };
    m.def("handlers", [] {
        nb::dict h;
        h["build"] = nb::capsule(reinterpret_cast<void*>(kBuild));
        h["build_aabbs"] = nb::capsule(reinterpret_cast<void*>(kBuildAabbs));
        h["trace"] = nb::capsule(reinterpret_cast<void*>(kTrace));
        h["trace_aabbs"] = nb::capsule(reinterpret_cast<void*>(kTraceAabbs));
        return h;
    });
    m.def("lease", [at](int dev, uintptr_t addr) {
        std::scoped_lock lock(cache.mu);
        cache.leases.insert({dev, at(addr)});
    });
    m.def("unlease", [at](int dev, uintptr_t addr) { cache.unlease(dev, at(addr)); });
    m.def("release", [at](int32_t tok, uintptr_t v, uintptr_t f) {
        return (tok > 0 || v != 0) && cache.release(tok, at(v), at(f)) > 0;
    });
    m.def("clear_cache", [] { cache.release(0, nullptr, nullptr); });
    m.def("cache_size", [] {
        std::scoped_lock lock(cache.mu);
        return cache.entries.size();
    });
    m.def("cache_capacity", &Cache::capacity);
    m.def("rebuild_count", [] { return cache.rebuilds.load(); });
    m.def("shutdown", [] {
        // Evict all GASes first so ~Gas runs while their Runtime/OptiX contexts exist.
        cache.release(0, nullptr, nullptr);
        std::scoped_lock lock(runtimes_mu);
        runtimes.clear();
    });
}
