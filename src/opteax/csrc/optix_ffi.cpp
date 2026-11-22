// OptiX runtime, pipeline, SBT, and XLA FFI build/trace handlers.

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include "nanobind/nanobind.h"
#include "xla/ffi/api/ffi.h"

#include "params.h"
#include "shaders_ir.h"

namespace ffi = xla::ffi;
namespace nb = nanobind;

namespace opteax {
namespace {

CUdeviceptr dptr(const void* p) { return reinterpret_cast<CUdeviceptr>(p); }

ffi::Error failed(const char* api, const char* text) {
    return ffi::Error::Internal(std::string("opteax ") + api + " error: " + (text ? text : "?"));
}
ffi::Error status(ffi::Error err) { return err; }
ffi::Error status(cudaError_t code) {
    return code == cudaSuccess ? ffi::Error::Success() : failed("CUDA", cudaGetErrorString(code));
}
ffi::Error status(OptixResult code) {
    return code == OPTIX_SUCCESS ? ffi::Error::Success() : failed("OptiX", optixGetErrorName(code));
}

#define TRY(call)                                                                                      do {                                                                                                   if (ffi::Error err_ = status(call); err_.failure()) return err_;                               } while (0)

struct Runtime {
    std::mutex mu;
    int device = 0;
    OptixDeviceContext context = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup groups[3] = {};
    OptixPipeline pipeline = nullptr;
    OptixShaderBindingTable sbt = {};
    void* sbt_records = nullptr;
    void* params = nullptr;

    ~Runtime() {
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

struct Gas {
    OptixTraversableHandle handle = 0;
    void* buffer = nullptr;
    size_t bytes = 0;

    ~Gas() { cudaFree(buffer); }
};

std::mutex state_mu;
auto& runtimes = *new std::map<int, std::unique_ptr<Runtime>>();
auto& gas_by_token = *new std::map<int32_t, std::shared_ptr<Gas>>();
int32_t next_token = 1;

ffi::Error create_runtime(int device, std::unique_ptr<Runtime>* out) {
    static const OptixResult loaded = optixInit();
    TRY(loaded);
    auto rt = std::make_unique<Runtime>();
    rt->device = device;

    OptixDeviceContextOptions ctx_opts = {};
    ctx_opts.logCallbackLevel = 2;
    TRY(optixDeviceContextCreate(nullptr, &ctx_opts, &rt->context));

    char log[4096] = "";
    size_t log_size = sizeof(log);
    OptixModuleCompileOptions mod_opts = {};
    mod_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    OptixPipelineCompileOptions pipe_opts = {};
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipe_opts.numPayloadValues = 1;
    pipe_opts.numAttributeValues = 2;
    pipe_opts.pipelineLaunchParamsVariableName = "params";
    pipe_opts.pipelineLaunchParamsSizeInBytes = sizeof(LaunchParams);
    pipe_opts.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    TRY(optixModuleCreate(rt->context, &mod_opts, &pipe_opts,
                          reinterpret_cast<const char*>(kShadersIr), kShadersIr_size, log,
                          &log_size, &rt->module));

    OptixProgramGroupDesc descs[3] = {};
    descs[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[0].raygen = {rt->module, "__raygen__trace"};
    descs[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    descs[1].miss = {rt->module, "__miss__trace"};
    descs[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[2].hitgroup.moduleCH = rt->module;
    descs[2].hitgroup.entryFunctionNameCH = "__closesthit__trace";
    OptixProgramGroupOptions group_opts = {};
    log_size = sizeof(log);
    TRY(optixProgramGroupCreate(rt->context, descs, 3, &group_opts, log, &log_size, rt->groups));

    OptixPipelineLinkOptions link_opts = {};
    link_opts.maxTraceDepth = 1;
    log_size = sizeof(log);
    TRY(optixPipelineCreate(rt->context, &pipe_opts, &link_opts, rt->groups, 3, log, &log_size,
                            &rt->pipeline));

    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
        char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    } records[3] = {};
    for (int i = 0; i < 3; ++i) TRY(optixSbtRecordPackHeader(rt->groups[i], &records[i]));
    TRY(cudaMalloc(&rt->sbt_records, sizeof(records)));
    TRY(cudaMemcpy(rt->sbt_records, records, sizeof(records), cudaMemcpyHostToDevice));
    const CUdeviceptr base = dptr(rt->sbt_records);
    rt->sbt.raygenRecord = base;
    rt->sbt.missRecordBase = base + sizeof(Record);
    rt->sbt.missRecordStrideInBytes = sizeof(Record);
    rt->sbt.missRecordCount = 1;
    rt->sbt.hitgroupRecordBase = base + 2 * sizeof(Record);
    rt->sbt.hitgroupRecordStrideInBytes = sizeof(Record);
    rt->sbt.hitgroupRecordCount = 1;

    TRY(cudaMalloc(&rt->params, sizeof(LaunchParams)));
    *out = std::move(rt);
    return ffi::Error::Success();
}

ffi::Error current_runtime(Runtime** out) {
    int device = 0;
    TRY(cudaGetDevice(&device));
    std::scoped_lock lock(state_mu);
    auto& rt = runtimes[device];
    if (!rt) TRY(create_runtime(device, &rt));
    *out = rt.get();
    return ffi::Error::Success();
}

ffi::Error Build(cudaStream_t stream, ffi::Buffer<ffi::F32> vertices, ffi::Buffer<ffi::S32> faces,
                 ffi::ResultBuffer<ffi::S32> token_out) {
    Runtime* rt = nullptr;
    TRY(current_runtime(&rt));
    const auto num_vertices = static_cast<unsigned int>(vertices.element_count() / 3);
    const auto num_faces = static_cast<unsigned int>(faces.element_count() / 3);

    CUdeviceptr d_vertices = dptr(vertices.typed_data());
    unsigned int geom_flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
    input.triangleArray.numVertices = num_vertices;
    input.triangleArray.vertexBuffers = &d_vertices;
    input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    input.triangleArray.indexStrideInBytes = 3 * sizeof(int32_t);
    input.triangleArray.numIndexTriplets = num_faces;
    input.triangleArray.indexBuffer = dptr(faces.typed_data());
    input.triangleArray.flags = &geom_flags;
    input.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions opts = {};
    opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    opts.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    TRY(optixAccelComputeMemoryUsage(rt->context, &opts, &input, 1, &sizes));

    auto gas = std::make_shared<Gas>();
    gas->bytes = sizes.outputSizeInBytes;
    TRY(cudaMalloc(&gas->buffer, gas->bytes));

    void* temp = nullptr;
    TRY(cudaMallocAsync(&temp, sizes.tempSizeInBytes, stream));
    const OptixResult res =
        optixAccelBuild(rt->context, stream, &opts, &input, 1, dptr(temp), sizes.tempSizeInBytes,
                        dptr(gas->buffer), gas->bytes, &gas->handle, nullptr, 0);
    cudaFreeAsync(temp, stream);
    TRY(res);

    int32_t token = 0;
    {
        std::scoped_lock lock(state_mu);
        token = next_token++;
        gas_by_token[token] = std::move(gas);
    }
    return status(cudaMemcpyAsync(token_out->typed_data(), &token, sizeof(token),
                                  cudaMemcpyHostToDevice, stream));
}

ffi::Error Trace(cudaStream_t stream, ffi::Buffer<ffi::S32> token_in, ffi::Buffer<ffi::F32> origins,
                 ffi::Buffer<ffi::F32> directions, ffi::Result<ffi::AnyBuffer> out, double tmin,
                 double tmax, int64_t ray_flags) {
    const auto num_rays = static_cast<unsigned int>(out->element_count());
    if (num_rays == 0) return ffi::Error::Success();
    Runtime* rt = nullptr;
    TRY(current_runtime(&rt));

    int32_t token = 0;
    TRY(cudaMemcpyAsync(&token, token_in.typed_data(), sizeof(int32_t), cudaMemcpyDeviceToHost,
                        stream));
    TRY(cudaStreamSynchronize(stream));

    std::shared_ptr<Gas> gas;
    {
        std::scoped_lock lock(state_mu);
        auto it = gas_by_token.find(token);
        if (it == gas_by_token.end()) {
            return ffi::Error::InvalidArgument("unknown opteax scene token");
        }
        gas = it->second;
    }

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
    std::scoped_lock lock(rt->mu);
    TRY(cudaMemcpyAsync(rt->params, &params, sizeof(params), cudaMemcpyHostToDevice, stream));
    return status(optixLaunch(rt->pipeline, stream, dptr(rt->params), sizeof(params), &rt->sbt,
                              num_rays, 1, 1));
}

XLA_FFI_DEFINE_HANDLER(kBuild, Build,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<cudaStream_t>>()
                           .Arg<ffi::Buffer<ffi::F32>>()
                           .Arg<ffi::Buffer<ffi::S32>>()
                           .Ret<ffi::Buffer<ffi::S32>>());

XLA_FFI_DEFINE_HANDLER(kTrace, Trace,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<cudaStream_t>>()
                           .Arg<ffi::Buffer<ffi::S32>>()
                           .Arg<ffi::Buffer<ffi::F32>>()
                           .Arg<ffi::Buffer<ffi::F32>>()
                           .Ret<ffi::AnyBuffer>()
                           .Attr<double>("tmin")
                           .Attr<double>("tmax")
                           .Attr<int64_t>("ray_flags"));

}  // namespace
}  // namespace opteax

NB_MODULE(_optix_ffi, m) {
    using namespace opteax;
    m.def("handlers", [] {
        nb::dict h;
        h["build"] = nb::capsule(reinterpret_cast<void*>(kBuild));
        h["trace"] = nb::capsule(reinterpret_cast<void*>(kTrace));
        return h;
    });
    m.def("shutdown", [] {
        std::scoped_lock lock(state_mu);
        gas_by_token.clear();
        runtimes.clear();
    });
}
