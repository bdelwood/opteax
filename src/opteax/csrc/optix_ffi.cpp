// Initial C++ OptiX runtime and XLA FFI build/trace handlers.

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
    void* params = nullptr;

    ~Runtime() {
        cudaFree(params);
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

ffi::Error current_runtime(Runtime** out) {
    int device = 0;
    TRY(cudaGetDevice(&device));
    std::scoped_lock lock(state_mu);
    auto& rt = runtimes[device];
    if (!rt) {
        static const OptixResult loaded = optixInit();
        TRY(loaded);
        auto created = std::make_unique<Runtime>();
        created->device = device;
        OptixDeviceContextOptions opts = {};
        opts.logCallbackLevel = 2;
        TRY(optixDeviceContextCreate(nullptr, &opts, &created->context));
        TRY(cudaMalloc(&created->params, sizeof(LaunchParams)));
        rt = std::move(created);
    }
    *out = rt.get();
    return ffi::Error::Success();
}

ffi::Error Build(cudaStream_t stream, ffi::Buffer<ffi::F32> vertices, ffi::Buffer<ffi::S32> faces,
                 ffi::ResultBuffer<ffi::S32> token_out) {
    Runtime* rt = nullptr;
    TRY(current_runtime(&rt));
    const auto num_vertices = static_cast<unsigned int>(vertices.element_count() / 3);
    const auto num_faces = static_cast<unsigned int>(faces.element_count() / 3);
    if (num_vertices < 3 || num_faces < 1) {
        return ffi::Error::InvalidArgument("opteax needs at least 3 vertices and 1 face");
    }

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

XLA_FFI_DEFINE_HANDLER(kBuild, Build,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::PlatformStream<cudaStream_t>>()
                           .Arg<ffi::Buffer<ffi::F32>>()
                           .Arg<ffi::Buffer<ffi::S32>>()
                           .Ret<ffi::Buffer<ffi::S32>>());

}  // namespace
}  // namespace opteax

NB_MODULE(_optix_ffi, m) {
    using namespace opteax;
    m.def("handlers", [] {
        nb::dict h;
        h["build"] = nb::capsule(reinterpret_cast<void*>(kBuild));
        return h;
    });
    m.def("shutdown", [] {
        std::scoped_lock lock(state_mu);
        gas_by_token.clear();
        runtimes.clear();
    });
}
