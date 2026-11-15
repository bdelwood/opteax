// XLA FFI native extension skeleton for OptiX RT-core ray tracing.

#include <cstdint>
#include <string>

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

ffi::Error failed(const char* api, const char* text) {
    return ffi::Error::Internal(std::string("opteax ") + api + " error: " + (text ? text : "?"));
}

ffi::Error status(cudaError_t code) {
    return code == cudaSuccess ? ffi::Error::Success() : failed("CUDA", cudaGetErrorString(code));
}

ffi::Error status(OptixResult code) {
    return code == OPTIX_SUCCESS ? ffi::Error::Success() : failed("OptiX", optixGetErrorName(code));
}

struct Runtime {
    int device = 0;
    OptixDeviceContext context = nullptr;

    ~Runtime() {
        if (context) optixDeviceContextDestroy(context);
    }
};

}  // namespace
}  // namespace opteax

NB_MODULE(_optix_ffi, m) {
    m.doc() = "Native OptiX XLA FFI extension for opteax";
}
