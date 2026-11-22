cmake_minimum_required(VERSION 3.26...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)
find_package(nanobind CONFIG REQUIRED)

find_library(CUDART_LIB
  NAMES cudart libcudart libcudart.so.13 libcudart.so
  HINTS $ENV{CUDA_HOME}/lib64 /opt/cuda/lib64 /usr/local/cuda/lib64
  REQUIRED
)
find_library(CUDA_DRIVER_LIB
  NAMES cuda libcuda.so.1
  HINTS $ENV{CUDA_HOME}/lib64/stubs /usr/local/cuda/lib64/stubs /opt/cuda/lib64/stubs
  REQUIRED
)
find_program(NVCC_EXECUTABLE
  NAMES nvcc
  HINTS $ENV{CUDA_HOME}/bin /opt/cuda/bin /usr/local/cuda/bin
  REQUIRED
)

execute_process(
  COMMAND "${Python_EXECUTABLE}" "-c" "from jax import ffi; print(ffi.include_dir())"
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE XLA_FFI_INCLUDE_DIR
  RESULT_VARIABLE _xla_res
)
if(NOT _xla_res EQUAL 0)
  message(FATAL_ERROR "Failed to query jax.ffi.include_dir()")
endif()

set(OPTIX_INCLUDE_DIR "$ENV{OPTIX_INCLUDE_DIR}" CACHE PATH "Path to OptiX include directory")
if(NOT OPTIX_INCLUDE_DIR OR NOT EXISTS "${OPTIX_INCLUDE_DIR}/optix.h")
  include(FetchContent)
  FetchContent_Declare(
    optix_dev
    GIT_REPOSITORY https://github.com/NVIDIA/optix-dev.git
    GIT_TAG v9.1.0
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(optix_dev)
  set(OPTIX_INCLUDE_DIR "${optix_dev_SOURCE_DIR}/include")
endif()

set(SHADERS_CU "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc/shaders.cu")
set(PARAMS_H "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc/params.h")
set(SHADERS_OPTIXIR "${CMAKE_CURRENT_BINARY_DIR}/shaders.optixir")
set(SHADERS_IR_H "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders_ir.h")

add_custom_command(
  OUTPUT "${SHADERS_OPTIXIR}"
  COMMAND "${NVCC_EXECUTABLE}"
    --optix-ir -arch=sm_75 -O3 --use_fast_math
    -I"${OPTIX_INCLUDE_DIR}"
    -I"${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc"
    "${SHADERS_CU}"
    -o "${SHADERS_OPTIXIR}"
  DEPENDS "${SHADERS_CU}" "${PARAMS_H}"
  VERBATIM
)
add_custom_command(
  OUTPUT "${SHADERS_IR_H}"
  COMMAND "${Python_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc/embed_ir.py"
    "${SHADERS_OPTIXIR}"
    "${SHADERS_IR_H}"
    kShadersIr
  DEPENDS "${SHADERS_OPTIXIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc/embed_ir.py"
  VERBATIM
)

nanobind_add_module(_optix_ffi STABLE_ABI NOMINSIZE
  src/opteax/csrc/optix_ffi.cpp
  "${SHADERS_IR_H}"
)
target_include_directories(_optix_ffi PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc"
  "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_include_directories(_optix_ffi SYSTEM PRIVATE
  "${XLA_FFI_INCLUDE_DIR}"
  "${OPTIX_INCLUDE_DIR}"
  $ENV{CUDA_HOME}/include
  /opt/cuda/include
  /usr/local/cuda/include
)
target_link_libraries(_optix_ffi PRIVATE "${CUDART_LIB}" "${CUDA_DRIVER_LIB}" ${CMAKE_DL_LIBS})
install(TARGETS _optix_ffi LIBRARY DESTINATION opteax)
