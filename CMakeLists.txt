cmake_minimum_required(VERSION 3.26...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# For clangd and clang-tidy.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)
find_package(nanobind CONFIG REQUIRED)

# Locate CUDA runtime from the active Python environment's nvidia/* wheels,
# falling back to the system CUDA toolkit if present.
set(_site_prefix "")
foreach(_p IN LISTS CMAKE_PREFIX_PATH)
  if(_p MATCHES "site-packages" OR _p MATCHES "dist-packages")
    if(EXISTS "${_p}/nvidia")
      set(_site_prefix "${_p}")
      break()
    endif()
  endif()
endforeach()

set(ENV_NVIDIA_LIB_DIRS "")
set(ENV_NVIDIA_INCLUDE_DIRS "")
set(ENV_NVIDIA_LEAFS "")

if(_site_prefix AND EXISTS "${_site_prefix}/nvidia")
  file(GLOB _nvidia_candidates LIST_DIRECTORIES true "${_site_prefix}/nvidia/*")
  foreach(_cand IN LISTS _nvidia_candidates)
    if(IS_DIRECTORY "${_cand}")
      if(EXISTS "${_cand}/lib")
        list(APPEND ENV_NVIDIA_LIB_DIRS "${_cand}/lib")
        get_filename_component(_leaf "${_cand}" NAME)
        list(APPEND ENV_NVIDIA_LEAFS "${_leaf}")
      endif()
      if(EXISTS "${_cand}/include")
        list(APPEND ENV_NVIDIA_INCLUDE_DIRS "${_cand}/include")
      endif()
    endif()
  endforeach()
endif()

list(REMOVE_DUPLICATES ENV_NVIDIA_LIB_DIRS)
list(REMOVE_DUPLICATES ENV_NVIDIA_INCLUDE_DIRS)
list(REMOVE_DUPLICATES ENV_NVIDIA_LEAFS)

find_library(CUDART_LIB
  NAMES cudart libcudart libcudart.so.13 libcudart.so.12 libcudart.so
  HINTS ${ENV_NVIDIA_LIB_DIRS}
  NO_DEFAULT_PATH
)
if(NOT CUDART_LIB)
  find_library(CUDART_LIB
    NAMES cudart libcudart libcudart.so
    HINTS $ENV{CUDA_HOME}/lib64 /opt/cuda/lib64 /usr/local/cuda/lib64
    REQUIRED
  )
endif()
message(STATUS "Found libcudart: ${CUDART_LIB}")

# Locate nvcc for compiling the OptiX device shaders to OptiX-IR.
find_program(NVCC_EXECUTABLE
  NAMES nvcc
  HINTS $ENV{CUDA_HOME}/bin /opt/cuda/bin /usr/local/cuda/bin
  REQUIRED
)
message(STATUS "Found nvcc: ${NVCC_EXECUTABLE}")

# Locate OptiX headers (OPTIX_INCLUDE_DIR -> third_party/optix-dev/include -> FetchContent).
set(OPTIX_INCLUDE_DIR "$ENV{OPTIX_INCLUDE_DIR}" CACHE PATH "Path to OptiX include directory")
if(NOT OPTIX_INCLUDE_DIR OR NOT EXISTS "${OPTIX_INCLUDE_DIR}/optix.h")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/optix-dev/include/optix.h")
    set(OPTIX_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/optix-dev/include")
  else()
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
endif()
message(STATUS "OptiX include directory: ${OPTIX_INCLUDE_DIR}")

# XLA FFI headers from jaxlib.
execute_process(
  COMMAND "${Python_EXECUTABLE}" "-c" "from jax import ffi; print(ffi.include_dir())"
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE XLA_FFI_INCLUDE_DIR
  RESULT_VARIABLE _xla_res
)
if(NOT _xla_res EQUAL 0)
  message(FATAL_ERROR "Failed to query jax.ffi.include_dir()")
endif()
message(STATUS "XLA FFI include directory: ${XLA_FFI_INCLUDE_DIR}")

# Compile OptiX shaders to OptiX-IR and embed as a C++ header byte array.
set(SHADERS_CU "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc/shaders.cu")
set(PARAMS_H "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc/params.h")
set(SHADERS_OPTIXIR "${CMAKE_CURRENT_BINARY_DIR}/shaders.optixir")
set(SHADERS_IR_H "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders_ir.h")

add_custom_command(
  OUTPUT "${SHADERS_OPTIXIR}"
  COMMAND "${NVCC_EXECUTABLE}"
    --optix-ir
    -arch=sm_75
    -O3
    --use_fast_math
    -I"${OPTIX_INCLUDE_DIR}"
    -I"${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc"
    "${SHADERS_CU}"
    -o "${SHADERS_OPTIXIR}"
  DEPENDS "${SHADERS_CU}" "${PARAMS_H}"
  COMMENT "Compiling OptiX shaders to OptiX-IR"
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
  COMMENT "Embedding OptiX-IR into shaders_ir.h"
  VERBATIM
)

# Compile the plain CUDA kernels to PTX and embed them the same way. They are loaded at
# run time through the driver API, so the module needs no CUDA language support in CMake.
set(KERNELS_CU "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc/kernels.cu")
set(KERNELS_PTX "${CMAKE_CURRENT_BINARY_DIR}/kernels.ptx")
set(KERNELS_PTX_H "${CMAKE_CURRENT_BINARY_DIR}/generated/kernels_ptx.h")

add_custom_command(
  OUTPUT "${KERNELS_PTX}"
  COMMAND "${NVCC_EXECUTABLE}" --ptx -arch=sm_75 -O3 "${KERNELS_CU}" -o "${KERNELS_PTX}"
  DEPENDS "${KERNELS_CU}"
  COMMENT "Compiling CUDA kernels to PTX"
  VERBATIM
)

add_custom_command(
  OUTPUT "${KERNELS_PTX_H}"
  COMMAND "${Python_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc/embed_ir.py"
    "${KERNELS_PTX}"
    "${KERNELS_PTX_H}"
    kKernelsPtx
  DEPENDS "${KERNELS_PTX}" "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc/embed_ir.py"
  COMMENT "Embedding PTX into kernels_ptx.h"
  VERBATIM
)

# Driver library ships with the NVIDIA driver; fall back to toolkit stubs on CPU-only build hosts.
find_library(CUDA_DRIVER_LIB
  NAMES cuda libcuda.so.1
  HINTS $ENV{CUDA_HOME}/lib64/stubs /usr/local/cuda/lib64/stubs /opt/cuda/lib64/stubs
  REQUIRED
)
message(STATUS "Found libcuda: ${CUDA_DRIVER_LIB}")

nanobind_add_module(_optix_ffi STABLE_ABI NOMINSIZE
  src/opteax/csrc/optix_ffi.cpp
  "${SHADERS_IR_H}"
  "${KERNELS_PTX_H}"
)

target_include_directories(_optix_ffi PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/opteax/csrc"
  "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
# SYSTEM keeps warnings from the XLA, OptiX and CUDA headers out of the build.
target_include_directories(_optix_ffi SYSTEM PRIVATE
  "${XLA_FFI_INCLUDE_DIR}"
  "${OPTIX_INCLUDE_DIR}"
  ${ENV_NVIDIA_INCLUDE_DIRS}
  $ENV{CUDA_HOME}/include
  /opt/cuda/include
  /usr/local/cuda/include
)

target_link_libraries(_optix_ffi PRIVATE
  "${CUDART_LIB}"
  "${CUDA_DRIVER_LIB}"
  ${CMAKE_DL_LIBS}
)

target_compile_options(_optix_ffi PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wno-attributes>
)

set(ENV_NVIDIA_BUILD_RPATH "")
foreach(_libdir IN LISTS ENV_NVIDIA_LIB_DIRS)
  if(ENV_NVIDIA_BUILD_RPATH)
    set(ENV_NVIDIA_BUILD_RPATH "${ENV_NVIDIA_BUILD_RPATH}:${_libdir}")
  else()
    set(ENV_NVIDIA_BUILD_RPATH "${_libdir}")
  endif()
endforeach()

set(ENV_NVIDIA_INSTALL_RPATH "")
foreach(_leaf IN LISTS ENV_NVIDIA_LEAFS)
  if(ENV_NVIDIA_INSTALL_RPATH)
    set(ENV_NVIDIA_INSTALL_RPATH "${ENV_NVIDIA_INSTALL_RPATH}:$ORIGIN/../nvidia/${_leaf}/lib")
  else()
    set(ENV_NVIDIA_INSTALL_RPATH "$ORIGIN/../nvidia/${_leaf}/lib")
  endif()
endforeach()

set_target_properties(_optix_ffi PROPERTIES
  BUILD_RPATH "${ENV_NVIDIA_BUILD_RPATH}"
  INSTALL_RPATH "${ENV_NVIDIA_INSTALL_RPATH}:${ENV_NVIDIA_BUILD_RPATH}"
  INSTALL_RPATH_USE_LINK_PATH FALSE
)

install(TARGETS _optix_ffi LIBRARY DESTINATION opteax)
