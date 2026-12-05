# strata-q4-lite: the Qwen4-35B-A3B (.strata v1.1, Compact / Balanced / Ultra) CUDA engine.  Standalone like src/ling32:
#
#   cmake -S engine/src/q4lite -B build-q4lite -DQ4LITE_CUDA_ARCH="86" [-G Ninja]
#   cmake --build build-q4lite -j
#
# Compiles Ling's generic S_K kernels (src/ling32, not edited) and the Flash-Next kernels at the q4_lite geometry into its own target; the shape
# component is `strata-q4-lite`.  strata-engine and strata-ling32 are not touched.
cmake_minimum_required(VERSION 3.24)
project(strata_q4lite LANGUAGES C CXX)

get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# the model shape the shared kernels are compiled for: q4_lite (include/strata/core/geometries/q4_lite.hpp)
set(STRATA_GEOMETRY "q4_lite" CACHE STRING "")
include(${engine_root}/cmake/strata_geometry.cmake)

# The ONE version: engine/CMakeLists.txt (like Ling)
set(Q4LITE_VERSION "" CACHE STRING "override of the engine version (empty: read engine/CMakeLists.txt)")
if(NOT Q4LITE_VERSION)
  file(READ "${engine_root}/CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(Q4LITE_VERSION "${CMAKE_MATCH_1}")
endif()
message(STATUS "strata-q4-lite version ${Q4LITE_VERSION}")

set(Q4LITE_CUDA_ARCH "86" CACHE STRING "CUDA architectures (semicolon list)")
option(Q4LITE_HIP "Build for AMD (HIP, wave32 RDNA2 / RDNA3 / RDNA4) instead of CUDA" OFF)
set(Q4LITE_HIP_ARCH "gfx1201" CACHE STRING "HIP architectures (semicolon list)")
if(Q4LITE_HIP)
  set(CMAKE_HIP_ARCHITECTURES ${Q4LITE_HIP_ARCH})   # before the first target
endif()
option(Q4LITE_VENDORED_ZSTD "Link the bundled zstd decoder even when the system has libzstd (release packages)" OFF)
find_package(Threads REQUIRED)

# --- zstd (the reader only decompresses) ---
find_library(ZSTD_LIBRARY NAMES zstd libzstd zstd_static)
find_path(ZSTD_INCLUDE_DIR zstd.h)
if(NOT Q4LITE_VENDORED_ZSTD AND ZSTD_LIBRARY AND ZSTD_INCLUDE_DIR)
  set(_zstd_link "${ZSTD_LIBRARY}")
  set(_zstd_inc "${ZSTD_INCLUDE_DIR}")
else()
  set(_zd "${engine_root}/third_party/zstd-dec")
  add_library(strata_zstd_dec STATIC
    ${_zd}/common/debug.c ${_zd}/common/entropy_common.c ${_zd}/common/error_private.c ${_zd}/common/fse_decompress.c
    ${_zd}/common/xxhash.c ${_zd}/common/zstd_common.c ${_zd}/decompress/huf_decompress.c ${_zd}/decompress/zstd_ddict.c
    ${_zd}/decompress/zstd_decompress.c ${_zd}/decompress/zstd_decompress_block.c)
  target_include_directories(strata_zstd_dec PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
  target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  set(_zstd_link strata_zstd_dec)
  set(_zstd_inc "")
endif()

# --- the CPU core: container reader, S_K codecs, manifest, PLE hash and table reader ---
# `STEER` v1（docs/独立推理服务_Strata双引擎_工程实现文档_v4.0.md §7/§8/§9）：协议解析与方向表加载是纯 host 源，
# 与 q36 共用 engine/src/steer/ 的同一份实现；注入核（steer_apply.cu）在下面的 q4lite_gpu 里。两者都读 CX-S 仓库根的
# include/cx_steer/*.hpp（单一 header 的数值契约），所以补一个 include 目录（跟随 vendor 搬走时只告警）。
get_filename_component(_q4_cx_root "${engine_root}/../../.." ABSOLUTE)
add_library(q4lite_core STATIC
  ${engine_root}/src/artifact/strata_reader.cpp
  ${engine_root}/src/artifact/gguf_reader.cpp
  ${engine_root}/src/artifact/dequant.cpp
  ${engine_root}/src/quant/sk_codecs.cpp
  ${engine_root}/src/platform/direct_file.cpp
  ${engine_root}/src/platform/memory.cpp
  ${engine_root}/src/kernels/ngram.cpp
  ${engine_root}/src/ngram/ple_reader.cpp
  ${engine_root}/src/steer/steer_protocol.cpp
  q4_file.cpp
  q4_ple.cpp
  q4_moe_cpu.cpp
  q4_tier.cpp)
target_include_directories(q4lite_core PUBLIC ${engine_root}/include ${_zstd_inc})
if(EXISTS "${_q4_cx_root}/include/cx_steer/scalar_step.hpp")
  target_include_directories(q4lite_core PUBLIC "${_q4_cx_root}/include")
else()
  message(WARNING "strata-q4-lite: ${_q4_cx_root}/include/cx_steer/scalar_step.hpp not found - the STEER entry will not compile")
endif()
target_link_libraries(q4lite_core PUBLIC ${_zstd_link} Threads::Threads)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
  set_source_files_properties(${engine_root}/src/quant/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()

# --- the GPU part ---
set(_ling ${engine_root}/src/ling32)
if(Q4LITE_HIP)
  # AMD wave32 RDNA (gfx1030 .. gfx1201): the same sources through the hip_compat shim, as src/ling32 does (LING32_HIP)
  set(CMAKE_HIP_STANDARD 17)
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED)
  set(_hc "${engine_root}/include/strata/hip_compat")
  file(GLOB _q4_cu_files CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cu" "${_ling}/*.cu")
  set_source_files_properties(${_q4_cu_files} ${engine_root}/src/kernels/cuda/mla_latent_attn.cu PROPERTIES LANGUAGE HIP)
  add_library(q4lite_hip_rt INTERFACE)
  target_include_directories(q4lite_hip_rt BEFORE INTERFACE "${_hc}" "${engine_root}/include")
  target_compile_definitions(q4lite_hip_rt INTERFACE STRATA_USE_HIP=1 STRATA_WMMA_GFX11=1)
  file(TO_CMAKE_PATH "${_hc}/cuda_runtime.h" _hc_force)
  file(TO_CMAKE_PATH "${_hc}/cuda_fp16.h" _hc_force_fp16)
  target_compile_options(q4lite_hip_rt INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_hc_force}>"
                                              "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_hc_force}>" "$<$<COMPILE_LANGUAGE:HIP>:-w>")
  target_link_libraries(q4lite_hip_rt INTERFACE hip::host)
  set(_q4_rt q4lite_hip_rt)
else()
  set(CMAKE_CUDA_ARCHITECTURES ${Q4LITE_CUDA_ARCH})
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(_q4_rt CUDA::cudart)
endif()
add_library(q4lite_gpu STATIC
  # Ling's generic kernels (S_K GEMV / GEMM, FWHT, Q8_1, routed experts, grouped experts), compiled unchanged
  ${_ling}/ling32_kernels.cu ${_ling}/ling32_layers.cu ${_ling}/ling32_moe_tc.cu ${_ling}/ling32_mla_exp.cu ${_ling}/ling32_mla_exp_hip.cu
  ${engine_root}/src/kernels/cuda/mla_latent_attn.cu
  # Qwen4
  q4_model.cu q4_glue.cu q4_gemv.cu q4_hc.cu q4_router.cu q4_moe.cu q4_loop.cu q4_engine.cu q4_mtp.cu q4_spec.cu q4_tier.cu
  # `STEER` v1 的残差注入核（Step 1-9；`compose_step()` 的唯一调用点，禁 fast-math / 禁 FMA 收缩）与方向表加载器
  # （后者是 host 源，但读 CUDA runtime 的 cudaMalloc / cudaMemcpy，所以跟 nvcc 目标一起编）
  ${engine_root}/src/steer/steer_apply.cu ${engine_root}/src/steer/steer_tables.cpp
  # Q4-ELASTIC: the experts and the KV pools in virtual memory (core/vmm.hpp)
  q4_elastic.cu q4_kv_elastic.cu ${engine_root}/src/core/vmm.cpp)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_fn.cu")
  # the token mixers: Flash-Next kernels at the q4_lite geometry + q4_gdn / q4_attn (q4_mixer_sources.cmake)
  include(${CMAKE_CURRENT_SOURCE_DIR}/q4_mixer_sources.cmake)
  if(Q4LITE_HIP)
    set_source_files_properties(${Q4_MIXER_KERNELS} PROPERTIES LANGUAGE HIP)   # the same files, compiled as HIP through the hip_compat shim
  endif()
  target_sources(q4lite_gpu PRIVATE q4_mixers_fn.cu ${Q4_MIXER_KERNELS})
  target_compile_definitions(q4lite_gpu PUBLIC ${Q4_MIXER_DEFS})
  if(Q4LITE_HIP)
    # clang has no --use_fast_math (left out: the HIP mixers run in plain float math); gdn_chunk.cu takes __half from the shim's cuda_fp16.h
    set_source_files_properties(${engine_root}/src/prefill/gdn_chunk.cu PROPERTIES COMPILE_OPTIONS "-include;${_hc_force_fp16}")
  else()
    set_source_files_properties(${Q4_MIXER_FASTMATH} PROPERTIES COMPILE_OPTIONS "--use_fast_math")
  endif()
  target_include_directories(q4lite_gpu PRIVATE ${engine_root}/third_party/ggml)
else()
  target_sources(q4lite_gpu PRIVATE q4_mixers_stub.cpp)
endif()
target_include_directories(q4lite_gpu PUBLIC ${engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR} ${_ling})
target_compile_options(q4lite_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>)
if(NOT Q4LITE_HIP AND "60" IN_LIST Q4LITE_CUDA_ARCH)
  # Pascal GP100 (sm_60) has no dp4a: Ling's dev header calls it unguarded, so a plain-arithmetic __dp4a is force-included for the sm_60 pass (q4_dp4a_compat.cuh)
  target_compile_options(q4lite_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-include;${CMAKE_CURRENT_SOURCE_DIR}/q4_dp4a_compat.cuh>)
endif()
target_link_libraries(q4lite_gpu PUBLIC q4lite_core ${_q4_rt})
if(NOT Q4LITE_HIP)
  set_target_properties(q4lite_gpu PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

add_executable(strata-q4-lite q4_main.cpp)
target_compile_definitions(strata-q4-lite PRIVATE Q4LITE_VERSION="${Q4LITE_VERSION}")
target_link_libraries(strata-q4-lite PRIVATE q4lite_gpu)
if(NOT Q4LITE_HIP)
  set_target_properties(strata-q4-lite PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
