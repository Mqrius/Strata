# EXL3 (turboderp's trellis format, read straight from safetensors) on this engine: the loader, the GPU and CPU
# kernels and the expert stream, carried forward from nasone32/Strata-EXL3-fork.  -DSTRATA_ENABLE_EXL3=ON adds them
# to the engine's own libraries; OFF (the default) adds nothing, so every other build is as before.
option(STRATA_ENABLE_EXL3 "Build EXL3 safetensors support (--exl3)" OFF)
macro(strata_exl3)
  if(STRATA_ENABLE_EXL3 AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP))
    add_compile_definitions(STRATA_EXL3=1)
    # the in-RAM expert arena and the packed store: host code only
    add_library(strata_exl3_store STATIC src/artifact/exl3_band8_store.cpp src/artifact/exl3_resident.cpp)
    target_include_directories(strata_exl3_store PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(strata_exl3_store PUBLIC strata_warnings)
    # the loader builds the engine's weight table from the model directory
    target_sources(strata_core PRIVATE src/artifact/exl3_pack.cpp)
    target_link_libraries(strata_core PRIVATE strata_kernels_cpu)   # the loader dequantizes the indexer with the CPU codec
    # GPU kernels and the expert stream
    target_sources(strata_kernels PRIVATE src/kernels/cuda/exl3.cu src/kernels/cuda/exl3_experts.cu)
    target_link_libraries(strata_kernels PUBLIC strata_exl3_store)
    # CPU codec and the CPU expert tier (every tier is a per-function target: no file-wide flags for GCC/Clang)
    target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/exl3.cpp src/kernels/cpu/exl3_moe.cpp)
    if(MSVC)
      set_source_files_properties(src/kernels/cpu/exl3_moe.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
    # the fork's own checks: GPU against the CPU reference on synthetic trellises, on real expert weights, on a whole
    # layer's routed experts, and the weight table the loader builds (the last three need a downloaded model)
    foreach(_t IN ITEMS exl3_gpu_parity:src/kernels/exl3_gpu_parity.cpp strata-exl3-gpu:src/kernels/exl3_gpu_model_check.cpp
                         strata-exl3-moe:src/kernels/exl3_moe_layer_check.cpp strata-exl3-pack:src/artifact/exl3_pack_check.cpp)
      string(REPLACE ":" ";" _p "${_t}")
      list(GET _p 0 _name)
      list(GET _p 1 _src)
      add_executable(${_name} ${_src})
      target_include_directories(${_name} PRIVATE ${_strata_gpu_include_directories} include)
      target_link_libraries(${_name} PRIVATE strata_core strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
    endforeach()
  endif()
endmacro()
