add_executable(test_launch_hooks test_launch_hooks.cpp)
target_link_libraries(test_launch_hooks PRIVATE TritonJIT::triton_jit)
add_test(NAME launch_hooks COMMAND test_launch_hooks)

add_executable(test_tuple_args test_tuple_args.cpp)
target_link_libraries(test_tuple_args PRIVATE TritonJIT::triton_jit)

add_test(NAME tuple_args_cpp COMMAND test_tuple_args)
add_test(
    NAME tuple_signature_python
    COMMAND
        ${CMAKE_COMMAND} -E env
        TRITON_JIT_BACKEND=${TRITON_BACKEND_NAME}
        ${Python_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/test_standalone_tuple_signature.py
        ${PROJECT_SOURCE_DIR}/scripts/standalone_compile.py
)

if(BACKEND STREQUAL "CPU")
    function(use_torch_openmp_rpath target)
        if(APPLE AND OpenMP_libomp_LIBRARY)
            add_custom_command(TARGET "${target}" POST_BUILD
                COMMAND "${CMAKE_INSTALL_NAME_TOOL}" -change
                    "${OpenMP_libomp_LIBRARY}" "@rpath/libomp.dylib"
                    "$<TARGET_FILE:${target}>"
                VERBATIM)
        endif()
    endfunction()

    set(CPU_TEST_KERNEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/cpu-kernels")

    add_library(cpu_mixed_kernel SHARED cpu_mixed_kernel.cpp)
    set_target_properties(cpu_mixed_kernel PROPERTIES
        PREFIX ""
        OUTPUT_NAME "_cpu_mixed_kernel"
        SUFFIX ".so"
        LIBRARY_OUTPUT_DIRECTORY "${CPU_TEST_KERNEL_DIR}")

    add_library(cpu_three_pointer_kernel SHARED cpu_three_pointer_kernel.cpp)
    set_target_properties(cpu_three_pointer_kernel PROPERTIES
        PREFIX ""
        OUTPUT_NAME "_cpu_three_pointer_kernel"
        SUFFIX ".so"
        LIBRARY_OUTPUT_DIRECTORY "${CPU_TEST_KERNEL_DIR}")

    add_library(cpu_two_pointer_i32_i32_kernel SHARED
        cpu_two_pointer_i32_i32_kernel.cpp)
    set_target_properties(cpu_two_pointer_i32_i32_kernel PROPERTIES
        PREFIX ""
        OUTPUT_NAME "_cpu_two_pointer_i32_i32_kernel"
        SUFFIX ".so"
        LIBRARY_OUTPUT_DIRECTORY "${CPU_TEST_KERNEL_DIR}")

    add_library(cpu_three_pointer_i32_i32_kernel SHARED
        cpu_three_pointer_i32_i32_kernel.cpp)
    set_target_properties(cpu_three_pointer_i32_i32_kernel PROPERTIES
        PREFIX ""
        OUTPUT_NAME "_cpu_three_pointer_i32_i32_kernel"
        SUFFIX ".so"
        LIBRARY_OUTPUT_DIRECTORY "${CPU_TEST_KERNEL_DIR}")

    add_library(cpu_five_pointer_kernel SHARED cpu_five_pointer_kernel.cpp)
    set_target_properties(cpu_five_pointer_kernel PROPERTIES
        PREFIX ""
        OUTPUT_NAME "_cpu_five_pointer_kernel"
        SUFFIX ".so"
        LIBRARY_OUTPUT_DIRECTORY "${CPU_TEST_KERNEL_DIR}")

    add_executable(test_cpu_backend test_cpu_backend.cpp)
    target_compile_definitions(test_cpu_backend PRIVATE
        CPU_TEST_KERNEL_DIR="${CPU_TEST_KERNEL_DIR}")
    target_link_libraries(test_cpu_backend PRIVATE TritonJIT::triton_jit)
    add_dependencies(test_cpu_backend cpu_mixed_kernel cpu_three_pointer_kernel
        cpu_two_pointer_i32_i32_kernel cpu_three_pointer_i32_i32_kernel
        cpu_five_pointer_kernel)
    add_test(NAME cpu_backend COMMAND test_cpu_backend)

    add_executable(test_cpu_jit test_cpu_jit.cpp)
    target_compile_definitions(test_cpu_jit PRIVATE
        CPU_JIT_KERNEL_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/cpu_jit_kernel.py")
    target_link_libraries(test_cpu_jit PRIVATE TritonJIT::triton_jit)
    use_torch_openmp_rpath(test_cpu_jit)
    add_test(NAME cpu_jit COMMAND test_cpu_jit)

    add_executable(bench_cpu_jit_launch bench_cpu_jit_launch.cpp)
    target_compile_definitions(bench_cpu_jit_launch PRIVATE
        CPU_JIT_KERNEL_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/cpu_jit_kernel.py")
    target_link_libraries(bench_cpu_jit_launch PRIVATE TritonJIT::triton_jit)
    use_torch_openmp_rpath(bench_cpu_jit_launch)

    add_executable(bench_cpu_q8_pipeline bench_cpu_q8_pipeline.cpp)
    target_compile_definitions(bench_cpu_q8_pipeline PRIVATE
        Q8_KERNEL_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/cpu_q8_kernel.py")
    target_link_libraries(bench_cpu_q8_pipeline PRIVATE TritonJIT::triton_jit)
    use_torch_openmp_rpath(bench_cpu_q8_pipeline)

    add_executable(bench_cpu_q4_pipeline bench_cpu_q4_pipeline.cpp)
    target_compile_definitions(bench_cpu_q4_pipeline PRIVATE
        Q4_KERNEL_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/cpu_q4_kernel.py")
    target_link_libraries(bench_cpu_q4_pipeline PRIVATE TritonJIT::triton_jit)
    use_torch_openmp_rpath(bench_cpu_q4_pipeline)
endif()
