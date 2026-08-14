add_executable(test_launch_hooks test_launch_hooks.cpp)
target_link_libraries(test_launch_hooks PRIVATE TritonJIT::triton_jit)
triton_jit_relocate_openmp(test_launch_hooks)
add_test(NAME launch_hooks COMMAND test_launch_hooks)

add_executable(test_tuple_args test_tuple_args.cpp)
target_link_libraries(test_tuple_args PRIVATE TritonJIT::triton_jit)
triton_jit_relocate_openmp(test_tuple_args)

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

add_executable(test_jit_function_arg test_jit_function_arg.cpp)
target_link_libraries(test_jit_function_arg PRIVATE TritonJIT::triton_jit)
triton_jit_relocate_openmp(test_jit_function_arg)
target_compile_definitions(
    test_jit_function_arg
    PRIVATE TRITON_JIT_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
add_test(NAME jit_function_arg_cpp COMMAND test_jit_function_arg)
add_test(
    NAME jit_function_arg_python
    COMMAND
        ${CMAKE_COMMAND} -E env
        TRITON_JIT_BACKEND=${TRITON_BACKEND_NAME}
        ${Python_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/test_standalone_jit_function.py
        ${PROJECT_SOURCE_DIR}/scripts/standalone_compile.py
        ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/jit_function_module.py
        ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/jit_function_compile_module.py
)

if(BACKEND STREQUAL "CPU")
    set(CPU_TEST_KERNEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/cpu-kernels")

    foreach(kernel IN ITEMS
            mixed
            three_pointer
            two_pointer_i32_i32
            three_pointer_i32_i32
            five_pointer)
        add_library(cpu_${kernel}_kernel SHARED cpu_${kernel}_kernel.cpp)
        set_target_properties(cpu_${kernel}_kernel PROPERTIES
            PREFIX ""
            OUTPUT_NAME "_cpu_${kernel}_kernel"
            SUFFIX ".so"
            LIBRARY_OUTPUT_DIRECTORY "${CPU_TEST_KERNEL_DIR}")
    endforeach()

    add_executable(test_cpu_backend test_cpu_backend.cpp)
    target_compile_definitions(test_cpu_backend PRIVATE
        CPU_TEST_KERNEL_DIR="${CPU_TEST_KERNEL_DIR}")
    target_link_libraries(test_cpu_backend PRIVATE TritonJIT::triton_jit)
    add_dependencies(test_cpu_backend
        cpu_mixed_kernel
        cpu_three_pointer_kernel
        cpu_two_pointer_i32_i32_kernel
        cpu_three_pointer_i32_i32_kernel
        cpu_five_pointer_kernel)
    triton_jit_relocate_openmp(test_cpu_backend)
    add_test(NAME cpu_backend COMMAND test_cpu_backend)

    add_executable(test_cpu_jit test_cpu_jit.cpp)
    target_compile_definitions(test_cpu_jit PRIVATE
        CPU_JIT_KERNEL_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/cpu_jit_kernel.py")
    target_link_libraries(test_cpu_jit PRIVATE TritonJIT::triton_jit)
    triton_jit_relocate_openmp(test_cpu_jit)
    add_test(NAME cpu_jit COMMAND test_cpu_jit)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
            "import pathlib, triton; print(pathlib.Path(triton.__file__).resolve().parent.parent)"
        OUTPUT_VARIABLE TRITON_JIT_TEST_TRITON_PYTHON_ROOT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    set_tests_properties(cpu_jit PROPERTIES
        ENVIRONMENT
            "PYTHONPATH=${TRITON_JIT_TEST_TRITON_PYTHON_ROOT}:${Python_SITELIB}")
endif()
