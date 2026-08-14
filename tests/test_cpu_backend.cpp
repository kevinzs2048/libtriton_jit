#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

#include "triton_jit/backends/cpu_backend.h"
#include "triton_jit/triton_kernel.h"

namespace {

bool close(float left, float right) {
  return std::abs(left - right) < 1.0e-6f;
}

}  // namespace

int main() {
  using CpuKernel = triton_jit::TritonKernelImpl<triton_jit::CpuBackend>;

  setenv("TRITON_JIT_CPU_PARTITIONED_KERNEL", "_cpu_partition_test", 1);
  setenv("TRITON_JIT_CPU_CORE_WEIGHTS", "2, 3,5", 1);
  auto partition_options = triton_jit::CpuBackend::prepare_launch(
      "", "_cpu_partition_test", 0, "*fp32,*fp32,i32,i32,i32,i32,i32", 7);
  unsetenv("TRITON_JIT_CPU_PARTITIONED_KERNEL");
  unsetenv("TRITON_JIT_CPU_CORE_WEIGHTS");
  if (!partition_options.partitioned_schedule ||
      !partition_options.core_weights ||
      *partition_options.core_weights != std::vector<uint32_t>({2, 3, 5})) {
    std::cerr << "CPU deployment-provided core weights were not parsed\n";
    return 1;
  }

  constexpr int32_t count = 17;
  std::array<float, count> input {};
  std::array<float, count> output {};
  for (int32_t index = 0; index < count; ++index) {
    input[index] = static_cast<float>(index) * 0.25f;
  }

  void* input_pointer = input.data();
  void* output_pointer = output.data();
  int32_t runtime_count = count;
  float bias = 1.5f;
  void* mixed_arguments[] = {&input_pointer, &output_pointer, &runtime_count, &bias};
  CpuKernel mixed(CPU_TEST_KERNEL_DIR, "_cpu_mixed_kernel");
  mixed.launch_with_signature(4, 1, 1, 1, nullptr, mixed_arguments, "*fp32:16,*fp32:16,i32,fp32", 4);
  for (int32_t index = 0; index < count; ++index) {
    if (!close(output[index], input[index] + bias)) {
      std::cerr << "mixed libffi CPU launch mismatch at " << index << '\n';
      return 1;
    }
  }

  std::array<float, 4> left {1.0f, 2.0f, 3.0f, 4.0f};
  std::array<float, 4> right {4.0f, 3.0f, 2.0f, 1.0f};
  std::array<float, 4> sum {};
  void* left_pointer = left.data();
  void* right_pointer = right.data();
  void* sum_pointer = sum.data();
  void* pointer_arguments[] = {&left_pointer, &right_pointer, &sum_pointer};
  CpuKernel three_pointer(CPU_TEST_KERNEL_DIR, "_cpu_three_pointer_kernel");
  three_pointer.launch_with_signature(4, 1, 1, 1, nullptr, pointer_arguments, "*fp32,*fp32,*fp32", 3);
  for (int32_t index = 0; index < 4; ++index) {
    if (!close(sum[index], 9.0f)) {
      std::cerr << "three-pointer CPU fast path mismatch at " << index << '\n';
      return 1;
    }
  }

  std::array<int32_t, 4> integer_left {1, 2, 3, 4};
  std::array<int32_t, 4> integer_right {4, 3, 2, 1};
  std::array<int32_t, 4> integer_sum {};
  void* integer_left_pointer = integer_left.data();
  void* integer_right_pointer = integer_right.data();
  void* integer_sum_pointer = integer_sum.data();
  int32_t integer_count = 4;
  int32_t integer_bias = 7;
  void* three_pointer_i32_arguments[] = {&integer_left_pointer,
                                         &integer_right_pointer,
                                         &integer_sum_pointer,
                                         &integer_count,
                                         &integer_bias};
  CpuKernel three_pointer_i32_i32(CPU_TEST_KERNEL_DIR, "_cpu_three_pointer_i32_i32_kernel");
  three_pointer_i32_i32.launch_with_signature(4,
                                              1,
                                              1,
                                              1,
                                              nullptr,
                                              three_pointer_i32_arguments,
                                              "*i32:16,*i32:16,*i32:16,i32:16,i32",
                                              5);
  for (int32_t value : integer_sum) {
    if (value != 12) {
      std::cerr << "three-pointer/two-i32 CPU fast path mismatch\n";
      return 1;
    }
  }

  std::array<int32_t, 4> five_pointer_output {};
  void* five_pointer_output_pointer = five_pointer_output.data();
  void* five_pointer_arguments[] = {&integer_left_pointer,
                                    &integer_right_pointer,
                                    &integer_left_pointer,
                                    &integer_right_pointer,
                                    &five_pointer_output_pointer};
  CpuKernel five_pointer(CPU_TEST_KERNEL_DIR, "_cpu_five_pointer_kernel");
  five_pointer.launch_with_signature(4,
                                     1,
                                     1,
                                     1,
                                     nullptr,
                                     five_pointer_arguments,
                                     "*i32:16,*i32:16,*i32:16,*i32:16,*i32:16",
                                     5);
  for (int32_t value : five_pointer_output) {
    if (value != 10) {
      std::cerr << "five-pointer CPU fast path mismatch\n";
      return 1;
    }
  }

  std::array<int32_t, 8> strided_input {1, 9, 2, 9, 3, 9, 4, 9};
  std::array<int32_t, 4> strided_output {};
  void* strided_input_pointer = strided_input.data();
  void* strided_output_pointer = strided_output.data();
  int32_t strided_count = 4;
  int32_t stride = 2;
  void* two_pointer_arguments[] = {&strided_input_pointer, &strided_output_pointer, &strided_count, &stride};
  CpuKernel two_pointer_i32_i32(CPU_TEST_KERNEL_DIR, "_cpu_two_pointer_i32_i32_kernel");
  two_pointer_i32_i32
      .launch_with_signature(4, 1, 1, 1, nullptr, two_pointer_arguments, "*i32:16,*i32:16,i32:16,i32", 4);
  for (int32_t index = 0; index < 4; ++index) {
    if (strided_output[index] != strided_input[index * stride] + strided_count) {
      std::cerr << "two-pointer/i32 CPU fast path mismatch at " << index << '\n';
      return 1;
    }
  }

  // Runtime tuple elements are flattened into the parameter buffer by the
  // generic JIT frontend.  The CPU ABI parser must count them the same way.
  auto tuple_options = triton_jit::CpuBackend::prepare_launch("", "", 0, "(*fp32,i32),fp32,128", 3);
  if (!tuple_options.layout || tuple_options.layout->runtime_argument_count != 3) {
    std::cerr << "CPU runtime tuple layout was not flattened\n";
    return 1;
  }

  // Share one fresh lazy kernel across threads. Each thread owns its buffers,
  // so any failure here comes from first-load/launch synchronization rather
  // than test-data races.
  CpuKernel concurrent(CPU_TEST_KERNEL_DIR, "_cpu_three_pointer_kernel");
  constexpr int thread_count = 8;
  constexpr int launches_per_thread = 200;
  std::atomic<bool> start {false};
  std::atomic<bool> failed {false};
  std::vector<std::thread> threads;
  threads.reserve(thread_count);
  for (int thread_index = 0; thread_index < thread_count; ++thread_index) {
    threads.emplace_back([&, thread_index]() {
      std::array<float, 4> thread_left {static_cast<float>(thread_index), 2.0f, 3.0f, 4.0f};
      std::array<float, 4> thread_right {4.0f, 3.0f, 2.0f, 1.0f};
      std::array<float, 4> thread_sum {};
      void* thread_left_pointer = thread_left.data();
      void* thread_right_pointer = thread_right.data();
      void* thread_sum_pointer = thread_sum.data();
      void* thread_arguments[] = {&thread_left_pointer, &thread_right_pointer, &thread_sum_pointer};
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (int launch = 0; launch < launches_per_thread; ++launch) {
        concurrent.launch_with_signature(4, 1, 1, 1, nullptr, thread_arguments, "*fp32,*fp32,*fp32", 3);
      }
      for (int32_t index = 0; index < 4; ++index) {
        const float expected_value = thread_left[index] + thread_right[index] + 4.0f;
        if (!close(thread_sum[index], expected_value)) {
          failed.store(true, std::memory_order_relaxed);
        }
      }
    });
  }
  start.store(true, std::memory_order_release);
  for (std::thread& thread : threads) {
    thread.join();
  }
  if (failed.load(std::memory_order_relaxed) || !concurrent.is_loaded()) {
    std::cerr << "concurrent CPU kernel first-load/launch failed\n";
    return 1;
  }

  std::cout << "PASS CPU backend direct, libffi, fast-path, tuple ABI and concurrency\n";
  return 0;
}
