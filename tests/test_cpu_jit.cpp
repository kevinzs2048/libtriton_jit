#include <atomic>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

#include "torch/torch.h"
#include "triton_jit/triton_jit_function.h"

int main() {
  constexpr int32_t count = 17;
  constexpr int32_t block_size = 16;
  at::Tensor input = at::arange(
      count, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
  at::Tensor output = at::empty_like(input);

  triton_jit::TritonJITFunction &function =
      triton_jit::TritonJITFunction::get_instance(
          CPU_JIT_KERNEL_SOURCE, "cpu_jit_add_kernel");
  function(nullptr, 2, 1, 1, 1, 1, input, output, count, block_size);

  at::Tensor expected = input + 1.25f;
  if (!at::equal(output, expected)) {
    std::cerr << "CPU JIT-compiled Triton kernel output mismatch\n";
    return 1;
  }

  constexpr int thread_count = 8;
  constexpr int launches_per_thread = 100;
  std::vector<at::Tensor> thread_inputs;
  std::vector<at::Tensor> thread_outputs;
  thread_inputs.reserve(thread_count);
  thread_outputs.reserve(thread_count);
  for (int thread_index = 0; thread_index < thread_count; ++thread_index) {
    thread_inputs.push_back(input + static_cast<float>(thread_index));
    thread_outputs.push_back(at::empty_like(input));
  }
  std::atomic<bool> start {false};
  std::vector<std::thread> threads;
  threads.reserve(thread_count);
  for (int thread_index = 0; thread_index < thread_count; ++thread_index) {
    threads.emplace_back([&, thread_index]() {
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (int launch = 0; launch < launches_per_thread; ++launch) {
        function(nullptr,
                 2,
                 1,
                 1,
                 1,
                 1,
                 thread_inputs[thread_index],
                 thread_outputs[thread_index],
                 count,
                 block_size);
      }
    });
  }
  start.store(true, std::memory_order_release);
  for (std::thread& thread : threads) {
    thread.join();
  }
  for (int thread_index = 0; thread_index < thread_count; ++thread_index) {
    if (!at::equal(
            thread_outputs[thread_index],
            thread_inputs[thread_index] + 1.25f)) {
      std::cerr << "concurrent CPU JIT launch mismatch for thread "
                << thread_index << '\n';
      return 1;
    }
  }

  std::cout << "PASS libtriton_jit compiled and concurrently launched Triton-CPU kernel\n";
  return 0;
}
