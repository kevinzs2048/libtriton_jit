#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>

#include "torch/torch.h"
#include "triton_jit/triton_jit_function.h"

namespace {

template <typename Function>
double ns_per_call(Function &&function, int warmup, int iterations) {
  for (int index = 0; index < warmup; ++index) {
    function();
  }
  const auto begin = std::chrono::steady_clock::now();
  for (int index = 0; index < iterations; ++index) {
    function();
  }
  const auto elapsed = std::chrono::steady_clock::now() - begin;
  return std::chrono::duration<double, std::nano>(elapsed).count() /
         static_cast<double>(iterations);
}

}  // namespace

int main(int argc, char **argv) {
  const int iterations = argc > 1 ? std::stoi(argv[1]) : 20000;
  constexpr int32_t count = 17;
  constexpr int32_t block_size = 16;
  at::Tensor input = at::arange(
      count, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
  at::Tensor output = at::empty_like(input);
  triton_jit::TritonJITFunction &function =
      triton_jit::TritonJITFunction::get_instance(
          CPU_JIT_KERNEL_SOURCE, "cpu_jit_add_kernel");

  auto generic = [&]() {
    function(nullptr, 2, 1, 1, 1, 1, input, output, count, block_size);
  };
  generic();

  void *input_pointer = input.data_ptr();
  void *output_pointer = output.data_ptr();
  int32_t runtime_count = count;
  void *arguments[] = {
      &input_pointer, &output_pointer, &runtime_count};
  const std::string signature = "*fp32:16,*fp32:16,i32,16";
  auto raw = [&]() {
    function.launch_with_raw_args(
        nullptr, 2, 1, 1, 1, 1, signature, arguments, 3);
  };

  const double generic_ns = ns_per_call(generic, 200, iterations);
  const double raw_ns = ns_per_call(raw, 200, iterations);
  if (!at::equal(output, input + 1.25f)) {
    std::cerr << "CPU launch benchmark output mismatch\n";
    return 1;
  }
  std::cout << "generic_cpp_jit_ns=" << generic_ns << '\n'
            << "raw_cpp_jit_ns=" << raw_ns << '\n'
            << "generic_over_raw=" << generic_ns / raw_ns << "x\n";
  return 0;
}
