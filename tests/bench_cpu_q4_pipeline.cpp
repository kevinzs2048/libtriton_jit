#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "torch/torch.h"
#include "triton_jit/triton_jit_function.h"

namespace {

uint16_t float_to_bf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

double median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

template <typename Function>
double median_us(Function&& function, int warmup, int iterations, int batches) {
  for (int i = 0; i < warmup; ++i) {
    function();
  }
  std::vector<double> samples;
  samples.reserve(batches);
  for (int batch = 0; batch < batches; ++batch) {
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
      function();
    }
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    samples.push_back(std::chrono::duration<double, std::micro>(elapsed).count() / iterations);
  }
  return median(std::move(samples));
}

}  // namespace

int main(int argc, char** argv) {
  const int32_t m = argc > 1 ? std::stoi(argv[1]) : 16;
  const int iterations = argc > 2 ? std::stoi(argv[2]) : 500;
  const int batches = argc > 3 ? std::stoi(argv[3]) : 15;
  constexpr int32_t n = 1024;
  constexpr int32_t k = 1024;
  constexpr int groups = k / 32;
  const int lhs_bytes = (m / 4) * groups * 136;
  constexpr int rhs_bytes = (n / 4) * groups * 72;
  if (m < 4 || m > 16 || m % 4 != 0 || iterations <= 0 || batches <= 0) {
    std::cerr << "usage: " << argv[0] << " [M=4|8|12|16] [ITERATIONS] [BATCHES]\n";
    return 2;
  }

  at::Tensor input = at::empty({m, k}, at::TensorOptions().dtype(at::kBFloat16).device(at::kCPU));
  at::Tensor lhs_data = at::empty({lhs_bytes}, at::TensorOptions().dtype(at::kChar).device(at::kCPU));
  at::Tensor rhs_data = at::empty({rhs_bytes}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  at::Tensor output = at::empty({m, n}, at::TensorOptions().dtype(at::kBFloat16).device(at::kCPU));
  at::Tensor lhs_scale = at::from_blob(lhs_data.data_ptr(),
                                       {lhs_bytes / 2},
                                       at::TensorOptions().dtype(at::kHalf).device(at::kCPU));
  at::Tensor rhs_scale = at::from_blob(rhs_data.data_ptr(),
                                       {rhs_bytes / 2},
                                       at::TensorOptions().dtype(at::kHalf).device(at::kCPU));

  auto* input_bits = reinterpret_cast<uint16_t*>(input.data_ptr());
  auto* rhs_bytes_pointer = static_cast<uint8_t*>(rhs_data.data_ptr());
  for (size_t index = 0; index < input.numel(); ++index) {
    const float value = std::sin(static_cast<float>(index) * 0.017f) * 1.75f +
                        std::cos(static_cast<float>(index) * 0.031f) * 0.125f;
    input_bits[index] = float_to_bf16(value);
  }
  for (int tile = 0; tile < n / 4; ++tile) {
    for (int group = 0; group < groups; ++group) {
      uint8_t* block = rhs_bytes_pointer + (static_cast<size_t>(tile) * groups + group) * 72;
      for (int lane = 0; lane < 4; ++lane) {
        const c10::Half scale(0.001f + ((tile * 7 + group * 3 + lane) % 29) * 0.00011f);
        std::memcpy(block + lane * 2, &scale, sizeof(scale));
      }
      for (int byte = 0; byte < 64; ++byte) {
        const uint8_t low = static_cast<uint8_t>((tile * 13 + group * 5 + byte * 3) & 15);
        const uint8_t high = static_cast<uint8_t>((tile * 11 + group * 7 + byte * 5) & 15);
        block[8 + byte] = static_cast<uint8_t>(low | (high << 4));
      }
    }
  }

  triton_jit::TritonJITFunction& pack =
      triton_jit::TritonJITFunction::get_instance(Q4_KERNEL_SOURCE,
                                                  "_pack_lhs_qsi8d32p_panel4_scalar_kernel");
  triton_jit::TritonJITFunction& matrix =
      triton_jit::TritonJITFunction::get_instance(Q4_KERNEL_SOURCE, "_q4_prefill_i8mm_kai_kernel");
  auto run_generic = [&] {
    pack(nullptr, m / 4, 1, 1, 1, 1, input, lhs_scale, lhs_data, m, k, k, true);
    matrix(nullptr, 1, n / 4, 1, 1, 1, lhs_data, lhs_scale, rhs_data, rhs_scale, output, n, k, m);
  };
  run_generic();
  const auto* output_bits = reinterpret_cast<const uint16_t*>(output.data_ptr());
  std::vector<uint16_t> expected(output_bits, output_bits + output.numel());

  void* input_pointer = input.data_ptr();
  void* lhs_scale_pointer = lhs_scale.data_ptr();
  void* lhs_data_pointer = lhs_data.data_ptr();
  void* rhs_data_pointer = rhs_data.data_ptr();
  void* rhs_scale_pointer = rhs_scale.data_ptr();
  void* output_pointer = output.data_ptr();
  int32_t runtime_m = m;
  int32_t runtime_stride = k;
  void* pack_args[] = {&input_pointer, &lhs_scale_pointer, &lhs_data_pointer, &runtime_m, &runtime_stride};
  void* matrix_args[] = {&lhs_data_pointer,
                         &lhs_scale_pointer,
                         &rhs_data_pointer,
                         &rhs_scale_pointer,
                         &output_pointer};
  const std::string pack_signature =
      "*bf16:16,*fp16:16,*i8:16,i32" + std::string(m % 16 == 0 ? ":16" : "") + ",i32:16,1024,1";
  const std::string matrix_signature =
      "*i8:16,*fp16:16,*u8:16,*fp16:16,*bf16:16,1024,1024," + std::to_string(m);
  auto run_raw = [&] {
    pack.launch_with_raw_args(nullptr, m / 4, 1, 1, 1, 1, pack_signature, pack_args, 5);
    matrix.launch_with_raw_args(nullptr, 1, n / 4, 1, 1, 1, matrix_signature, matrix_args, 5);
  };
  run_raw();
  if (!std::equal(expected.begin(), expected.end(), output_bits)) {
    std::cerr << "generic and raw Q4 pipelines differ\n";
    return 1;
  }

  const double generic_us = median_us(run_generic, 100, iterations, batches);
  const double raw_us = median_us(run_raw, 100, iterations, batches);
  std::cout << "PASS libtriton_jit Q4 pipeline M=" << m << " N=" << n << " K=" << k << '\n'
            << "generic_cpp_jit_us=" << generic_us << '\n'
            << "raw_cpp_jit_us=" << raw_us << '\n'
            << "generic_over_raw=" << generic_us / raw_us << "x\n"
            << "generic_raw_bit_exact=true\n";
  return 0;
}
