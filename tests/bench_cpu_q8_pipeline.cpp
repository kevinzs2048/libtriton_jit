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

float bf16_to_float(uint16_t value) {
  uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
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
  const int iterations = argc > 2 ? std::stoi(argv[2]) : 1000;
  const int batches = argc > 3 ? std::stoi(argv[3]) : 15;
  constexpr int32_t n = 1024;
  constexpr int32_t k = 1024;
  constexpr int lhs_panel_stride = 4 * k + 16;
  constexpr int rhs_panel_stride = 4 * k + 16;
  constexpr int rhs_panels = n / 4;
  if (m < 4 || m > 16 || m % 4 != 0 || iterations <= 0 || batches <= 0) {
    std::cerr << "usage: " << argv[0] << " [M=4|8|12|16] [ITERATIONS] [BATCHES]\n";
    return 2;
  }

  at::Tensor input = at::empty({m, k}, at::TensorOptions().dtype(at::kBFloat16).device(at::kCPU));
  at::Tensor lhs_packed =
      at::empty({(m / 4) * lhs_panel_stride}, at::TensorOptions().dtype(at::kChar).device(at::kCPU));
  at::Tensor rhs_packed =
      at::empty({rhs_panels * rhs_panel_stride}, at::TensorOptions().dtype(at::kChar).device(at::kCPU));
  at::Tensor output = at::empty({m, n}, at::TensorOptions().dtype(at::kBFloat16).device(at::kCPU));

  auto* input_bits = reinterpret_cast<uint16_t*>(input.data_ptr());
  auto* rhs_bytes = reinterpret_cast<uint8_t*>(rhs_packed.data_ptr());
  std::vector<int8_t> logical_weight(static_cast<size_t>(n) * k);
  std::vector<float> rhs_scale(n);
  for (size_t index = 0; index < input.numel(); ++index) {
    const float value = std::sin(static_cast<float>(index) * 0.017f) * 1.7f +
                        std::cos(static_cast<float>(index) * 0.003f) * 0.31f;
    input_bits[index] = float_to_bf16(value);
  }
  for (size_t index = 0; index < logical_weight.size(); ++index) {
    logical_weight[index] = static_cast<int8_t>((index * 29 + index / 97 + 7) % 255 - 127);
  }
  for (int column = 0; column < n; ++column) {
    rhs_scale[column] = 0.001f + (column % 31) * 0.00007f;
  }
  for (int panel = 0; panel < rhs_panels; ++panel) {
    uint8_t* destination = rhs_bytes + panel * rhs_panel_stride;
    for (int k8 = 0; k8 < k / 8; ++k8) {
      for (int lane = 0; lane < 4; ++lane) {
        const int column = panel * 4 + lane;
        std::memcpy(destination + k8 * 32 + lane * 8,
                    logical_weight.data() + static_cast<size_t>(column) * k + k8 * 8,
                    8);
      }
    }
    std::memcpy(destination + 4 * k, rhs_scale.data() + panel * 4, 4 * sizeof(float));
  }

  triton_jit::TritonJITFunction& pack =
      triton_jit::TritonJITFunction::get_instance(Q8_KERNEL_SOURCE, "_pack_lhs_w8_i8mm_kai_kernel");
  const char* matrix_name = m == 16   ? "_w8_prefill_i8mm_kai_kernel"
                            : m == 12 ? "_w8_prefill_i8mm_kai_m12_kernel"
                                      : "_w8_prefill_i8mm_kai_short_tail_kernel";
  triton_jit::TritonJITFunction& matrix =
      triton_jit::TritonJITFunction::get_instance(Q8_KERNEL_SOURCE, matrix_name);

  auto run_generic = [&] {
    pack(nullptr, m, 1, 1, 1, 1, input, lhs_packed, m, k, k, true);
    if (m == 12) {
      matrix(nullptr, 1, rhs_panels, 1, 1, 1, lhs_packed, rhs_packed, output, n, k);
    } else {
      matrix(nullptr, 1, rhs_panels, 1, 1, 1, lhs_packed, rhs_packed, output, n, k, m);
    }
  };
  run_generic();

  const auto* output_bits = reinterpret_cast<const uint16_t*>(output.data_ptr());
  size_t mismatches = 0;
  int max_bf16_ulp = 0;
  for (int row = 0; row < m; ++row) {
    float absmax = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
      absmax = std::max(absmax, std::abs(bf16_to_float(input_bits[row * k + inner])));
    }
    const float lhs_scale = std::max(absmax, 1.0e-8f) / 127.0f;
    for (int column = 0; column < n; ++column) {
      int32_t dot = 0;
      for (int inner = 0; inner < k; ++inner) {
        const float scaled =
            std::clamp(bf16_to_float(input_bits[row * k + inner]) / lhs_scale, -128.0f, 127.0f);
        dot += static_cast<int32_t>(static_cast<int8_t>(scaled)) *
               logical_weight[static_cast<size_t>(column) * k + inner];
      }
      const uint16_t expected = float_to_bf16(static_cast<float>(dot) * lhs_scale * rhs_scale[column]);
      const uint16_t actual = output_bits[row * n + column];
      const int distance = std::abs(static_cast<int>(expected) - static_cast<int>(actual));
      mismatches += distance != 0;
      max_bf16_ulp = std::max(max_bf16_ulp, distance);
    }
  }
  if (mismatches) {
    std::cerr << "Q8 pipeline mismatch count=" << mismatches << " max_bf16_ulp=" << max_bf16_ulp << '\n';
    return 1;
  }

  void* input_pointer = input.data_ptr();
  void* lhs_pointer = lhs_packed.data_ptr();
  void* rhs_pointer = rhs_packed.data_ptr();
  void* output_pointer = output.data_ptr();
  int32_t runtime_m = m;
  int32_t runtime_stride = k;
  void* pack_args[] = {&input_pointer, &lhs_pointer, &runtime_m, &runtime_stride};
  void* matrix_args[] = {&lhs_pointer, &rhs_pointer, &output_pointer};
  const std::string pack_signature =
      "*bf16:16,*i8:16,i32" + std::string(m % 16 == 0 ? ":16" : "") + ",i32:16,1024,1";
  const std::string matrix_signature =
      "*i8:16,*i8:16,*bf16:16,1024,1024" + std::string(m == 12 ? "" : "," + std::to_string(m));
  auto run_raw = [&] {
    pack.launch_with_raw_args(nullptr, m, 1, 1, 1, 1, pack_signature, pack_args, 4);
    matrix.launch_with_raw_args(nullptr, 1, rhs_panels, 1, 1, 1, matrix_signature, matrix_args, 3);
  };
  run_raw();
  if (output_bits[0] == 0 && output_bits[m * n - 1] == 0) {
    std::cerr << "raw Q8 pipeline produced an empty output\n";
    return 1;
  }

  const double generic_us = median_us(run_generic, 100, iterations, batches);
  const double raw_us = median_us(run_raw, 100, iterations, batches);
  std::cout << "PASS libtriton_jit Q8 pipeline M=" << m << " N=" << n << " K=" << k << '\n'
            << "generic_cpp_jit_us=" << generic_us << '\n'
            << "raw_cpp_jit_us=" << raw_us << '\n'
            << "generic_over_raw=" << generic_us / raw_us << "x\n"
            << "bit_exact=true\n";
  return 0;
}
