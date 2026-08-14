#include <cstdint>

extern "C" void _cpu_mixed_kernel(
    void *input_pointer, void *output_pointer, int32_t count, float bias,
    uint32_t pid_x, uint32_t, uint32_t, uint32_t grid_x, uint32_t, uint32_t) {
  const auto *input = static_cast<const float *>(input_pointer);
  auto *output = static_cast<float *>(output_pointer);
  for (int32_t index = static_cast<int32_t>(pid_x); index < count;
       index += static_cast<int32_t>(grid_x)) {
    output[index] = input[index] + bias;
  }
}
