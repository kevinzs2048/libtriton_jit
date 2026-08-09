#include <cstdint>

extern "C" void _cpu_three_pointer_kernel(
    void *left_pointer, void *right_pointer, void *output_pointer,
    uint32_t pid_x, uint32_t, uint32_t, uint32_t grid_x, uint32_t, uint32_t) {
  const auto *left = static_cast<const float *>(left_pointer);
  const auto *right = static_cast<const float *>(right_pointer);
  auto *output = static_cast<float *>(output_pointer);
  output[pid_x] = left[pid_x] + right[pid_x] + static_cast<float>(grid_x);
}
