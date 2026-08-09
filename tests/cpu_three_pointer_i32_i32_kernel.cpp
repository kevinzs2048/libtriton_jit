#include <cstdint>

extern "C" void _cpu_three_pointer_i32_i32_kernel(void* left_pointer,
                                                  void* right_pointer,
                                                  void* output_pointer,
                                                  int32_t count,
                                                  int32_t bias,
                                                  uint32_t pid_x,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t) {
  const auto* left = static_cast<const int32_t*>(left_pointer);
  const auto* right = static_cast<const int32_t*>(right_pointer);
  auto* output = static_cast<int32_t*>(output_pointer);
  if (pid_x < static_cast<uint32_t>(count)) {
    output[pid_x] = left[pid_x] + right[pid_x] + bias;
  }
}
