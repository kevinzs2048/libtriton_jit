#include <cstdint>

extern "C" void _cpu_two_pointer_i32_i32_kernel(void* input_pointer,
                                                void* output_pointer,
                                                int32_t count,
                                                int32_t stride,
                                                uint32_t pid_x,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t) {
  const auto* input = static_cast<const int32_t*>(input_pointer);
  auto* output = static_cast<int32_t*>(output_pointer);
  if (pid_x < static_cast<uint32_t>(count)) {
    output[pid_x] = input[pid_x * static_cast<uint32_t>(stride)] + count;
  }
}
