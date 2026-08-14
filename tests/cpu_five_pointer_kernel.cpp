#include <cstdint>

extern "C" void _cpu_five_pointer_kernel(void* input0_pointer,
                                         void* input1_pointer,
                                         void* input2_pointer,
                                         void* input3_pointer,
                                         void* output_pointer,
                                         uint32_t pid_x,
                                         uint32_t,
                                         uint32_t,
                                         uint32_t,
                                         uint32_t,
                                         uint32_t) {
  const auto* input0 = static_cast<const int32_t*>(input0_pointer);
  const auto* input1 = static_cast<const int32_t*>(input1_pointer);
  const auto* input2 = static_cast<const int32_t*>(input2_pointer);
  const auto* input3 = static_cast<const int32_t*>(input3_pointer);
  auto* output = static_cast<int32_t*>(output_pointer);
  output[pid_x] = input0[pid_x] + input1[pid_x] + input2[pid_x] + input3[pid_x];
}
