import triton
import triton.language as tl


@triton.jit
def cpu_jit_add_kernel(
    input_pointer,
    output_pointer,
    count,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < count
    values = tl.load(input_pointer + offsets, mask=mask, other=0.0)
    tl.store(output_pointer + offsets, values + 1.25, mask=mask)
