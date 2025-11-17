// Copyright (c) OpenMMLab. All rights reserved.
// Python bindings for CUTLASS FFN fusion kernel

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// Forward declaration of CUDA kernel
void cutlass_silu_and_mul_cuda(
    torch::Tensor output,
    torch::Tensor gate_up
);

// Python-facing function
torch::Tensor cutlass_silu_and_mul(torch::Tensor gate_up) {
    TORCH_CHECK(gate_up.is_cuda(), "gate_up must be a CUDA tensor");
    TORCH_CHECK(gate_up.dim() == 2, "gate_up must be 2D");
    TORCH_CHECK(gate_up.size(1) % 2 == 0, "gate_up last dimension must be even");

    const int M = gate_up.size(0);
    const int N = gate_up.size(1) / 2;

    auto output = torch::empty({M, N}, gate_up.options());

    cutlass_silu_and_mul_cuda(output, gate_up);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("silu_and_mul", &cutlass_silu_and_mul, "CUTLASS SiLU and Mul fusion");
}
