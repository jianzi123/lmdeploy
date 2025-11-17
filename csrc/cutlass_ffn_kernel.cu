// Copyright (c) OpenMMLab. All rights reserved.
// CUTLASS-based SiLU and Mul kernel implementation for PyTorch extension

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// SiLU activation functor
template<typename T>
struct SiluActivation {
    __device__ __forceinline__ T operator()(T x) const {
        float fx = static_cast<float>(x);
        return static_cast<T>(fx / (1.0f + expf(-fx)));
    }
};

// Optimized kernel with CUTLASS design principles
template<typename scalar_t, int kTileSize>
__global__ void cutlass_silu_and_mul_kernel(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ gate_up,
    int M,
    int N
) {
    const int tile_n = blockIdx.x * kTileSize;
    const int tile_m = blockIdx.y;

    if (tile_m >= M) return;

    const int tid = threadIdx.x;
    const int global_offset_base = tile_m * (N * 2);

    SiluActivation<scalar_t> silu_op;

    // Process elements in the tile
    for (int i = tid; i < kTileSize; i += blockDim.x) {
        const int n_idx = tile_n + i;
        if (n_idx >= N) continue;

        const int gate_offset = global_offset_base + n_idx;
        const int up_offset = global_offset_base + N + n_idx;

        // Load gate and up values
        scalar_t gate_val = gate_up[gate_offset];
        scalar_t up_val = gate_up[up_offset];

        // Apply SiLU activation and multiply
        scalar_t activated_gate = silu_op(gate_val);
        scalar_t result = static_cast<scalar_t>(
            static_cast<float>(activated_gate) * static_cast<float>(up_val)
        );

        // Store result
        output[tile_m * N + n_idx] = result;
    }
}

// Host function callable from PyTorch
void cutlass_silu_and_mul_cuda(
    torch::Tensor output,
    torch::Tensor gate_up
) {
    const int M = gate_up.size(0);
    const int N = gate_up.size(1) / 2;

    constexpr int kTileSize = 256;
    constexpr int kThreads = 256;

    const int grid_x = (N + kTileSize - 1) / kTileSize;
    const int grid_y = M;

    dim3 grid(grid_x, grid_y);
    dim3 block(kThreads);

    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(gate_up.scalar_type(), "cutlass_silu_and_mul", ([&] {
        cutlass_silu_and_mul_kernel<scalar_t, kTileSize><<<grid, block, 0, stream>>>(
            output.data_ptr<scalar_t>(),
            gate_up.data_ptr<scalar_t>(),
            M,
            N
        );
    }));
}
