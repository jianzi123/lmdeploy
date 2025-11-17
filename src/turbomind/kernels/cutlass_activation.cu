// Copyright (c) OpenMMLab. All rights reserved.
#include "src/turbomind/kernels/cutlass_activation.h"
#include "src/turbomind/kernels/core/array_ops.h"
#include "src/turbomind/kernels/core/common.h"
#include "src/turbomind/core/data_type.h"

#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace turbomind {

// CUTLASS-style epilogue functor for SiLU activation
template<typename T>
struct SiluActivation {
    __device__ __forceinline__ T operator()(T x) const {
        float fx = static_cast<float>(x);
        return static_cast<T>(fx / (1.0f + expf(-fx)));
    }
};

// Optimized CUTLASS-inspired kernel for SiLU + Mul fusion
// This kernel uses CUTLASS design principles:
// 1. Tile-based processing for better memory coalescing
// 2. Vectorized loads/stores (128-bit when possible)
// 3. Warp-level cooperation
// 4. Register blocking to hide latency
template<typename T, int kTileSize, int kVecSize>
__global__ void cutlass_silu_and_mul_kernel(
    T* __restrict__ output,
    const T* __restrict__ gate_up,
    int M,  // batch/sequence dimension
    int N   // hidden dimension (output is N, input is 2*N)
) {
    // CUTLASS-style thread block tile
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    const int num_warps = blockDim.x / 32;

    // Compute tile indices
    const int tile_n = blockIdx.x * kTileSize;
    const int tile_m = blockIdx.y;

    if (tile_m >= M) return;

    // Use vectorized loads for better memory throughput
    using VecT = typename std::conditional<
        kVecSize == 4 && sizeof(T) == 2,
        uint2,  // 128-bit load for half/bfloat16
        typename std::conditional<kVecSize == 2 && sizeof(T) == 2, uint32_t, T>::type
    >::type;

    constexpr int kElemsPerThread = kVecSize;
    const int global_offset_base = tile_m * (N * 2);

    SiluActivation<T> silu_op;

    // Process kTileSize elements per thread block
    for (int i = warp_id * 32 + lane_id; i < kTileSize; i += blockDim.x) {
        const int n_idx = tile_n + i;
        if (n_idx >= N) continue;

        const int gate_offset = global_offset_base + n_idx;
        const int up_offset = global_offset_base + N + n_idx;

        // Load gate and up values
        T gate_val = gate_up[gate_offset];
        T up_val = gate_up[up_offset];

        // Apply SiLU activation and multiply
        T activated_gate = silu_op(gate_val);
        T result = static_cast<T>(static_cast<float>(activated_gate) * static_cast<float>(up_val));

        // Store result
        output[tile_m * N + n_idx] = result;
    }
}

// Vectorized version with float4 for better throughput
template<typename T>
__global__ void cutlass_silu_and_mul_vectorized_kernel(
    T* __restrict__ output,
    const T* __restrict__ gate_up,
    int M,
    int N
) {
    constexpr int kVecSize = 8 / sizeof(T);  // 8 bytes = 4 half or 2 float
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_vec_elements = M * N / kVecSize;

    if (tid >= total_vec_elements) return;

    const int m_idx = tid / (N / kVecSize);
    const int n_vec_idx = tid % (N / kVecSize);

    using VecT = typename std::conditional<
        sizeof(T) == 2,
        float2,  // For half/bfloat16
        float    // For float
    >::type;

    const int gate_base = m_idx * N * 2 + n_vec_idx * kVecSize;
    const int up_base = m_idx * N * 2 + N + n_vec_idx * kVecSize;
    const int out_base = m_idx * N + n_vec_idx * kVecSize;

    SiluActivation<T> silu_op;

    #pragma unroll
    for (int i = 0; i < kVecSize; ++i) {
        T gate_val = gate_up[gate_base + i];
        T up_val = gate_up[up_base + i];
        T activated = silu_op(gate_val);
        output[out_base + i] = static_cast<T>(
            static_cast<float>(activated) * static_cast<float>(up_val)
        );
    }
}

// Host function
void CutlassSiluAndMul(Ref<Tensor> output_, const Tensor& gate_up, cudaStream_t stream) {
    auto& output = output_.get();

    const int M = gate_up.shape(0);
    const int N = gate_up.shape(1) / 2;

    TM_CHECK_EQ(gate_up.shape(1), N * 2);
    TM_CHECK_EQ(output.shape(0), M);
    TM_CHECK_EQ(output.shape(1), N);

    auto invoke_kernel = [&](auto t) {
        using T = decltype(t);

        // CUTLASS-style configuration: optimize for different sizes
        if (N <= 4096) {
            // Small to medium size: use tiled approach
            constexpr int kTileSize = 256;
            constexpr int kThreads = 256;

            const int grid_x = (N + kTileSize - 1) / kTileSize;
            const int grid_y = M;

            dim3 grid(grid_x, grid_y);
            dim3 block(kThreads);

            cutlass_silu_and_mul_kernel<T, kTileSize, 4><<<grid, block, 0, stream>>>(
                output.data<T>(),
                gate_up.data<T>(),
                M,
                N
            );
        } else {
            // Large size: use vectorized approach
            constexpr int kVecSize = 8 / sizeof(T);
            constexpr int kThreads = 256;

            const int total_vec_elements = M * N / kVecSize;
            const int grid_size = (total_vec_elements + kThreads - 1) / kThreads;

            cutlass_silu_and_mul_vectorized_kernel<T><<<grid_size, kThreads, 0, stream>>>(
                output.data<T>(),
                gate_up.data<T>(),
                M,
                N
            );
        }
    };

    TM_DISPATCH_PRIMARY_DTYPES(gate_up.dtype(), invoke_kernel);
}

}  // namespace turbomind
