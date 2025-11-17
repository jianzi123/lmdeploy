#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""
Benchmark script to compare Triton vs CUTLASS FFN fusion implementations.

This script compares:
1. Triton implementation (current lmdeploy default)
2. CUTLASS-inspired implementation (new)
3. PyTorch native implementation (baseline)

Usage:
    python benchmarks/ffn_fusion_benchmark.py --batch-sizes 1 32 128 --hidden-sizes 4096 8192
"""

import argparse
import time
from typing import List, Tuple
import numpy as np
import torch
import torch.nn.functional as F

# Try to import implementations
try:
    from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul as triton_silu_and_mul
    TRITON_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Triton implementation not available: {e}")
    TRITON_AVAILABLE = False

try:
    import cutlass_ffn
    CUTLASS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: CUTLASS extension not available: {e}")
    print("To build: cd csrc && python setup.py install")
    CUTLASS_AVAILABLE = False


class FFNBenchmark:
    """Benchmark for FFN fusion operations."""

    def __init__(self, device='cuda', dtype=torch.float16):
        self.device = device
        self.dtype = dtype

    def pytorch_silu_and_mul(self, gate_up: torch.Tensor) -> torch.Tensor:
        """PyTorch native implementation (baseline)."""
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up

    def triton_impl(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Triton-based implementation."""
        if not TRITON_AVAILABLE:
            raise RuntimeError("Triton implementation not available")
        return triton_silu_and_mul(gate_up)

    def cutlass_impl(self, gate_up: torch.Tensor) -> torch.Tensor:
        """CUTLASS-based implementation."""
        if not CUTLASS_AVAILABLE:
            raise RuntimeError("CUTLASS implementation not available")
        return cutlass_ffn.silu_and_mul(gate_up)

    def benchmark_kernel(
        self,
        kernel_fn,
        gate_up: torch.Tensor,
        warmup: int = 10,
        iterations: int = 100
    ) -> Tuple[float, float]:
        """
        Benchmark a kernel function.

        Args:
            kernel_fn: Function to benchmark
            gate_up: Input tensor
            warmup: Number of warmup iterations
            iterations: Number of benchmark iterations

        Returns:
            Tuple of (mean_time_ms, std_time_ms)
        """
        # Warmup
        for _ in range(warmup):
            _ = kernel_fn(gate_up)
        torch.cuda.synchronize()

        # Benchmark
        times = []
        for _ in range(iterations):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            output = kernel_fn(gate_up)
            end.record()

            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))

        return np.mean(times), np.std(times)

    def verify_correctness(self, batch_size: int, hidden_size: int, tolerance: float = 1e-3):
        """Verify that all implementations produce the same results."""
        gate_up = torch.randn(
            batch_size, hidden_size * 2,
            device=self.device, dtype=self.dtype
        )

        # PyTorch baseline
        pytorch_out = self.pytorch_silu_and_mul(gate_up)

        results = {'pytorch': pytorch_out}

        if TRITON_AVAILABLE:
            triton_out = self.triton_impl(gate_up)
            results['triton'] = triton_out

        if CUTLASS_AVAILABLE:
            cutlass_out = self.cutlass_impl(gate_up)
            results['cutlass'] = cutlass_out

        # Compare all implementations
        print(f"\n=== Correctness Check (batch={batch_size}, hidden={hidden_size}) ===")
        for name1, out1 in results.items():
            for name2, out2 in results.items():
                if name1 < name2:  # Compare each pair once
                    max_diff = torch.max(torch.abs(out1 - out2)).item()
                    mean_diff = torch.mean(torch.abs(out1 - out2)).item()
                    is_close = torch.allclose(out1, out2, rtol=tolerance, atol=tolerance)

                    status = "✓ PASS" if is_close else "✗ FAIL"
                    print(f"{name1:10s} vs {name2:10s}: {status} "
                          f"(max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f})")

        return all(
            torch.allclose(results[k1], results[k2], rtol=tolerance, atol=tolerance)
            for k1 in results for k2 in results if k1 != k2
        )

    def run_benchmark(
        self,
        batch_sizes: List[int],
        hidden_sizes: List[int],
        warmup: int = 10,
        iterations: int = 100
    ):
        """Run comprehensive benchmark across different sizes."""

        print("\n" + "="*80)
        print("FFN Fusion Benchmark: Triton vs CUTLASS vs PyTorch")
        print("="*80)
        print(f"Device: {self.device}")
        print(f"Dtype: {self.dtype}")
        print(f"Warmup iterations: {warmup}")
        print(f"Benchmark iterations: {iterations}")
        print("="*80)

        implementations = []
        if True:  # PyTorch always available
            implementations.append(('PyTorch', self.pytorch_silu_and_mul))
        if TRITON_AVAILABLE:
            implementations.append(('Triton', self.triton_impl))
        if CUTLASS_AVAILABLE:
            implementations.append(('CUTLASS', self.cutlass_impl))

        results_table = []

        for batch_size in batch_sizes:
            for hidden_size in hidden_sizes:
                # Create input tensor
                gate_up = torch.randn(
                    batch_size, hidden_size * 2,
                    device=self.device, dtype=self.dtype
                )

                row_results = {
                    'batch_size': batch_size,
                    'hidden_size': hidden_size,
                    'num_elements': batch_size * hidden_size * 2,
                }

                print(f"\n--- Batch: {batch_size}, Hidden: {hidden_size} ---")

                baseline_time = None
                for impl_name, impl_fn in implementations:
                    try:
                        mean_time, std_time = self.benchmark_kernel(
                            impl_fn, gate_up, warmup, iterations
                        )

                        throughput_gflops = (batch_size * hidden_size * 2 * 3) / (mean_time * 1e-3) / 1e9
                        bandwidth_gb_s = (batch_size * hidden_size * 2 * 2 *
                                        torch.finfo(self.dtype).bits // 8) / (mean_time * 1e-3) / 1e9

                        row_results[f'{impl_name}_time_ms'] = mean_time
                        row_results[f'{impl_name}_std_ms'] = std_time
                        row_results[f'{impl_name}_throughput_gflops'] = throughput_gflops

                        # Calculate speedup relative to PyTorch
                        if impl_name == 'PyTorch':
                            baseline_time = mean_time
                            speedup = 1.0
                        else:
                            speedup = baseline_time / mean_time if baseline_time else 0

                        row_results[f'{impl_name}_speedup'] = speedup

                        print(f"  {impl_name:10s}: {mean_time:7.3f} ± {std_time:5.3f} ms "
                              f"| {throughput_gflops:6.2f} GFLOPS "
                              f"| {bandwidth_gb_s:6.2f} GB/s "
                              f"| Speedup: {speedup:.2f}x")

                    except Exception as e:
                        print(f"  {impl_name:10s}: ERROR - {e}")
                        row_results[f'{impl_name}_time_ms'] = None

                results_table.append(row_results)

        return results_table

    def print_summary(self, results_table: List[dict]):
        """Print summary statistics."""
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)

        if TRITON_AVAILABLE and results_table:
            triton_speedups = [r.get('Triton_speedup', 0) for r in results_table if r.get('Triton_speedup')]
            if triton_speedups:
                print(f"Triton vs PyTorch - Avg Speedup: {np.mean(triton_speedups):.2f}x "
                      f"(min: {np.min(triton_speedups):.2f}x, max: {np.max(triton_speedups):.2f}x)")

        if CUTLASS_AVAILABLE and results_table:
            cutlass_speedups = [r.get('CUTLASS_speedup', 0) for r in results_table if r.get('CUTLASS_speedup')]
            if cutlass_speedups:
                print(f"CUTLASS vs PyTorch - Avg Speedup: {np.mean(cutlass_speedups):.2f}x "
                      f"(min: {np.min(cutlass_speedups):.2f}x, max: {np.max(cutlass_speedups):.2f}x)")

        if TRITON_AVAILABLE and CUTLASS_AVAILABLE and results_table:
            # Compare Triton vs CUTLASS
            comparisons = []
            for r in results_table:
                triton_time = r.get('Triton_time_ms')
                cutlass_time = r.get('CUTLASS_time_ms')
                if triton_time and cutlass_time:
                    comparisons.append(triton_time / cutlass_time)

            if comparisons:
                avg_ratio = np.mean(comparisons)
                winner = "CUTLASS" if avg_ratio > 1 else "Triton"
                print(f"\nCUTLASS vs Triton - Avg Ratio: {avg_ratio:.2f}x "
                      f"({'CUTLASS faster' if avg_ratio > 1 else 'Triton faster'})")


def main():
    parser = argparse.ArgumentParser(description='Benchmark FFN fusion implementations')
    parser.add_argument('--batch-sizes', type=int, nargs='+',
                        default=[1, 8, 32, 128],
                        help='Batch sizes to test')
    parser.add_argument('--hidden-sizes', type=int, nargs='+',
                        default=[2048, 4096, 8192, 11008],  # 11008 is LLaMA intermediate size
                        help='Hidden sizes to test')
    parser.add_argument('--dtype', type=str, default='float16',
                        choices=['float16', 'bfloat16', 'float32'],
                        help='Data type for computation')
    parser.add_argument('--warmup', type=int, default=10,
                        help='Number of warmup iterations')
    parser.add_argument('--iterations', type=int, default=100,
                        help='Number of benchmark iterations')
    parser.add_argument('--verify', action='store_true',
                        help='Run correctness verification')

    args = parser.parse_args()

    # Setup dtype
    dtype_map = {
        'float16': torch.float16,
        'bfloat16': torch.bfloat16,
        'float32': torch.float32,
    }
    dtype = dtype_map[args.dtype]

    # Create benchmark
    benchmark = FFNBenchmark(device='cuda', dtype=dtype)

    # Verify correctness if requested
    if args.verify:
        print("\n" + "="*80)
        print("CORRECTNESS VERIFICATION")
        print("="*80)
        all_correct = True
        for bs in args.batch_sizes[:2]:  # Test first 2 batch sizes
            for hs in args.hidden_sizes[:2]:  # Test first 2 hidden sizes
                correct = benchmark.verify_correctness(bs, hs)
                all_correct = all_correct and correct

        if all_correct:
            print("\n✓ All implementations produce correct results!")
        else:
            print("\n✗ Some implementations have incorrect results!")
            return

    # Run benchmark
    results = benchmark.run_benchmark(
        batch_sizes=args.batch_sizes,
        hidden_sizes=args.hidden_sizes,
        warmup=args.warmup,
        iterations=args.iterations
    )

    # Print summary
    benchmark.print_summary(results)

    # Save results to CSV
    try:
        import pandas as pd
        df = pd.DataFrame(results)
        output_file = 'ffn_fusion_benchmark_results.csv'
        df.to_csv(output_file, index=False)
        print(f"\nResults saved to {output_file}")
    except ImportError:
        print("\nInstall pandas to save results to CSV: pip install pandas")


if __name__ == '__main__':
    main()
