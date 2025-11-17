#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""
Simple test script for CUTLASS FFN fusion.

Usage:
    python tests/test_cutlass_ffn.py
"""

import torch
import torch.nn.functional as F


def test_cutlass_ffn_basic():
    """Test basic functionality of CUTLASS FFN fusion."""
    try:
        import cutlass_ffn
    except ImportError:
        print("CUTLASS FFN extension not installed. Building...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "csrc/setup.py", "install"])
        import cutlass_ffn

    print("Testing CUTLASS FFN fusion...")

    # Test configurations
    configs = [
        (1, 4096),      # Single sequence
        (32, 4096),     # Small batch
        (128, 8192),    # Medium batch
        (256, 11008),   # Large batch (LLaMA-style)
    ]

    for batch_size, hidden_size in configs:
        print(f"\nTesting batch_size={batch_size}, hidden_size={hidden_size}")

        # Create input
        gate_up = torch.randn(
            batch_size, hidden_size * 2,
            device='cuda', dtype=torch.float16
        )

        # PyTorch reference implementation
        gate, up = gate_up.chunk(2, dim=-1)
        expected = F.silu(gate) * up

        # CUTLASS implementation
        output = cutlass_ffn.silu_and_mul(gate_up)

        # Verify
        max_diff = torch.max(torch.abs(output - expected)).item()
        mean_diff = torch.mean(torch.abs(output - expected)).item()
        is_close = torch.allclose(output, expected, rtol=1e-3, atol=1e-3)

        status = "✓ PASS" if is_close else "✗ FAIL"
        print(f"  {status}: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        if not is_close:
            print(f"  Expected: {expected[0, :5]}")
            print(f"  Got:      {output[0, :5]}")
            raise AssertionError(f"Test failed for config ({batch_size}, {hidden_size})")

    print("\n✓ All tests passed!")


def test_dtypes():
    """Test different data types."""
    try:
        import cutlass_ffn
    except ImportError:
        print("CUTLASS FFN extension not available, skipping dtype tests")
        return

    print("\nTesting different data types...")

    batch_size, hidden_size = 32, 4096

    for dtype in [torch.float16, torch.float32]:
        print(f"\nTesting dtype={dtype}")

        gate_up = torch.randn(
            batch_size, hidden_size * 2,
            device='cuda', dtype=dtype
        )

        gate, up = gate_up.chunk(2, dim=-1)
        expected = F.silu(gate) * up

        output = cutlass_ffn.silu_and_mul(gate_up)

        is_close = torch.allclose(output, expected, rtol=1e-2, atol=1e-2)
        status = "✓ PASS" if is_close else "✗ FAIL"
        print(f"  {status}")

        if not is_close:
            raise AssertionError(f"Test failed for dtype {dtype}")

    print("\n✓ All dtype tests passed!")


if __name__ == '__main__':
    test_cutlass_ffn_basic()
    test_dtypes()
    print("\n" + "="*60)
    print("All tests completed successfully!")
    print("="*60)
