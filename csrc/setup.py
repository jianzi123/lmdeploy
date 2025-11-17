#!/usr/bin/env python
# Copyright (c) OpenMMLab. All rights reserved.
# Build script for CUTLASS FFN extension

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

# Get CUDA architecture flags
def get_cuda_arch_flags():
    """Get CUDA architecture flags for compilation."""
    # Support common architectures
    archs = ['7.0', '7.5', '8.0', '8.6', '8.9', '9.0']
    arch_flags = []
    for arch in archs:
        arch_flags.append(f'-gencode=arch=compute_{arch.replace(".", "")},code=sm_{arch.replace(".", "")}')
    return arch_flags

setup(
    name='cutlass_ffn',
    version='0.1.0',
    description='CUTLASS-based FFN Fusion Extension',
    ext_modules=[
        CUDAExtension(
            name='cutlass_ffn',
            sources=[
                'cutlass_ffn_ext.cpp',
                'cutlass_ffn_kernel.cu',
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': [
                    '-O3',
                    '--use_fast_math',
                    '--expt-extended-lambda',
                    '--expt-relaxed-constexpr',
                ] + get_cuda_arch_flags()
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
