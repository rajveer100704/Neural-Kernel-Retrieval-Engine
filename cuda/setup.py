from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

# Neural Kernel CUDA Kernels Setup - Phase 3
# Compiles: basic, warp, tiled, WMMA (Tensor Cores), and fused kernels.

setup(
    name='cuda_kernels',
    ext_modules=[
        CUDAExtension(
            'cuda_kernels',
            [
                'kernel_basic.cu',
                'kernel_warp.cu',
                'kernel_tiled.cu',
                'kernel_wmma.cu',
                'kernel_fused.cu',
                'bindings.cpp'
            ],
            extra_compile_args={
                'cxx': ['-g'],
                'nvcc': [
                    '-O3', 
                    '--use_fast_math', 
                    '-arch=sm_70' # Required for WMMA/Tensor Cores (Volta or higher)
                ]
            }
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)
