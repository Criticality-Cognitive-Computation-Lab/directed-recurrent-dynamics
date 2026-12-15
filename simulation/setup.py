from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

os.environ["CXX"] = "g++"
os.environ["CC"] = "gcc"

setup(
    name='neuroflow_backend',
    version='2.0.0+gpu',
    ext_modules=[
        CUDAExtension(
            name = 'neuroflow_backend',
            sources = [
                'bindings.cpp',
                'neuroflow.cu',
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': ['-O3', '-fmad=false']
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)

#python setup.py build_ext --inplace