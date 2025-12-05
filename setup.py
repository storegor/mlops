from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import pybind11
import sys

class BuildExt(build_ext):
    def build_extensions(self):
        if sys.platform == "darwin":
            for ext in self.extensions:
                ext.extra_compile_args = ["-std=c++11", "-O3"]
        elif sys.platform == "linux":
            for ext in self.extensions:
                ext.extra_compile_args = ["-std=c++11", "-O3", "-fPIC"]
        super().build_extensions()

ext_modules = [
    Extension(
        "_cholesky",
        sources=[
            "src/bindings.cpp",
            "src/CholeskyDecomposition.cpp",
        ],
        include_dirs=[
            pybind11.get_include(),
            "src",
        ],
        language="c++",
    ),
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExt},
)

