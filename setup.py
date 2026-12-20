from pathlib import Path
from setuptools import setup
import torch.utils.cpp_extension as cpp_ext
from torch.utils.cpp_extension import BuildExtension

if not hasattr(cpp_ext, "HIPExtension"):
    cpp_ext.HIPExtension = cpp_ext.CUDAExtension
HIPExtension = cpp_ext.HIPExtension

this_dir = Path(__file__).resolve().parent

setup(
    name="r9700_fp8_gfx1201",
    ext_modules=[
        HIPExtension(
            name="r9700_fp8_gfx1201",
            sources=[
                str(this_dir / "binding.cpp"),
                str(this_dir / "fp8_gemm_kernel.hip"),
                str(this_dir / "int4_gemm_kernel.hip"),
                str(this_dir / "moe_fp8_kernel.hip"),
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": ["-O3", "-std=c++20", "--offload-arch=gfx1201", "-ffast-math"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
