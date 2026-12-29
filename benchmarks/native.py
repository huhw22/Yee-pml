"""Build the reference-grid kernel with GCC on demand."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def load_kernel(name, openmp=False):
    gcc = shutil.which("g++")
    if gcc is None:
        raise RuntimeError("The benchmarks need g++ with C++17 and OpenMP support on PATH.")
    build = HERE.parent / "reproduced" / "build"
    build.mkdir(parents=True, exist_ok=True)
    # Give concurrent runs distinct build paths. Windows locks a loaded DLL.
    stage = Path(tempfile.mkdtemp(dir=build, prefix=name + "-"))
    output = stage / (name + (".dll" if os.name == "nt" else ".so"))
    flags = ["-O3", "-march=native", "-ffp-contract=off", "-std=c++17", "-fPIC", "-shared"]
    if openmp:
        flags.append("-fopenmp")
    shutil.copyfile(HERE / (name + ".cpp"), stage / (name + ".cpp"))
    subprocess.run([gcc, *flags, name + ".cpp", "-o", output.name], cwd=stage, check=True)
    if os.name == "nt":
        with os.add_dll_directory(str(Path(gcc).parent)):
            return ctypes.CDLL(str(output))
    return ctypes.CDLL(str(output))
