from native import load_kernel
import ctypes

PTR = ctypes.POINTER(ctypes.c_double)


def library():
    lib = load_kernel("bench_fast", openmp=True)
    lib.ref_create.argtypes = [ctypes.c_int] * 4 + [ctypes.c_double]
    lib.ref_create.restype = ctypes.c_void_p
    lib.ref_advance.argtypes = [ctypes.c_void_p, PTR, PTR]
    lib.ref_advance.restype = None
    lib.ref_free.argtypes = [ctypes.c_void_p]
    lib.ref_free.restype = None
    return lib
