"""Replay the supplied V3 release handler unchanged. No firmware clock inference."""
import ctypes
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

import numpy as np

V3_SHA = "b65d445ddcfe4d50edd51fbc4923cf88b7fd54610ee89b2fe120ffe913ff6a60"
REASONS = ("unobserved", "guard", "clear", "weak", "below_hold", "timeout", "invalid")


def compile_handler(path):
    """Accept only the V3 used in the handoff. Never load arbitrary code from a ZIP."""
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != V3_SHA:
        raise ValueError("Expected the unchanged six-argument pressure_release_v3.h")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "pressure_release_v3.h").write_bytes(data)
        lib = Path(tmp) / "handler.so"
        subprocess.run(["cc", "-O2", "-fPIC", "-shared", "-std=c99", "-Wall", "-Werror",
                        "-I", tmp, str(Path(__file__).with_name("handler.c")), "-o", str(lib)], check=True)
        func = ctypes.CDLL(str(lib)).trace_release
        func.argtypes = [np.ctypeslib.ndpointer(np.int8, ndim=2, flags="C_CONTIGUOUS"),
                         ctypes.c_int, ctypes.c_int,
                         np.ctypeslib.ndpointer(np.int32, ndim=2, flags="C_CONTIGUOUS")]
        func.restype = ctypes.c_int

    def trace(scores, trigger):
        v = np.asarray(scores)
        if (v.ndim != 2 or v.shape[1] != 4 or not 0 <= trigger < len(v)
                or not np.issubdtype(v.dtype, np.integer)
                or np.any((v < 0) | (v > [100, 100, 100, 20]))):
            raise ValueError("Expected integer LP percentages, Q20 and a valid trigger")
        state = np.zeros((len(v), 6), np.int32)
        i = func(np.ascontiguousarray(v, np.int8), len(v), int(trigger), state)
        if i >= 0:
            state[i+1:] = -1
        return i, state, REASONS[0 if i < 0 else state[i, 5]]

    return trace
