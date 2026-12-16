"""Keep Windows from going to idle sleep while a session runs. It lasts only as
long as the process and changes no setting. Closing the lid still sleeps."""
import sys
from contextlib import contextmanager


@contextmanager
def keep_awake():
    if sys.platform != "win32":
        yield
        return
    import ctypes
    CONTINUOUS, SYSTEM = 0x80000000, 0x00000001
    f = ctypes.windll.kernel32.SetThreadExecutionState
    f.argtypes, f.restype = [ctypes.c_uint], ctypes.c_uint
    f(CONTINUOUS | SYSTEM)
    try:
        yield
    finally:
        f(CONTINUOUS)
