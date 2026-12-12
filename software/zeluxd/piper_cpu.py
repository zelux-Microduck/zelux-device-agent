"""Start the packaged Piper CLI inside its board-specific CPU mask (Linux)."""
import ctypes
import errno
import os
import sys


def restrict_cpus(cpu_list):
    allowed = {int(cpu) for cpu in cpu_list.split(",")} & os.sched_getaffinity(0)
    if not allowed:
        raise ValueError(f"no available Piper CPU in {cpu_list}")
    os.sched_setaffinity(0, allowed)

    # The bundled ONNX Runtime calls pthread_setaffinity_np when creating its pool.
    # Keep the inherited mask on every worker, including ones created after warmup.
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.restype = None
    allow = 0x7fff0000  # SCMP_ACT_ALLOW
    deny_affinity_change = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
    ctx = seccomp.seccomp_init(allow)
    if not ctx:
        raise MemoryError("seccomp_init")
    try:
        number = seccomp.seccomp_syscall_resolve_name(b"sched_setaffinity")
        if number < 0:
            raise ValueError("unknown sched_setaffinity syscall")
        result = seccomp.seccomp_rule_add(ctx, deny_affinity_change, number, 0)
        if result == 0:
            result = seccomp.seccomp_load(ctx)
        if result < 0:
            raise OSError(-result, os.strerror(-result))
    finally:
        seccomp.seccomp_release(ctx)


if __name__ == "__main__":
    try:
        restrict_cpus(sys.argv[1])
        os.execvp(sys.argv[2], sys.argv[2:])
    except (ValueError, OSError) as exc:
        sys.exit(f"Piper CPU policy: {exc}")
