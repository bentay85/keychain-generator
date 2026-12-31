"""Run a command without letting it take over the computer:

    uv run --no-sync python tests/limited.py [--gb 20] [--gpu] command ...

- The command and everything it starts share a memory cap (Windows job
  object). Past it, allocations fail; the computer is not affected.
- Lower priority, and only one such command at a time: others wait.
- The AI models run on the CPU, so no graphics memory is used, unless --gpu is
  given. Then everything is stopped once graphics memory has grown by 11 GB
  (measured for the whole computer, twice a second; needs nvidia-smi).
"""

import argparse
import ctypes
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes as w


class Basic(ctypes.Structure):
    _fields_ = [
        ("process_time", w.LARGE_INTEGER), ("job_time", w.LARGE_INTEGER),
        ("flags", w.DWORD), ("min_ws", ctypes.c_size_t), ("max_ws", ctypes.c_size_t),
        ("processes", w.DWORD), ("affinity", ctypes.c_size_t),
        ("priority", w.DWORD), ("scheduling", w.DWORD),
    ]


class Extended(ctypes.Structure):
    _fields_ = [
        ("basic", Basic), ("io", ctypes.c_ulonglong * 6),
        ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
        ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t),
    ]


JOB_MEMORY, PRIORITY, KILL_ON_CLOSE = 0x200, 0x20, 0x2000
BELOW_NORMAL, EXTENDED_INFO = 0x4000, 9
GPU_GB = 11  # stops a little before the limit of 12

parser = argparse.ArgumentParser()
parser.add_argument("--gb", type=float, default=20)
parser.add_argument("--gpu", action="store_true")
parser.add_argument("command", nargs=argparse.REMAINDER)
args = parser.parse_args()

k = ctypes.WinDLL("kernel32", use_last_error=True)
for f in (k.CreateJobObjectW, k.CreateMutexW, k.GetCurrentProcess):
    f.restype = w.HANDLE
k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
k.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]
k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
k.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]

mutex = k.CreateMutexW(None, False, "KeychainGeneratorLimitedRun")
k.WaitForSingleObject(mutex, 0xFFFFFFFF)

job = k.CreateJobObjectW(None, None)
info = Extended()
info.basic.flags = JOB_MEMORY | PRIORITY | KILL_ON_CLOSE
info.basic.priority = BELOW_NORMAL
info.job_memory = int(args.gb * 2**30)
if not (
    k.SetInformationJobObject(job, EXTENDED_INFO, ctypes.byref(info), ctypes.sizeof(info))
    and k.AssignProcessToJobObject(job, k.GetCurrentProcess())
):
    sys.exit(f"could not set the memory limit: {ctypes.WinError(ctypes.get_last_error())}")


def gpu_gb() -> float:
    """Graphics memory in use on the whole computer."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return sum(map(int, out.split())) / 1024


def watch_gpu(before: float) -> None:
    global gpu_peak
    while True:
        try:
            used = gpu_gb() - before
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            stop(f"cannot measure graphics memory: {error}")
        gpu_peak = max(gpu_peak, used)
        if used > GPU_GB:
            stop(f"graphics memory went over {GPU_GB} GB ({used:.1f} GB)")
        time.sleep(0.5)


def stop(why: str) -> None:
    print(f"[limited] stopped: {why}", file=sys.stderr, flush=True)
    k.TerminateJobObject(job, 1)


gpu_peak = 0.0
env = dict(os.environ)
if args.gpu:
    env.pop("KEYCHAIN_GENERATOR_CPU", None)
    threading.Thread(target=watch_gpu, args=(gpu_gb(),), daemon=True).start()
else:
    env["KEYCHAIN_GENERATOR_CPU"] = "1"
code = subprocess.run(args.command, env=env, check=False).returncode
k.QueryInformationJobObject(job, EXTENDED_INFO, ctypes.byref(info), ctypes.sizeof(info), None)
print(f"[limited] peak memory {info.peak_job / 2**30:.1f} of {args.gb:g} GB", file=sys.stderr)
if args.gpu:
    print(f"[limited] peak graphics memory {gpu_peak:.1f} GB", file=sys.stderr)
sys.stderr.flush()
os._exit(code if 0 <= code < 256 else 1)  # a crash gives a huge number
