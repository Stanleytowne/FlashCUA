"""Optional per-thread scheduling hint for the launch thread on schedutil hosts."""

import os
import shutil
import subprocess
import threading


def launch_thread():
    value = int(os.getenv("FC_UCLAMP", "0"))
    if not value:
        return
    if not 0 < value <= 1024:
        raise ValueError("FC_UCLAMP must be in 0..1024")
    cmd = shutil.which("uclampset")
    # Apply to this single thread after model loading. Do not change process
    # priority, system limits, CPU governor, GPU clock policy, or other workers.
    if not cmd:
        print("FC: uclampset unavailable", flush=True)
        return
    result = subprocess.run(
        [cmd, "-m", str(value), "--pid", str(threading.get_native_id())],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode:
        print("FC: could not set launch hint", result.stdout, flush=True)
    else:
        print("FC: main launch thread util_min", value, flush=True)
