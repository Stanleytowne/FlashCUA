"""Install the digest-checked author overlay and a minimal optional DFlash2 hook.

Auxiliary capture follows vLLM's Qwen4 hc_mix convention. Default MTP does not
request auxiliary activations. Never edit the base environment or the checkout.
"""

from pathlib import Path
import argparse
import shutil
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from tools.prepare import PROFILES, digest, read_tree  # noqa: E402


def install(src, dest, aux):
    verified = digest(read_tree(src))
    if verified != PROFILES["live"]["sha256"]:
        raise ValueError("Live overlay checksum mismatch")
    if (
        not (dest / "vllm/__init__.py").exists()
        or not (dest.parents[2] / "pyvenv.cfg").exists()
    ):
        raise ValueError(f"Not a vLLM venv: {dest}")
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / "overlay"
        shutil.copytree(src, tmp)
        if aux:
            subprocess.run(
                [
                    "patch",
                    "-p1",
                    "--batch",
                    "--fuzz=0",
                    "-i",
                    str(SRC / "sm120/aux.patch"),
                ],
                cwd=tmp,
                check=True,
            )
        files = read_tree(tmp)
        for name, data in files.items():
            if not name.startswith("vllm/") or not name.endswith(".py"):
                raise ValueError(name)
            compile(data, name, "exec")
        shutil.copytree(tmp, dest, dirs_exist_ok=True)
        assert digest({k: (dest / k).read_bytes() for k in files}) == digest(files)
        print(
            "Author overlay",
            verified,
            "DFlash2 enabled",
            aux,
            "installed",
            digest(files),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aux", action="store_true")
    args = parser.parse_args()
    (overlay,) = (SRC / ".build/live").glob("*/vllm_patch")
    install(overlay, SRC.parent / "env/lib/python3.12/site-packages", args.aux)
