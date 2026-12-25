#!/usr/bin/env bash
# The GUI is a private build of Live with its own application identity and a bundled SSH helper.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ "$(uname)" = Darwin ]] || { echo 'Build this app on the Mac' >&2; exit 1; }
if [[ "${1:-}" != "--bundle-only" ]]; then h200/build_mac.sh; fi
python3.12 - <<'PY'
import os, plistlib, shutil, subprocess, sys, tempfile
from pathlib import Path

backend = os.environ.get("FC_BACKEND", "h200")
if backend not in ("h200", "sm120"):
    raise SystemExit("Unknown FC_BACKEND")
dest = Path(".build/sm120/FlashCUA.app" if os.environ.get("FC_STAGE")=="1" else "FlashCUA.app")
dest.parent.mkdir(parents=True, exist_ok=True)
ident = "local.flashcua.h200"
if dest.is_symlink():
    raise SystemExit("Refusing to replace a symlink")
if dest.exists():
    with (dest / "Contents/Info.plist").open("rb") as f:
        if plistlib.load(f).get("CFBundleIdentifier") != ident:
            raise SystemExit("Refusing to replace another app")
with tempfile.TemporaryDirectory(dir=".build/h200", prefix="bundle-") as d:
    app = Path(d) / dest.name
    tree = app / "Contents"
    resources = tree / "Resources"
    resources.mkdir(parents=True)
    (tree / "MacOS").mkdir()
    shutil.copy2(".build/h200/bin/Live", tree / "MacOS/FlashCUA")
    for module in ("desktop.py", "desktop_link.py", "relay.py", "transport.py"):
        shutil.copyfile(Path("h200") / module, resources / module)
    for module in ("pro_bridge.py", "screen_transport.py"):
        shutil.copyfile(Path("sm120") / module, resources / module)
    info = dict(
        CFBundleIdentifier=ident, CFBundleName="FlashCUA", CFBundleDisplayName="FlashCUA",
        CFBundleExecutable="FlashCUA", CFBundlePackageType="APPL", LSMinimumSystemVersion="26.0",
        CFBundleShortVersionString="1.0", CFBundleVersion="1", LSUIElement=True,
        FCPython=sys.executable, FCBackend=backend,
        NSScreenCaptureUsageDescription="只有提交任务时，FlashCUA 才会把主屏幕画面通过 SSH 发送到面板所示的 GPU 实例，供模型分析。",
        NSAccessibilityUsageDescription="打开允许控制后，FlashCUA 会按指令操作鼠标和键盘。",
    )
    (tree / "Info.plist").write_bytes(plistlib.dumps(info))
    subprocess.run(["plutil", "-lint", tree / "Info.plist"], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", app], check=True)
    subprocess.run(["codesign", "--verify", "--strict", app], check=True)
    backup = Path(d) / "previous.app"
    if dest.exists():
        dest.rename(backup)
    try:
        app.rename(dest)
    except BaseException:
        if backup.exists():
            backup.rename(dest)
        raise
print("Built", dest.resolve())
PY
