"""Optional accelerated 4:4:4 decode and HEVC multi-thread / NVDEC patch.

The fallback matches Live's swscale settings bit-for-bit.
"""

import ctypes as ct
import importlib
import os
from pathlib import Path
import sys
import numpy as np

_lib = None
_nvdec_disabled = False
_nvdec_logged = False
_installed = False
_reload_hooked = False


def convert(f, out=None, prev=None, mask=None, tile=32, *, assume_bt709=False):
    import av

    global _lib
    w, h = f.width, f.height
    valid_range = f.color_range in (0, 1) if assume_bt709 else f.color_range == 1
    valid_space = f.colorspace in (1, 2) if assume_bt709 else f.colorspace == 1
    if (
        f.format.name != "yuv444p"
        or (w, h) != (1280, 736)
        or av.library_versions.get("libswscale") != (10, 5, 100)
        or not valid_range
        or not valid_space
        or not tile
        or w % tile
        or h % tile
    ):
        return None
    if _lib is None:
        p = Path(os.environ["FC_HOME"]) / "bin/convert_exact.so"
        if not p.is_file():
            return None
        lib = ct.CDLL(str(p))
        ptr, num = ct.c_void_p, ct.c_int
        lib.convert444.argtypes = [
            ptr,
            num,
            ptr,
            num,
            ptr,
            num,
            num,
            num,
            num,
            ptr,
            ptr,
            ptr,
        ]
        lib.convert444.restype = None
        _lib = lib
        print("FC: exact BT.709 444 tile conversion", flush=True)
    if out is None:
        out = np.empty((h, w, 3), dtype=np.uint8)
    dst = np.frombuffer(out, dtype=np.uint8).reshape(h, w, 3)
    base = (
        None if prev is None else np.frombuffer(prev, dtype=np.uint8).reshape(h, w, 3)
    )
    if not dst.flags.writeable:
        raise ValueError("output must be writable")
    flags = None
    if mask is not None and base is not None and not mask.all():
        flags = np.ascontiguousarray(mask, dtype=np.uint8).reshape(h // tile, w // tile)
    args = []
    for plane in f.planes:
        if plane.line_size < w or plane.buffer_size < plane.line_size * h:
            return None
        args.extend([plane.buffer_ptr, plane.line_size])
    _lib.convert444(
        *args,
        w,
        h,
        tile,
        None if flags is None else flags.ctypes.data,
        None if base is None else base.ctypes.data,
        dst.ctypes.data,
    )
    return dst


def _hevc_threads():
    raw = os.environ.get("FC_HEVC_THREADS")
    if not raw:
        return 4
    try:
        return max(1, min(16, int(raw)))
    except ValueError:
        return 4


def _open_cpu_decoder(av, threads):
    ctx = av.CodecContext.create("hevc", "r")
    ctx.thread_count = threads
    ctx.thread_type = "SLICE"
    return ctx


def _disable_nvdec(reason):
    global _nvdec_disabled
    if not _nvdec_disabled:
        _nvdec_disabled = True
        print(
            f"FC: hevc_cuvid fallback to CPU hevc ({reason})",
            flush=True,
        )


def _open_decoder(av, *, use_nvdec, threads):
    global _nvdec_logged
    if use_nvdec and not _nvdec_disabled:
        try:
            ctx = av.CodecContext.create("hevc_cuvid", "r")
            low_delay = getattr(
                getattr(av.codec.context, "Flags", None), "low_delay", 0x00080000
            )
            try:
                ctx.flags |= low_delay
            except Exception:
                pass
            if not _nvdec_logged:
                print("FC: NVDEC hevc_cuvid decoder enabled", flush=True)
                _nvdec_logged = True
            return ctx, True
        except Exception as exc:
            _disable_nvdec(repr(exc))
    return _open_cpu_decoder(av, threads), False


def _wire_modules():
    modules = []
    for name in ("wire", "live.wire"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "Film") and mod not in modules:
            modules.append(mod)
    if not modules:
        for name in ("live.wire", "wire"):
            try:
                mod = __import__(name, fromlist=["Film"])
            except ImportError:
                continue
            if hasattr(mod, "Film") and mod not in modules:
                modules.append(mod)
                break
    return modules


def _patch_film(mod):
    Film = mod.Film
    OutOfStep = mod.OutOfStep
    if getattr(Film, "_fc_patched", False):
        return
    Film._fc_orig_init = Film.__init__
    Film._fc_orig_apply = Film.apply

    def __init__(self):
        import av

        self.convert = convert if os.environ.get("FC_VIDEO_FAST") == "1" else None
        self.av = av
        self.next = 0
        self._threads = _hevc_threads()
        want_nvdec = os.environ.get("FC_NVDEC", "0") == "1"
        self.c, self._nvdec = _open_decoder(
            av, use_nvdec=want_nvdec, threads=self._threads
        )

    def apply(self, body, prev, w, h, out):
        if len(body) < 8:
            raise OutOfStep("incomplete video header")
        T = body[5]
        if not T or w % T or h % T:
            raise OutOfStep("video tiles do not cover the frame")
        n = body[6] | body[7] << 8
        th, tw = h // T, w // T
        k = 8 + (th * tw + 7) // 8
        if len(body) <= k:
            raise OutOfStep("incomplete video payload")
        m = (
            np.unpackbits(np.frombuffer(body, np.uint8, k - 8, 8), bitorder="little")[
                : th * tw
            ]
            .astype(bool)
            .reshape(th, tw)
        )
        if n != self.next:
            raise OutOfStep(f"picture {n} came, {self.next} was due")
        self.next = (n + 1) & 0xFFFF
        pkt = self.av.Packet(bytes(body[k:]))
        if self._nvdec:
            err = None
            try:
                f = self.c.decode(pkt)
            except Exception as exc:
                f = None
                err = exc
            if (
                f is None
                or len(f) != 1
                or f[0].is_corrupt
                or (f[0].width, f[0].height) != (w, h)
            ):
                reason = (
                    repr(err)
                    if err is not None
                    else f"{len(f)} pictures"
                    + (", damaged" if f and f[0].is_corrupt else "")
                    + (f", size {(f[0].width, f[0].height)}" if f else "")
                )
                _disable_nvdec(reason)
                self._nvdec = False
                if n == 0:
                    self.c = _open_cpu_decoder(self.av, self._threads)
                    try:
                        f = self.c.decode(pkt)
                    except Exception as e:
                        raise OutOfStep(f"it does not decode: {e!r}"[:120])
                else:
                    raise OutOfStep(f"hevc_cuvid fallback mid-stream: {reason}"[:120])
        else:
            try:
                f = self.c.decode(pkt)
            except Exception as e:
                raise OutOfStep(f"it does not decode: {e!r}"[:120])
        if len(f) != 1 or f[0].is_corrupt or (f[0].width, f[0].height) != (w, h):
            raise OutOfStep(
                f"{len(f)} pictures came out"
                + (", damaged" if f and f[0].is_corrupt else "")
            )
        if (
            self.convert
            and self.convert(f[0], out, prev, m, T, assume_bt709=self._nvdec)
            is not None
        ):
            return None
        new = (
            f[-1]
            .reformat(
                format="rgb24",
                src_colorspace="ITU709",
                dst_colorspace="ITU709",
                src_color_range="MPEG",
                dst_color_range="JPEG",
            )
            .to_ndarray()
        )
        o = np.frombuffer(out, np.uint8).reshape(h, w, 3)
        if prev is None or m.all():
            o[:] = new
            return None
        o[:] = np.frombuffer(prev, np.uint8).reshape(h, w, 3)
        for y in np.flatnonzero(m.any(1)):
            x = np.flatnonzero(m[y])
            a, b = x[0], x[-1] + 1
            s = slice(y * T, (y + 1) * T)
            if m[y, a:b].all():
                o[s, a * T : b * T] = new[s, a * T : b * T]
            else:
                for i in x:
                    o[s, i * T : (i + 1) * T] = new[s, i * T : (i + 1) * T]
        return None

    Film.__init__ = __init__
    Film.apply = apply
    Film._fc_patched = True


def _hook_reload():
    global _reload_hooked
    if _reload_hooked:
        return
    orig_reload = importlib.reload

    def _reload(module):
        res = orig_reload(module)
        if getattr(res, "__name__", None) in ("wire", "live.wire") and hasattr(
            res, "Film"
        ):
            _patch_film(res)
        return res

    importlib.reload = _reload
    _reload_hooked = True


def install():
    """Patch live.wire.Film for multi-threaded SLICE HEVC decode and optional NVDEC.

    Callable from sm120/port.py, h200/patches.py, or h200/inline.py. Survives
    live/server.py's per-session `importlib.reload(wire)`. Controlled by:
      - FC_HEVC_THREADS (default 4, uses zero-reorder thread_type='SLICE')
      - FC_NVDEC=1 (uses hevc_cuvid with automatic CPU fallback)
    """
    global _installed
    _hook_reload()
    for mod in _wire_modules():
        _patch_film(mod)
    if not _installed:
        _installed = True
        print(
            f"FC: video decode patch installed (threads={_hevc_threads()}, nvdec={os.environ.get('FC_NVDEC', '0') == '1'})",
            flush=True,
        )


install_video = install
