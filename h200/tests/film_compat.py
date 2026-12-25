import json
import os
import struct
import time
import statistics as st
from pathlib import Path
import av
import numpy as np
from live.wire import Film
from h200.film import convert


def exhaustive():
    # Sweep all 256**3 triples in the native frame geometry. Exercise odd
    # column positions too, independently of the recorded-frame mask test.
    w, h = 1280, 736
    f = av.VideoFrame(w, h, "yuv444p")
    f.colorspace = f.color_range = 1
    ids = np.arange(w * h, dtype=np.uint32).reshape(h, w)
    for start in range(0, 1 << 24, w * h):
        for i, plane in enumerate(f.planes):
            buf = np.frombuffer(plane, np.uint8).reshape(h, -1)
            buf[:, :w] = (ids + start) >> (8 * i)
        expected = f.reformat(
            format="rgb24",
            src_colorspace="ITU709",
            dst_colorspace="ITU709",
            src_color_range="MPEG",
            dst_color_range="JPEG",
        ).to_ndarray()
        np.testing.assert_array_equal(convert(f), expected)
    print("Matched all 16777216 YUV444 triples", flush=True)


def run():
    exhaustive()
    files = sorted((Path(os.environ["FC_HOME"]) / "artifacts/frames").glob("*.hevc"))
    assert len(files) == 120
    rng = np.random.default_rng(1337)
    w, h = 1280, 736
    samples = {0: [], 1: []}
    errors = []
    for idx, f in enumerate(files):
        if not idx % 40:
            prev = [None, None]
            pair = []
            for mode in [0, 1]:
                os.environ["FC_VIDEO_FAST"] = str(mode)
                pair.append(Film())
        density = (1.0, 0.07, 0.3, 1.0)[idx % 4]
        mask = rng.random((h // 32, w // 32)) < density
        msg = (
            struct.pack("<4sBBH", b"H265", int(idx % 40 == 0), 32, idx % 40)
            + np.packbits(mask, bitorder="little").tobytes()
            + f.read_bytes()
        )
        for mode in rng.permutation(2):
            out = bytearray(w * h * 3)
            t = time.perf_counter()
            pair[mode].apply(msg, prev[mode], w, h, out)
            samples[mode].append((time.perf_counter() - t) * 1000)
            prev[mode] = out
        diff = np.abs(
            np.frombuffer(prev[1], np.uint8).astype(np.int16)
            - np.frombuffer(prev[0], np.uint8)
        )
        errors.append((float(diff.mean()), int(diff.max())))
        assert errors[-1][1] == 0, (idx, errors[-1])
    result = {
        str(k): {"median_ms": st.median(v), "p95_ms": sorted(v)[113], "ms": v}
        for k, v in samples.items()
    }
    result["max_error"] = max(b for _, b in errors)
    result["mean_error"] = st.mean(a for a, _ in errors)
    print(
        "ms",
        [(k, st.median(v), sorted(v)[113]) for k, v in samples.items()],
        "error",
        result["max_error"],
        result["mean_error"],
    )
    result["triples"] = 1 << 24
    result["libswscale"] = av.library_versions["libswscale"]
    (Path(os.environ["FC_HOME"]) / "artifacts/film_exact.json").write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    run()
