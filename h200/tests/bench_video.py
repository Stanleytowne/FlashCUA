from pathlib import Path
import av, numpy as np, os, time, statistics as st
from film import convert


def main():
    files = sorted((Path(os.environ["FC_HOME"]) / "artifacts/frames").glob("*.hevc"))
    assert len(files) == 120
    raw = [f.read_bytes() for f in files]
    rng = np.random.default_rng(15)
    for workers in (4, 1):
        decode = []
        native = []
        fast = []
        partial = []
        mean = []
        peak = 0
        for i, b in enumerate(raw):
            if i % 40 == 0:
                c = av.CodecContext.create("hevc", "r")
                c.thread_count = workers
                c.thread_type = "SLICE"
            t = time.perf_counter()
            (f,) = c.decode(av.Packet(b))
            t1 = time.perf_counter()
            a = f.reformat(
                format="rgb24",
                src_colorspace="ITU709",
                dst_colorspace="ITU709",
                src_color_range="MPEG",
                dst_color_range="JPEG",
            ).to_ndarray()
            t2 = time.perf_counter()
            z = convert(f)
            t3 = time.perf_counter()
            decode.append((t1 - t) * 1000)
            native.append((t2 - t1) * 1000)
            fast.append((t3 - t2) * 1000)
            err = np.abs(z.astype(np.int16) - a)
            mean.append(float(err.mean()))
            peak = max(peak, int(err.max()))
            mask = rng.random((23, 40)) < 0.07
            prev = np.full_like(z, 13)
            t = time.perf_counter()
            u = convert(f, prev=prev, mask=mask)
            partial.append((time.perf_counter() - t) * 1000)
            assert np.array_equal(
                u, np.where(np.repeat(np.repeat(mask, 32, 0), 32, 1)[:, :, None], z, prev)
            )
        print(
            workers,
            "threads median ms",
            dict(
                decode=st.median(decode),
                live=st.median(native),
                new=st.median(fast),
                tiles=st.median(partial),
            ),
            "average abs error",
            st.mean(mean),
            "max",
            peak,
        )
        assert peak <= 2 and st.mean(mean) < 0.5


if __name__ == "__main__":
    main()
