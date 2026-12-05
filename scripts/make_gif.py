"""Turn the demo recorder's screencast frames into an animated GIF for the README.

    python scripts/make_gif.py <frames dir> docs/images/demo.gif --fps 5 --width 960

Frames are named ``f<n>_<ms>.jpg``, where ms is when the page painted them (Chromium's
screencast sends a frame whenever the page repaints, at an irregular rate). They are
resampled by that timestamp to a fixed rate: at each tick the latest frame painted so far
is shown, so the GIF plays in real time. One palette is shared by all frames (the dashboard
has few colours), which keeps colours from flickering and lets Pillow store only the
changed region of each frame.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("frames", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--colors", type=int, default=96)
    p.add_argument("--hold-last-s", type=float, default=2.0, help="pause on the last frame")
    args = p.parse_args()

    shots = sorted((int(p.stem.split("_")[1]), p) for p in args.frames.glob("f*_*.jpg"))
    if not shots:
        raise SystemExit(f"no frames in {args.frames}")
    step = 1000 / args.fps
    ticks = [round(i * step) for i in range(int(shots[-1][0] / step) + 1)]
    paths, j = [], 0
    for t in ticks:  # latest frame painted at or before each tick
        while j + 1 < len(shots) and shots[j + 1][0] <= t:
            j += 1
        paths.append(shots[j][1])
    cache: dict[Path, Image.Image] = {}
    frames = []
    for path in paths:
        if path in cache:
            frames.append(cache[path])
            continue
        im = Image.open(path).convert("RGB")
        h = round(im.height * args.width / im.width)
        cache[path] = im.resize((args.width, h), Image.Resampling.LANCZOS)
        frames.append(cache[path])

    # One adaptive palette from a frame in the middle (every panel is populated by then).
    palette = frames[len(frames) // 2].quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]

    frame_ms = round(1000 / args.fps)
    durations = [frame_ms] * len(quantized)
    durations[-1] += round(args.hold_last_s * 1000)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        args.out,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )
    size_mb = args.out.stat().st_size / 1e6
    print(
        f"{args.out}: {len(quantized)} frames ({len(cache)} distinct of {len(shots)} painted)"
        f" over {ticks[-1] / 1000:.1f} s, {args.width}px wide, {size_mb:.1f} MB"
    )


if __name__ == "__main__":
    main()
