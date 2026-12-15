#!/usr/bin/env python3
"""
render_video.py - Runs gol_seq, encodes PGM frames into an MP4 video via ffmpeg,
and automatically cleans up all intermediate .pgm files.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def default_binary() -> str:
    return "gol_seq.exe" if os.name == "nt" else "./gol_seq"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Game of Life video from gol_seq and clean up PGM frames."
    )
    # Same core flags as gol_seq, with glider-friendly defaults
    parser.add_argument("-n", "--size", type=int, default=64,
                        help="Grid dimension N x N (default: 64)")
    parser.add_argument("-g", "--gens", type=int, default=120,
                        help="Number of generations (default: 120)")
    parser.add_argument("-p", "--pattern", choices=["glider", "random"], default="glider",
                        help="Initial pattern (default: glider)")
    parser.add_argument("-s", "--seed", type=int, default=42,
                        help="RNG seed for random pattern (default: 42)")
    parser.add_argument("-d", "--density", type=float, default=0.30,
                        help="Initial alive probability in [0, 1] (default: 0.30)")
    parser.add_argument("-k", "--dump-every", type=int, default=1,
                        help="Capture 1 frame every K generations (default: 1)")

    # Video & executable options
    parser.add_argument("--fps", type=int, default=15,
                        help="Output video framerate (default: 15)")
    parser.add_argument("--scale", type=int, default=512,
                        help="Output width/height in px using nearest-neighbor; 0 keeps N x N (default: 512)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output MP4 filename (default: <pattern>.mp4)")
    parser.add_argument("--bin", dest="binary", type=str, default=default_binary(),
                        help=f"Path to compiled executable (default: {default_binary()})")

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.size <= 0 or args.gens < 0 or args.dump_every <= 0 or args.fps <= 0:
        print("Error: --size, --dump-every, and --fps must be > 0 (and --gens >= 0).", file=sys.stderr)
        return 1

    bin_path = Path(args.binary)
    if not bin_path.is_file():
        print(f"Error: executable not found: {bin_path}", file=sys.stderr)
        return 1

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("Error: 'ffmpeg' not found in PATH.", file=sys.stderr)
        return 1

    output_path = Path(args.output if args.output else f"{args.pattern}.mp4")

    # TemporaryDirectory deletes itself and all .pgm files on exit, even on error
    with tempfile.TemporaryDirectory(prefix="gol_frames_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        prefix = tmp_path / "frame"

        sim_cmd = [
            str(bin_path.resolve()),
            "-n", str(args.size),
            "-g", str(args.gens),
            "-p", args.pattern,
            "-s", str(args.seed),
            "-d", str(args.density),
            "--dump-prefix", str(prefix),
            "--dump-every", str(args.dump_every),
        ]

        print(f"[1/2] Running simulation ({args.pattern}, {args.size}x{args.size}, {args.gens} gens)...")
        sim_res = subprocess.run(sim_cmd, capture_output=True, text=True)
        if sim_res.returncode != 0:
            print(sim_res.stderr, file=sys.stderr)
            return sim_res.returncode

        if sim_res.stdout.strip():
            print(sim_res.stdout.strip())

        # Collect and renumber frames sequentially so --dump-every > 1 works on all OSes
        frames = sorted(
            tmp_path.glob("frame_*.pgm"),
            key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
        )
        if not frames:
            print("Error: no PGM frames were generated.", file=sys.stderr)
            return 1

        for idx, frame in enumerate(frames):
            frame.rename(tmp_path / f"seq_{idx:05d}.pgm")

        vf_filters = []
        if args.scale > 0:
            scale_even = args.scale + (args.scale % 2)
            vf_filters.append(f"scale={scale_even}:{scale_even}:flags=neighbor")
        elif args.size % 2 != 0:
            vf_filters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")

        ffmpeg_cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel", "error",
            "-framerate", str(args.fps),
            "-i", str(tmp_path / "seq_%05d.pgm"),
        ]
        if vf_filters:
            ffmpeg_cmd += ["-vf", ",".join(vf_filters)]
        ffmpeg_cmd += [
            "-c:v", "libx264",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            str(output_path),
        ]

        print(f"[2/2] Encoding {len(frames)} frames into {output_path}...")
        enc_res = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if enc_res.returncode != 0:
            print(enc_res.stderr, file=sys.stderr)
            return enc_res.returncode

    print(f"Done: {output_path} (all temporary .pgm files removed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())