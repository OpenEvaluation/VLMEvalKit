#!/usr/bin/env python3
"""
Compress video with ffmpeg to stay under a target file size while maximizing
quality (two-pass libx264, same preset for both passes).

If the source is already smaller than the limit, create a symlink.

Safety: encodes to a temp file, validates with ffprobe, then renames.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile


def parse_size(s: str) -> int:
    s = s.strip().upper().replace(" ", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)(?:I?B)?", s)
    if not m:
        raise argparse.ArgumentTypeError(
            f"Invalid size: {s!r}. Use e.g. 500M, 1.5G, 900K"
        )
    val = float(m.group(1))
    unit = m.group(2) or ""
    mult = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
    return int(val * mult[unit]) or (_ for _ in ()).throw(
        argparse.ArgumentTypeError("Size must be positive")
    )


def which_or_die(name: str) -> str:
    p = shutil.which(name)
    if not p:
        sys.exit(f"error: `{name}` not found in PATH")
    return p


def probe_info(ffprobe: str, path: str) -> dict:
    """Return duration (float) and has_audio (bool) in one ffprobe call."""
    r = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-show_entries", "stream=codec_type",
            "-of", "json",
            path,
        ],
        capture_output=True, text=True, check=False,
    )
    if r.returncode != 0:
        sys.exit(f"ffprobe failed on {path}: {r.stderr}")

    import json
    data = json.loads(r.stdout)
    duration = float(data.get("format", {}).get("duration", 0))
    streams = data.get("streams", [])
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return {"duration": duration, "has_audio": has_audio}


def validate_output(ffprobe: str, path: str) -> str | None:
    """Return None if valid, or an error string."""
    r = subprocess.run(
        [ffprobe, "-v", "error", "-i", path,
         "-show_entries", "format=duration", "-of", "csv=p=0"],
        capture_output=True, text=True, timeout=120,
    )
    errors = (r.stderr or "").strip()
    if r.returncode != 0 or errors:
        return errors or "ffprobe returned non-zero"
    dur = (r.stdout or "").strip()
    if not dur:
        return "could not read duration from output"
    return None


def symlink_or_copy(src: str, tgt: str, force: bool) -> None:
    src_abs = os.path.abspath(src)
    tgt_abs = os.path.abspath(tgt)
    tgt_dir = os.path.dirname(tgt_abs)
    if tgt_dir:
        os.makedirs(tgt_dir, exist_ok=True)
    if os.path.lexists(tgt_abs):
        if not force:
            sys.exit(f"error: target exists: {tgt_abs}")
        if os.path.islink(tgt_abs) or os.path.isfile(tgt_abs):
            os.unlink(tgt_abs)
        else:
            sys.exit(f"error: target is not a file/symlink: {tgt_abs}")
    os.symlink(src_abs, tgt_abs)
    print(f"source already under limit; symlink: {tgt_abs} -> {src_abs}")


def run_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr or p.stdout or "ffmpeg failed")
    return p


def _cleanup_passlog(passlog: str) -> None:
    for p in glob.glob(glob.escape(passlog) + "*"):
        try:
            os.unlink(p)
        except OSError:
            pass


def _safe_unlink(path: str | None) -> None:
    if path and os.path.isfile(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def _prepare_target(tgt_abs: str, force: bool) -> str:
    """Ensure target is writable; return tgt_dir."""
    if os.path.lexists(tgt_abs):
        if not force:
            sys.exit(f"error: target exists: {tgt_abs}")
        if os.path.islink(tgt_abs) or os.path.isfile(tgt_abs):
            os.unlink(tgt_abs)
        else:
            sys.exit(f"error: target is not a file/symlink: {tgt_abs}")
    tgt_dir = os.path.dirname(tgt_abs) or "."
    os.makedirs(tgt_dir, exist_ok=True)
    return tgt_dir


def _commit(tmp_out: str, tgt_abs: str, ffprobe: str,
            target_bytes: int) -> None:
    """Validate tmp_out with ffprobe, then rename to tgt_abs."""
    err = validate_output(ffprobe, tmp_out)
    if err:
        raise RuntimeError(f"output validation failed: {err}")
    out_size = os.path.getsize(tmp_out)
    if out_size > target_bytes:
        print(
            f"warning: output ({out_size / (1024**2):.1f} MiB) "
            f"exceeds target ({target_bytes / (1024**2):.1f} MiB)"
        )
    os.rename(tmp_out, tgt_abs)
    print(f"done: {tgt_abs} ({out_size / (1024**2):.1f} MiB)")


def _two_pass(
    ffmpeg: str, src_abs: str, tmp_out: str, passlog: str,
    preset: str, video_k: int, has_audio: bool, audio_kbps: int,
) -> None:
    """Standard two-pass with -vsync cfr to handle VFR sources."""
    pass1 = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-threads", "0",
        "-i", src_abs,
        "-vsync", "cfr",
        "-c:v", "libx264", "-preset", preset,
        "-b:v", f"{video_k}k",
        "-pass", "1", "-passlogfile", passlog,
        "-an", "-f", "null",
        "/dev/null" if os.name != "nt" else "NUL",
    ]
    pass2 = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-threads", "0",
        "-i", src_abs,
        "-vsync", "cfr",
        "-c:v", "libx264", "-preset", preset,
        "-b:v", f"{video_k}k",
        "-pass", "2", "-passlogfile", passlog,
    ]
    if has_audio:
        pass2.extend(["-c:a", "aac", "-b:a", f"{audio_kbps}k"])
    else:
        pass2.append("-an")
    pass2.extend(["-movflags", "+faststart", tmp_out])

    run_ffmpeg(pass1)
    run_ffmpeg(pass2)


def _single_pass_crf(
    ffmpeg: str, src_abs: str, tmp_out: str,
    preset: str, video_k: int, has_audio: bool, audio_kbps: int,
) -> None:
    """Fallback: single-pass CRF with maxrate cap (no frame-count issues)."""
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-threads", "0",
        "-i", src_abs,
        "-c:v", "libx264", "-preset", preset,
        "-crf", "23",
        "-maxrate", f"{video_k}k",
        "-bufsize", f"{video_k * 2}k",
    ]
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", f"{audio_kbps}k"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", tmp_out])

    run_ffmpeg(cmd)


def compress(
    ffmpeg: str,
    ffprobe: str,
    src: str,
    tgt: str,
    target_bytes: int,
    audio_kbps: int,
    preset: str,
    overhead_ratio: float,
    force: bool,
) -> None:
    info = probe_info(ffprobe, src)
    duration = info["duration"]
    has_audio = info["has_audio"]
    if duration <= 0:
        sys.exit("error: invalid duration")

    total_bits = target_bytes * 8 * (1.0 - overhead_ratio)
    audio_bps = (audio_kbps * 1000) if has_audio else 0
    video_bps = max(total_bits / duration - audio_bps, 50_000)
    video_k = int(video_bps / 1000)

    src_abs = os.path.abspath(src)
    tgt_abs = os.path.abspath(tgt)
    tgt_dir = _prepare_target(tgt_abs, force)

    fd, tmp_out = tempfile.mkstemp(suffix=".mp4", dir=tgt_dir)
    os.close(fd)
    fd2, passlog = tempfile.mkstemp(prefix="ffmpeg2pass_", dir=tgt_dir)
    os.close(fd2)

    print(
        f"encoding: duration={duration:.1f}s, video ~{video_k}k, "
        f"audio={'aac ' + str(audio_kbps) + 'k' if has_audio else 'none'}, "
        f"preset={preset}"
    )

    try:
        _two_pass(ffmpeg, src_abs, tmp_out, passlog,
                  preset, video_k, has_audio, audio_kbps)
    except RuntimeError as e:
        err_msg = str(e)
        if "2nd pass has more frames" in err_msg:
            _safe_unlink(tmp_out)
            _cleanup_passlog(passlog)
            fd3, tmp_out = tempfile.mkstemp(suffix=".mp4", dir=tgt_dir)
            os.close(fd3)
            print("two-pass failed (VFR source); retrying with single-pass CRF …")
            _single_pass_crf(ffmpeg, src_abs, tmp_out,
                             preset, video_k, has_audio, audio_kbps)
        else:
            _safe_unlink(tmp_out)
            raise
    finally:
        _cleanup_passlog(passlog)

    try:
        _commit(tmp_out, tgt_abs, ffprobe, target_bytes)
        tmp_out = None
    finally:
        _safe_unlink(tmp_out)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Compress video under a max size (ffmpeg two-pass H.264); "
            "symlink if already small enough."
        )
    )
    ap.add_argument("--size", type=parse_size, required=True,
                    help="Max output size, e.g. 500M")
    ap.add_argument("--src", required=True, help="Input video")
    ap.add_argument("--tgt", required=True, help="Output video or symlink path")
    ap.add_argument("--preset", default="medium",
                    help="libx264 preset (default: medium)")
    ap.add_argument("--audio-kbps", type=int, default=128,
                    help="AAC bitrate when audio exists (default 128)")
    ap.add_argument("--overhead", type=float, default=0.03,
                    help="Container overhead fraction (default 0.03)")
    ap.add_argument("-f", "--force", action="store_true",
                    help="Overwrite existing target")
    args = ap.parse_args()

    src = args.src
    if not os.path.isfile(src):
        sys.exit(f"error: source not found: {src}")

    src_abs = os.path.abspath(src)
    tgt_abs = os.path.abspath(args.tgt)
    if os.path.normpath(src_abs) == os.path.normpath(tgt_abs) or (
        os.path.exists(tgt_abs)
        and os.path.exists(src_abs)
        and os.path.samefile(src_abs, tgt_abs)
    ):
        sys.exit("error: --src and --tgt must differ")

    if os.path.getsize(src) <= args.size:
        symlink_or_copy(src, args.tgt, args.force)
        return

    ffmpeg = which_or_die("ffmpeg")
    ffprobe = which_or_die("ffprobe")

    compress(
        ffmpeg, ffprobe, src, args.tgt, args.size,
        args.audio_kbps, args.preset, args.overhead, args.force,
    )


if __name__ == "__main__":
    main()
