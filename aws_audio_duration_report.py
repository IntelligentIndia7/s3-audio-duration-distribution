#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional

import boto3
import botocore
import matplotlib.pyplot as plt
import numpy as np
from dateutil import tz
from mutagen import File as MutagenFile


SUPPORTED_EXTS_DEFAULT = (
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".mp4",
    ".ogg",
    ".opus",
    ".aac",
    ".wma",
)


@dataclass(frozen=True)
class AudioItem:
    key: str
    size_bytes: int
    last_modified: Optional[datetime]
    duration_sec: float


def _human_time_local(dt: Optional[datetime]) -> str:
    if not dt:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(tz.tzlocal()).strftime("%Y-%m-%d %H:%M:%S %Z")


def iter_s3_keys(
    s3_client,
    *,
    bucket: str,
    prefix: str,
    exts: tuple[str, ...],
) -> Iterable[dict]:
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            if exts and not key.lower().endswith(exts):
                continue
            yield obj


def get_duration_seconds(local_path: str) -> float:
    audio = MutagenFile(local_path)
    if audio is None or not hasattr(audio, "info") or audio.info is None:
        raise ValueError("Unsupported or unreadable audio file")
    length = getattr(audio.info, "length", None)
    if length is None:
        raise ValueError("Could not determine duration from file metadata")
    length = float(length)
    if not math.isfinite(length) or length < 0:
        raise ValueError("Invalid duration value")
    return length


def compute_bins(
    durations: np.ndarray,
    *,
    bucket_count: int,
    min_edge: Optional[float] = None,
    max_edge: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    if durations.size == 0:
        return np.array([]), np.array([])

    dmin = float(np.min(durations)) if min_edge is None else float(min_edge)
    dmax = float(np.max(durations)) if max_edge is None else float(max_edge)
    if dmax < dmin:
        dmin, dmax = dmax, dmin

    if dmax == dmin:
        # Make a tiny range so histogram works.
        dmax = dmin + 1e-9

    edges = np.linspace(dmin, dmax, bucket_count + 1)
    counts, _ = np.histogram(durations, bins=edges)
    return edges, counts


def summarize(durations: np.ndarray) -> dict:
    if durations.size == 0:
        return {}
    return {
        "count": int(durations.size),
        "min_sec": float(np.min(durations)),
        "max_sec": float(np.max(durations)),
        "mean_sec": float(np.mean(durations)),
        "std_sec": float(np.std(durations, ddof=0)),
        "median_sec": float(np.median(durations)),
        "p90_sec": float(np.percentile(durations, 90)),
        "p95_sec": float(np.percentile(durations, 95)),
        "p99_sec": float(np.percentile(durations, 99)),
        "total_hours": float(np.sum(durations) / 3600.0),
    }


def _fmt_sec(s: float) -> str:
    if not math.isfinite(s):
        return str(s)
    if s < 60:
        return f"{s:.3f}s"
    return f"{s:.3f}s ({s/60:.3f}m)"


def write_csv(items: list[AudioItem], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "size_bytes", "last_modified_local", "duration_sec"])
        for it in items:
            w.writerow([it.key, it.size_bytes, _human_time_local(it.last_modified), f"{it.duration_sec:.6f}"])


def write_distribution_csv(edges: np.ndarray, counts: np.ndarray, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bucket_idx", "start_sec_inclusive", "end_sec_exclusive", "count"])
        for i in range(counts.size):
            w.writerow([i, f"{edges[i]:.6f}", f"{edges[i+1]:.6f}", int(counts[i])])


def plot_histogram(edges: np.ndarray, counts: np.ndarray, *, title: str, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    widths = np.diff(edges)
    centers = edges[:-1] + widths / 2.0

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(1, 1, 1)
    ax.bar(centers, counts, width=widths, align="center", edgecolor="black")
    ax.set_title(title)
    ax.set_xlabel("Duration (seconds)")
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        description="Scan S3 audio files, compute durations, and output a 20-bucket distribution + plot."
    )
    p.add_argument("--bucket", required=True, help="S3 bucket name")
    p.add_argument("--prefix", default="", help="S3 prefix to scan, e.g. data/audio/")
    p.add_argument(
        "--exts",
        default=",".join(SUPPORTED_EXTS_DEFAULT),
        help="Comma-separated file extensions to include (case-insensitive). Use empty string to include all.",
    )
    p.add_argument("--buckets", type=int, default=20, help="Number of duration buckets (default: 20)")
    p.add_argument("--region", default=None, help="AWS region (optional; otherwise uses default config)")
    p.add_argument("--profile", default=None, help="AWS profile name (optional)")
    p.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional cap for number of files (for quick tests).",
    )
    p.add_argument(
        "--workdir",
        default=None,
        help="Directory for temporary downloads (optional). Default: system temp.",
    )
    p.add_argument(
        "--outdir",
        default="out",
        help="Output directory (default: ./out). Writes CSVs + histogram PNG.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce per-file logging.",
    )
    args = p.parse_args(argv)

    exts = tuple(
        (e.strip().lower() if e.strip().startswith(".") else f".{e.strip().lower()}")
        for e in (args.exts.split(",") if args.exts.strip() else [])
        if e.strip()
    )
    if args.profile:
        session = boto3.Session(profile_name=args.profile, region_name=args.region)
    else:
        session = boto3.Session(region_name=args.region)
    s3 = session.client("s3")

    started = datetime.now(timezone.utc)
    items: list[AudioItem] = []
    failed: list[tuple[str, str]] = []

    tmp_root_ctx = None
    try:
        if args.workdir:
            os.makedirs(args.workdir, exist_ok=True)
            tmp_root = args.workdir
        else:
            tmp_root_ctx = tempfile.TemporaryDirectory(prefix="s3-audio-durations-")
            tmp_root = tmp_root_ctx.name

        for i, obj in enumerate(iter_s3_keys(s3, bucket=args.bucket, prefix=args.prefix, exts=exts), start=1):
            if args.max_files is not None and len(items) >= args.max_files:
                break

            key = obj["Key"]
            size = int(obj.get("Size") or 0)
            last_modified = obj.get("LastModified")

            base = os.path.basename(key)
            local_path = os.path.join(tmp_root, f"{i:08d}__{base}")

            try:
                s3.download_file(args.bucket, key, local_path)
                dur = get_duration_seconds(local_path)
                items.append(AudioItem(key=key, size_bytes=size, last_modified=last_modified, duration_sec=dur))
                if not args.quiet:
                    print(f"[{i}] {_fmt_sec(dur)}  {key}")
            except Exception as e:  # noqa: BLE001
                failed.append((key, str(e)))
                if not args.quiet:
                    print(f"[{i}] FAILED  {key}  ({e})", file=sys.stderr)
            finally:
                try:
                    if os.path.exists(local_path):
                        os.remove(local_path)
                except Exception:
                    pass

    except botocore.exceptions.ClientError as e:
        print(f"ERROR: S3 access failed: {e}", file=sys.stderr)
        return 2
    finally:
        if tmp_root_ctx is not None:
            tmp_root_ctx.cleanup()

    durations = np.array([it.duration_sec for it in items], dtype=float)
    stats = summarize(durations)

    print("\n=== Summary ===")
    if not stats:
        print("No audio files matched the filter.")
    else:
        for k in [
            "count",
            "min_sec",
            "max_sec",
            "mean_sec",
            "median_sec",
            "p90_sec",
            "p95_sec",
            "p99_sec",
            "std_sec",
            "total_hours",
        ]:
            v = stats[k]
            if k == "count":
                print(f"{k:>12}: {v}")
            elif k == "total_hours":
                print(f"{k:>12}: {v:.6f}")
            else:
                print(f"{k:>12}: {_fmt_sec(float(v))}")

    edges, counts = compute_bins(durations, bucket_count=args.buckets)
    if counts.size:
        print("\n=== Distribution (20 buckets by default) ===")
        for i in range(counts.size):
            print(f"{i:02d}: [{edges[i]:.3f}, {edges[i+1]:.3f}) sec -> {int(counts[i])}")

    if failed:
        print(f"\n=== Failed to process ({len(failed)}) ===", file=sys.stderr)
        for key, err in failed[:50]:
            print(f"- {key}: {err}", file=sys.stderr)
        if len(failed) > 50:
            print(f"... and {len(failed) - 50} more", file=sys.stderr)

    # Outputs
    ts = started.astimezone(tz.tzlocal()).strftime("%Y%m%d_%H%M%S")
    outdir = args.outdir
    per_file_csv = os.path.join(outdir, f"durations_{ts}.csv")
    dist_csv = os.path.join(outdir, f"distribution_{ts}.csv")
    plot_png = os.path.join(outdir, f"histogram_{ts}.png")

    if items:
        write_csv(items, per_file_csv)
    if counts.size:
        write_distribution_csv(edges, counts, dist_csv)
        title = f"S3 Audio Duration Histogram ({args.bucket}/{args.prefix or ''})"
        plot_histogram(edges, counts, title=title, out_path=plot_png)

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    print("\n=== Outputs ===")
    print(f"processed_ok : {len(items)}")
    print(f"processed_bad: {len(failed)}")
    print(f"elapsed_sec  : {elapsed:.2f}")
    if items:
        print(f"per_file_csv : {per_file_csv}")
    if counts.size:
        print(f"dist_csv     : {dist_csv}")
        print(f"plot_png     : {plot_png}")

    return 0 if items else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

