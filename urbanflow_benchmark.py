"""
UrbanFlow benchmark.
Put this file in the UrbanFlow REPO ROOT (next to processor.py, config.py) and run from there:

    python urbanflow_benchmark.py --video path\\to\\traffic.mp4

Optional:
    --frame-skip 1        process every Nth frame (default 1 = every frame)
    --model yolo11n.pt    YOLO weights to use (default = config.py value)

Measures (on YOUR machine, CPU/GPU whatever you have):
  - Processing FPS (median-based, first frames skipped as warm-up) and real-time factor
  - Per-stage time: YOLO detection / lane detection / tracking
  - Traffic density distribution (LOW / MEDIUM / HIGH) and vehicle-count stats
  - Violation counts by type (rule-based heuristics, NO ground truth -> counts, not accuracy)
  - Process memory (RSS)
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from processor import VideoProcessor  # noqa: E402

WARMUP_FRAMES = 5


def wrap(obj, name, bucket):
    orig = getattr(obj, name)

    def timed(*a, **k):
        t = time.perf_counter()
        r = orig(*a, **k)
        bucket.append(time.perf_counter() - t)
        return r

    setattr(obj, name, timed)


def med_ms(xs):
    xs = xs[WARMUP_FRAMES:] or xs
    return statistics.median(xs) * 1000 if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frame-skip", type=int, default=1)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.video):
        sys.exit(f"Video not found: {args.video}")

    proc = VideoProcessor(
        video_path=args.video,
        output_path="bench_output.mp4",
        model_path=args.model,
        frame_skip=args.frame_skip,
    )

    frame_t, det_t, lane_t, trk_t = [], [], [], []
    counts, density = [], []

    track_ids = set()
    wrap(proc.detector, "detect", det_t)
    wrap(proc.lane_detector, "detect_lanes", lane_t)

    orig_update = proc.tracker.update

    def timed_update(*a, **k):
        t = time.perf_counter()
        r = orig_update(*a, **k)
        trk_t.append(time.perf_counter() - t)
        try:
            track_ids.update(r.keys())
        except Exception:
            pass
        return r

    proc.tracker.update = timed_update

    orig_frame = proc._process_frame

    def timed_frame(frame):
        t = time.perf_counter()
        out = orig_frame(frame)
        frame_t.append(time.perf_counter() - t)
        counts.append(proc.current_vehicle_count)
        density.append(proc.current_density)
        return out

    proc._process_frame = timed_frame

    t0 = time.perf_counter()
    proc.process_video()
    wall = time.perf_counter() - t0

    n = len(frame_t)
    fps_median = 1000.0 / med_ms(frame_t)
    fps_overall = n / wall if wall else float("nan")
    video_fps = proc.fps / max(1, args.frame_skip)

    summary = {}
    unique_by_type = {}
    try:
        summary = proc.logger.get_summary()
        df = proc.logger.get_records_df()
        if not df.empty:
            unique_by_type = df.groupby("violation_type")["vehicle_id"].nunique().to_dict()
    except Exception:
        pass

    try:
        import psutil
        rss_gb = psutil.Process().memory_info().rss / (1024 ** 3)
    except ImportError:
        rss_gb = None

    dens = Counter(density)
    print("\n=== URBANFLOW BENCHMARK SUMMARY ===")
    print(f"Machine:               {platform.processor() or platform.machine()} | cores={os.cpu_count()} | Python {platform.python_version()}")
    print(f"Video:                 {proc.width}x{proc.height} @ {proc.fps}fps, {proc.total_frames} frames")
    print(f"Frames processed:      {n} (frame_skip={args.frame_skip})")
    print(f"Wall time:             {wall:.1f}s (includes video writing + CSV)")
    print(f"Processing FPS:        {fps_median:.1f} (median per-frame) | {fps_overall:.1f} (overall)")
    print(f"Real-time factor:      {fps_median / video_fps:.2f}x of the video's own {video_fps:.0f} fps")
    print(f"Median per frame:      total {med_ms(frame_t):.0f} ms | YOLO {med_ms(det_t):.0f} ms | "
          f"lanes {med_ms(lane_t):.0f} ms | tracking {med_ms(trk_t):.1f} ms")
    if counts:
        print(f"Vehicles per frame:    mean {statistics.mean(counts):.1f} | max {max(counts)}")
    if density:
        tot = sum(dens.values())
        print("Density distribution:  " + " | ".join(f"{k} {100*v/tot:.0f}%" for k, v in dens.most_common()))
    print(f"Unique vehicles tracked: {len(track_ids)}")
    print(f"Unique vehicles flagged by type: {unique_by_type}")
    print(f"Violation log rows (per-frame events, inflated): {summary.get('total_violations', 0)}")
    if rss_gb is not None:
        print(f"Process memory (RSS):  {rss_gb:.2f} GB")
    else:
        print("Memory: run `python -m pip install psutil` and re-run for RSS")

    with open("urbanflow_benchmark_results.json", "w") as f:
        json.dump({
            "video": os.path.basename(args.video), "resolution": [proc.width, proc.height],
            "video_fps": proc.fps, "frames_processed": n, "wall_s": wall,
            "fps_median": fps_median, "fps_overall": fps_overall,
            "ms_median": {"frame": med_ms(frame_t), "yolo": med_ms(det_t),
                          "lanes": med_ms(lane_t), "tracking": med_ms(trk_t)},
            "density": dict(dens), "violations": summary, "unique_vehicles_tracked": len(track_ids),
            "unique_vehicles_flagged_by_type": unique_by_type, "rss_gb": rss_gb,
        }, f, indent=2, default=str)
    print("Saved: urbanflow_benchmark_results.json")


if __name__ == "__main__":
    main()
