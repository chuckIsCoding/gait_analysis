"""
Full gait-analysis pipeline: give it a video (or a folder of videos), get everything back.

    python run_pipeline.py videos/runner_01.mp4 --height 1.75
    python run_pipeline.py videos/ --height 1.75          # every .mp4/.mov/.avi in the folder

Per video it writes to output/:
    <name>_landmarks.json   33 MediaPipe landmarks per frame
    <name>_angles.csv       per-frame hip/knee/ankle angles
    <name>_summary.json     cadence, stride time/length, stance/swing
    <name>_analysis.png     report-ready figure
    <name>_overlay.mp4      video with skeleton, knee angles, heel-strike markers
For a folder it also writes output/all_videos_summary.csv (one row per video).
"""
import argparse
import csv
import os
import sys

from step1_pose_extraction import extract_pose_from_video
from step2_gait_analysis import analyze

VIDEO_EXT = (".mp4", ".mov", ".avi", ".m4v")


def find_videos(path):
    if os.path.isdir(path):
        return sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(VIDEO_EXT))
    return [path]


def main():
    ap = argparse.ArgumentParser(description="Video in, gait analysis out.")
    ap.add_argument("input", help="a video file or a folder of videos")
    ap.add_argument("--height", type=float, default=1.75, help="subject height in meters (sets pixel-to-meter scale)")
    ap.add_argument("--out", default="output", help="output folder")
    args = ap.parse_args()

    videos = find_videos(args.input)
    if not videos:
        sys.exit(f"No videos found in {args.input}")

    rows = []
    for v in videos:
        name = os.path.splitext(os.path.basename(v))[0]
        print(f"\n=== {name} ===")
        frames = extract_pose_from_video(v, output_dir=args.out, visualize=False)
        if not frames:
            print("  skipped (could not read video)")
            continue
        try:
            res = analyze(os.path.join(args.out, f"{name}_landmarks.json"), v, args.height, args.out)
        except ValueError as e:
            print(f"  skipped: {e}")
            continue
        rows.append({
            "video": name, "duration_s": res["duration_s"], "steps": res["steps_detected"],
            "cadence_spm": res["cadence_steps_per_min"],
            "L_stride_time_s": res["l"]["stride_time_s"], "R_stride_time_s": res["r"]["stride_time_s"],
            "L_stride_length_m": res["l"]["stride_length_m"], "R_stride_length_m": res["r"]["stride_length_m"],
            "L_stance_pct": res["l"]["stance_pct_of_cycle"], "R_stance_pct": res["r"]["stance_pct_of_cycle"],
        })

    if len(rows) > 1:
        path = os.path.join(args.out, "all_videos_summary.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader(); w.writerows(rows)
        print(f"\nCombined summary: {path}")
    print(f"\nDone. Results are in '{args.out}/'")


if __name__ == "__main__":
    main()
