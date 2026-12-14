"""
Step 2: Gait analysis from MediaPipe landmarks.

Input : output/<video>_landmarks.json   (from step1_pose_extraction.py)
Output: output/<video>_angles.csv       per-frame joint angles
        output/<video>_summary.json     cadence, stride time/length, stance/swing
        output/<video>_analysis.png     report-ready figure
        output/<video>_overlay.mp4      video with skeleton + live angles (if the video is found)

Usage:
    python step2_gait_analysis.py output/runner_01_landmarks.json --video videos/runner_01.mp4 --height 1.75
"""

import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, savgol_filter

# MediaPipe Pose landmark indices
LM = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26,
    "l_ankle": 27, "r_ankle": 28,
    "l_heel": 29, "r_heel": 30,
    "l_foot": 31, "r_foot": 32,
}
SKELETON = [("l_shoulder", "r_shoulder"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
            ("l_hip", "r_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_foot"),
            ("l_ankle", "l_heel"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
            ("r_ankle", "r_foot"), ("r_ankle", "r_heel")]
MIN_VISIBILITY = 0.5


# ---------------------------------------------------------------- loading
def load_landmarks(path):
    """Return fps, width, height and dict name -> (T, 2) pixel coordinates (NaN where unreliable)."""
    with open(path) as f:
        data = json.load(f)
    fps, w, h = data["fps"], data["width"], data["height"]
    T = len(data["frames"])
    xy = np.full((T, 33, 2), np.nan)
    for i, fr in enumerate(data["frames"]):
        if fr["landmarks"] is None:
            continue
        for j, lm in enumerate(fr["landmarks"]):
            if lm["visibility"] >= MIN_VISIBILITY:
                xy[i, j] = (lm["x"] * w, lm["y"] * h)   # normalized -> pixels (x and y scale differ)
    pts = {name: xy[:, idx] for name, idx in LM.items()}
    return fps, w, h, pts


def clean_and_smooth(pts, fps):
    """Fill gaps by linear interpolation, then Savitzky-Golay smooth every coordinate."""
    win = int(round(fps * 0.25)) | 1          # ~0.25 s window, forced odd
    win = max(win, 5)
    out = {}
    for name, arr in pts.items():
        arr = arr.copy()
        for c in range(2):
            col = arr[:, c]
            good = ~np.isnan(col)
            if good.sum() < win + 2:
                raise ValueError(f"Too few reliable frames for landmark '{name}'")
            col[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), col[good])
            arr[:, c] = savgol_filter(col, win, polyorder=3)
        out[name] = arr
    return out


# ---------------------------------------------------------------- angles
def angle_at(a, b, c):
    """Interior angle (degrees) at b for points a-b-c, per frame."""
    u, v = a - b, c - b
    cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def joint_angles(p):
    angles = {}
    for s in ("l", "r"):
        angles[f"{s}_knee"] = angle_at(p[f"{s}_hip"], p[f"{s}_knee"], p[f"{s}_ankle"])
        angles[f"{s}_hip"] = angle_at(p[f"{s}_shoulder"], p[f"{s}_hip"], p[f"{s}_knee"])
        angles[f"{s}_ankle"] = angle_at(p[f"{s}_knee"], p[f"{s}_ankle"], p[f"{s}_foot"])
    return angles


# ---------------------------------------------------------------- gait events
def travel_direction(p):
    """+1 if the person moves left->right in the image, -1 otherwise."""
    hip_x = (p["l_hip"][:, 0] + p["r_hip"][:, 0]) / 2
    return 1.0 if hip_x[-1] >= hip_x[0] else -1.0


def detect_events(p, fps, direction):
    """
    Heel strike  = foot furthest AHEAD of the hips (peak of relative ankle position).
    Toe-off      = foot furthest BEHIND the hips (trough).
    Works for a stationary side-view camera; relative position removes the body's own travel.
    """
    hip_x = (p["l_hip"][:, 0] + p["r_hip"][:, 0]) / 2
    min_gap = int(0.3 * fps)                  # steps of one foot are never < 0.3 s apart
    events = {}
    for s in ("l", "r"):
        rel = (p[f"{s}_ankle"][:, 0] - hip_x) * direction
        prom = 0.25 * (np.nanmax(rel) - np.nanmin(rel))
        hs, _ = find_peaks(rel, distance=min_gap, prominence=prom)
        to, _ = find_peaks(-rel, distance=min_gap, prominence=prom)
        events[s] = {"heel_strike": hs, "toe_off": to, "rel": rel}
    return events


# ---------------------------------------------------------------- parameters
def pixels_per_meter(p, height_m):
    """Scale from known body height: nose-to-ankle length is ~87% of standing height (approximation)."""
    ankle_y = (p["l_ankle"][:, 1] + p["r_ankle"][:, 1]) / 2
    px_height = np.median(ankle_y - p["nose"][:, 1]) / 0.87
    return px_height / height_m


def gait_parameters(p, events, fps, height_m):
    ppm = pixels_per_meter(p, height_m)
    hip_x = (p["l_hip"][:, 0] + p["r_hip"][:, 0]) / 2
    duration = len(hip_x) / fps

    all_hs = np.concatenate([events["l"]["heel_strike"], events["r"]["heel_strike"]])
    steps = len(all_hs)
    result = {
        "duration_s": round(duration, 2),
        "steps_detected": int(steps),
        "cadence_steps_per_min": round(steps / duration * 60, 1) if duration > 0 else None,
        "pixels_per_meter": round(ppm, 1),
    }

    for s in ("l", "r"):
        hs, to = events[s]["heel_strike"], events[s]["toe_off"]
        stride_t, stride_len, stance = [], [], []
        for a, b in zip(hs[:-1], hs[1:]):
            stride_t.append((b - a) / fps)
            stride_len.append(abs(hip_x[b] - hip_x[a]) / ppm)   # valid for a static camera
            nxt = to[(to > a) & (to < b)]
            if len(nxt):
                stance.append((nxt[0] - a) / fps)
        st = np.mean(stride_t) if stride_t else None
        sw = np.mean(stance) if stance else None
        result[s] = {
            "strides": len(stride_t),
            "stride_time_s": round(float(st), 3) if st else None,
            "stride_length_m": round(float(np.mean(stride_len)), 2) if stride_len else None,
            "stance_time_s": round(float(sw), 3) if sw else None,
            "swing_time_s": round(float(st - sw), 3) if (st and sw) else None,
            "stance_pct_of_cycle": round(float(sw / st * 100), 1) if (st and sw) else None,
        }
    return result


# ---------------------------------------------------------------- plots
def normalized_cycles(signal, hs, n=101):
    """Resample each heel-strike-to-heel-strike segment to 0..100% of the gait cycle."""
    cycles = []
    for a, b in zip(hs[:-1], hs[1:]):
        seg = signal[a:b + 1]
        cycles.append(np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg))
    return np.array(cycles)


def make_figure(angles, events, fps, path, title):
    t = np.arange(len(angles["l_knee"])) / fps
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))

    # (1) angles over time
    for k, c in (("l_knee", "#1f6feb"), ("r_knee", "#ff9500")):
        ax[0, 0].plot(t, angles[k], color=c, label=k.replace("_", " ").title())
    ax[0, 0].set_title("Knee angle over time"); ax[0, 0].set_xlabel("Time (s)"); ax[0, 0].set_ylabel("Degrees")
    ax[0, 0].legend(frameon=False)

    # (2) knee angle across the gait cycle (mean +/- sd over strides)
    for s, c in (("l", "#1f6feb"), ("r", "#ff9500")):
        cyc = normalized_cycles(angles[f"{s}_knee"], events[s]["heel_strike"])
        if len(cyc):
            m, sd, x = cyc.mean(0), cyc.std(0), np.linspace(0, 100, 101)
            ax[0, 1].plot(x, m, color=c, label=f"{s.upper()} knee (n={len(cyc)})")
            ax[0, 1].fill_between(x, m - sd, m + sd, color=c, alpha=0.2)
    ax[0, 1].set_title("Knee angle across the gait cycle"); ax[0, 1].set_xlabel("Gait cycle (%)")
    ax[0, 1].legend(frameon=False)

    # (3) hip angle across the gait cycle
    for s, c in (("l", "#1f6feb"), ("r", "#ff9500")):
        cyc = normalized_cycles(angles[f"{s}_hip"], events[s]["heel_strike"])
        if len(cyc):
            m, sd, x = cyc.mean(0), cyc.std(0), np.linspace(0, 100, 101)
            ax[1, 0].plot(x, m, color=c, label=f"{s.upper()} hip")
            ax[1, 0].fill_between(x, m - sd, m + sd, color=c, alpha=0.2)
    ax[1, 0].set_title("Hip angle across the gait cycle"); ax[1, 0].set_xlabel("Gait cycle (%)")
    ax[1, 0].legend(frameon=False)

    # (4) event detection
    for s, c in (("l", "#1f6feb"), ("r", "#ff9500")):
        ev = events[s]
        ax[1, 1].plot(t, ev["rel"], color=c, alpha=0.8, label=f"{s.upper()} ankle vs hips")
        ax[1, 1].scatter(t[ev["heel_strike"]], ev["rel"][ev["heel_strike"]], color="red", s=25, zorder=3)
        ax[1, 1].scatter(t[ev["toe_off"]], ev["rel"][ev["toe_off"]], color="black", marker="v", s=25, zorder=3)
    ax[1, 1].set_title("Gait events (red = heel strike, black = toe-off)")
    ax[1, 1].set_xlabel("Time (s)"); ax[1, 1].set_ylabel("Pixels ahead of hips")
    ax[1, 1].legend(frameon=False)

    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- overlay video
def write_overlay_video(video_path, p, angles, events, fps, out_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open {video_path}; skipping overlay video")
        return
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    hs_frames = {s: set(events[s]["heel_strike"].tolist()) for s in ("l", "r")}
    flash = {"l": 0, "r": 0}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= len(angles["l_knee"]):
            break
        for a, b in SKELETON:
            cv2.line(frame, tuple(p[a][i].astype(int)), tuple(p[b][i].astype(int)), (83, 211, 57), 3)
        for name in LM:
            cv2.circle(frame, tuple(p[name][i].astype(int)), 5, (48, 59, 255), -1)
        for s in ("l", "r"):
            kx, ky = p[f"{s}_knee"][i].astype(int)
            cv2.putText(frame, f"{angles[f'{s}_knee'][i]:.0f}", (kx + 8, ky),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
            if i in hs_frames[s]:
                flash[s] = 6
            if flash[s] > 0:                       # brief marker at each heel strike
                ax_, ay_ = p[f"{s}_ankle"][i].astype(int)
                cv2.circle(frame, (ax_, ay_), 18, (0, 0, 255), 3)
                flash[s] -= 1
        cv2.putText(frame, f"Frame {i}  t={i / fps:.2f}s", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (83, 211, 57), 2)
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()


# ---------------------------------------------------------------- main
def analyze(landmarks_path, video_path=None, height_m=1.75, out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(landmarks_path).replace("_landmarks.json", "")

    fps, w, h, raw = load_landmarks(landmarks_path)
    p = clean_and_smooth(raw, fps)
    angles = joint_angles(p)
    direction = travel_direction(p)
    events = detect_events(p, fps, direction)
    params = gait_parameters(p, events, fps, height_m)
    params["video"] = name
    params["assumed_height_m"] = height_m

    # per-frame angles
    csv_path = os.path.join(out_dir, f"{name}_angles.csv")
    cols = list(angles.keys())
    header = "frame,time_s," + ",".join(cols)
    rows = np.column_stack([np.arange(len(angles[cols[0]])), np.arange(len(angles[cols[0]])) / fps]
                           + [angles[c] for c in cols])
    np.savetxt(csv_path, rows, delimiter=",", header=header, comments="", fmt="%.3f")

    with open(os.path.join(out_dir, f"{name}_summary.json"), "w") as f:
        json.dump(params, f, indent=2)

    make_figure(angles, events, fps, os.path.join(out_dir, f"{name}_analysis.png"), f"Gait analysis: {name}")
    if video_path:
        write_overlay_video(video_path, p, angles, events, fps, os.path.join(out_dir, f"{name}_overlay.mp4"))

    print(json.dumps(params, indent=2))
    return params


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("landmarks", help="path to *_landmarks.json from step 1")
    ap.add_argument("--video", help="original video, for the overlay output")
    ap.add_argument("--height", type=float, default=1.75, help="subject height in meters (sets pixel scale)")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()
    analyze(args.landmarks, args.video, args.height, args.out)
