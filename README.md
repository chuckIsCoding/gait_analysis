# Gait analysis pipeline

## Setup (once)
Use Python 3.9-3.11 (mediapipe does not support newer versions well).

    pip install -r requirements.txt

## Run
Put your side-view videos in `videos/`, then:

    python run_pipeline.py videos/runner_01.mp4 --height 1.75     # one video
    python run_pipeline.py videos/ --height 1.75                   # all videos

`--height` is the runner's height in meters; it converts pixels to meters for stride length.

## Outputs (in `output/`)
- `<name>_overlay.mp4`   skeleton + knee angles + heel-strike markers
- `<name>_analysis.png`  figure for the report
- `<name>_summary.json`  cadence, stride time/length, stance/swing
- `<name>_angles.csv`    per-frame angles
- `all_videos_summary.csv`  one row per video (folder runs)

## Filming tips
Side view, camera on a tripod and not moving, full body in frame, even lighting,
runner crossing the whole frame. Stride length assumes a stationary camera.
