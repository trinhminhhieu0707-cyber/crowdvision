# CrowdVision

[![CI](https://github.com/trinhminhhieu0707-cyber/crowdvision/actions/workflows/ci.yml/badge.svg)](https://github.com/trinhminhhieu0707-cyber/crowdvision/actions/workflows/ci.yml)

CrowdVision is a fixed-camera computer vision system for **people flow (IN/OUT line crossing)** and **ROI zone capacity monitoring** at entrances and gates, built on a single-pass **YOLO11s + ByteTrack** pipeline alongside CLI tools, a Streamlit web app, and an automated QA/test suite.

> **Product Scope:** The application targets **stationary cameras with sparse-to-medium crowd density** (entrances, corridors, gates). Dense crowds are **not** supported in the Streamlit UI ([LIM-001](docs/testing/bug-reports/LIM-001-yolo-dense-crowd-underestimation.md)); see [Research & evaluation](#research--evaluation-csrnet-vs-yolo11s) for dense-crowd experiments.

```text
Video Frame ──▶ YOLO11s + ByteTrack (1x/frame) ──▶ LineCounter (IN / OUT) ──▶ [Optional] ZoneOccupancyTracker (ROI + Alerts)
```

> **Demo:** Generated from the live Streamlit app via [docs/media/make_demo.py](docs/media/make_demo.py) ([setup guide](docs/media/README.md)).
>
> ![CrowdVision UI Demo](docs/media/demo.gif)

<details>
<summary>Static UI screenshots (Giám sát — Stepper 4 bước, Kết quả H.264 + KPI, Báo cáo)</summary>

| Giám sát (Stepper ①–④) | Kết quả giám sát | Báo cáo phiên |
|---|---|---|
| ![Giám sát](docs/media/screenshot-monitor-setup.png) | ![Kết quả](docs/media/screenshot-monitor-result.png) | ![Báo cáo](docs/media/screenshot-reports.png) |

</details>

## Research & evaluation (CSRNet vs. YOLO11s)

Pretrained COCO YOLO11s severely undercounts densely packed crowds (`ShanghaiTech Part A` tiled MAE `408.49`, bias `-408.49`) because small occluded heads do not form full-body COCO person boxes. To document and benchmark that boundary, the repository preserves **CSRNet** (`src/crowd_counting/`), CLI scripts (`scripts/analyze_crowd_density.py`, `scripts/evaluate_frame_models.py`), core CSRNet tests, and `outputs/` as a **research and evaluation module** (hidden from the main Streamlit UI).

## Evaluation results (ShanghaiTech Part A test — 182 images)

Metrics below are taken directly from [outputs/csrnet/metrics.json](outputs/csrnet/metrics.json) and [outputs/frame_evaluation_tiled/frame_metrics.json](outputs/frame_evaluation_tiled/frame_metrics.json) (ground truth = head-point annotation count per image). ShanghaiTech Part A contains densely packed crowds (`<200` to `>=1000` people per frame), which is structurally unfavorable for COCO bounding-box detectors even with 320×320 tiling (`overlap=0.25`, `conf=0.25`).

| Model | Images | MAE | RMSE | Signed Bias | Mean Inference (ms/img) | Throughput (FPS) |
|---|---:|---:|---:|---:|---:|---:|
| **YOLO11s (tiled 320px)** | 182 | 408.49 | 542.54 | -408.49 | 136.82 | 7.31 |
| **CSRNet (`PartAmodel_best.pth.tar`)** | 182 | **66.94** | **107.15** | **-19.68** | 98.22 | 10.18 |

*Note: Standalone CSRNet evaluation on Tesla T4 in `outputs/csrnet/metrics.json` recorded MAE `66.94`, RMSE `107.15`, `191.38 ms/img`.*

<details>
<summary>Breakdown by crowd-density range (from outputs/frame_evaluation_tiled/frame_metrics.json)</summary>

| Crowd Density Group | Images | Mean GT | YOLO MAE | YOLO Bias | CSRNet MAE | CSRNet Bias |
|---|---:|---:|---:|---:|---:|---:|
| `<200` | 43 | 144.65 | 114.86 | -114.86 | 27.10 | +3.48 |
| `200-499` | 93 | 323.66 | 299.69 | -299.69 | 50.61 | -1.84 |
| `500-999` | 27 | 678.56 | 649.26 | -649.26 | 91.63 | -29.08 |
| `>=1000` | 19 | 1280.47 | 1263.47 | -1263.47 | 201.96 | -146.08 |

</details>

| CSRNet training curves | YOLO (tiled) vs. CSRNet visual example (`IMG_117`, GT vs. dense crowd) |
|---|---|
| ![CSRNet training curves](outputs/csrnet/training_curves.png) | ![YOLO vs CSRNet comparison on IMG_117](outputs/frame_evaluation_tiled/comparison_examples/IMG_117_comparison.jpg) |

## Testing & QA

CrowdVision includes an automated test suite and structured QA documentation under [`docs/testing/`](docs/testing/).

### How to run tests

```powershell
pip install -r requirements-dev.txt
python -m pytest -m "not slow" -q
python -m pytest -m "not slow" --cov=src --cov-report=term-missing
```

- **Test structure (`tests/` — 22 test files):** unit & differential tests for the single-pass monitoring pipeline (`src/pipeline/`), pure UI zone geometry helpers (`src/ui/zone_helpers.py`), H.264 browser transcoding (`src/video_transcode.py`), detection/tiling, tracking, line crossing, zone monitoring, CSRNet/density analysis (research module), shared `video_io`, CLI integration (`@pytest.mark.integration`), Hypothesis property-based invariants, evaluation metric verification & report integrity guards, bug regression tests, and headless Streamlit UI tests (`streamlit.testing.v1.AppTest`).
- **Verified local run (`-m "not slow"`):** **143 passed** (1 deselected `@pytest.mark.slow`, which requires the local ShanghaiTech dataset).
- **Code coverage (`src/`):** **95%** overall (1,400 statements, 68 missed) using fake/stub models and synthetic OpenCV inputs; `src/pipeline/`, `src/video_transcode.py`, `src/ui/reports.py`, and `src/ui/zone_helpers.py` reach **100%**, core non-UI modules reach **93%–100%**, and `src/ui/` reaches **88%**.
- **QA Documentation:**
  - [Test Plan](docs/testing/test-plan.md)
  - [Test Cases (Markdown)](docs/testing/test-cases.md) · [Test Cases (Excel CSV, utf-8-sig)](docs/testing/test-cases.csv)
  - [Traceability Matrix](docs/testing/traceability-matrix.md)
  - [Test Report](docs/testing/test-report.md)
  - [Bug Reports, Limitations & Enhancements](docs/testing/bug-reports/README.md)

## Known limitations

- **[LIM-001](docs/testing/bug-reports/LIM-001-yolo-dense-crowd-underestimation.md) (Model Limitation):** Pretrained COCO YOLO11s (even with 320×320 tiling) severely undercounts dense crowds (`MAE 408.49`, `bias -408.49` on ShanghaiTech Part A test). Use CSRNet for dense-crowd density estimation.
- **[LIM-002](docs/testing/bug-reports/LIM-002-fixed-line-moving-camera.md) (Design Limitation):** `LineCounter` and `zone_monitor` anchor coordinates in image pixel space, assuming a stationary camera. Moving cameras or edited clips with scene cuts invalidate physical IN/OUT footfall counts (verified on `datasets/videos/linecrosser.mp4` in [phase7b_linecrosser_review.md](outputs/reports/phase7b_linecrosser_review.md)).
- **[ENH-001](docs/testing/bug-reports/ENH-001-ui-zone-thresholds.md) (UI vs. CLI Parity):** The Streamlit ROI zone expander exposes `near_full_ratio`, whereas `scripts/monitor_zones.py` also exposes CLI flags for `alert_min_seconds` and `alert_clear_seconds`.
- **[ENH-002](docs/testing/bug-reports/ENH-002-yolo-parameter-sensitivity.md) (YOLO Parameter Usability — Mitigated):** Confidence (`0.35`), IoU (`0.45`, capped at `0.70`), Image size (`640`), and Device are grouped in the sidebar **Nâng cao** expander with Vietnamese help text.
- **[ENH-003](docs/testing/bug-reports/ENH-003-single-pass-pipeline.md) (Single-Pass Video Pipeline — Mitigated/Done):** Implemented `src/pipeline/monitor.py` (`process_monitoring_video`) so YOLO + ByteTrack runs once per frame and feeds both `LineCounter` and `ZoneOccupancyTracker` simultaneously.
- **[ENH-005](docs/testing/bug-reports/ENH-005-ui-redesign-rect-zones.md) (UI Redesign — Done):** Consolidated the Streamlit UI into 2 pages (**Giám sát**, **Báo cáo**) with a 4-step stepper and 2-click rectangle zone drawing.
- *Fixed defects tracked in QA history:* [BUG-002](docs/testing/bug-reports/BUG-002-zone-name-case-sensitivity.md), [BUG-003](docs/testing/bug-reports/BUG-003-line-counter-vertical-docs-mismatch.md), [BUG-004](docs/testing/bug-reports/BUG-004-csrnet-unclamped-negative-count.md), [BUG-005](docs/testing/bug-reports/BUG-005-low-contrast-dark-mode.md), and [BUG-006](docs/testing/bug-reports/BUG-006-video-not-playable-in-browser.md) have been resolved and covered by regression tests.

## Phase 1: YOLO people detection

Phase 1 detects people in a single image with a COCO-pretrained YOLO11s model, draws each person bounding box with its confidence score, counts detected people, and saves an annotated image.

YOLO11s is used as the initial detector because it offers a practical accuracy-speed balance for CPU development. The checkpoint is downloaded automatically by Ultralytics the first time it is used and is not committed to Git.

### Concepts

- A **bounding box** is a rectangle around one detected object: `(x1, y1, x2, y2)`.
- A **confidence score** estimates how strongly the detector supports the prediction.
- A **class ID** identifies the predicted COCO class. The COCO `person` class is ID `0`; the module verifies this from model metadata rather than relying on a hardcoded class list.
- The **confidence threshold** removes weak detections before results are returned.
- **IoU** measures overlap between boxes. YOLO uses it during non-maximum suppression to remove duplicate boxes that describe the same person.

### Windows setup

Use Python 3.11 or 3.12. In PowerShell at the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once for the current shell and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Run Phase 1

1. Put a crowd image in `datasets/images/`, for example `datasets/images/crowd.jpg`.
2. Run:

```powershell
python scripts/detect_image.py --input datasets/images/crowd.jpg
```

The result is saved to `outputs/images/people_detected.jpg`.

Optional parameters:

```powershell
python scripts/detect_image.py `
  --input datasets/images/crowd.jpg `
  --output outputs/images/crowd_annotated.jpg `
  --confidence 0.40 `
  --iou 0.45 `
  --device cpu
```

### Test

```powershell
python -m pytest
```

## Current project structure

```text
CrowdVision/
├── datasets/images/       # Local test images, ignored by Git
├── datasets/videos/       # Local test videos, ignored by Git
├── models/yolo/           # Optional local checkpoints, ignored by Git
├── outputs/images/        # Annotated images, ignored by Git
├── outputs/videos/        # Annotated videos, ignored by Git
├── scripts/detect_image.py
├── scripts/detect_video.py
├── src/detection/detector.py
├── src/detection/video_processor.py
├── tests/
├── requirements.txt
└── README.md
```

## Phase 2: video people detection

Phase 2 applies the Phase 1 detector to each video frame. The count shown in each frame means people visible in that frame only. It is not a total number of people who appeared during the video; line-crossing and total footfall are introduced later with tracking.

The output keeps the input video's frame rate for normal playback. `Processing FPS` is the current inference and drawing speed on the computer, while `Source FPS` is the original recording frame rate.

1. Put an MP4 video in `datasets/videos/`, for example `datasets/videos/entrance.mp4`.
2. In the PyCharm run configuration for `scripts/detect_video.py`, use these parameters:

```text
--input datasets/videos/entrance.mp4 --device cpu
```

3. Set the working directory to the project root and run it.

The annotated result is written to `outputs/videos/people_detected.mp4`.

To give the output a distinct filename, add:

```text
--output outputs/videos/entrance_annotated.mp4
```

## Phase 3: ByteTrack people tracking

Phase 3 gives each currently tracked person a Track ID. The ID is intended to remain stable while the person is visible across consecutive frames. It is not a permanent identity: it can change after a long occlusion, missed detection, abrupt camera movement, or when people overlap heavily.

Detection answers, "where are people in this frame?" Tracking answers, "which detection in this frame likely belongs to the same person from earlier frames?" The module passes each consecutive frame to Ultralytics with `persist=True` and explicitly selects the ByteTrack backend.

1. Reuse a video from `datasets/videos/`.
2. In the PyCharm run configuration for `scripts/track_video.py`, use:

```text
--input datasets/videos/entrance.mp4 --device cpu
```

3. Run it and open `outputs/videos/people_tracked.mp4`.

Each box displays a Track ID and confidence. The top label shows the number of currently tracked people, not the number of unique people in the complete video.


## Phase 6: independent CSRNet crowd density analysis

CSRNet is a separate analysis module. It estimates the visible crowd count and spatial density for an image or sampled video frames. It does not assign identities, track people, or count line crossings. Keep these estimates separate from YOLO + ByteTrack People Counting and IN/OUT metrics.

### Checkpoint

Place the trusted CSRNet Part A checkpoint in `models/csrnet/PartAmodel_best.pth.tar` (or pass another path using `--checkpoint`). The module accepts a raw state dictionary or a checkpoint containing a `state_dict`. Do not use untrusted checkpoint files.

### Analyze one image

```powershell
python scripts/analyze_crowd_density.py --mode image --input datasets/images/crowd.jpg --device cpu
```

Outputs are saved under `outputs/crowd_density/crowd/`: a heatmap overlay, a dense-region view, the raw colorized density map, and `density_analysis.json` with the estimated count and top grid regions. Dense-region counts are approximate sums of nonnegative density values in coarse grid cells, not individual detections.

### Analyze a video

```powershell
python scripts/analyze_crowd_density.py --mode video --input datasets/videos/people.mp4 --sample-every 15 --device cpu
```

The default analyzes every 15th frame and carries the most recent estimate on intervening frames for display. Use `--sample-every 1` to run CSRNet on every frame (slower). Outputs include an annotated MP4, `density_counts.csv` with one estimate per sampled frame, and `density_trend.png`. Video estimates are per-frame crowd estimates, not unique-person totals and not IN/OUT counts.

To select a different checkpoint or output folder:

```powershell
python scripts/analyze_crowd_density.py --mode image --input datasets/images/crowd.jpg --checkpoint models/csrnet/PartAmodel_best.pth.tar --output-dir outputs/crowd_density/demo --device cpu
```


## Phase 7A: frame-based model evaluation

Compare YOLO and CSRNet on the same ShanghaiTech images using the annotation point count as frame-level ground truth. The report includes MAE, RMSE, signed bias, average inference time, throughput, and a breakdown by crowd-count ranges. The per-image CSV and visual examples make individual errors inspectable. Count-level metrics alone do not prove object-level false positives or false negatives; use a defined point-to-box matching protocol before reporting those categories.

Install the dependencies, then run from the project root:

```powershell
python scripts/evaluate_frame_models.py `
  --dataset-root "D:/path/to/ShanghaiTech" `
  --part part_A `
  --split test `
  --yolo-weights yolo11s.pt `
  --csrnet-weights models/csrnet/PartAmodel_best.pth.tar `
  --device cpu
```

`--dataset-root` must contain `part_A_final/test_data/images` and `part_A_final/test_data/ground_truth`. On a CUDA machine, use `--device 0`. Outputs are written to `outputs/reports/frame_evaluation/`: `frame_metrics.json`, `frame_predictions.csv`, `metrics_by_density.csv`, and a few side-by-side examples with the largest combined count errors. The run uses the full chosen split unless you select a different split explicitly.


### Phase 4: horizontal and vertical counting lines

The line-crossing command supports a horizontal line with `--line-y` or a vertical line with `--line-x`. Downward is IN and upward is OUT for horizontal lines; rightward is IN and leftward is OUT for vertical lines. Use `--start-second` and `--end-second` to process a single continuous segment from a longer montage.

Example for the `linecrosser.mp4` dashcam sample:

```powershell
python scripts/count_line_crossing.py --input datasets/videos/linecrosser.mp4 --line-x 480 --start-second 0 --end-second 8 --output outputs/videos/linecrosser_flow.mp4 --device cpu
```

## Phase 8: zone-based monitoring

Zone monitoring is a separate YOLO + ByteTrack analysis. Configure one or more polygon ROIs and a capacity for each zone in `configs/zones.example.json`. Polygon coordinates are normalized from 0 to 1, so they scale to the input video's resolution. Each tracked person is assigned using the bottom-center (foot point) of the bounding box. A point on a polygon edge belongs to that polygon; when polygons overlap, the first matching zone in the JSON file wins, so one Track ID cannot count in two zones in the same frame. Counts are current occupancy per frame, never accumulated across frames.

Use the interactive ROI tool to select polygon vertices on a representative video frame and set each zone's capacity. From the project root in PyCharm Terminal, run:

```powershell
python scripts/configure_zones.py --input datasets/videos/people.mp4 --at-second 5 --output configs/zones.json
```

In the frame window, left-click polygon vertices in order. Press `U` to undo a point, `N` to finish a polygon (then enter its name and capacity in the terminal), and `S` to save all zones. Repeat `N` for each additional zone. `Q` cancels. Coordinates are saved normalized, so they scale to the video frame size.

Then run monitoring:

```powershell
python scripts/monitor_zones.py `
  --input datasets/videos/people.mp4 `
  --zones configs/zones.json `
  --output outputs/videos/zone_monitoring.mp4 `
  --device cpu
```

The default state thresholds are normal below 80% capacity, near-full from 80% through capacity, and over-capacity above capacity. Use `--near-full-ratio 0.9` to change the near-full threshold to 90%. The command saves an annotated video, per-frame/per-zone occupancy CSV, and an alert CSV that records each transition into over-capacity. `Zone Occupancy` is reported per configured ROI; zones describe only the portion of the scene visible to this camera and do not imply occupancy of unseen space. `people.mp4` is suitable for a basic demo; define real zones using a stable camera view, since moving cameras and scene cuts change where an image-coordinate polygon lies in the physical space.

## Phase 9: Streamlit application

Install dependencies and start the local interface from the project root using the `.venv` Python environment (so `streamlit-image-coordinates` and `imageio-ffmpeg` are available):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The sidebar contains 2 sections — **Giám sát** (default) and **Báo cáo** — plus a **Nâng cao** expander for Confidence (`0.35`), IoU (`0.45`, max `0.70`), Image size (`640`), and Device (`CPU`/`GPU 0`). Uploads are processed in temporary folders and removed after each run.

- **Giám sát** follows a 4-step stepper (`① Video → ② Khu vực → ③ Chạy → ④ Kết quả`) powered by `src/pipeline/monitor.py`:
  1. **① Video:** Upload a stationary-camera video (`MP4`/`MOV`/`AVI`/`MKV`).
  2. **② Khu vực:** Two-column layout (`1/3` left controls + `2/3` sticky right preview capped at `75vh`, stacking preview-on-top on narrow screens). Configure the counting line (`Ngang`/`Dọc`, position slider, `"xuống/phải = VÀO"`) and optional monitoring zones. Default drawing mode is **Hình chữ nhật (2 lần bấm)** alongside **Đa giác**, with a live preview showing the line and all zones, zone cards (`Sửa`/`Xóa`), **`Xóa tất cả vùng`**, and a fallback normalized-coordinate input when `streamlit-image-coordinates` is absent. Zones live strictly in `st.session_state` (starting empty per session/video; UI never reads or writes `configs/zones.json`).
  3. **③ Chạy:** Single **Chạy giám sát** button with live progress bar and elapsed processing time.
  4. **④ Kết quả:** KPI row (`VÀO`, `RA`, `Ròng`, `Đỉnh vùng`, `Cảnh báo`), browser-playable H.264 video (`ensure_browser_playable`, BUG-006) with a **Tải video gốc** button, per-zone occupancy chart & alerts, downloadable `<stem>_zones.csv` & `<stem>_alerts.csv`, and an optional ground-truth `VÀO`/`RA` expander.
- **Báo cáo** builds a session report from analyses run through the app (`"Video Monitoring"`, plus backwards-compatible `"Line Crossing"` / `"Image / YOLO"` entries); it does not load old reports from `outputs/`. Download the current session report as JSON or CSV before closing the app.
