# Experiment Log

Every detection / tracking experiment is recorded here as a new entry,
newest at the bottom. Numbers are measured on this project's data only.

---

## 2026-10-10 — 118575_yolo11m_botsort

**Goal:** first full-frame tracking baseline on the SoccerTrack v2 MOT clip,
in the same pixel coordinate space as the ground truth (no resizing of the
video, no cropping).

### Data

- Dataset: SoccerTrack v2, match 118575, panoramic full-pitch camera
- Clip: first 2 minutes of the MOT clip
  - video: `data/SoccerTrackv2/mot/118575.mp4`
  - ground truth: `data/SoccerTrackv2/mot/118575_gt.txt`
- Video properties: 4096 x 1080, 25 fps, 3000 frames, 120.0 s
- GT format (MOT, comma separated, 10 columns):
  `frame, id, x_left, y_top, width, height, -1, -1, -1, -1`
  (pixel units in the original 4096 x 1080 frame; columns 7-10 are always -1)
- GT frame numbers are **0-based** (0 ... 2999), covering all 3000 video frames

### Command

```
yolo track model=yolo11m.pt source=data/SoccerTrackv2/mot/118575.mp4
  tracker=botsort.yaml classes=0 imgsz=2560 half=True device=0
  save=True save_txt=True save_conf=True
  project=outputs/tracking name=118575_yolo11m_botsort exist_ok=True
```

Settings: COCO-pretrained YOLO11m, class 0 (person) only, input size 2560
(letterboxed to 704 x 2560 by Ultralytics), FP16, default BoT-SORT
configuration (`botsort.yaml` shipped with Ultralytics), default detection
confidence threshold (lowest saved confidence: 0.10).

Note: with Ultralytics 8.4 a relative `project=` path is placed under
`runs/detect/`. The run was written to
`runs/detect/outputs/tracking/118575_yolo11m_botsort` and moved afterwards
to `outputs/tracking/118575_yolo11m_botsort`. Future runs should pass an
absolute `project=` path.

### Environment

- GPU: NVIDIA GeForce RTX 4080 Laptop GPU (CUDA available)
- PyTorch 2.6.0+cu124, Ultralytics 8.4.171, Python 3.12

### Runtime

- Wall-clock time: 598 s for 3000 frames → **5.0 fps** end to end
  (includes model loading, tracking and writing the annotated video)
- Ultralytics per-frame timing: 14.5 ms preprocess, 63.6 ms inference,
  2.9 ms postprocess (~81 ms → ~12 fps for the model alone)

### Outputs (not versioned)

- Annotated video: `outputs/tracking/118575_yolo11m_botsort/118575.avi`
  (4096 x 1080, 25 fps, 3000 frames)
- Labels: `outputs/tracking/118575_yolo11m_botsort/labels/`, 3000 files
  (`118575_<frame>.txt`, no empty files)
- Label row format (space separated, 7 columns):
  `class x_center y_center width height confidence track_id`
  — box coordinates **normalised** to [0, 1] by image width / height
- Label frame numbers are **1-based** (1 ... 3000):
  label file `118575_N.txt` corresponds to GT frame `N - 1`

These outputs, the evaluation folder below and `tracks.csv` were deleted on
2026-10-16, when the ROI run replaced this run; the numbers in this entry
are kept as the before-ROI baseline (`tracks.csv` remains in git history).

Versioned evidence in `docs/`:

- `tracking_118575_frame.jpg` — annotated frame at t = 60 s from the output video
- `tracking_118575_log.txt` — full terminal output of the run

### Summary numbers

| Measure | Tracker output | Ground truth |
|---|---|---|
| Rows (boxes) | 74,437 | 66,000 |
| Unique IDs | 575 | 22 |
| Boxes per frame (mean) | 24.81 | 22.00 |

Observations:

- The tracker finds ~2.8 more boxes per frame than the GT, which labels only
  the 22 players (likely extra: referees, substitutes, staff, spectators).
- 575 track IDs for 22 players means heavy ID fragmentation (largest raw
  ID: 4774). No matching against the GT has been done yet; these are raw
  counts, not MOT metrics.

### Performance evaluation (with GT)

Run on 2026-10-11 with `src/evaluate_tracking.py` v1 (reads the label files
into pixel boxes, shifts frame numbers to the GT's 0-based numbering, own
implementation of CLEAR MOT and ID metrics; only the Hungarian algorithm
from scipy).
Outputs: `outputs/evaluation/118575_yolo11m_botsort/`
(`performance_metrics.json`, `performance_report.md`, `per_frame.csv`,
`alignment_check.jpg`).

- Matching: per frame, Hungarian assignment on cost 1 - IoU; a pair counts
  only if IoU >= 0.5.
- GT filter (MOT rule): rows with conf == 0 or a non-person class are
  excluded. In this GT, conf, class and visibility are all -1 (not
  annotated), so all 66,000 rows are evaluated.
- Self-test (GT evaluated against itself): Precision = Recall = MOTA =
  IDF1 = 1, IDSW = FP = FN = 0 — passed.
- `alignment_check.jpg` (frames 0, 1499, 2999): GT and predicted boxes lie
  on top of each other; no coordinate or frame offset.

| Measure | Value |
|---|---|
| GT boxes / predicted boxes | 66,000 / 74,437 |
| GT IDs / predicted IDs | 22 / 575 |
| TP / FP / FN | 57,263 / 17,174 / 8,737 |
| ID switches | 770 |
| Precision / Recall | 0.769 / 0.868 |
| MOTA | 0.596 |
| MOTP (mean IoU of matches) | 0.810 |
| IDF1 (IDTP = 24,339) | 0.347 |
| Mostly tracked / partially tracked / mostly lost | 18 / 4 / 0 |

Notes:

- Error budget of MOTA: FP 17,174 (64 %), FN 8,737 (33 %), IDSW 770 (3 %).
- FP split: 15,221 unmatched predictions have IoU <= 0.1 with every GT box
  (people not in the GT: referees, staff, people behind the goal); only
  1,953 overlap a GT box (box too loose / too tight, or a duplicate).
- 4,324 of the 8,737 FN have a prediction nearby (IoU > 0.1) that missed the
  0.5 threshold — mostly small, distant players where a few pixels of box
  error change the IoU a lot.
- IDF1 is far below MOTA: detection is reasonable, but identities fragment
  (575 IDs for 22 players), so one player rarely keeps one ID for long.

---

## 2026-10-16 — 118575_yolo11m_botsort_roi

**Goal:** remove people outside the pitch (substitutes, staff, spectators)
from tracking by restricting the model to a region of interest (ROI).
Same video, model and tracker as `118575_yolo11m_botsort`, so the only
change is the ROI.

### Method

`src/track.py` v2 reads the video frame by frame with OpenCV:

1. Pixels outside the ROI polygon are painted black (`cv2.fillPoly` mask).
   The video is **not cropped**, the frame stays 4096 x 1080, so every
   coordinate remains in the original pixel space of the ground truth.
2. `model.track(masked_frame, persist=True, ...)` runs detection and
   BoT-SORT on the masked frame.
3. A tracked box is dropped if its foot point (bottom centre,
   `x + w/2, y + h`) lies outside the polygon (`cv2.pointPolygonTest`).
   The mask alone can leave half-visible people on the polygon edge.
   The filter acts on the tracker output, so dropped boxes may still have
   used a track ID inside BoT-SORT.

### Settings

| Setting | Value |
|---|---|
| Video | `data/SoccerTrackv2/mot/118575.mp4` (4096 x 1080, 25 fps, 3000 frames) |
| ROI | `data/roi/118575_roi.json` (21 corners, original pixels) |
| Model | `yolo11m.pt` (COCO-pretrained), class 0 (person) |
| Tracker | `botsort.yaml` (Ultralytics default) |
| Input size | `imgsz=2560` |
| Precision | FP16 (`half=True`) |
| Confidence threshold | Ultralytics default |
| Environment | RTX 4080 Laptop GPU, PyTorch 2.6.0+cu124, Ultralytics 8.4.171 |

Ultralytics 8.4.171 prints `'half' is deprecated ... Use 'quantize'`;
the setting still takes effect in this version.

### Outputs

In `outputs/tracking/118575_yolo11m_botsort_roi/`:

- `labels/118575_<N>.txt`: 3000 files, N = 1 ... 3000, same format as the
  run without ROI (`class xc yc w h conf id`, normalised). The first rows
  of frame 1 match the earlier run to 6 digits; `evaluate_tracking.py`
  reads the folder unchanged.
- `tracks.csv`: `frame` (0-based), `track_id`, `x, y, w, h` (pixels,
  top-left), `conf` (versioned).
- `118575.mp4`: boxes drawn on the original (unmasked) frame, ROI outline
  semi-transparent (575 MB, not versioned; deleted on 2026-10-16 in favour
  of `118575_tracks.mp4`).
- `118575_tracks.mp4`: tracking video regenerated from this run's `tracks.csv` by `src/draw_boxes_video.py` (yellow ROI outline).
- `sample_frame.jpg`: frame 1500 of the output video.

The output of the run without ROI is kept for comparison.

### Summary numbers

| Measure | Without ROI | With ROI | Change | GT |
|---|---|---|---|---|
| Boxes | 74,437 | 62,565 | -11,872 (-15.9 %) | 66,000 |
| Unique IDs | 575 | 448 | -127 (-22.1 %) | 22 |
| Boxes per frame (mean) | 24.81 | 20.86 | -3.95 | 22.00 |
| Removed by foot-point filter | - | 2,895 | | |
| Runtime | 598 s (5.0 fps) | 601.5 s (5.0 fps) | | |

Observations:

- Boxes per frame dropped below the 22 GT players. The ROI removes people
  outside the pitch, but some players may also be missed (occlusion,
  distant players). Only an evaluation against the GT can separate these
  two effects; it has not been run yet.
- In frame 1500, the person standing outside the touchline at the right
  corner (not in the GT, ID 2022 in the run without ROI) is no longer
  tracked.
- The ROI edge runs very close to the near touchline. The white outline
  lies on the white line there and is hard to see in the video.

---

## 2026-10-29 — Foot point

**Goal:** give every box one ground point. This is the point that later goes
to the pitch (homography), so heatmaps, distance and speed are all built on
it.

### Definition

`foot_point(x, y, w, h) = (x + w/2, y + h)`, the bottom centre of the box
(x, y = top-left corner, original 4096 x 1080 pixels).

- **Why the bottom centre:** it is the box point closest to where the
  player touches the ground. The box centre lies about half a body height
  above the ground; projected onto the pitch with perspective, it lands
  behind the player, further from the camera.
- **Limits:** a player who falls, slides or jumps does not touch the ground
  at this point, so the position is off for those frames. A box that is
  cut by occlusion or by the frame edge also moves the point.

### Where it is defined

Only in `src/track.py` (`foot_point()`). Every other use goes through it:

- the ROI filter in `track.py` (a box is kept if its foot point is inside
  the polygon),
- `tracks.csv`, which now has the columns `foot_x, foot_y`
  (`add_foot_columns()`),
- `src/draw_boxes_video.py`, which draws the point as a small filled dot,
  for the tracker output and for the ground truth.

`tracks.csv` of `118575_yolo11m_botsort_roi` was rebuilt from the saved
label files with `track.rebuild_tracks_csv()`, without running the tracker
again: 62,565 rows, 448 IDs (unchanged). Box values differ from the earlier
file by at most 0.1 px (rounding of the normalised label values).

### Current output video

**Decision:** from this stage on, the project continues on the **ground
truth** boxes and IDs (22 players, 22 IDs), not on the tracker output
(448 IDs, IDF1 far below MOTA). The later stages (homography, distance,
speed, heatmaps) can then be measured without tracking errors mixed in.
The tracker is kept for comparison.

`outputs/118575_latest.mp4` is the project's **current output video**:
the ground truth boxes, GT IDs, foot points (computed from the GT boxes with
`track.foot_point()`) and the ROI outline on the original frame
(`SOURCE = "gt"` in `draw_boxes_video.py`). Every new stage overwrites it.
It replaces `outputs/tracking/118575_gt.mp4`.
The tracker output drawn the same way (`SOURCE = "tracking"`) stays in its
run folder: `outputs/tracking/118575_yolo11m_botsort_roi/118575_tracks.mp4`.

Both videos were checked against the source: 4096 x 1080, 25 fps, 3000
frames, H.264 (CRF 23), about 140 MB each (not versioned). The middle frame
of the current video (frame 1500, 22 GT boxes) is
`outputs/118575_latest_frame.jpg` (versioned).

---

## 2026-10-29 — Movement (pixel space)

**Goal:** per-frame foot point movement for every GT player, in pixels and
px/s only. Metres, m/s and km/h come after the homography stage, which
sets the pixel-to-metre scale.

### Input

- `outputs/tracking/118575_gt/tracks.csv`: the ground truth in tracks.csv
  format (`frame, track_id, x, y, w, h, conf, foot_x, foot_y`), written by
  `track.export_gt_tracks_csv()`. 66,000 rows, 22 IDs, every ID in all
  3000 frames, no frame gaps. GT boxes are whole pixels, so foot_x moves
  in steps of 0.5 px.
- fps (25.00) and duration (120.00 s) are read from
  `data/SoccerTrackv2/mot/118575.mp4`.

### Method (`src/movement.py` v1)

Per track, sorted by frame: `timestamp = frame / fps`; `dx, dy, dt` to the
previous row; `pixel_speed = sqrt(dx² + dy²) / dt`. The first row of each
track has these fields empty. Movement uses the foot point, not the box
centre (the box centre also moves when only the box height changes).

Derived columns are added next to the untouched raw columns:
`smooth_x, smooth_y` (centred moving average inside the track),
`smooth_speed`, `gap_flag`, `outlier_flag`. Project rule: rows are never
deleted and never interpolated, only flagged.

| Constant | Value | Reason |
|---|---|---|
| `GAP_FRAMES` | 3 | a step longer than 3 frames (0.12 s) is a gap |
| `SMOOTH_WINDOW` | 5 frames (0.2 s) | removes 1-2 px box jitter, keeps changes of direction |
| `OUTLIER_SPEED_PX_S` | 290 px/s | ≈ p99.7 of the raw speed (288.7 px/s) |

Raw speed distribution (65,978 steps, px/s): p50 35.4, p90 112.5,
p99 226.4, p99.5 265.8, p99.7 288.7, p99.9 340.2, max 575.1.
290 px/s (11.6 px in one frame) flags about the fastest 0.3 % of steps for
a closer look. It is a pixel threshold: a player near the camera covers
more pixels for the same run, so flags gather near the camera. A metric
threshold replaces it after the homography.

### Summary numbers

| Measure | Value |
|---|---|
| Rows / tracks | 66,000 / 22 |
| Consistency checks passed | 4 / 4 (timestamps, monotonic frames, no duplicates, 120.00 s covered) |
| Gap rows | 0 |
| Outlier rows (> 290 px/s) | 198 (0.30 %) |
| Short-lived tracks (< 2 s) | 0 |
| Raw speed mean / median / max | 49.1 / 35.4 / 575.1 px/s |
| Smoothed speed mean / median / max | 43.3 / 28.3 / 342.5 px/s |

Observation: the smallest non-zero raw step is 0.5 px per frame
(12.5 px/s), so box jitter alone creates speed. Smoothing lowers the mean
by 12 % and the maximum by 40 %.

Smoothing check (measurement only, in `consistency_report.md`): raw vs
smoothed speed differs by 20.0 % at the median (35.4 vs 28.3 px/s) and by
13.8 % at p99 (226.4 vs 195.3 px/s). A standing player (net movement
< 2 px in 1 s, 4,115 rows) still has a raw speed of 6.3 px/s on average
(p90 25.0 px/s) from 0.5-1 px box steps. The difference is above the 5 %
"negligible" limit, so the smoothed columns are kept.

### Outputs

- `outputs/movement/118575_gt/movement.csv`: all columns, 3 decimals
  (8.4 MB, not versioned).
- `outputs/movement/118575_gt/consistency_report.md` (versioned).
- `outputs/118575_latest.mp4` regenerated with fading 3 s foot point
  trails (`draw_boxes_video.py` v4, `USE_SMOOTH = True`): newest point
  large and opaque, older points smaller and fainter, in the track colour.
  Rendering takes about 7.5 min for 3000 frames.

---

## 2026-11-14 — Pitch landmark selection

**Goal:** collect pairs of (pixel position, pitch position in metres) for the
pitch calibration. No homography is computed in this step.

### Command

```
python src/calibrate.py select --video data/SoccerTrackv2/mot/118575.mp4 --frame 0
```

Re-click one landmark: `python src/calibrate.py select --redo NAME`.
A second run without `--redo` asks only for the landmarks that have no row
yet.

### Method (`src/calibrate.py` v1, `select`)

- The landmark names and metre values come from `config/field_config.yaml`
  (31 landmarks, pitch model 105 x 68 m; see "Pitch coordinate system" in
  `docs/data.md`). The tool asks for them in config order.
- The frame is shown scaled down to fit the screen. A magnifier in a top
  corner shows the original pixels around the cursor (4x) with a crosshair.
  The saved value is the **original 4096 x 1080 pixel** under the crosshair.
- The mouse moves in window pixels, so a click can only land on every
  `1 / display scale` original pixel ("click step", printed by the tool).
- Controls: left click = save, `s` = skip, `u` = undo last click,
  `q` = finish.

### Outputs

- `config/calibration_points.csv`: `name, x_m, y_m, px_x, px_y`, one row per
  clicked landmark (skipped landmarks have no row).
- `outputs/calibration/118575_points.jpg`: the full-resolution frame with
  every clicked point drawn and labelled (name and metres; not versioned).

### Clicked points

To be filled in after the selection run.

| Measure | Value |
|---|---|
| Frame used | |
| Click step (original px per window px) | |
| Landmarks clicked / in config | / 31 |
| Landmarks skipped | |

| Landmark | x_m | y_m | px_x | px_y | Note |
|---|---|---|---|---|---|
| corner_left_far | 0 | 0 | | | |
| corner_left_near | 0 | 68 | | | |
| corner_right_far | 105 | 0 | | | |
| corner_right_near | 105 | 68 | | | |
| halfway_far | 52.5 | 0 | | | |
| halfway_near | 52.5 | 68 | | | |
| centre_spot | 52.5 | 34 | | | |
| centre_circle_far | 52.5 | 24.85 | | | |
| centre_circle_near | 52.5 | 43.15 | | | |
| centre_circle_left | 43.35 | 34 | | | |
| centre_circle_right | 61.65 | 34 | | | |
| left_pen_far_goal | 0 | 13.84 | | | |
| left_pen_near_goal | 0 | 54.16 | | | |
| left_pen_far_in | 16.5 | 13.84 | | | |
| left_pen_near_in | 16.5 | 54.16 | | | |
| left_goalarea_far_goal | 0 | 24.84 | | | |
| left_goalarea_near_goal | 0 | 43.16 | | | |
| left_goalarea_far_in | 5.5 | 24.84 | | | |
| left_goalarea_near_in | 5.5 | 43.16 | | | |
| left_post_far | 0 | 30.34 | | | |
| left_post_near | 0 | 37.66 | | | |
| right_pen_far_goal | 105 | 13.84 | | | |
| right_pen_near_goal | 105 | 54.16 | | | |
| right_pen_far_in | 88.5 | 13.84 | | | |
| right_pen_near_in | 88.5 | 54.16 | | | |
| right_goalarea_far_goal | 105 | 24.84 | | | |
| right_goalarea_near_goal | 105 | 43.16 | | | |
| right_goalarea_far_in | 99.5 | 24.84 | | | |
| right_goalarea_near_in | 99.5 | 43.16 | | | |
| right_post_far | 105 | 30.34 | | | |
| right_post_near | 105 | 37.66 | | | |

The Note column records why a landmark was skipped or is uncertain (hidden
by a player, outside the frame, line not visible).

---

## 2026-11-14 — Pixel-to-metre mapping: three variants

**Goal:** turn the 31 clicked landmarks into a mapping from video pixels to
pitch metres, and measure how far its positions are from the true ones.

### Command

```
python src/calibrate.py fit
```

Inputs: `config/calibration_points.csv` (31 landmarks, raw 4096 x 1080
pixels and metres), `config/118575_camera_intrinsics.npz` (fisheye lens
model shipped with the dataset: `K`, `D`, `Knew`), `overlap_m = 10` from
`config/field_config.yaml`.

### Method (`src/calibrate.py` v2, `fit`)

The panoramic image is curved, so one homography does not fit the whole
pitch. The pitch is cut into pieces of equal length along x and every piece
gets its own homography (`cv2.findHomography`, method 0 = least squares,
pixel -> metres).

| Variant | Pixels | Pieces | Split at x_m |
|---|---|---|---|
| `raw_2piece` | raw | 2 | 52.5 |
| `raw_3piece` | raw | 3 | 35, 70 |
| `undist_2piece` | undistorted with the lens model | 2 | 52.5 |

- **Piece rule:** a piece is fitted on the landmarks whose `x_m` lies in its
  range extended by `overlap_m` on both sides (fewer than 5 landmarks: the
  range is widened and a warning is printed; this did not happen).
  Landmarks per piece: 19 + 19 (two pieces), 13 + 7 + 13 (three pieces).
- **Mapping a pixel:** a global homography fitted on all landmarks gives a
  rough `x_m`, the rough `x_m` selects the piece, the homography of that
  piece gives the position.
- **Undistortion** is applied to points only
  (`cv2.fisheye.undistortPoints(..., P=Knew)`); the video is never
  undistorted.
- Later stages call one function: `pixel_to_pitch(points_px, method)`.

### Evaluation: leave-one-out

Each landmark is left out in turn, the variant is fitted on the other 30
and the left-out landmark is predicted. The error is the distance between
the predicted and the true position in metres, so it is measured at a point
the mapping has not seen.

| Variant | Mean (m) | Median (m) | Max (m) | Worst landmark |
|---|---|---|---|---|
| `raw_2piece` | 3.24 | 2.21 | 12.78 | `halfway_far` |
| `raw_3piece` | 2.53 | 1.45 | 11.49 | `centre_circle_right` |
| `undist_2piece` | 1.52 | 1.21 | 6.46 | `corner_left_near` |

### Selected variant

`undist_2piece` is selected (`mapping_method` in `field_config.yaml`). It
has the lowest mean, median and maximum leave-one-out error, and in the grid
image its lines bend with the touchlines, while the raw variants draw
straight lines over a curved pitch (`raw_2piece` misses the near touchline,
`raw_3piece` shows visible jumps at its two splits). Its largest errors are
at the two near corners (6.46 m and 4.80 m), where a left-out landmark lies
outside the remaining ones. All positions from this mapping are approximate.

### Outputs

- `config/homography.npz`: the fitted matrices of all three variants
  (global and per piece, split positions) and the `video` they belong to.
- `outputs/calibration/118575_fit_report.md`: variant table and error per
  landmark; `118575_fit_errors.csv`: predicted position and error per
  landmark and variant (not versioned).
- `outputs/calibration/118575_grid_<method>.jpg`: frame 0 with a 5 m grid
  (yellow) and the pitch markings (red) projected back into the image, one
  per variant (not versioned).

---

## 2026-11-14 — Touchline points added (67 landmarks)

**Goal:** the 31 line landmarks give only three points on each touchline
(two corners and the end of the halfway line), and the largest mapping
errors were at the near touchline. 36 touchline points were added and the
three variants were fitted again.

### What changed

- `config/field_config.yaml`: 36 new landmarks `touchline_far_<x>m` and
  `touchline_near_<x>m`, every 5.5 m along both touchlines.
- `config/calibration_points.csv`: 36 rows appended, 67 reference points in
  total. The 31 earlier rows are unchanged (checked byte by byte against a
  copy made before the change).
- On frame 0 the 36 points lie on the touchlines, at the edges of the
  mowing stripes.
- Same command (`python src/calibrate.py fit`), same code, `overlap_m = 10`.
  Landmarks per piece: 41 + 41 (two pieces), 29 + 27 + 29 (three pieces).

### Leave-one-out error, 31 vs 67 landmarks

| Variant | Landmarks | Mean (m) | Median (m) | Max (m) | Worst landmark |
|---|---|---|---|---|---|
| `raw_2piece` | 31 | 3.24 | 2.21 | 12.78 | `halfway_far` |
| `raw_2piece` | 67 | 2.90 | 3.11 | 6.23 | `corner_right_near` |
| `raw_3piece` | 31 | 2.53 | 1.45 | 11.49 | `centre_circle_right` |
| `raw_3piece` | 67 | 1.83 | 1.74 | 4.88 | `corner_right_near` |
| `undist_2piece` | 31 | 1.52 | 1.21 | 6.46 | `corner_left_near` |
| `undist_2piece` | 67 | 1.49 | 1.24 | 5.32 | `corner_left_near` |

The two rows of a variant are not measured on the same points. The 67-point
run split by group:

| Variant | 31 line landmarks: mean / max (m) | 36 touchline points: mean / max (m) |
|---|---|---|
| `raw_2piece` | 3.36 / 6.23 | 2.51 / 4.30 |
| `raw_3piece` | 2.15 / 4.88 | 1.56 / 2.94 |
| `undist_2piece` | 1.60 / 5.32 | 1.40 / 3.58 |

### Result

`undist_2piece` stays selected: it is still the best variant on every
measure except the maximum, where `raw_3piece` is lower (4.88 m vs 5.32 m).
For `undist_2piece` the extra points changed little: the mean went from
1.52 m to 1.49 m, and on the 31 line landmarks alone it is 1.60 m. The
maximum dropped from 6.46 m to 5.32 m. The raw variants gained more
(`raw_3piece` 2.53 m -> 1.83 m, its maximum 11.49 m -> 4.88 m), because its
middle piece no longer rests on seven points. The remaining error of
`undist_2piece` therefore does not come from too few points: two
homographies do not describe this image exactly, and the largest errors
stay at the two near corners. All positions remain approximate.

Outputs were regenerated in place: `config/homography.npz`,
`outputs/calibration/118575_fit_report.md`, `118575_fit_errors.csv`, the
three `118575_grid_<method>.jpg` and `118575_points.jpg`.

---

## 2026-11-14 — Calibration from reference points

**Goal:** choose the pixel-to-metre mapping that gives the most accurate
player positions and speeds, and make it the default.

### Reference points

The calibration is built from reference points: named points of the pitch
with a known position in metres and a pixel position on frame 0. The pitch
grid in the check images is drawn from them.

67 reference points were selected:

- **31 line landmarks**: crossings of marked lines, the centre spot, the two
  side points of the centre circle and the feet of the goal posts.
- **36 touchline points**: every 5.5 m along both touchlines, where the
  edges of the mowing stripes meet the touchline.

A touchline point is used only if the 31 line landmarks alone predict it
within 2 m of its nominal position (blended 3 pieces on undistorted pixels).
21 pass; 15 do not: 14 on the far touchline and `touchline_near_5.5m`.
`config/calibration_points.csv` keeps all 67 rows; the column `use` marks
the 52 rows the calibration uses. `fit` repeats the 2 m check and reports
it.

### Method

`reference_points`: each position is mapped with a homography fitted to all
reference points, where the points near that position count more. The
weight of a reference point for a position is
`max(exp(-(d / radius_m)^2), min_weight)`, with `d` the distance in metres
between the two. The position of a pixel is not known before it is mapped,
so a single homography with equal weights gives a rough position first and
the weights are set around that. The weighting idea follows moving DLT
(Zaragoza et al., "As-Projective-As-Possible Image Stitching with Moving
DLT", CVPR 2013).

Settings (`calibration` in `config/field_config.yaml`):
`method: reference_points`, `radius_m: 30`, `min_weight: 0.05`,
`pixel_space: undistorted`. The blended 3-piece mapping stays available as
method `pieces`, only as the baseline for comparison.
`pixel_to_pitch(points_px, method=None)` is the single entry point; every
point is mapped directly (66,000 foot points take about 1 s).

### What was compared

190 configurations, all scored in the same way:

| Factor | Values |
|---|---|
| Method | blended 3 pieces (baseline); reference points |
| Radius | 10, 15, 20, 30, 40, 60 m |
| Minimum weight | 0, 0.05, 0.15 |
| Point set | 31 line landmarks; all 67; line landmarks + touchline points with 16.5 <= x_m <= 88.5; all 67 with the touchline points weighted 0.3; line landmarks + touchline points within 2 m of the prediction from the line landmarks |
| Pixel space | undistorted; raw |

Scores:

- leave-one-out error at the reference points;
- positions and speeds of the 22 GT tracks over the whole clip (66,000
  positions; speeds in 2640 one-second bins) against the reference
  positions and speeds of the dataset (see "Reference positions of the
  players" in `docs/data.md`);
- smoothness of the pitch grid that a configuration draws.

Selection rule, fixed before the run: discard every configuration whose
median position error is more than 10 % above the best one, then take the
lowest speed error.

### Baseline vs selected

| | Baseline: blended 3 pieces, all 67 points | Selected: reference points, 30 m, 0.05, 52 points |
|---|---|---|
| Position error, median (m) | 1.80 | 0.93 |
| Position error, p95 (m) | 4.02 | 2.65 |
| Speed, mean absolute error (m/s) | 0.276 | 0.284 |
| Speed, bias (ours minus reference, m/s) | +0.104 | +0.182 |
| Distance covered, difference (%) | 5.5 | 8.3 |

Both on undistorted pixels. The selected mapping halves the position error.
Speed and distance are not improved; they are slightly worse than with the
baseline, within the spread between neighbouring configurations.

Leave-one-out error at the 52 reference points (fit report), mean / median
/ max: `reference_points` 1.14 / 0.75 / 3.85 m, `pieces` on the same points
1.28 / 0.95 / 5.79 m.

### Findings

1. **The waviness of the grid has no measurable effect on speed.** Over the
   configurations with reference points on undistorted pixels, the rank
   correlation between speed error and the two waviness scores is +0.04 and
   +0.06. The speed error stays between 0.26 and 0.29 m/s for radii of 10 to
   40 m without minimum weight, although the grid is much wavier at 10 m.
2. **A radius of 20-30 m is best.** Median position error by radius (minimum
   weight 0.05, selected point set): 1.54 m at 10 m, 1.03 m at 15 m, 0.95 m
   at 20 m, 0.93 m at 30 m, 1.04 m at 40 m, 1.53 m at 60 m. 20 m and 30 m
   cannot be told apart. A minimum weight of 0.05 lowers the position error
   and raises the speed error; 0.15 is worse on both.
3. **The far-touchline points deviate systematically along the line.**
   Predicted from the line landmarks, they are off by -3.8 m on the left to
   +3.2 m on the right, near zero at the halfway line. It is a smooth shift
   of the whole row, not single bad points. Leaving these points out lowers
   the median position error from 1.20 m (all 67 points) to 0.93 m.
   Leave-one-out cannot see such a shift, because a touchline point is
   always predicted well by its neighbours 5.5 m away.

### Limits

- The reference positions lie on a grid of 1.05 x 0.68 m (two decimals of
  the pitch size). Rounding alone gives 0.34 m mean error even for a perfect
  mapping, and the reference tracking has an unknown error of its own.
- One 2-minute clip and one calibration frame; 4 of the 24 pitch regions
  have too few samples to be scored.
- In the far strip the selected mapping is worse than the baseline in 3 of
  20 regions (for example 0.68 m -> 1.29 m), and its far touchline runs up
  to 4.7 m beside the touchline points that are not used.
- All positions and speeds remain approximate.

### Outputs

- `config/homography.npz`: the 52 reference points in the pixel space of
  the calibration, their metre positions, the settings and the `video` they
  belong to (written by `fit`, read by `pixel_to_pitch`).
- `outputs/calibration/118575_fit_report.md`, `118575_fit_errors.csv`: both
  methods, the 2 m check of the touchline points, error per point (not
  versioned).
- `outputs/calibration/118575_grid.jpg` (default) and
  `118575_grid_pieces.jpg` (baseline): frame 0 with a 5 m grid (yellow), the
  pitch markings (red) and the points of the points file (not versioned).
- The comparison of the 190 configurations was run with a scratch script;
  its results are in `outputs/calibration/experiments/` (not versioned).

---

## 2026-11-14 — The calibration passes through the reference points

**Goal:** the pitch lines of the grid image must run through the reference
points, and positions and speeds must be computed from that same mapping.

### Problem

With the setting selected in the section above (52 reference points, radius
30 m, minimum weight 0.05) the mapping only came close to its own reference
points. In the grid image the drawn lines missed them by 7.6 px on average
and by up to 22 px (0.94 m mean, 3.06 m max on the pitch), most visibly at
the corners, and the far touchline ran beside the 15 touchline points that
were not used.

### Change (`src/calibrate.py`, method `reference_points`)

- **Weight.** The weight of a reference point for a position is now
  `max(exp(-(d / radius_m)^2), min_weight) / (d^2 + 0.05^2)`, with `d` the
  distance in metres. The division by `d^2` lets the weight grow without
  limit as the position reaches a reference point, so the mapping passes
  through every reference point instead of only close to it.
- **Position in steps.** A pixel is mapped from a rough position first and
  then three more times, each time with the weights set around the position
  found before. After that a reference pixel lands on its own pitch
  position.
- **All 67 points are used** (`use = 1` for every row of
  `config/calibration_points.csv`), including the 15 touchline points that
  were left out before. `radius_m: 30` and `min_weight: 0.05` are unchanged.
- `fit` now measures and reports whether the mapping passes through its
  reference points.

### Result

| | Baseline `pieces`, 67 points | Previous default, 52 points | Now, 67 points |
|---|---|---|---|
| Error at the reference points, mean / max (m) | 1.18 / 4.61 | 0.94 / 3.06 | 0.00 / 0.01 |
| Reference point to drawn line, mean / max (px) | 11.3 / 38 | 7.6 / 22 | 0.0 / 0 |
| Leave-one-out, line landmarks, mean / max (m) | 1.57 / 5.63 | 1.39 / 3.05 | 0.76 / 2.63 |
| Player position error, median (m) | 1.80 | 0.93 | 1.36 |
| Player position error, p95 (m) | 4.02 | 2.65 | 3.19 |
| Speed, mean absolute error (m/s) | 0.276 | 0.284 | 0.260 |
| Speed, bias (ours minus reference, m/s) | +0.105 | +0.182 | +0.113 |
| Distance covered, difference (%) | 5.5 | 8.3 | 5.5 |

Player rows: the 22 GT tracks over the whole clip against the reference
positions and speeds of the dataset, as in the section above.

- The mapping now passes through all 67 reference points, and the pitch
  lines of `118575_grid.jpg` run through them.
- A reference point that is left out is predicted better than before
  (0.76 m against 1.39 m on the line landmarks).
- Speed and distance agree better with the reference than with the
  previous default, and slightly better than with the baseline.
- **The median player position error against the dataset reference is
  higher than with the previous default: 1.36 m against 0.93 m.** By the
  selection rule of the section above this setting would not have been
  chosen. It is used because the calibration has to honour the reference
  points; it is still lower than the baseline (1.80 m).
- The far right of the pitch is the weakest area: mean position error
  1.96 m and 3.59 m in the two far-right regions.
- Radius and minimum weight now matter little: for radii of 20 to 60 m and
  minimum weights of 0 to 0.15 the median position error stays between 1.30
  and 1.45 m and the speed error between 0.26 and 0.29 m/s.
- 15 touchline points are still more than 2 m from where the line landmarks
  alone put them, 14 of them along the far touchline; the fit report lists
  them. They are used anyway: they lie on the visible touchline, and only
  their place along the line is uncertain.

The limits of the section above still hold: the reference positions lie on
a 1.05 x 0.68 m grid, and all of this is measured on one 2-minute clip.
All positions and speeds remain approximate.

Mapping the 66,000 foot points of the clip takes about 3 s.

---

## 2026-11-14 — Metric positions of the foot points

**Goal:** give every row of the movement table its position on the pitch in
metres. Positions only: metric speed and metric smoothing are a later step.

### Command

```
python src/movement.py
```

### Method (`src/movement.py` v2)

- Input: the raw foot points (`foot_x`, `foot_y`) of
  `outputs/tracking/118575_gt/tracks.csv` (66,000 rows, 22 tracks).
- `add_pitch_position()` maps them with `calibrate.pixel_to_pitch`, default
  method from `config/field_config.yaml` (`reference_points`, 67 reference
  points).
- New columns in `outputs/movement/118575_gt/movement.csv`:

| Column | Content |
|---|---|
| `x_m` | position along the pitch in metres, 0 = left goal line, 105 = right goal line |
| `y_m` | position across the pitch in metres, 0 = far touchline, 68 = touchline on the camera side |
| `on_pitch` | 1 if `-2 <= x_m <= 107` and `-2 <= y_m <= 70`, else 0 |

- The 2 m margin of `on_pitch` allows for players who step over a line and
  for the error of the mapping. Rows with `on_pitch = 0` are kept and only
  flagged.
- All earlier columns are unchanged: every line of the old `movement.csv` is
  the unchanged start of the new line, and `consistency_report.md` is
  byte-identical.

### Summary numbers

| Measure | Value |
|---|---|
| Rows / tracks | 66,000 / 22 |
| `x_m` min / max | -4.14 / 103.69 m |
| `y_m` min / max | -4.09 / 65.49 m |
| Rows with `on_pitch = 0` | 202 (0.31 %) |
| Rows outside the pitch lines (no margin) | 1,210 (1.83 %): 1,077 beyond the far touchline, 133 behind the left goal line |
| Rows without a position | 0 |

The 202 rows with `on_pitch = 0` belong to five tracks:

- track 1, frames 2115-2211 (95 rows): 2.0 to 4.1 m behind the left goal
  line at `y_m` 43-45. In the image the foot point is 35 to 85 px beyond the
  goal line, so the player is behind the line there.
- tracks 11, 13, 15 and 22 (107 rows): 2.0 to 4.1 m beyond the far touchline
  between `x_m` 55 and 95. This is the area where the mapping is weakest, and
  one pixel covers 0.5 to 0.7 m in depth there, so these rows cannot be told
  apart from mapping error.

### Figure

![Foot point positions on the pitch](../outputs/movement/118575_gt/positions_pitch.png)

`outputs/movement/118575_gt/positions_pitch.png`: all 66,000 positions on a
top view of the pitch, camera side at the bottom, one colour per track (the
same colours as in the box videos). The dashed frame is the `on_pitch`
limit; rows outside it are marked with a white x.

Observations:

- The positions fill the pitch as expected: no track leaves the right goal
  line or the near touchline, and the two goalkeepers stay in front of
  their goals.
- **Far from the camera the positions lie on visible rows.** The GT boxes
  are whole pixels, and one pixel covers very different distances:

| Place in the image | 1 px sideways | 1 px in depth |
|---|---|---|
| Near side, centre | 0.01 m | 0.03 m |
| Centre circle | 0.04 m | 0.23 m |
| Left penalty area | 0.09 m | 0.34 m |
| Near the far touchline, centre | 0.05 m | 0.52 m |
| Far right | 0.11 m | 0.70 m |

  39 % of the rows (25,849) have `y_m` below 17 m, where a one-pixel change
  of the box moves the position by about half a metre. This will show up as
  noise in metric speed and has to be handled when speed is computed.
- All positions are approximate (see "The calibration passes through the
  reference points" above).

---

## 2026-11-14 — Metric speed and distance

**Goal:** compute speed (m/s, km/h) and distance from the metric positions,
and choose the smoothing and the speed window against the reference of the
dataset instead of guessing them.

### Commands

```
python src/movement.py params     # choose smooth_frames and speed_window_s, write them to the config
python src/movement.py            # movement table, summaries and figures with the config values
```

### Reference

- `load_reference()` reads the first half of
  `data/referans/raw/118575/118575_tracker_box_data.xml` (position and speed
  of every player in every frame, see `docs/data.md`) and caches it as `.npy`
  in `outputs/validation/118575/` (not versioned).
- Clip frame `j` = reference `frameNumber` `6252 + j`; the offset is kept as
  `reference_offset` in `config/field_config.yaml`.
- `reference_for_tracks()` assigns every GT track to a reference player:
  in every 10th frame our metric positions are matched to the reference
  positions (Hungarian matching), and the player matched most often wins.
  Lowest vote share of a track: 95.7 %. The table is saved as
  `outputs/validation/118575/id_map.csv`.
- The reference is used only to check our values and to choose the two
  parameters. No position or speed is taken from it.

### Method (`src/movement.py` v3, `add_metric_speed()`)

All values are computed inside one piece of a track; a gap (`gap_flag`)
starts a new piece, so neither the smoothing nor a speed window reaches
across it.

| Column | Content |
|---|---|
| `x_m_smooth`, `y_m_smooth` | centred moving average of `x_m`, `y_m` over `smooth_frames` frames |
| `speed_mps` | distance between the smoothed positions `k` frames before and after the row, divided by the time between them; `2k / fps` = `speed_window_s` |
| `speed_kmh` | `speed_mps * 3.6` |
| `dist_m` | length of the step from the previous smoothed position |
| `speed_mps_raw` | frame-to-frame speed of the unsmoothed positions, kept only to show the effect |
| `speed_flag` | 1 if `speed_mps > 10.0`; flagged rows are kept |

- `k` is rounded down to whole frames: 0.5 s uses 12 frames (0.48 s), 1 s
  uses 24 frames (0.96 s). The speed is divided by the real time span.
- At the ends of a piece the widest symmetric window that fits is used
  (at least 2 frames on each side); below that the speed is empty. This
  leaves 88 rows without a speed (the first two and the last two rows of
  every track).
- Why smoothing is needed: the raw frame-to-frame speed has a median of
  3.6 m/s, a p99 of 28 m/s and a maximum of 235 m/s; 21.5 % of the rows are
  above 10 m/s. Far from the camera one pixel is about half a metre, so a
  box that moves by one pixel between two frames looks like 12 m/s.

### Parameter test

Grid: `smooth_frames` 5, 9, 13, 25 x `speed_window_s` 0.5, 1.0. Our speed
and the reference speed are averaged in 1 s bins per track (2640 bins).
Bias = ours minus reference. Distance = per-track sum of `dist_m` against
the reference speed summed over the same frames. Peak = fastest moment of
every track against the 5-frame smoothing with the same speed window.

| smooth_frames | speed_window_s | MAE (m/s) | Bias (m/s) | Correlation | Ours p95 / p99 / max (m/s) | Distance difference (%) | Peak vs 5 frames (%) |
|---|---|---|---|---|---|---|---|
| 5 | 0.5 | 0.261 | +0.113 | 0.964 | 5.37 / 6.72 / 8.56 | 38.3 | 0.0 |
| 9 | 0.5 | 0.238 | +0.066 | 0.969 | 5.32 / 6.64 / 8.46 | 15.9 | -10.4 |
| 13 | 0.5 | 0.218 | +0.026 | 0.974 | 5.32 / 6.60 / 8.38 | 7.9 | -15.6 |
| 25 | 0.5 | 0.195 | -0.066 | 0.982 | 5.24 / 6.48 / 8.22 | 1.6 | -24.5 |
| **5** | **1.0** | **0.191** | **-0.030** | 0.982 | 5.27 / 6.52 / 8.21 | 38.3 | 0.0 |
| 9 | 1.0 | 0.191 | -0.047 | 0.982 | 5.26 / 6.49 / 8.23 | 15.9 | -3.4 |
| 13 | 1.0 | 0.193 | -0.061 | 0.982 | 5.24 / 6.48 / 8.23 | 7.9 | -5.4 |
| 25 | 1.0 | 0.199 | -0.103 | 0.983 | 5.18 / 6.42 / 8.10 | 1.6 | -8.6 |

Reference speed in the same bins: p95 5.30, p99 6.60, max 7.71 m/s.

### Chosen values

Rule, fixed before the run: among the pairs whose mean absolute error is
within 0.02 m/s of the best (0.191 m/s), take the one with the bias closest
to zero; if equal, the shorter smoothing window.

**`smooth_frames: 5`, `speed_window_s: 1`** (written to
`config/field_config.yaml` by the `params` run). Five pairs are within the
tie band; this one has the smallest bias (-0.030 m/s). With these values:

| Measure | Value |
|---|---|
| Speed, mean absolute error against the reference | 0.191 m/s |
| Speed, bias | -0.030 m/s |
| Correlation | 0.982 |
| Our speed: median / p95 / max | 6.1 / 19.2 / 34.8 km/h |
| Rows with `speed_flag = 1` | 0 |
| Rows without a speed | 88 (0.13 %) |

The 1 s speed window does most of the work: with it the speed error is
almost the same for every smoothing window (0.191 to 0.199 m/s), while with
0.5 s it depends strongly on the smoothing (0.261 to 0.195 m/s).

### Limit: the summed distance is too long

The rule looks at speed only. `dist_m` depends only on the smoothing, and
with 5 frames the summed distance per track is **38.3 % above the
reference** (363 m against 267 m on average). A step from frame to frame
adds up the jitter that is left in the positions; the speed does not suffer
from this, because it measures over one second. The difference falls to
15.9 %, 7.9 % and 1.6 % for 9, 13 and 25 frames, but long smoothing
flattens sprints: the fastest moment of a track drops by 24.5 % (0.5 s
window) or 8.6 % (1 s window) with 25 frames.

As a cross-check that is not an output of the script: summing `speed_mps`
over time instead of the steps gives a distance within 1.9 % of the
reference for the chosen values. The `distance_m` column of
`speed_summary.csv` is the sum of `dist_m` and therefore too long; this is
open and has to be settled before distances are reported.

Settled in the next section: `dist_m` is now computed from the speed.

### Figure

![Metric speed against the reference](../outputs/movement/118575_gt/speed_metric.png)

(a) Speed of every row, ours and reference: the two distributions agree.
(b) Track 13, the track with the fastest reference moment: the raw
frame-to-frame speed (grey) is far off the scale, the chosen setting (blue)
follows the reference (orange). The reference peak at 52 s is not in our
positions.

### Outputs

- `outputs/movement/118575_gt/movement.csv`: the new columns above; every
  earlier column is unchanged (12 MB, not versioned).
- `outputs/movement/118575_gt/speed_summary.csv`: per track the distance
  (m), mean, median, p95 and maximum speed (km/h) and the share of flagged
  rows.
- `outputs/movement/118575_gt/speed_param_test.md`: the table above and the
  choice.
- `outputs/movement/118575_gt/speed_metric.png`: the figure.
- All positions, speeds and distances are approximate.

---

## 2026-11-14 — Distance as speed x time

**Goal:** settle the open point of the section above: the summed distance
was 38 % above the reference. Find the setting that is closest to the
reference in speed, sprint peaks and distance.

### Experiment

173 scenarios were scored against the reference of the dataset with a
scratch script (results in `outputs/movement/speed_experiments/`, not
versioned): moving average with a chord speed (the method in
`movement.py`), Savitzky-Golay, Butterworth low-pass, a median filter
before the average, and two Kalman smoothers (one with the same position
noise everywhere, one with pixel noise pushed through the mapping). Each
scenario was scored with distance as summed frame-to-frame steps and as
`speed x time`.

Diagnostics before the comparison:

- No time shift between our speed and the reference speed.
- Apart from any smoothing, our displacements over 2 to 10 s are 2 % shorter
  than those of the reference positions. A perfect filter would therefore
  show about -2 % of distance.

| Scenario (distance = speed x time) | Speed error, 1 s bins (m/s) | Speed error per frame (m/s) | Peak per track, mean (%) | Distance, mean (%) | Distance, mean absolute (%) | Distance above 19.8 km/h (%) |
|---|---|---|---|---|---|---|
| **5-frame average, 1 s window (kept)** | 0.191 | 0.271 | +3.9 | -1.4 | 1.9 | 0.0 |
| 9-frame average, 1 s window | 0.191 | 0.254 | 0.0 | -2.3 | 2.5 | -3.0 |
| Butterworth 0.6 Hz | 0.197 | 0.251 | 0.0 | -0.9 | 1.8 | +3.6 |
| Kalman, pixel noise 1 px, acceleration 3 m/s^2 | 0.183 | 0.244 | -1.4 | -2.3 | 2.8 | +1.0 |
| Kalman, pixel noise 1 px, acceleration 2 m/s^2 | 0.179 | 0.228 | -2.9 | -3.2 | 3.5 | -2.0 |

### Findings

1. **The 38 % came from how distance was summed, not from the smoothing.**
   A step between two smoothed positions still contains jitter, and the
   steps add it up. `speed x time` uses the speed measured over one second
   and is within 2 % for the settings already chosen.
2. **No scenario is clearly better on speed.** Every reasonable one ends
   between 0.18 and 0.20 m/s. The Kalman smoother with pixel noise is the
   best (0.183 against 0.191 m/s; 95 % interval of the difference over
   resampled tracks: 0.003 to 0.013 m/s) but loses 0.3 to 1.6 points of
   distance.
3. **The sprint peaks are limited by the calibration, not by the
   smoothing.** In the second around the six fastest sprints our speed is 7
   to 8 % below the reference in every scenario. All six are on the far
   side of the pitch. The ratio of our speed to the reference speed is 0.97
   to 1.03 on most of the pitch, but 0.95 and 0.88 in the two far-right
   regions, where the calibration is weakest. With the kept setting the
   single-frame peaks look right (+0.5 % on the six fastest tracks) only
   because noise spikes cancel that deficit.

### Change (`src/movement.py` v4)

`dist_m` is now `speed_mps` times the time since the previous row, not the
length of the step between two smoothed positions. `smooth_frames: 5` and
`speed_window_s: 1` are unchanged; the `params` run chooses them again by
the same rule. No other column changed.

| | Before | Now |
|---|---|---|
| Distance per track, mean | 362.5 m | 263.3 m |
| Reference | 267.2 m | 267.2 m |
| Difference, mean / mean absolute | +38.3 % / 38.3 % | -1.5 % / 1.9 % |
| Per track, smallest to largest difference | | -4.1 % to +1.7 % |
| Speed error, bias, correlation | 0.191 m/s, -0.030 m/s, 0.982 | unchanged |

The distance column of the parameter table changes with it (1.8 % for the
chosen pair, 1.8 to 5.5 % over the grid); see
`outputs/movement/118575_gt/speed_param_test.md`.

### Limits

- The reference is not the truth: its speed is a processed signal and its
  positions lie on a 1.05 x 0.68 m grid.
- About -2 % of distance and 7 to 8 % of the sprint peaks belong to the
  calibration on the far side; smoothing does not change them.
- 88 rows have no speed (the first two and the last two rows of every
  track) and add no distance: 0.16 s per track.
- The parameters were chosen and scored on the same 2-minute clip. The two
  halves of the clip and odd / even tracks give the same ranking.
- All positions, speeds and distances remain approximate.

---

## 2026-11-14 — Output video with the pitch grid

**Goal:** show the calibration in the current output video
(`outputs/118575_latest.mp4`), next to the boxes and trails it already had.

### Command

```
python src/draw_boxes_video.py
```

### What the video shows (`src/draw_boxes_video.py` v5, `SOURCE = "gt"`)

- **Pitch grid:** the 5 m grid (yellow) and the pitch markings (red) of the
  calibration, drawn into every frame at 45 % opacity, under the trails and
  the boxes. The lines are sampled densely in metres and mapped to pixels
  with `calibrate.pitch_to_pixel` (the way back of `pixel_to_pitch`), so
  they follow the curve of the panoramic image. They are computed once,
  because the camera is fixed.
- **Boxes, IDs and foot points** of the ground truth, one colour per ID, as
  before.
- **Trails:** the last 3 s of every foot point, fading, as before.
- Top left: frame number, number of boxes and the note "pitch grid 5 m
  (approximate)".

The outline of the pitch area is not drawn when the grid is on, because the
grid already shows the pitch outline.

### Result

- `outputs/118575_latest.mp4`: 4096 x 1080, 25 fps, 3000 frames (the same
  as the source clip, checked by the script), H.264 at CRF 23, 141 MB
  (not versioned). It replaces the earlier video with boxes and trails only.
- `outputs/118575_latest_frame.jpg`: frame 1500 of the new video
  (versioned).
- Rendering takes about 9 minutes.

Things to see in the video:

- The grid lines run through the reference points, so the pitch markings
  drawn in red lie on the white lines.
- A trail can be read against the grid: one square is 5 m, so a player who
  crosses one square during the 3 s of the trail moves at about 6 km/h.
- On the far side one square is much smaller in the image than on the
  camera side, so the same pixel jitter is a larger distance in metres
  there.
- The grid is approximate, like every position derived from it.

---

## 2026-11-25 — Validation against the reference

**Goal:** one command that reports how accurate the current settings are.
It measures only: no setting, table or parameter is changed.

### Command

```
python src/movement.py validate
```

It reads `outputs/movement/118575_gt/movement.csv` and
`outputs/validation/118575/id_map.csv` as they are (run
`python src/movement.py` first) and compares them with the reference of the
dataset: clip frame `j` = reference frame `6252 + j` (`reference_offset`).
Settings of the table: `smooth_frames: 5`, `speed_window_s: 1`.

- Position error: distance between (`x_m`, `y_m`) and the reference position
  of the matched player, all 66,000 rows.
- Speed error: `speed_mps` against the reference speed, both averaged in 1 s
  bins per track (2640 bins). Bias = ours minus reference.
- Distance: sum of `dist_m` (speed x time) against the reference speed x
  time over the same frames, summed over the 22 tracks.

### Overall

| Measure | Value |
|---|---|
| Position error, mean / median (m) | 1.53 / 1.36 |
| Speed, mean absolute error (m/s) | 0.191 |
| Speed, bias (m/s) | -0.030 |
| Distance covered, all tracks: ours / reference (m) | 5794 / 5873 |
| Distance difference (%) | -1.4 |

Per track the mean position error is 0.84 to 2.65 m, the speed error 0.107
to 0.275 m/s and the distance difference -4.0 to +1.8 %; the table is in the
report.

Limits: the reference positions lie on a 1.05 x 0.68 m grid; the alignment
between the clip and the reference is accurate to a few frames; everything
is measured on one 2-minute clip. All values are approximate.

### Outputs

In `outputs/validation/118575/` (not versioned):

- `validation_report.md`: the overall table, the per-track table and the
  limits.
- `speed_scatter.png`: our speed against the reference speed, one dot per
  1 s bin, with the diagonal drawn.

---

## 2026-12-01 — Minimap panel under the output video

**Goal:** show the metric positions next to the video: a top view of the
pitch with one dot per player, in the current output video
(`outputs/118575_latest.mp4`).

### Command

```
python src/draw_boxes_video.py
```

It needs `outputs/movement/118575_gt/movement.csv` (run
`python src/movement.py` first) and, for the team colours,
`outputs/validation/118575/id_map.csv` (written by `movement.py`) and the
dataset metadata `data/referans/raw/118575/118575_tracker_box_metadata.xml`.

### Layout

Four ways of showing the minimap were considered:

| Option | Why not / why |
|---|---|
| Drawn over the video | hides players or is too small to read |
| A separate video | the link between a player and its dot is lost |
| Video left, minimap right | the frame is 4096 px wide already; it would become wider |
| Video on top, panel below (chosen) | the video is not covered, the minimap is large, and the panel has room left for later values |

The panel is 640 px high, so the output is 4096 x 1720 (source: 4096 x 1080).
The script checks that width, frame rate and frame count equal the source
and that the height is the source height plus the panel.

### What the panel shows (`src/draw_boxes_video.py` v6)

- **Minimap** in the middle, 8 px per metre (105 x 68 m -> 840 x 544 px, plus
  4 m around the lines). Orientation as in the video: left goal on the left,
  camera-side touchline at the bottom. The markings come from
  `calibrate.pitch_lines`, the same pitch model as the grid in the video.
- **One dot per player** at (`x_m_smooth`, `y_m_smooth`) of `movement.csv`,
  with the **track ID** written in the dot. The same ID stands above the box
  in the video, so a player can be found in both views.
- **Team colour:** blue = Team A, orange = Team B (the home and the away
  side of the dataset metadata). The team of a track comes from `id_map.csv`
  (track -> reference player) and the metadata of the dataset
  (player -> team, position). 11 tracks belong to each team.
- **White ring** = goalkeeper (tracks 20 and 21).
- **Hollow dot** = position flagged `on_pitch = 0` (more than 2 m outside the
  lines). A dot outside the minimap is drawn at its edge.
- **No trail** on the minimap, only the current position. The trails are in
  the video above; on the small pitch they hid the dots of players who stand
  close together.
- Left: time and frame number. Right: the two team colours (Team A, Team B).
  The ring and the hollow dot have no text in the panel; they are explained
  here.

`draw_minimap(minimap, frame, selected=None)` returns the minimap of one
frame as an image and does not depend on the video. `selected` marks one
track with a yellow ring; it is not used in the video.

### Result

- `outputs/118575_latest.mp4`: 4096 x 1720, 25 fps, 3000 frames, H.264 at
  CRF 23, 143 MB (not versioned). It replaces the video without the
  panel.
- `outputs/118575_latest_frame.jpg`: frame 1500 of the new video
  (versioned).

Things to see in the video:

- The dots are steadier than the positions deserve to look: they use the
  5-frame smoothed positions. On the far side a dot still wobbles while its
  player stands, the same pixel noise that the speed computation has to
  handle.
- Around 85 s, track 1 stands behind the left goal line; its dot is hollow
  and sits at the left edge of the minimap.

All positions are approximate (median position error 1.36 m against the
reference, see the validation above).

---

## 2026-12-01 — Player viewer: values of one selected player while the clip plays

**Goal:** an interactive view of the results. The clip plays like a live
picture; a click on a player opens a card with what is known about that
player up to the current moment. Only the selected player has a card.

### Command

```
python src/viewer.py
```

It needs `outputs/movement/118575_gt/movement.csv` (run
`python src/movement.py` first) and, for team and position, the same two
files as the minimap of the output video.

| Control | Effect |
|---|---|
| left click on a box in the video or on a dot of the minimap | select that player |
| left click on empty grass, or Esc | clear the selection |
| space | pause / play |
| a / d (or left / right arrow) | 5 s back / forward |
| q | quit |

### Design decisions

- **A plain OpenCV window**, like the point and ROI selection tools of the
  project: no new library, and the minimap is drawn by the functions of
  `draw_boxes_video.py`. A web page or a GUI toolkit would add a second code
  base for the same picture.
- **Recorded data, shown as if live.** The values of a frame use only rows
  up to that frame (`movement.add_running_stats`), so the card never shows
  something that has not happened yet in the clip. One exception has to be
  named: the speed of a frame is a centred difference over 1 s, so it uses
  positions up to 0.5 s after the frame. A real live system would show it
  0.5 s late.
- **Two ways to select.** Far players are only a few pixels wide and their
  boxes overlap in a crowd; there the dot on the minimap is the easier
  target. A click selects the box it is in or, within 30 original pixels,
  the nearest one.
- **View size.** The view is composed at 1920 px width (video 1920 x 506,
  panel 470 px) and then fitted to the screen. Drawing at 4096 px width
  with all overlays takes about 0.15 s per frame and cannot follow 25 fps.
  In the viewer only thin boxes and IDs are drawn, plus the 3 s trail of the
  selected player.

### The card

| Line | Source |
|---|---|
| speed now (km/h) | `speed_kmh` of the frame |
| distance so far (m) | running sum of `dist_m` (speed x time) |
| top speed so far (km/h) | running maximum of `speed_kmh`; rows with `speed_flag = 1` do not count |
| mean speed so far (km/h) | distance so far / time with a measured speed |
| speed, last 10 s | `speed_kmh` as a line, with the zone limits |
| time in speed zones so far | share of the time per zone |

Speed zones (km/h): walk below 7, jog 7 to 14, run 14 to 20, high speed 20
to 25, sprint above 25 (`SPEED_ZONES` in `movement.py`). Over the whole clip
and all players the zones hold 54.6 %, 29.2 %, 12.3 %, 3.3 % and 0.6 % of the
rows with a speed.

The title of the card gives the track ID, the team (Team A / Team B) and the
position from the dataset metadata (for example RB or GK).

### Code changes

- `src/viewer.py` (new): the window, the selection and the card.
- `src/movement.py`: `SPEED_ZONES` and `add_running_stats(df)`. They are
  computed when the viewer starts; `movement.csv` is unchanged.
- `src/draw_boxes_video.py`: the minimap functions take the scale and the
  dot radius as parameters, so the viewer can draw a smaller minimap
  (6 px per metre) with the same code; `load_teams` also returns the
  position. The panel of the output video is unchanged, pixel for pixel
  (checked on five frames), so the video was not rendered again.

### Checks

- A click on the centre of every box and of every minimap dot, on 31 frames
  spread over the clip (1364 clicks), selects the right track every time.
- The window was run with clicks and keys: selection on the minimap and in
  the video, Esc, pause, both seek directions and quit behave as described.
- In the test run, building one view took 15 to 30 ms and the clip played
  at about 21 frames per second; the rate reached is written in the panel.
  A jump (a / d) can take a moment, because the video is decoded from the
  previous key frame.

All values are approximate; the limits of the validation above apply. Peak
speeds in particular are not reliable.

---

## 2026-12-02 — Pitch grid on the minimap

**Goal:** make it easier to compare where a player stands in the video and
where its dot is on the minimap.

### Command

```
python src/draw_boxes_video.py
```

### Change (`src/draw_boxes_video.py`, `minimap_base()`)

The 5 m grid of the video is now also drawn on the minimap. Both come from
the same lines (`calibrate.pitch_lines`, 36 grid lines): in the video they
are mapped to pixels with the calibration and follow the curve of the image,
on the minimap they are straight, because the minimap is drawn in metres.
A square of the video is therefore the same square on the minimap, and a
player can be found by counting squares from a pitch line.

- The grid is drawn once into the empty minimap, under the pitch markings
  and the dots.
- 1 px wide, the same yellow as in the video, blended in at 35 %
  (`MINIMAP_GRID_OPACITY`): readable, but the dots and the white markings
  stay in front.
- With `DRAW_GRID = False` neither the video nor the minimap has a grid.
- `viewer.py` draws its minimap with the same function and shows the grid
  as well.

As in the video, the last row of squares is only 3 m deep (65 to 68 m), the
grid starts at the left far corner.

### Result

- `outputs/118575_latest.mp4`: 4096 x 1720, 25 fps, 3000 frames, H.264 at
  CRF 23 (not versioned). It replaces the video without the grid on the
  minimap.
- `outputs/118575_latest_frame.jpg`: frame 1500 of the new video
  (versioned).

The grid does not make the positions more accurate. A dot and the foot
point of its box lie in the same square because both views use the same
calibration; the error of that calibration (median position error 1.36 m
against the reference, more on the far side) is in both views alike. All
positions are approximate.

---

## 2026-12-02 — Steadier dots on the minimap

**Goal:** the dots of the minimap moved in small waves, most visibly while a
player runs. Find the cause and remove it from the picture.

### Cause (measured on `movement.csv`, GT boxes)

The clip was cut into 4 s windows per track (660 windows) and the movement of
the box was split by frequency.

| Speed class | Bottom of the box, 1.5-4 Hz (px RMS) | Strongest frequency (Hz) | Bottom of the box, above 4 Hz (px RMS) |
|---|---|---|---|
| standing, below 0.5 m/s | 0.23 | - | 0.24 |
| walking, 0.5-2 m/s | 0.44 | 1.75 | 0.39 |
| jogging, 2-4 m/s | 0.73 | 2.12 | 0.61 |
| running, above 4 m/s | 1.08 | 3.25 | 0.92 |

Three things add up:

1. **Steps.** The bottom of the box moves up and down with every step. The
   movement grows with the speed and its frequency rises from 1.75 Hz
   (walking) to 3.25 Hz (running), which is the step rate.
2. **Box noise.** A part of about the same size lies above 4 Hz and has
   nothing to do with steps: the boxes are whole pixels and move a little
   from frame to frame.
3. **Perspective.** One pixel of depth is up to half a metre on the far
   side, so the wobble is 2 to 3 times larger across the pitch (`y_m`) than
   along it (`x_m`): 0.25 m RMS in the far strip, 0.12 m near the camera
   (1.5-4 Hz, moving players).

The minimap showed `x_m_smooth`, `y_m_smooth`, the 5-frame mean. Five frames
(0.2 s) remove the noise above 4 Hz but let most of the step movement pass:
of 0.28 m RMS wobble in the raw positions (depth, above 1.5 Hz), 0.15 m was
still in the picture.

### What was compared

Every candidate is the position that the minimap would show. Wobble = what
is left above 1.5 Hz in depth (moving players). Path = length of the line a
dot draws against the reference distance. Position error against the
reference positions of the dataset. Shift = how far a dot moves away from
the 5-frame mean while its player runs.

| Shown position | Wobble (m RMS) | Path (%) | Position error, median (m) | Shift while running, p99 (m) |
|---|---|---|---|---|
| 5-frame mean (before) | 0.147 | +38.3 | 1.348 | - |
| 13-frame mean (0.52 s) | 0.041 | +7.9 | 1.340 | 0.75 |
| 19-frame mean (0.76 s) | 0.031 | +2.3 | 1.337 | 0.89 |
| 25-frame mean (1 s) | 0.026 | -0.8 | 1.335 | 1.01 |
| **low-pass 1 Hz, forwards and backwards** | **0.018** | **+4.0** | **1.340** | **0.69** |
| low-pass 0.6 Hz | 0.003 | -0.9 | 1.336 | 0.89 |
| lowest box bottom of 9 frames, then 5-frame mean | 0.103 | +18.4 | 1.677 | 2.22 |

- The low-pass at 1 Hz leaves less wobble than the 13-frame mean, draws a
  shorter path and moves the dots less. The cut-off has a reason: the steps
  lie at 1.75 Hz and above, a player's change of place is slower.
- No smoothing makes the position error against the reference worse.
- Taking the lowest point of the box bottom (the moment a foot is on the
  ground) does not help: the position error rises from 1.35 m to 1.68 m.

### Change (`src/draw_boxes_video.py`, `add_shown_position()`)

The minimap now shows `x_m`, `y_m` filtered with a second-order Butterworth
low-pass at `MINIMAP_LOWPASS_HZ = 1.0`, run forwards and backwards
(`scipy.signal.filtfilt`), per track. A gap (`gap_flag`) starts a new piece,
as in `movement.py`.

- **For the picture only.** `movement.csv`, speed and distance are not
  changed; they keep `smooth_frames` and the 1 s speed window, and the
  validation numbers stay as they are.
- `viewer.py` reads the same positions and shows the steadier dots too. The
  values on its card do not change.
- The trails in the video are drawn in pixels with the 5-frame mean and are
  not changed.

### Result

| | Before (5-frame mean) | Now (low-pass 1 Hz) |
|---|---|---|
| Wobble above 1.5 Hz, depth (m RMS) | 0.147 | 0.018 |
| Path of a dot against the reference distance (%) | +38.3 | +4.0 |
| Position error, median / p95 (m) | 1.348 / 3.157 | 1.340 / 3.137 |

A dot now stands 0.08 m (median) from its earlier place, 0.57 m at p99. The
44 rows with more than 1.2 m are places where the box itself jumps in one
frame (for example track 5 at frame 1800: the bottom of the box drops by
23 px and comes back); the 5-frame mean followed the jump, the low-pass
does not.

`outputs/118575_latest.mp4` and `outputs/118575_latest_frame.jpg` were
rendered again (same format as before).

### Limits

- The filter looks about half a second ahead as well as back. This is fine
  for a recorded clip; a live picture would need a one-sided filter and
  would show the dots late.
- Sharp turns are rounded slightly.
- The dots look steadier, they are not more accurate: the error of the
  calibration is unchanged. All positions are approximate.
- The comparison was run with scratch scripts that are not versioned.

## 2026-12-05 — Heat maps and pitch zones

**Goal:** show where the players spent the time of the clip: a heat map per
team and per player, and the share of the time in nine pitch zones. Both are
built on the metric positions of `movement.csv`; nothing is measured again.

### Command

```
python src/heatmap.py        all figures and zones.csv
python src/heatmap.py 13     only the large figure of track 13
```

It needs `outputs/movement/118575_gt/movement.csv` and, for the teams, the
same two files as the minimap (`id_map.csv`, the dataset metadata).

### Method

- **Input rows:** `x_m_smooth`, `y_m_smooth` of the rows with `on_pitch = 1`:
  65,798 of 66,000 rows. The 202 rows with `on_pitch = 0` stay in
  `movement.csv` and are only left out here. Every row is one frame, so it
  counts 1 / 25 s = 0.04 s.
- **Heat map:** the pitch and 4 m around it (the area of the minimap) are cut
  into cells of 1 m x 1 m, 113 x 76 cells. The time of a row goes to the cell
  of its position, then the grid is blurred with a Gaussian of 2 m
  (`BLUR_M`). A cell holds seconds, and the cells of a player add up to that
  player's time on the pitch.
- **Why 2 m:** the positions are 1.36 m (median) from the reference of the
  dataset, so a single cell is finer than what is known. The blur spreads a
  position over about that uncertainty and still keeps the lane of a player
  visible.
- **Zones:** 3 x 3 equal zones, 35 m along the pitch and 22.67 m across it.
  They are named as the team sees them: defence, middle, attack and left,
  centre, right. A team defends the half in which its goalkeeper stands
  (mean `x_m`): Team A's goalkeeper (track 21) stands at 95.6 m, so Team A
  attacks to the left; Team B's (track 20) at 17.9 m, so Team B attacks to
  the right. For the team that attacks to the left both zone indexes are
  reversed. A position up to 2 m outside the lines counts for the nearest
  zone.
- **Team values** use the 10 outfield players. The goalkeeper stands in a few
  cells and would be the only dark spot of a team heat map.
- **Colour:** one colour per team, the same blue and orange as on the
  minimap, from the light surface (no time) to a dark step (most time). The
  small maps of the players each have their own scale, because a player who
  stands still and one who covers the pitch differ too much for one scale.

### Outputs (`outputs/heatmaps/`)

| File | Content |
|---|---|
| `team_a.png`, `team_b.png` | heat map of the 10 outfield players of the team together |
| `team_a_players.png`, `team_b_players.png` | one small heat map per player, from the own goal to the attack |
| `zones.png` | share of the time per zone, both teams side by side |
| `zones.csv` | one row per track: team, position, seconds on the pitch, share of the 9 zones (%) |
| `player_<id>.png` | only on request: heat map and zone shares of one player |

### Result (120 s clip, 22 tracks)

Share of the time of the outfield players per zone (%), as the team sees it:

| Team A (attacks left) | left | centre | right | sum |
|---|---|---|---|---|
| defence | 0.1 | 19.5 | 26.9 | 46.5 |
| middle | 4.3 | 20.6 | 22.5 | 47.4 |
| attack | 1.3 | 4.6 | 0.0 | 5.9 |

| Team B (attacks right) | left | centre | right | sum |
|---|---|---|---|---|
| defence | 0.5 | 7.5 | 1.5 | 9.5 |
| middle | 32.8 | 23.3 | 3.8 | 59.9 |
| attack | 20.6 | 9.5 | 0.5 | 30.6 |

- In these two minutes the play is in Team A's half and on the far side of
  the pitch: 73 % (Team A) and 81 % (Team B) of the outfield positions lie in
  the far half. Team A's right is Team B's left, and both hold the largest
  shares.
- Team B spends 31 % of the time in its attacking third, Team A 6 %.
- Both goalkeepers are in their own `defence centre` zone for 100 % of the
  time.
- The darkest cell of a team map holds 1.35 s (Team A) and 1.51 s (Team B)
  of player time.

### Checks

- **Zones against a second computation:** the 22 x 9 shares were computed
  again with plain comparisons of `x_m`, `y_m` against the zone borders; all
  198 values agree, and every row of `zones.csv` adds up to 100 %.
- **Time is kept:** the heat grid of all players holds 2628 of 2632
  player-seconds; the rest is blurred over the edge of the grid. The largest
  loss for one player is 1.0 %.
- **Orientation:** the full backs and wide midfielders lie on their own side
  or in the centre, never on the opposite side (for example track 13, RB of
  Team A, 94 % right; track 22, LB of Team B, 89 % left). The darkest cell of
  goalkeeper 21 lies in the right goal area at mid-width.

### Limits

- **Two minutes are a path, not a habit.** A heat map of a whole half shows
  where a player usually is; here it shows where the play went in this clip.
  The figures must be read that way.
- The positions keep the error of the calibration (median 1.36 m, larger on
  the far side). A zone border is a sharp line and the positions are not:
  a player near a border can be counted on either side.
- The zones are equal parts of the pitch, not tactical areas.
- All values are approximate.
