"""Draw tracked boxes, foot points, trails, the pitch grid and a minimap on the clip (v6).

v1 drew only the ground truth. v2 made the drawing generic: any table with
the columns `frame, track_id, x, y, w, h` (pixels, top-left origin, frame
0-based) can be drawn, so the ground truth and the tracker output
(`tracks.csv`) go through the same code and look the same. v3 adds the foot
point (a small filled dot, the point that later goes to the pitch) and
chooses the table with one constant, SOURCE. v4 draws the last few seconds
of every foot point as a fading trail, read from movement.py's output, so
movement and its jitter can be seen in the video. v5 draws the 5 m pitch grid
and the pitch markings of the calibration into every frame, under the trails
and the boxes. The grid is computed once, because the camera does not move.
v6 adds a panel under the video with a minimap: the pitch seen from above,
one dot per player at its metric position (movement.py), blue and orange by
team, with the track ID written in the dot. The shown positions are low-pass
filtered, so the dots do not wobble with every step of a player. The video
itself is not covered.
The minimap is drawn by one function (draw_minimap) that only needs the
positions of a frame, so later stages can reuse it.

Every ID keeps one colour for the whole video and shows its number above
the box, so a viewer can follow one player. The GT is read with
evaluate_tracking.load_ground_truth() and its foot points come from
track.foot_point(), so the GT reader and the foot point formula each exist
once.
"""

import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from calibrate import load_field_config, pitch_lines, pitch_to_pixel
from evaluate_tracking import load_ground_truth
from select_roi import load_roi
from track import add_foot_columns

# --- Settings -------------------------------------------------------------
# The project continues on the ground truth boxes and IDs, so "gt" is the
# default; "tracking" (ROI run's tracks.csv) is kept for comparison.
SOURCE = "gt"                    # "gt" or "tracking"
VIDEO_PATH = "data/SoccerTrackv2/mot/118575.mp4"
GT_PATH = "data/SoccerTrackv2/mot/118575_gt.txt"
RUN_NAME = "118575_yolo11m_botsort_roi"   # tracking run whose tracks.csv is drawn
TRACKS_PATH = f"outputs/tracking/{RUN_NAME}/tracks.csv"
ROI_PATH = "data/roi/118575_roi.json"
# The GT video is the project's current result video; every new stage
# overwrites it. The tracker video stays in its run folder for comparison.
OUTPUT_PATHS = {"gt": "outputs/118575_latest.mp4",
                "tracking": f"outputs/tracking/{RUN_NAME}/118575_tracks.mp4"}
FRAME_IMAGE_PATH = "outputs/118575_latest_frame.jpg"   # middle frame of the current video
DRAW_ROI_OUTLINE = True          # thin yellow ROI polygon
DRAW_FOOT_POINT = True           # small filled dot at the foot point
ROI_COLOR = (0, 255, 255)        # BGR yellow
FOOT_RADIUS = 4                  # px; visible at 4096 px width, smaller than a player
LINE_WIDTH = 2
FONT_SCALE = 0.7
INVALID_COLOR = (128, 128, 128)   # rows with is_valid = False: grey and thin
H264_CRF = 23                     # ffmpeg quality; 23 is the usual default
# Foot point trails from movement.py; drawn only if the table exists.
DRAW_TRAILS = True
MOVEMENT_PATHS = {"gt": "outputs/movement/118575_gt/movement.csv"}
TRAIL_SECONDS = 3.0              # length of the trail behind each player
USE_SMOOTH = True                # smooth_x/smooth_y (True) or raw foot_x/foot_y
TRAIL_FADE_STEPS = 4             # opacity levels; each costs one blend of the frame
# Pitch grid of the last calibration fit (config/homography.npz).
DRAW_GRID = True                 # 5 m grid and pitch markings
GRID_COLOR = (0, 255, 255)       # BGR yellow
MARKING_COLOR = (0, 0, 255)      # BGR red
GRID_OPACITY = 0.45              # the players stay visible through the lines
# Minimap panel under the video; needs the metric columns of movement.csv.
DRAW_MINIMAP = True
PANEL_HEIGHT = 640               # px added under the frame (kept even for H.264)
PANEL_COLOR = (32, 32, 32)       # BGR dark grey
MINIMAP_SCALE = 8                # px per metre; with the margin the pitch still fits into the panel
MINIMAP_MARGIN_M = 4             # shown around the pitch lines, for positions just outside
PITCH_COLOR = (58, 110, 48)      # BGR dark green
LINE_COLOR = (235, 235, 235)     # BGR near white: pitch markings of the minimap
# The grid of the video again on the minimap (same lines, same yellow), so a
# player can be found in the same square in both views. It is thin and faint:
# it only has to be readable, the dots and the markings stay in front.
MINIMAP_GRID_OPACITY = 0.35
# Positions shown on the minimap are low-pass filtered, for the picture only.
# Measured on the GT boxes: the bottom of a box moves up and down with every
# step, at 1.75 Hz (walking) to 3.25 Hz (running), and one pixel of depth is up
# to half a metre on the far side, so the dots wobbled. A player's real change
# of place is slower than a step, so the cut-off lies just below the steps.
MINIMAP_LOWPASS_HZ = 1.0
TEAM_COLORS = {"home": (214, 120, 42), "away": (52, 104, 235)}   # BGR blue, orange
TEAM_NAMES = {"home": "Team A", "away": "Team B"}                # shown in the legend
NO_TEAM_COLOR = (190, 190, 190)  # track without a team (no id_map.csv or metadata)
DOT_RADIUS = 12                  # px; large enough for a two-digit ID inside
SELECT_COLOR = (0, 255, 255)     # BGR yellow ring around a selected track
# Team of every track: track -> reference player (movement.py validate) -> team.
ID_MAP_PATH = "outputs/validation/118575/id_map.csv"
TEAMS_XML = "data/referans/raw/118575/118575_tracker_box_metadata.xml"


def id_color(track_id):
    """Fixed, well-separated BGR colour for a track ID.

    The hue walks around OpenCV's 0-179 hue wheel in steps of 37 (180 and 37
    share no factor), so neighbouring IDs get clearly different colours.
    """
    hsv = np.uint8([[[(track_id * 37) % 180, 220, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw_frame(img, rows, frame, title):
    """Draw one frame's rows and a counter '<title> frame N boxes K' top-left."""
    for row in rows.itertuples():
        x, y, w, h = int(row.x), int(row.y), int(row.w), int(row.h)
        if row.is_valid:
            color, width = id_color(row.track_id), LINE_WIDTH
        else:
            color, width = INVALID_COLOR, 1
        cv2.rectangle(img, (x, y), (x + w, y + h), color, width)
        cv2.putText(img, str(row.track_id), (x, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, 2)
        if DRAW_FOOT_POINT:
            cv2.circle(img, (round(row.foot_x), round(row.foot_y)), FOOT_RADIUS, color, -1, cv2.LINE_AA)
    n_valid = int(rows["is_valid"].sum())
    cv2.putText(img, f"{title}  frame {frame}  boxes {n_valid}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)


def load_grid():
    """Pitch grid and markings as pixel polylines, or None if DRAW_GRID is off.

    The lines are sampled densely in metres and mapped to pixels with the
    calibration, so they follow the curve of the panoramic image.
    """
    if not DRAW_GRID:
        return None
    pitch = load_field_config()
    length, width = float(pitch["pitch"]["length_m"]), float(pitch["pitch"]["width_m"])
    grid, marks = pitch_lines(pitch["landmarks"], length, width)
    to_pixels = lambda lines: [np.round(pitch_to_pixel(line)).astype(np.int32).reshape(-1, 1, 2) for line in lines]
    print(f"Grid             : {len(grid)} grid lines, {len(marks)} markings from the calibration")
    return {"grid": to_pixels(grid), "marks": to_pixels(marks)}


def draw_grid(img, grid):
    """Blend the grid (thin, yellow) and the pitch markings (red) into the frame."""
    overlay = img.copy()
    cv2.polylines(overlay, grid["grid"], False, GRID_COLOR, 1, cv2.LINE_AA)
    cv2.polylines(overlay, grid["marks"], False, MARKING_COLOR, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, GRID_OPACITY, img, 1 - GRID_OPACITY, 0, dst=img)


def load_trails(source):
    """Return {track_id: (frames, xy points)} from movement.csv, or None."""
    path = MOVEMENT_PATHS.get(source)
    if not DRAW_TRAILS or path is None or not Path(path).exists():
        print(f"Trails           : off (no movement table for {source!r})")
        return None
    cols = ["smooth_x", "smooth_y"] if USE_SMOOTH else ["foot_x", "foot_y"]
    table = pd.read_csv(path, usecols=["frame", "track_id", *cols]).sort_values("frame")
    print(f"Trails           : {path} ({cols[0]}, {cols[1]}), {TRAIL_SECONDS:g} s")
    return {tid: (g["frame"].to_numpy(), g[cols].to_numpy())
            for tid, g in table.groupby("track_id")}


def draw_trails(img, trails, frame, fps):
    """Draw the last TRAIL_SECONDS of every track: newest point large and opaque.

    Points are split into TRAIL_FADE_STEPS age bands. Each band is drawn on a
    copy of the frame and blended in with its own opacity, oldest band first,
    so a few blends give a smooth fade instead of one blend per point.
    """
    n = round(TRAIL_SECONDS * fps)
    for band in range(TRAIL_FADE_STEPS):          # 0 = oldest ... last = newest
        overlay = img.copy()
        for tid, (frames, xy) in trails.items():
            lo, hi = np.searchsorted(frames, [frame - n + 1, frame + 1])
            for f, (x, y) in zip(frames[lo:hi], xy[lo:hi]):
                fresh = 1 - (frame - f) / n        # 1 = current frame, -> 0 = oldest
                if min(int(fresh * TRAIL_FADE_STEPS), TRAIL_FADE_STEPS - 1) == band:
                    radius = max(1, round(FOOT_RADIUS * fresh))
                    cv2.circle(overlay, (round(x), round(y)), radius, id_color(tid), -1, cv2.LINE_AA)
        alpha = (band + 1) / TRAIL_FADE_STEPS
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)


def load_teams():
    """Return {track_id: (side, is_goalkeeper, position)}; empty if a file is missing.

    The dataset metadata lists every player with team and position, and
    id_map.csv (written by movement.py) links a GT track to one of these
    players. side is "home" (shown as Team A) or "away" (Team B); position
    is the short name of the metadata, for example "RB" or "GK".
    """
    if not (Path(ID_MAP_PATH).exists() and Path(TEAMS_XML).exists()):
        print("Teams            : off (id_map.csv or the dataset metadata is missing), dots are grey")
        return {}
    root = ET.parse(TEAMS_XML).getroot()
    side = {team.get("id"): team.get("side") for team in root.iter("team")}
    players = {player.get("id"): player for player in root.iter("player")}
    teams = {}
    for row in pd.read_csv(ID_MAP_PATH).itertuples():
        player = players.get(str(row.player_id))
        if player is not None:
            position = player.get("position")
            teams[row.track_id] = (side[player.get("teamId")], position == "GK", position)
    return teams


def to_minimap(points_m, scale=MINIMAP_SCALE):
    """Pitch metres (x, y) -> minimap pixels. Same orientation as the video:
    left goal on the left, camera-side touchline at the bottom."""
    return np.round((np.asarray(points_m, dtype=float) + MINIMAP_MARGIN_M) * scale).astype(np.int32)


def minimap_base(config, scale=MINIMAP_SCALE):
    """Empty minimap: green pitch, the grid of the video and the pitch markings, drawn once.

    The grid lines are the ones load_grid() maps into the video (pitch_lines),
    here drawn straight in metres, so square k of the video is square k here.
    """
    length, width = float(config["pitch"]["length_m"]), float(config["pitch"]["width_m"])
    w, h = to_minimap((length + MINIMAP_MARGIN_M, width + MINIMAP_MARGIN_M), scale)
    img = np.full((h, w, 3), PITCH_COLOR, np.uint8)
    grid, marks = pitch_lines(config["landmarks"], length, width)
    if DRAW_GRID:                           # no grid in the video, none here
        overlay = img.copy()
        cv2.polylines(overlay, [to_minimap(line, scale).reshape(-1, 1, 2) for line in grid], False, GRID_COLOR, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, MINIMAP_GRID_OPACITY, img, 1 - MINIMAP_GRID_OPACITY, 0, dst=img)
    cv2.polylines(img, [to_minimap(line, scale).reshape(-1, 1, 2) for line in marks], False, LINE_COLOR, 2, cv2.LINE_AA)
    return img


def add_shown_position(table, fps):
    """Add mx, my: the position (metres) that the minimap shows for every row.

    x_m and y_m are low-pass filtered at MINIMAP_LOWPASS_HZ. The filter runs
    forwards and backwards over the track (filtfilt), so the dot is not late,
    but it looks up to about half a second ahead: fine for a recorded clip.
    It is used for the picture only; speed and distance keep their own
    smoothing in movement.py.

    As in movement.py a gap (gap_flag) starts a new piece and the filter never
    reaches across it. A piece too short for the filter keeps its raw values.
    """
    b, a = butter(2, MINIMAP_LOWPASS_HZ / (fps / 2))
    shortest = 3 * max(len(a), len(b))              # filtfilt needs more rows than this
    steady = lambda s: filtfilt(b, a, s) if len(s) > shortest else s.to_numpy()
    table = table.sort_values(["track_id", "frame"]).reset_index(drop=True)
    pieces = [table["track_id"], table.groupby("track_id")["gap_flag"].cumsum().rename("piece")]
    table["mx"] = table.groupby(pieces)["x_m"].transform(steady)
    table["my"] = table.groupby(pieces)["y_m"].transform(steady)
    return table


def load_minimap(source, scale=MINIMAP_SCALE, dot_radius=DOT_RADIUS):
    """Everything the minimap needs, or None if it is off or the metric table is missing.

    `scale` (px per metre) and `dot_radius` are those of the video panel by
    default; viewer.py draws a smaller minimap with the same functions.
    """
    path = MOVEMENT_PATHS.get(source)
    if not DRAW_MINIMAP or path is None or not Path(path).exists():
        print(f"Minimap          : off (no movement table for {source!r})")
        return None
    cols = ["frame", "track_id", "x_m", "y_m", "gap_flag", "on_pitch"]
    table = add_shown_position(pd.read_csv(path, usecols=cols), video_info(VIDEO_PATH)[2])
    teams = load_teams()
    config = load_field_config()
    print(f"Minimap          : {path} (x_m, y_m, low-pass {MINIMAP_LOWPASS_HZ:g} Hz), {len(teams)} tracks with a team")
    return {"base": minimap_base(config, scale), "teams": teams, "by_frame": dict(list(table.groupby("frame"))),
            "scale": scale, "dot_radius": dot_radius,
            "pitch_size": f"{config['pitch']['length_m']:g} x {config['pitch']['width_m']:g} m"}


def minimap_dot(minimap, x_m, y_m):
    """Minimap pixel of a pitch position, moved inside the image so that the whole dot is visible."""
    edge = minimap["dot_radius"] + 4
    h, w = minimap["base"].shape[:2]
    x, y = np.clip(to_minimap((x_m, y_m), minimap["scale"]), edge, (w - edge, h - edge))
    return int(x), int(y)


def draw_minimap(minimap, frame, selected=None):
    """Return the minimap image of one frame: one dot per track with its ID inside.

    Only the current position is drawn, no trail: the trails are in the video
    above, and on the small pitch they hid the dots of players close together.
    Dot colour = team, white ring = goalkeeper, hollow dot = position flagged
    on_pitch = 0 by movement.py. `selected` (a track ID) gets a yellow ring;
    nothing is selected in the video, viewer.py uses it.
    """
    img = minimap["base"].copy()
    teams = minimap["teams"]
    color_of = lambda tid: TEAM_COLORS.get(teams.get(tid, (None, False))[0], NO_TEAM_COLOR)
    rows = minimap["by_frame"].get(frame)
    if rows is None:
        return img
    radius = minimap["dot_radius"]
    font_scale = 0.45 * radius / DOT_RADIUS                  # the ID stays inside a smaller dot
    for row in rows.itertuples():
        x, y = minimap_dot(minimap, row.mx, row.my)
        color = color_of(row.track_id)
        if row.on_pitch:
            cv2.circle(img, (x, y), radius, color, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (x, y), radius, PITCH_COLOR, -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), radius, color, 2, cv2.LINE_AA)
        if teams.get(row.track_id, (None, False))[1]:
            cv2.circle(img, (x, y), radius + 3, (255, 255, 255), 2, cv2.LINE_AA)
        if row.track_id == selected:
            cv2.circle(img, (x, y), radius + 7, SELECT_COLOR, 2, cv2.LINE_AA)
        label = str(row.track_id)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.putText(img, label, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_panel(width, minimap, frame, fps):
    """Panel under the video: the minimap in the middle, time on the left, the two teams on the right."""
    panel = np.full((PANEL_HEIGHT, width, 3), PANEL_COLOR, np.uint8)
    small = draw_minimap(minimap, frame)
    h, w = small.shape[:2]
    x0, y0 = (width - w) // 2, (PANEL_HEIGHT - h) // 2
    panel[y0:y0 + h, x0:x0 + w] = small

    def text(line, x, row, color=(255, 255, 255)):
        cv2.putText(panel, line, (x, y0 + 40 + 44 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

    left = x0 - 560
    text(f"Minimap: pitch from above, {minimap['pitch_size']}", left, 0)
    text("positions are approximate", left, 1, (190, 190, 190))
    text(f"time {frame / fps:.1f} s   frame {frame}", left, 3)
    right = x0 + w + 60
    for row, side in enumerate(("home", "away")):
        cv2.circle(panel, (right + DOT_RADIUS, y0 + 32 + 44 * row), DOT_RADIUS, TEAM_COLORS[side], -1, cv2.LINE_AA)
        text(TEAM_NAMES[side], right + 40, row)
    return panel


def video_info(path):
    """Return (width, height, fps, frame count) of a video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    info = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            round(cap.get(cv2.CAP_PROP_FPS), 2), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


def write_video(boxes, video_path, output_path, title, roi=None, frame_image_path=None,
                trails=None, grid=None, minimap=None):
    """Read the clip frame by frame, draw the boxes and write an mp4 of the same fps.

    `boxes` needs the columns frame, track_id, x, y, w, h, foot_x, foot_y. An
    optional `is_valid` column (from the GT reader) marks rows drawn grey;
    tables without it, like tracks.csv, are treated as all valid. `roi` (N x 2
    pixel polygon) is drawn as a thin outline when given. If
    `frame_image_path` is given, the middle frame is also saved as an image.
    `trails` (from load_trails) are drawn under the boxes, `grid` (from
    load_grid) under everything. With `minimap` (from load_minimap) a panel of
    PANEL_HEIGHT px is added under every frame, so the output is higher than
    the source by that amount.
    """
    if "is_valid" not in boxes.columns:
        boxes = boxes.assign(is_valid=True)
    width, height, fps, n_frames = video_info(video_path)
    size = (width, height + (PANEL_HEIGHT if minimap else 0))
    cap = cv2.VideoCapture(video_path)
    out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    by_frame = dict(list(boxes.groupby("frame")))
    empty = boxes.iloc[:0]
    frame = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if grid:
            draw_grid(img, grid)
        if trails:
            draw_trails(img, trails, frame, fps)
        draw_frame(img, by_frame.get(frame, empty), frame, title)
        if roi is not None and not grid:      # the grid already shows the pitch outline
            cv2.polylines(img, [roi], True, ROI_COLOR, 1, cv2.LINE_AA)
        if grid:
            cv2.putText(img, "pitch grid 5 m (approximate)", (20, 92),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        if minimap:
            img = np.vstack([img, draw_panel(width, minimap, frame, fps)])
        if frame_image_path and frame == n_frames // 2:
            cv2.imwrite(str(frame_image_path), img)
            print(f"Middle frame     : {frame_image_path}")
        out.write(img)
        frame += 1
    cap.release()
    out.release()
    print(f"Frames written   : {frame} ({size[0]} x {size[1]}, {fps:.2f} fps)")


def compress_with_ffmpeg(path):
    """Re-encode with H.264 if ffmpeg exists; OpenCV's mp4v files are very large."""
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found  : video left as written by OpenCV (mp4v)")
        return
    tmp = path.with_name(path.stem + "_h264.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
                    "-c:v", "libx264", "-crf", str(H264_CRF), "-an", str(tmp)], check=True)
    tmp.replace(path)
    print(f"Compressed (H.264): {path.stat().st_size / 1e6:.1f} MB")


def check_same_format(source_path, output_path, extra_height=0):
    """Fail if the output's width, fps or frame count differ from the source,
    or if its height is not the source height plus `extra_height` (the panel)."""
    src, dst = video_info(source_path), video_info(output_path)
    print(f"Source / output  : {src} / {dst}  (width, height, fps, frames)")
    expected = (src[0], src[1] + extra_height, src[2], src[3])
    if dst != expected:
        raise RuntimeError(f"Output video is {dst}, expected {expected}")


def draw_boxes(boxes, output_path, title, video_path=VIDEO_PATH, roi=None, frame_image_path=None,
               trails=None, grid=None, minimap=None):
    """Draw one box table on the clip, compress and check the result."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"{title:<17}: {len(boxes)} boxes, {boxes['track_id'].nunique()} IDs")
    write_video(boxes, video_path, output, title, roi, frame_image_path, trails, grid, minimap)
    compress_with_ffmpeg(output)
    check_same_format(video_path, output, PANEL_HEIGHT if minimap else 0)
    print(f"Saved to         : {output}")


def main(source=SOURCE):
    """Draw the table chosen by `source` ("tracking" or "gt") with the same function."""
    if source == "gt":
        boxes, frame_image = load_ground_truth(GT_PATH), FRAME_IMAGE_PATH
    elif source == "tracking":
        boxes, frame_image = pd.read_csv(TRACKS_PATH), None
    else:
        raise ValueError(f"SOURCE must be 'tracking' or 'gt', not {source!r}")
    if "foot_x" not in boxes.columns:   # the GT has no foot point; same formula as tracking
        boxes = add_foot_columns(boxes)
    roi = load_roi(ROI_PATH) if DRAW_ROI_OUTLINE else None
    draw_boxes(boxes, OUTPUT_PATHS[source], source, roi=roi, frame_image_path=frame_image,
               trails=load_trails(source), grid=load_grid(), minimap=load_minimap(source))


if __name__ == "__main__":
    main()
