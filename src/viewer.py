"""Player viewer: play the clip and show the values of one selected player (v1).

The clip plays like a live picture. A click on a player, in the video or on
the minimap, selects that player. The card on the right then shows what is
known about the player up to the current moment: speed now, distance so far,
top and mean speed so far, the speed of the last seconds and the time spent
in each speed zone. No later frame is used for these values. Only the
selected player has a card; a click on empty grass closes it.

Everything shown is read from movement.csv (movement.py). This program
computes nothing new: the values "so far" are the running sums of
movement.add_running_stats(), and the minimap is drawn by the functions of
draw_boxes_video.py.

Controls: left click = select a player, Esc = clear the selection,
space = pause / play, a / d (or left / right arrow) = 5 s back / forward,
q = quit.
"""

import time

import cv2
import numpy as np
import pandas as pd

from draw_boxes_video import (NO_TEAM_COLOR, SELECT_COLOR, TEAM_COLORS, TEAM_NAMES,
                              draw_minimap, load_minimap, minimap_dot)
from movement import SPEED_ZONES, add_running_stats
from select_roi import display_scale, shrink

# --- Settings -------------------------------------------------------------
VIDEO_PATH = "data/SoccerTrackv2/mot/118575.mp4"
MOVEMENT_CSV = "outputs/movement/118575_gt/movement.csv"
WINDOW = "Player viewer"
VIEW_WIDTH = 1920            # the view is composed at this width, then fitted to the screen
PANEL_HEIGHT = 470           # panel under the video: info, minimap, player card
MINIMAP_SCALE = 6            # px per metre on the minimap of the viewer
MINIMAP_DOT = 10             # dot radius on that minimap (px)
PANEL_COLOR = (32, 32, 32)   # BGR dark grey
TEXT_COLOR = (255, 255, 255)
MUTED_COLOR = (170, 170, 170)
SEEK_SECONDS = 5             # a / d jump this far
PICK_PX = 30                 # a click this close to a box (original pixels) still selects it
TRAIL_SECONDS = 3.0          # trail of the selected player in the video
CHART_SECONDS = 10           # the speed chart of the card shows the last 10 s
CHART_MAX_KMH = 36           # top of the speed chart (10 m/s)
ZONE_COLORS = [(245, 226, 205), (239, 182, 134), (229, 135, 57), (171, 92, 28), (107, 54, 13)]  # BGR, light to dark
FONT = cv2.FONT_HERSHEY_SIMPLEX
KEY_LEFT, KEY_RIGHT = 2424832, 2555904   # arrow keys as cv2.waitKeyEx returns them on Windows


def load_players():
    """Read movement.csv with the running statistics; return it per frame and per track."""
    df = add_running_stats(pd.read_csv(MOVEMENT_CSV)).sort_values(["track_id", "frame"])
    by_frame = dict(list(df.groupby("frame")))
    by_track = {tid: rows.reset_index(drop=True) for tid, rows in df.groupby("track_id")}
    return by_frame, by_track


def make_layout(frame_w, frame_h, minimap):
    """Positions of the parts of the view (all in view pixels)."""
    scale = VIEW_WIDTH / frame_w                       # original pixel -> view pixel
    video_h = round(frame_h * scale)
    map_h, map_w = minimap["base"].shape[:2]
    map_x, map_y = (VIEW_WIDTH - map_w) // 2, video_h + (PANEL_HEIGHT - map_h) // 2
    return {"scale": scale, "video_h": video_h, "height": video_h + PANEL_HEIGHT,
            "map": (map_x, map_y, map_w, map_h), "info_x": 40, "card_x": map_x + map_w + 50}


def team_color(teams, track_id):
    return TEAM_COLORS.get(teams.get(track_id, (None,))[0], NO_TEAM_COLOR)


def rows_so_far(track_rows, frame, n_frames=1):
    """The last `n_frames` rows of one track up to `frame` (empty before its first row)."""
    end = np.searchsorted(track_rows["frame"].to_numpy(), frame, side="right")
    return track_rows.iloc[max(end - n_frames, 0):end]


def draw_video(img, rows, by_track, frame, fps, selected, teams, layout):
    """The frame at view size with a thin box and the ID per player; the selected one in yellow with its trail."""
    s = layout["scale"]
    # INTER_LINEAR: several times faster than INTER_AREA here, which matters for playing at 25 fps.
    view = cv2.resize(img, (VIEW_WIDTH, layout["video_h"]), interpolation=cv2.INTER_LINEAR)
    if rows is None:
        return view
    for row in rows.itertuples():
        chosen = row.track_id == selected
        color = SELECT_COLOR if chosen else team_color(teams, row.track_id)
        p1, p2 = (round(row.x * s), round(row.y * s)), (round((row.x + row.w) * s), round((row.y + row.h) * s))
        cv2.rectangle(view, p1, p2, color, 2 if chosen else 1, cv2.LINE_AA)
        cv2.putText(view, str(row.track_id), (p1[0], p1[1] - 4), FONT, 0.6 if chosen else 0.4, color,
                    2 if chosen else 1, cv2.LINE_AA)
    if selected in by_track:
        trail = rows_so_far(by_track[selected], frame, round(TRAIL_SECONDS * fps))
        trail = trail[trail["frame"] > frame - TRAIL_SECONDS * fps]
        if len(trail) > 1:
            points = np.round(trail[["smooth_x", "smooth_y"]].to_numpy() * s).astype(np.int32)
            cv2.polylines(view, [points.reshape(-1, 1, 2)], False, SELECT_COLOR, 2, cv2.LINE_AA)
    return view


def put(img, text, x, y, size=0.7, color=TEXT_COLOR, bold=False):
    cv2.putText(img, text, (x, y), FONT, size, color, 2 if bold else 1, cv2.LINE_AA)


def draw_info(view, layout, frame, n_frames, fps, playing, shown_fps):
    """Left block of the panel: time, state and the controls."""
    x, y = layout["info_x"], layout["video_h"] + 50
    put(view, "Player viewer", x, y, 0.9, bold=True)
    put(view, f"time {frame / fps:5.1f} s of {n_frames / fps:.1f} s    frame {frame}", x, y + 50)
    put(view, ("playing" if playing else "paused") + f"    {shown_fps:.0f} frames/s shown", x, y + 85, color=MUTED_COLOR)
    put(view, "values up to the current time, approximate", x, y + 410, 0.5, MUTED_COLOR)
    for i, side in enumerate(("home", "away")):
        cv2.circle(view, (x + 10, y + 137 + 34 * i), 10, TEAM_COLORS[side], -1, cv2.LINE_AA)
        put(view, TEAM_NAMES[side], x + 34, y + 144 + 34 * i)
    help_lines = ["click: select a player (video or minimap)", "Esc: clear the selection",
                  "space: pause / play", f"a / d: {SEEK_SECONDS} s back / forward", "q: quit"]
    for i, line in enumerate(help_lines):
        put(view, line, x, y + 240 + 30 * i, 0.55, MUTED_COLOR)


def draw_speed_chart(view, x, y, w, h, history, frame, fps):
    """Speed of the last CHART_SECONDS as a line; the zone limits are thin grey lines."""
    cv2.rectangle(view, (x, y), (x + w, y + h), (70, 70, 70), 1)
    for _, limit in SPEED_ZONES[:-1]:
        ly = y + h - round(h * limit / CHART_MAX_KMH)
        cv2.line(view, (x, ly), (x + w, ly), (70, 70, 70), 1)
        put(view, f"{limit:g}", x + w + 6, ly + 4, 0.4, MUTED_COLOR)
    rows = history.dropna(subset=["speed_kmh"])
    if len(rows) > 1:
        px = x + w - (frame - rows["frame"].to_numpy()) / (CHART_SECONDS * fps) * w     # now = right edge
        py = y + h - np.clip(rows["speed_kmh"].to_numpy() / CHART_MAX_KMH, 0, 1) * h
        points = np.round(np.stack([px, py], axis=1)).astype(np.int32)
        cv2.polylines(view, [points.reshape(-1, 1, 2)], False, SELECT_COLOR, 2, cv2.LINE_AA)
    put(view, f"speed, last {CHART_SECONDS} s (km/h)", x, y - 8, 0.5, MUTED_COLOR)


def draw_zone_bar(view, x, y, w, row):
    """Share of the time so far in each speed zone, as one bar with a legend."""
    seconds = np.array([getattr(row, f"zone_s_{i}") for i in range(len(SPEED_ZONES))])
    total = seconds.sum()
    put(view, "time in speed zones so far", x, y - 8, 0.5, MUTED_COLOR)
    left = x
    for i, share in enumerate(seconds / total if total > 0 else seconds):
        right = x + round(w * (seconds[:i + 1].sum() / total)) if total > 0 else x
        if right > left:
            cv2.rectangle(view, (left, y), (right, y + 18), ZONE_COLORS[i], -1)
        left = right
        name, limit = SPEED_ZONES[i]
        column, line = x + (i % 3) * 190, y + 42 + (i // 3) * 24
        cv2.rectangle(view, (column, line - 11), (column + 12, line + 1), ZONE_COLORS[i], -1)
        put(view, f"{name} {100 * share:.0f} %", column + 18, line, 0.48, MUTED_COLOR)
    cv2.rectangle(view, (x, y), (x + w, y + 18), (70, 70, 70), 1)


def draw_card(view, layout, by_track, frame, fps, selected, teams):
    """Right block of the panel: the values of the selected player up to the current frame."""
    x, y = layout["card_x"], layout["video_h"] + 50
    if selected not in by_track:
        put(view, "No player selected", x, y, 0.9, bold=True)
        put(view, "Click a player in the video or on the minimap.", x, y + 40, 0.6, MUTED_COLOR)
        return
    side, _, position = teams.get(selected, (None, False, None))
    cv2.circle(view, (x + 10, y - 9), 10, team_color(teams, selected), -1, cv2.LINE_AA)
    title = f"Player {selected}" + (f"   {TEAM_NAMES[side]}" if side else "") + (f"   {position}" if position else "")
    put(view, title, x + 34, y, 0.9, bold=True)
    history = rows_so_far(by_track[selected], frame, round(CHART_SECONDS * fps))
    if history.empty:
        put(view, "not in the picture yet", x, y + 40, 0.6, MUTED_COLOR)
        return
    row = history.iloc[-1]
    number = lambda value, unit, digits=1: "-" if pd.isna(value) else f"{value:.{digits}f} {unit}"
    lines = [("speed now", number(row.speed_kmh if row.frame == frame else np.nan, "km/h")),
             ("distance so far", number(row.dist_so_far_m, "m", 0)),
             ("top speed so far", number(row.top_speed_kmh, "km/h")),
             ("mean speed so far", number(row.mean_speed_kmh, "km/h"))]
    for i, (name, value) in enumerate(lines):
        put(view, name, x, y + 45 + 32 * i, 0.7, MUTED_COLOR)
        put(view, value, x + 260, y + 45 + 32 * i, 0.7, bold=(i == 0))
    history = history[history["frame"] > frame - CHART_SECONDS * fps]
    draw_speed_chart(view, x, y + 195, 500, 90, history, frame, fps)
    draw_zone_bar(view, x, y + 325, 500, row)


def compose(img, frame, n_frames, fps, state, players, minimap, layout):
    """Build the whole view of one frame: video on top, panel (info, minimap, card) below."""
    by_frame, by_track = players
    teams = minimap["teams"]
    video = draw_video(img, by_frame.get(frame), by_track, frame, fps, state["selected"], teams, layout)
    panel = np.full((PANEL_HEIGHT, VIEW_WIDTH, 3), PANEL_COLOR, np.uint8)
    view = np.vstack([video, panel])
    map_x, map_y, map_w, map_h = layout["map"]
    view[map_y:map_y + map_h, map_x:map_x + map_w] = draw_minimap(minimap, frame, state["selected"])
    draw_info(view, layout, frame, n_frames, fps, state["playing"], state["shown_fps"])
    draw_card(view, layout, by_track, frame, fps, state["selected"], teams)
    return view


def pick_player(x, y, frame, players, minimap, layout):
    """Answer a click at view pixel (x, y): (True, track ID or None) in the video or on the
    minimap, (False, None) elsewhere in the panel, where a click changes nothing."""
    rows = players[0].get(frame)
    map_x, map_y, map_w, map_h = layout["map"]
    if y < layout["video_h"]:
        if rows is None:
            return True, None
        px, py = x / layout["scale"], y / layout["scale"]            # original pixels
        bx, by, bw, bh = (rows[c].to_numpy() for c in ("x", "y", "w", "h"))
        # Distance from the click to each box (0 inside), then to its centre to break ties.
        outside = np.hypot(np.maximum.reduce([bx - px, px - (bx + bw), np.zeros(len(bx))]),
                           np.maximum.reduce([by - py, py - (by + bh), np.zeros(len(bx))]))
        centre = np.hypot(bx + bw / 2 - px, by + bh / 2 - py)
        best = np.lexsort((centre, outside))[0]
        return True, (int(rows["track_id"].iloc[best]) if outside[best] <= PICK_PX else None)
    if map_x <= x < map_x + map_w and map_y <= y < map_y + map_h:
        dots = minimap["by_frame"].get(frame)
        if dots is None:
            return True, None
        distance = [np.hypot(*(np.array(minimap_dot(minimap, r.mx, r.my)) - (x - map_x, y - map_y)))
                    for r in dots.itertuples()]
        best = int(np.argmin(distance))
        return True, (int(dots["track_id"].iloc[best]) if distance[best] <= MINIMAP_DOT + 6 else None)
    return False, None


def main():
    minimap = load_minimap("gt", MINIMAP_SCALE, MINIMAP_DOT)
    if minimap is None:
        raise FileNotFoundError(f"{MOVEMENT_CSV} is missing: run python src/movement.py first")
    players = load_players()
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {VIDEO_PATH}")
    fps, n_frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    layout = make_layout(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), minimap)
    fit = display_scale(VIEW_WIDTH, layout["height"])       # view pixel -> window pixel (never above 1)
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x / fit, y / fit))               # back to view pixels

    # AUTOSIZE: the window shows the image 1:1, so a mouse position is an image pixel.
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    state = {"selected": None, "playing": True, "shown_fps": fps}
    ok, img = cap.read()
    frame = 0                                                # index of the frame in `img`
    print(f"Viewer           : {n_frames} frames at {fps:g} fps, window scale {fit:.2f}; q quits")
    while ok:
        start = time.perf_counter()
        view = compose(img, frame, n_frames, fps, state, players, minimap, layout)
        cv2.imshow(WINDOW, shrink(view, fit) if fit < 1 else view)
        spent_ms = (time.perf_counter() - start) * 1000
        key = cv2.waitKeyEx(max(1, round(1000 / fps - spent_ms)))    # keeps the clip at its own speed
        if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 27:                                        # Esc
            state["selected"] = None
        elif key == 32:                                      # space
            state["playing"] = not state["playing"]
        for x, y in clicks:
            hit, track_id = pick_player(x, y, frame, players, minimap, layout)
            if hit:
                state["selected"] = track_id
        clicks.clear()
        jump = {ord("a"): -1, ord("A"): -1, KEY_LEFT: -1, ord("d"): 1, ord("D"): 1, KEY_RIGHT: 1}.get(key)
        if jump:
            frame = int(np.clip(frame + jump * round(SEEK_SECONDS * fps), 0, n_frames - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, img = cap.read()
        elif state["playing"] and frame < n_frames - 1:
            ok, img = cap.read()
            frame += 1
        elif state["playing"]:
            state["playing"] = False                          # the clip is over: stay on the last frame
        if state["playing"]:
            state["shown_fps"] = 0.9 * state["shown_fps"] + 0.1 / max(time.perf_counter() - start, 1e-6)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
