"""Heat maps and pitch zones: where the players spent the time of the clip (v1).

Reads movement.csv (movement.py) and uses the smoothed metric positions
x_m_smooth, y_m_smooth of the rows with on_pitch = 1. Every row is one frame
of the clip, so a row counts 1 / fps seconds.

- Heat map: the pitch is cut into cells of CELL_M metres. The time of every
  row goes to the cell of its position, then the grid is blurred with a
  Gaussian of BLUR_M metres. A cell holds seconds, so the values of all the
  cells of a player add up to the time that player was on the pitch.
- Zones: the pitch is cut into 3 x 3 equal zones. Along the pitch they are
  named defence, middle and attack, across it left, centre and right, both as
  the team sees them. The side a team defends is the half
  in which its goalkeeper stands. The share of a zone is the part of the time
  on the pitch that a player spent in it.

    python src/heatmap.py        all figures and zones.csv in OUT_DIR

OUT_DIR holds the figures of both teams together and zones.csv; the figures
of one team are in its own folder (team_a, team_b), with one large figure
per player (player_<track id>.png).

Nothing is computed again here: the positions are those of movement.py and
keep its error (see the validation report). All values are approximate.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                   # writes the files, opens no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.ndimage import gaussian_filter

from calibrate import load_field_config, pitch_lines
from draw_boxes_video import MINIMAP_MARGIN_M, TEAM_COLORS, TEAM_NAMES, load_teams
from movement import CHART_GRID, CHART_INK, CHART_MUTED, CHART_SURFACE, video_fps_and_duration

# --- Settings -------------------------------------------------------------
VIDEO_PATH = "data/SoccerTrackv2/mot/118575.mp4"   # only the fps is read from here
MOVEMENT_CSV = "outputs/movement/118575_gt/movement.csv"
OUT_DIR = "outputs/heatmaps"
CELL_M = 1.0            # side of a heat map cell (metres)
# The positions are off by 1.36 m (median) against the reference of the
# dataset, so one cell is not a place a player can be pinned to. A blur of
# 2 m spreads every position over about that uncertainty; a wider one would
# hide the lane a player runs in.
BLUR_M = 2.0
ALONG_NAMES = ["defence", "middle", "attack"]   # equal parts along the pitch, from the own goal
ACROSS_NAMES = ["left", "centre", "right"]      # equal parts across the pitch, as the team sees them
ZONES_ALONG, ZONES_ACROSS = len(ALONG_NAMES), len(ACROSS_NAMES)
DARK_END = 0.45         # the darkest step of a colour scale: the team colour times this
SIDES = ("home", "away")
PLAYER_COLUMNS = 4      # small pitches per row in the figure of all players


def load_positions():
    """Rows of movement.csv with on_pitch = 1 as (track_id, x, y) plus the team of every track.

    Returns the table, {track_id: (side, is_goalkeeper, position)} and the
    seconds one row stands for. Rows with on_pitch = 0 are not deleted from
    movement.csv; they are only left out of the heat maps and the zones.
    """
    fps, _ = video_fps_and_duration(VIDEO_PATH)
    table = pd.read_csv(MOVEMENT_CSV, usecols=["frame", "track_id", "x_m_smooth", "y_m_smooth", "on_pitch"])
    used = table[table["on_pitch"] == 1].rename(columns={"x_m_smooth": "x", "y_m_smooth": "y"})
    teams = load_teams()
    print(f"Input            : {MOVEMENT_CSV} ({len(table)} rows, {table['track_id'].nunique()} tracks), "
          f"one row = {1 / fps:g} s")
    print(f"Rows used        : {len(used)} with on_pitch = 1; {len(table) - len(used)} rows left out")
    return used, teams, 1 / fps


def attack_directions(table, teams, length):
    """Return {side: +1 or -1}: +1 if the team attacks towards larger x_m (to the right in the video).

    A team defends the half in which its goalkeeper stands on average.
    """
    directions = {}
    for track_id, (side, is_goalkeeper, _) in teams.items():
        if is_goalkeeper:
            keeper_x = table.loc[table["track_id"] == track_id, "x"].mean()
            directions[side] = 1 if keeper_x < length / 2 else -1
            print(f"{TEAM_NAMES[side]:<17}: attacks to the {'right' if directions[side] == 1 else 'left'} "
                  f"(goalkeeper = track {track_id}, mean x_m {keeper_x:.1f})")
    return directions


def heat_grid(x, y, row_seconds, length, width):
    """Seconds per cell as a (rows, columns) array: row 0 = far side, column 0 = left, as in the video.

    The grid covers the pitch and MINIMAP_MARGIN_M around it, the same area
    as the minimap, so it can be laid over the minimap later.
    """
    m = MINIMAP_MARGIN_M
    x_edges = np.arange(-m, length + m + CELL_M / 2, CELL_M)
    y_edges = np.arange(-m, width + m + CELL_M / 2, CELL_M)
    counts, _, _ = np.histogram2d(y, x, bins=[y_edges, x_edges])
    return gaussian_filter(counts * row_seconds, BLUR_M / CELL_M, mode="constant")


def zone_seconds(x, y, direction, row_seconds, length, width):
    """Seconds per zone as an array [defence..attack, left..right], seen from the team.

    For a team that attacks to the right, defence is the left third of the
    pitch and its left side is the far touchline. A team that attacks to the
    left sees the pitch turned by half a circle, so both indexes are reversed.
    A position just outside the lines counts for the nearest zone.
    """
    along = np.clip((np.asarray(x) // (length / ZONES_ALONG)).astype(int), 0, ZONES_ALONG - 1)
    across = np.clip((np.asarray(y) // (width / ZONES_ACROSS)).astype(int), 0, ZONES_ACROSS - 1)
    if direction == -1:
        along, across = ZONES_ALONG - 1 - along, ZONES_ACROSS - 1 - across
    seconds = np.zeros((ZONES_ALONG, ZONES_ACROSS))
    np.add.at(seconds, (along, across), row_seconds)
    return seconds


def zone_table(table, teams, directions, row_seconds, length, width):
    """One row per track: team, position, seconds on the pitch and the share of every zone in percent."""
    rows = []
    for track_id, track in table.groupby("track_id"):
        side, _, position = teams[track_id]
        seconds = zone_seconds(track["x"], track["y"], directions[side], row_seconds, length, width)
        share = 100 * seconds / seconds.sum()
        row = {"track_id": track_id, "team": TEAM_NAMES[side], "position": position,
               "seconds_on_pitch": seconds.sum()}
        row.update({f"{a}_{b}": share[i, j] for i, a in enumerate(ALONG_NAMES) for j, b in enumerate(ACROSS_NAMES)})
        rows.append(row)
    return pd.DataFrame(rows)


def team_colormap(side):
    """One colour per team, light to dark: the chart surface for no time, a dark step of the team colour for the most."""
    blue, green, red = TEAM_COLORS[side]                    # OpenCV order
    colour = np.array([red, green, blue]) / 255
    return LinearSegmentedColormap.from_list(side, [to_rgb(CHART_SURFACE), colour, colour * DARK_END])


def draw_pitch(ax, config, zones=False):
    """Pitch markings over whatever is drawn in `ax`; far side at the top, camera side at the bottom.

    With `zones` the borders of the zones are added as dashed lines and the
    markings are drawn faint, because there the zones are the subject.
    """
    length, width = float(config["pitch"]["length_m"]), float(config["pitch"]["width_m"])
    _, markings = pitch_lines(config["landmarks"], length, width)
    for line in markings:
        ax.plot(line[:, 0], line[:, 1], color=CHART_INK, linewidth=0.7, alpha=0.3 if zones else 0.75)
    if zones:
        for x in np.arange(1, ZONES_ALONG) * length / ZONES_ALONG:
            ax.plot([x, x], [0, width], color=CHART_INK, linewidth=0.8, linestyle=(0, (4, 3)))
        for y in np.arange(1, ZONES_ACROSS) * width / ZONES_ACROSS:
            ax.plot([0, length], [y, y], color=CHART_INK, linewidth=0.8, linestyle=(0, (4, 3)))
    m = MINIMAP_MARGIN_M
    ax.set_facecolor(CHART_SURFACE)
    ax.set_xlim(-m, length + m)
    ax.set_ylim(width + m, -m)              # y downwards, as in the video
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(CHART_GRID)


def draw_heat(ax, grid, config, side, top):
    """Draw a heat grid under the pitch markings; `top` is the value of the darkest colour."""
    length, width = float(config["pitch"]["length_m"]), float(config["pitch"]["width_m"])
    m = MINIMAP_MARGIN_M
    image = ax.imshow(grid, extent=(-m, length + m, width + m, -m), cmap=team_colormap(side), vmin=0, vmax=top,
                      interpolation="bilinear")
    draw_pitch(ax, config)
    return image


def add_colorbar(fig, image, ax, label):
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label(label, color=CHART_MUTED, labelpad=10)
    bar.ax.tick_params(colors=CHART_MUTED, labelsize=9)
    bar.outline.set_edgecolor(CHART_GRID)


def direction_text(direction):
    return "attacks to the right" if direction == 1 else "attacks to the left"


def save_team_figure(table, teams, side, direction, row_seconds, config, path):
    """Heat map of the outfield players of one team together (the goalkeeper would be one dark spot)."""
    length, width = float(config["pitch"]["length_m"]), float(config["pitch"]["width_m"])
    outfield = [t for t, (s, is_goalkeeper, _) in teams.items() if s == side and not is_goalkeeper]
    rows = table[table["track_id"].isin(outfield)]
    grid = heat_grid(rows["x"], rows["y"], row_seconds, length, width)
    fig, ax = plt.subplots(figsize=(11, 6.6), facecolor=CHART_SURFACE)
    image = draw_heat(ax, grid, config, side, grid.max())
    add_colorbar(fig, image, ax, f"seconds per {CELL_M:g} m x {CELL_M:g} m cell, all players added")
    ax.set_title(f"{TEAM_NAMES[side]}: where the {len(outfield)} outfield players were ({direction_text(direction)})\n"
                 f"{len(rows) * row_seconds / len(outfield):.0f} s of the clip, positions approximate, "
                 f"blurred by {BLUR_M:g} m", color=CHART_INK, fontsize=11, loc="left")
    fig.savefig(path, dpi=130, facecolor=CHART_SURFACE, bbox_inches="tight")
    plt.close(fig)


def save_players_figure(table, teams, side, direction, row_seconds, config, path):
    """One small heat map per player of a team, ordered from the own goal to the attack.

    Every small map has its own colour scale (darkest = the cell where that
    player was longest), because a goalkeeper stands in a few cells and a
    midfielder covers hundreds: on one common scale only the goalkeeper
    would be visible.
    """
    length, width = float(config["pitch"]["length_m"]), float(config["pitch"]["width_m"])
    tracks = [t for t, (s, _, _) in teams.items() if s == side]
    depth = {t: direction * table.loc[table["track_id"] == t, "x"].mean() for t in tracks}
    tracks.sort(key=depth.get)                              # nearest to the own goal first
    n_rows = -(-len(tracks) // PLAYER_COLUMNS)
    fig, axes = plt.subplots(n_rows, PLAYER_COLUMNS, figsize=(3.4 * PLAYER_COLUMNS, 2.55 * n_rows),
                             facecolor=CHART_SURFACE)
    for ax, track_id in zip(axes.flat, tracks):
        rows = table[table["track_id"] == track_id]
        grid = heat_grid(rows["x"], rows["y"], row_seconds, length, width)
        draw_heat(ax, grid, config, side, grid.max())
        ax.set_title(f"Player {track_id}  {teams[track_id][2]}  {len(rows) * row_seconds:.0f} s",
                     color=CHART_INK, fontsize=10, loc="left")
    for ax in axes.flat[len(tracks):]:
        ax.axis("off")
    fig.suptitle(f"{TEAM_NAMES[side]}: where each player was ({direction_text(direction)}); darkest = the place "
                 f"where that player was longest\npositions approximate, blurred by {BLUR_M:g} m",
                 color=CHART_INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.99), h_pad=1.6)
    fig.savefig(path, dpi=130, facecolor=CHART_SURFACE)
    plt.close(fig)


def draw_zone_shares(ax, share, direction, side, config, top, fontsize):
    """Colour the zones by their share (percent) and write the share into every zone.

    `share` is [defence..attack, left..right] as the team sees it; here it is
    turned back into the picture, where the far side is at the top.
    """
    length, width = float(config["pitch"]["length_m"]), float(config["pitch"]["width_m"])
    in_picture = share.T if direction == 1 else share[::-1, ::-1].T        # [far..near, left..right of the picture]
    colours = team_colormap(side)
    ax.imshow(in_picture, extent=(0, length, width, 0), cmap=colours, vmin=0, vmax=top)
    for i in range(ZONES_ACROSS):
        for j in range(ZONES_ALONG):
            value = in_picture[i, j]
            # The label sits on a patch of the zone's own colour, so no pitch line runs through the number.
            ax.text((j + 0.5) * length / ZONES_ALONG, (i + 0.5) * width / ZONES_ACROSS, f"{value:.0f} %",
                    ha="center", va="center", fontsize=fontsize,
                    color=CHART_SURFACE if value > 0.55 * top else CHART_INK,
                    bbox={"facecolor": colours(value / top), "edgecolor": "none", "pad": 3})
    draw_pitch(ax, config, zones=True)


def zone_axis_labels(ax, direction, config):
    """Name the thirds under the pitch and the three lanes on its left, as the team sees them."""
    length, width = float(config["pitch"]["length_m"]), float(config["pitch"]["width_m"])
    for j, name in enumerate(ALONG_NAMES if direction == 1 else ALONG_NAMES[::-1]):
        ax.text((j + 0.5) * length / ZONES_ALONG, width + 2.5, name, ha="center", va="top", color=CHART_MUTED, fontsize=10)
    for i, name in enumerate(ACROSS_NAMES if direction == 1 else ACROSS_NAMES[::-1]):
        ax.text(-2.5, (i + 0.5) * width / ZONES_ACROSS, name, ha="right", va="center", rotation=90,
                color=CHART_MUTED, fontsize=10)
    ax.set_ylim(width + 9, -MINIMAP_MARGIN_M)
    ax.set_xlim(-9, length + MINIMAP_MARGIN_M)
    for side in ax.spines.values():
        side.set_visible(False)


def team_zone_share(zones, side):
    """Share of every zone in percent for the outfield players of a team together (weighted by their time)."""
    rows = zones[(zones["team"] == TEAM_NAMES[side]) & (zones["position"] != "GK")]
    columns = [f"{a}_{b}" for a in ALONG_NAMES for b in ACROSS_NAMES]
    seconds = rows[columns].mul(rows["seconds_on_pitch"], axis=0).sum() / 100
    return (100 * seconds / seconds.sum()).to_numpy().reshape(ZONES_ALONG, ZONES_ACROSS)


def save_zones_figure(zones, directions, config, path):
    """Both teams side by side: share of the time of the outfield players in every zone."""
    shares = {side: team_zone_share(zones, side) for side in SIDES}
    top = max(share.max() for share in shares.values())                # one scale for both teams
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9), facecolor=CHART_SURFACE)
    for ax, side in zip(axes, SIDES):
        draw_zone_shares(ax, shares[side], directions[side], side, config, top, fontsize=15)
        zone_axis_labels(ax, directions[side], config)
        ax.set_title(f"{TEAM_NAMES[side]} ({direction_text(directions[side])})", color=CHART_INK, fontsize=11, loc="left")
    fig.suptitle("Share of the time in each pitch zone, outfield players of a team together "
                 "(zones named as the team sees them; approximate)", color=CHART_INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130, facecolor=CHART_SURFACE)
    plt.close(fig)


def save_player_figure(track_id, table, teams, directions, zones, row_seconds, config, path):
    """Large figure of one player: heat map on the left, zone shares on the right."""
    length, width = float(config["pitch"]["length_m"]), float(config["pitch"]["width_m"])
    side, _, position = teams[track_id]
    rows = table[table["track_id"] == track_id]
    grid = heat_grid(rows["x"], rows["y"], row_seconds, length, width)
    row = zones[zones["track_id"] == track_id].iloc[0]
    share = np.array([[row[f"{a}_{b}"] for b in ACROSS_NAMES] for a in ALONG_NAMES])
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.9), facecolor=CHART_SURFACE)
    image = draw_heat(left, grid, config, side, grid.max())
    add_colorbar(fig, image, left, f"seconds per {CELL_M:g} m x {CELL_M:g} m cell")
    left.set_title(f"Heat map, blurred by {BLUR_M:g} m", color=CHART_INK, fontsize=11, loc="left")
    draw_zone_shares(right, share, directions[side], side, config, share.max(), fontsize=15)
    zone_axis_labels(right, directions[side], config)
    right.set_title("Share of the time in each zone", color=CHART_INK, fontsize=11, loc="left")
    fig.suptitle(f"Player {track_id}, {TEAM_NAMES[side]}, {position} ({direction_text(directions[side])}): "
                 f"{row['seconds_on_pitch']:.0f} s on the pitch (approximate)", color=CHART_INK, fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, facecolor=CHART_SURFACE)
    plt.close(fig)


def main():
    """Write the heat maps and the zone table: both teams in OUT_DIR, every player in the folder of the team."""
    table, teams, row_seconds = load_positions()
    if len(teams) < table["track_id"].nunique():
        raise FileNotFoundError("Every track needs a team: run python src/movement.py validate first (id_map.csv)")
    config = load_field_config()
    length, width = float(config["pitch"]["length_m"]), float(config["pitch"]["width_m"])
    directions = attack_directions(table, teams, length)
    zones = zone_table(table, teams, directions, row_seconds, length, width)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    for side in SIDES:
        name = TEAM_NAMES[side].lower().replace(" ", "_")   # "Team A" -> team_a
        save_team_figure(table, teams, side, directions[side], row_seconds, config, out_dir / f"{name}.png")
        save_players_figure(table, teams, side, directions[side], row_seconds, config, out_dir / f"{name}_players.png")
        team_dir = out_dir / name                           # one large figure per player of the team
        team_dir.mkdir(exist_ok=True)
        tracks = sorted(t for t, (s, _, _) in teams.items() if s == side)
        for track_id in tracks:
            save_player_figure(track_id, table, teams, directions, zones, row_seconds, config,
                               team_dir / f"player_{track_id}.png")
        print(f"{TEAM_NAMES[side] + ' players':<17}: {len(tracks)} figures in {team_dir}")
    save_zones_figure(zones, directions, config, out_dir / "zones.png")
    zones.round(1).to_csv(out_dir / "zones.csv", index=False)

    grid = heat_grid(table["x"], table["y"], row_seconds, length, width)
    print(f"Heat map grid    : {grid.shape[1]} x {grid.shape[0]} cells of {CELL_M:g} m, blur {BLUR_M:g} m; "
          f"{grid.sum():.0f} of {len(table) * row_seconds:.0f} player-seconds stay inside the grid after the blur")
    for side in SIDES:
        share = team_zone_share(zones, side)
        i, j = np.unravel_index(share.argmax(), share.shape)
        print(f"{TEAM_NAMES[side] + ' zones':<17}: most time in {ALONG_NAMES[i]} {ACROSS_NAMES[j]} ({share[i, j]:.0f} %); "
              f"defence / middle / attack = " + " / ".join(f"{v:.0f}" for v in share.sum(axis=1)) + " %")
    print(f"Outputs in       : {OUT_DIR} (team heat maps, zones.png, zones.csv, one folder per team with its "
          f"players; all values approximate)")


if __name__ == "__main__":
    main()
