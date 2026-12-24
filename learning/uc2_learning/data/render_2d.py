"""Render a clean 2D top-down GIF animation from a recorded Step 3 episode."""

from __future__ import annotations

import argparse
import io
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

from uc2_learning.data.replay import load_episode


def _load_scene_static(scene_name):
    """Fetch static boxes and goal for a known scenarios.py scene."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    test_dir = os.path.join(repo_root, "catkin_ws", "src", "unity_slam_example", "test")
    if test_dir not in sys.path:
        sys.path.insert(0, test_dir)
    try:
        import scenarios
        sc = scenarios.SCENES.get(scene_name, {})
        return list(sc.get("boxes", [])), sc.get("goal")
    except Exception:
        return [], None


def _compute_bounds(scene_name, static_boxes, goal, labels):
    if scene_name == "busy":
        return (-1.8, 17.8, -6.2, 6.2)
    xs = [0.0]
    ys = [0.0]
    if goal:
        xs.append(float(goal[0]))
        ys.append(float(goal[1]))
    for lbl in labels:
        rp = lbl.get("sim_robot_pose") or {}
        if "x" in rp:
            xs.append(float(rp["x"]))
            ys.append(float(rp["y"]))
        for a in lbl.get("actors") or []:
            xs.extend([a["x"] - a["hx"], a["x"] + a["hx"]])
            ys.extend([a["y"] - a["hy"], a["y"] + a["hy"]])
    for cx, cy, hx, hy in static_boxes:
        xs.extend([cx - hx, cx + hx])
        ys.extend([cy - hy, cy + hy])
    xmin, xmax = min(xs) - 1.0, max(xs) + 1.0
    ymin, ymax = min(ys) - 1.0, max(ys) + 1.0
    # Keep reasonable aspect ratio
    if ymax - ymin < 4.5:
        mid = (ymin + ymax) / 2.0
        ymin, ymax = mid - 2.25, mid + 2.25
    return (xmin, xmax, ymin, ymax)


def render_episode_gif(
    episode_dir,
    output_gif,
    title=None,
    stride=2,
    fps=15,
    dpi=110,
):
    """Render a recorded episode directory into a top-down 2D GIF."""
    meta, steps, labels = load_episode(episode_dir)
    scene_name = meta.get("scene", "unknown")
    static_boxes, goal = _load_scene_static(scene_name)
    if goal is None and steps:
        g = (steps[0].get("observation") or {}).get("goal")
        if g:
            goal = (g["x"], g["y"])

    xmin, xmax, ymin, ymax = _compute_bounds(scene_name, static_boxes, goal, labels)
    aspect = (xmax - xmin) / max(ymax - ymin, 1e-6)
    fig_w = 7.8
    fig_h = max(4.0, min(6.2, fig_w / max(aspect, 1.2) + 1.25))

    t0 = steps[0]["decision_sim_time"]
    indices = list(range(0, len(steps), max(1, int(stride))))
    if indices[-1] != len(steps) - 1:
        indices.append(len(steps) - 1)
    # Hold final frame briefly so viewer sees arrival
    frame_indices = indices + [indices[-1]] * int(fps * 0.8)

    trail_x = [float((lbl.get("sim_robot_pose") or {}).get("x", 0.0)) for lbl in labels]
    trail_y = [float((lbl.get("sim_robot_pose") or {}).get("y", 0.0)) for lbl in labels]

    title_str = title or f"Warehouse Replay: {scene_name}"
    frames = []

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.11, top=0.81)
    title_artist = fig.text(0.04, 0.94, title_str, ha="left", va="top", fontsize=12.0, fontweight="bold", color="#0f172a")
    stats_artist = fig.text(0.04, 0.865, "", ha="left", va="top", fontsize=9.2, color="#475569")
    badge_artist = fig.text(
        0.96, 0.935, "", ha="right", va="top", fontsize=9.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#dbeafe", edgecolor="#1e40af", linewidth=1.0),
    )

    for idx in frame_indices:
        step = steps[idx]
        lbl = labels[idx]
        sim_elapsed = step["decision_sim_time"] - t0
        rp = lbl.get("sim_robot_pose") or {}
        rx, ry, ryaw = float(rp.get("x", 0.0)), float(rp.get("y", 0.0)), float(rp.get("yaw", 0.0))
        rv = float(rp.get("vx", 0.0))
        cmd = step.get("command_stages") or {}
        out = step.get("outcome") or {}
        clear = out.get("clearance_m")
        guard_hit = bool(cmd.get("guard_intervened"))
        rev_hit = bool(cmd.get("reverse_limit_active"))
        waiting = bool(out.get("traffic_wait"))
        is_end = (idx == len(steps) - 1) and (meta.get("goal_result") == "succeeded")

        ax.clear()
        ax.set_facecolor("#f8fafc")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
        ax.set_xlabel("Warehouse X (metres)", fontsize=8.5, color="#475569")
        ax.set_ylabel("Y (m)", fontsize=8.5, color="#475569")
        ax.tick_params(labelsize=8, colors="#64748b")

        # Static shelves / walls
        for cx, cy, hx, hy in static_boxes:
            rect = patches.Rectangle(
                (cx - hx, cy - hy), 2 * hx, 2 * hy,
                facecolor="#64748b", edgecolor="#334155", linewidth=1.0, zorder=2
            )
            ax.add_patch(rect)

        # Goal marker
        if goal is not None:
            gx, gy = float(goal[0]), float(goal[1])
            g_ring = patches.Circle((gx, gy), 0.30, facecolor="#dcfce7", edgecolor="#16a34a", linewidth=2.0, zorder=3)
            ax.add_patch(g_ring)
            ax.plot(gx, gy, marker="*", markersize=11, color="#15803d", zorder=4)
            ax.text(gx, gy + 0.45, "GOAL", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#15803d", zorder=5)

        # Robot path trail so far
        ax.plot(trail_x[: idx + 1], trail_y[: idx + 1], color="#38bdf8", linewidth=2.0, alpha=0.75, zorder=3)

        # Moving carts / boxes
        for a in lbl.get("actors") or []:
            ax_c, ay_c, ahx, ahy = float(a["x"]), float(a["y"]), float(a["hx"]), float(a["hy"])
            rect = patches.Rectangle(
                (ax_c - ahx, ay_c - ahy), 2 * ahx, 2 * ahy,
                facecolor="#f87171", edgecolor="#991b1b", linewidth=1.3, zorder=5
            )
            ax.add_patch(rect)
            vx_a, vy_a = float(a.get("vx", 0.0)), float(a.get("vy", 0.0))
            if math.hypot(vx_a, vy_a) > 0.08:
                ax.arrow(
                    ax_c, ay_c, vx_a * 0.6, vy_a * 0.6,
                    head_width=0.14, head_length=0.16, fc="#7f1d1d", ec="#7f1d1d", zorder=6
                )

        # Robot color & status badge
        if is_end:
            r_fc, r_ec, status_txt, badge_bg, badge_fg = "#10b981", "#065f46", "ARRIVED", "#dcfce7", "#166534"
        elif guard_hit:
            r_fc, r_ec, status_txt, badge_bg, badge_fg = "#ef4444", "#7f1d1d", "SAFETY BRAKE", "#fee2e2", "#991b1b"
        elif waiting:
            r_fc, r_ec, status_txt, badge_bg, badge_fg = "#f59e0b", "#92400e", "YIELDING TO CART", "#fef3c7", "#92400e"
        elif rev_hit:
            r_fc, r_ec, status_txt, badge_bg, badge_fg = "#f97316", "#9a3412", "REVERSE LIMIT", "#ffedd5", "#9a3412"
        else:
            r_fc, r_ec, status_txt, badge_bg, badge_fg = "#2563eb", "#1e3a8a", "DRIVING", "#dbeafe", "#1e40af"

        robot_circle = patches.Circle((rx, ry), 0.25, facecolor=r_fc, edgecolor=r_ec, linewidth=1.8, zorder=7)
        ax.add_patch(robot_circle)
        ax.arrow(
            rx, ry, 0.26 * math.cos(ryaw), 0.26 * math.sin(ryaw),
            head_width=0.12, head_length=0.12, fc="white", ec="white", zorder=8
        )

        clear_str = f"{clear:.2f} m" if clear is not None and clear < 50 else "open"
        stats_artist.set_text(f"Time: {sim_elapsed:5.1f} s    •    Speed: {rv:+.2f} m/s    •    Clearance: {clear_str}")
        badge_artist.set_text(status_txt)
        badge_artist.set_color(badge_fg)
        badge_artist.get_bbox_patch().set_facecolor(badge_bg)
        badge_artist.get_bbox_patch().set_edgecolor(badge_fg)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        buf.seek(0)
        img = Image.open(buf).convert("RGB").quantize(colors=64, method=Image.FASTOCTREE, dither=Image.NONE)
        frames.append(img)
        buf.close()

    plt.close(fig)
    os.makedirs(os.path.dirname(os.path.abspath(output_gif)), exist_ok=True)
    duration_ms = int(round(1000.0 / fps))
    frames[0].save(
        output_gif,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved {output_gif} ({len(frames)} frames, {os.path.getsize(output_gif) / 1024:.0f} KB)")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render a 2D top-down GIF from a recorded episode.")
    parser.add_argument("episode_dir", help="Recorded episode directory")
    parser.add_argument("output_gif", help="Output GIF path")
    parser.add_argument("--title", default=None, help="Custom title for the animation header")
    parser.add_argument("--stride", type=int, default=2, help="Render every Nth 0.1 s step")
    parser.add_argument("--fps", type=int, default=15, help="Playback frames per second")
    parser.add_argument("--dpi", type=int, default=110, help="Frame DPI")
    args = parser.parse_args(argv)
    render_episode_gif(args.episode_dir, args.output_gif, args.title, args.stride, args.fps, args.dpi)


if __name__ == "__main__":
    main()
