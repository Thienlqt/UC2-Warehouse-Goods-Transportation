"""Draw the same warehouse case side by side for the policy and reference."""
from collections import defaultdict
import gzip
import json
import math

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Rectangle
import numpy as np


def render_paths(folder):
    cases = defaultdict(dict)
    with gzip.open(folder/"trajectories.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            cases[row["step"], row["suite"], row["scene"], row["seed"]][row["controller"]] = row
    labels = {"ppo": "Scratch PPO", "direct": "Direct goal-seeking"}
    results = {"goal_reached": "Arrived", "contact": "Contact", "time_limit": "Timed out"}
    with PdfPages(folder/"validation.pdf") as pdf:
        for (step, suite, scene, seed), controllers in cases.items():
            fig, axes = plt.subplots(1, len(controllers), sharex=True, sharey=True, squeeze=False,
                                     figsize=(6*len(controllers), 4), layout="constrained")
            fig.suptitle(f"{scene.title()} · {suite} {seed} · {step:,} transitions")
            for ax, (controller, row) in zip(axes.flat, controllers.items()):
                path = np.asarray(row["path"])
                for x, y, hx, hy in row["boxes"]:
                    ax.add_patch(Rectangle((x-hx, y-hy), 2*hx, 2*hy, fc="#b88c5d", ec="#715134"))
                for x, y, hx, hy, vx, vy, _, travel in row["movers"]:
                    speed = math.hypot(vx, vy)
                    ax.plot([x, x+travel*vx/speed], [y, y+travel*vy/speed],
                            ls="--", color="#7c6a99", alpha=.65)
                    ax.add_patch(Rectangle((x-hx, y-hy), 2*hx, 2*hy, fc="#7c6a99", alpha=.35))
                gx, gy, yaw = row["goals"][0]
                ax.add_patch(Circle((gx, gy), .25, fc="#4daf85", alpha=.25))
                ax.arrow(gx, gy, .25*math.cos(yaw), .25*math.sin(yaw),
                         color="#187355", head_width=.08, length_includes_head=True)
                ax.plot(path[:, 0], path[:, 1], color="#176cab", lw=2)
                ax.scatter(*path[0, :2], marker="^", c="#18303f")
                ax.scatter(*path[-1, :2], marker="x", c="#c04825")
                ax.set_title(f'{labels[controller]} · {results[row["reason"]]} at {row["elapsed_s"]:.1f} s')
                ax.set_aspect("equal")
                ax.set_xlabel("X (m)")
                ax.set_ylabel("Y (m)")
                ax.grid(alpha=.2)
                ax.set_axisbelow(True)
            fig.supxlabel("Triangle = start    Cross = end    Green = goal pose    Dashed = cart route")
            pdf.savefig(fig)
            plt.close(fig)
