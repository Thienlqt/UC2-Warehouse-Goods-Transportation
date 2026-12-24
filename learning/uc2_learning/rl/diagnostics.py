"""Headless validation traces and per-round plots."""
from collections import Counter
import gzip
import json
import math

import numpy as np
from uc2_learning.env.geometry import DT_DECISION
from uc2_learning.env.rewards import ArrivalChecker


class Trace:
    def __init__(self, env):
        self.goals = [env.get_goal_pose()]
        self.path = [env.get_robot_pose()]
        self.terms = Counter()
        self.idle = self.inside = self.reverse = self.rotation = 0
        self.distance_travelled = 0.
        self.reverse_m = 0.
        self.closest = math.dist(self.path[0][:2], self.goals[0][:2])
        self.tolerance = ArrivalChecker()
        self.aligned = False
        self.settle = 0
        self.minimum_clearance = math.inf
        self.guard_interventions = 0

    def record(self, env, info):
        pose = env.get_robot_pose()
        self.rotation += abs(pose[2] - self.path[-1][2])
        self.distance_travelled += math.dist(pose[:2], self.path[-1][:2])
        self.path.append(pose)
        if info["leg_complete"]:
            self.goals.append(env.get_goal_pose())
        self.terms.update(info["reward_components"])
        self.minimum_clearance = min(self.minimum_clearance, info["clearance"])
        self.guard_interventions += int(info["command"]["guard_intervened"])
        d = info["pos_error"]
        self.closest = min(self.closest, d)
        v, w = info["command"]["measured_velocity"]
        self.reverse_m += max(0., -v) * DT_DECISION
        tol = self.tolerance
        self.reverse += info["command"]["clipped_action"][0] < 0
        self.idle += d > tol.pos_tol and abs(v) <= tol.v_tol and abs(w) <= tol.w_tol
        self.inside += d <= tol.pos_tol
        self.aligned |= d <= tol.pos_tol and abs(info["yaw_error"]) <= tol.yaw_tol
        self.settle = max(self.settle, info["settle_count"])

    def finish(self, seed, scene, info):
        reason = info["terminal_reason"]
        failure = reason
        if reason == "time_limit" and len(self.goals) == 1:
            failure = "settling" if self.aligned else "heading" if self.inside else "approach"
        return dict(seed=seed, scene=scene, reason=reason, outcome=failure,
                    error=info["pos_error"], yaw=info["yaw_error"], reward=sum(self.terms.values()),
                    elapsed_s=info["elapsed_s"], distance_travelled=self.distance_travelled, reverse_m=self.reverse_m,
                    closest=self.closest, rotation_rad=self.rotation, idle_s=self.idle*DT_DECISION,
                    inside_s=self.inside*DT_DECISION, reverse_fraction=self.reverse/(len(self.path)-1),
                    max_settle=self.settle, reward_components=dict(self.terms))


def write_traces(folder, step, suite, controller, traces):
    with gzip.open(folder/"trajectories.jsonl.gz", "at") as out:
        for trace in traces:
            out.write(json.dumps(dict(step=step, suite=suite, controller=controller, **trace),
                                 allow_nan=False) + "\n")


def render(folder):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Circle
    from itertools import groupby

    with gzip.open(folder/"trajectories.jsonl.gz", "rt") as data, PdfPages(folder/"validation.pdf") as pdf:
        for key, group in groupby(map(json.loads, data), lambda r: (r["step"], r["suite"], r["controller"])):
            rows = list(group)
            fig, axes = plt.subplots(4, 5, figsize=(16, 12), layout="constrained")
            fig.suptitle(f"{key[0]:,} steps   /   {key[1]}   /   {key[2]}     •     "
                         "Blue path from start dot to cross, green goals with desired heading")
            for ax in axes.flat:
                ax.set_visible(False)
            for ax, row in zip(axes.flat, rows):
                ax.set_visible(True)
                p = np.asarray(row["path"])
                ax.plot(*p[:, :2].T, color="#176cab")
                ax.scatter(*p[0, :2], color="#176cab")
                ax.scatter(*p[-1, :2], marker="x", color="#db572b")
                for x, y, h in row["goals"]:
                    ax.add_patch(Circle((x,y), .25, color="#29a06c", alpha=.22))
                    ax.arrow(x,y,.2*math.cos(h),.2*math.sin(h),color="green",head_width=.06)
                ax.set_aspect("equal", adjustable="datalim")
                ax.set_title(f'{row["seed"]}   {row["outcome"]}', fontsize=10)
                ax.set_xlabel(f'Final {row["error"]:.2f} m   /   Best {row["closest"]:.2f} m')
            # Use remaining panels for the per-case diagnostics.
            fields = [("idle_s","Idle away (s)"), ("inside_s","Inside (s)"),
                      ("reverse_fraction","Reverse fraction"), ("rotation_rad","Rotation (rad)"),
                      ("yaw","Final heading error (rad)"), ("reward","Episode return")]
            for ax, (field, label) in zip(axes.flat[10:], fields):
                ax.set_visible(True)
                ax.tick_params(axis="x", labelrotation=90, labelsize=7)
                ax.bar([str(r["seed"]) for r in rows], [abs(r[field]) if field=="yaw" else r[field] for r in rows])
                ax.set_title(label)
            terms = sorted({term for r in rows for term in r["reward_components"]})
            means = [np.mean([r["reward_components"].get(term, 0.) for r in rows]) for term in terms]
            for ax in axes.flat[-4:]:
                ax.remove()
            ax = fig.add_subplot(axes[0,0].get_gridspec()[3,1:])
            ax.bar(terms, means, color=["#176cab" if m >= 0 else "#db572b" for m in means])
            ax.set_title("Mean reward contributions")
            ax.tick_params(axis="x", labelrotation=25, labelsize=8)
            pdf.savefig(fig)
            plt.close(fig)
