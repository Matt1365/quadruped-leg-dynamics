"""Phase Q3 — the complete Go2: stand-up, trotting, speed ramp, turning and push recovery.

One continuous "tour" run and dedicated push-recovery runs are simulated with the model-based
controller in src/go2leg/quadruped.py; states are stored and the clips are rendered afterwards in
slow motion with follow cameras and foot trajectory traces.

Usage:  python scripts/q3_robot.py [--no-video]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from go2leg import model as M, quadruped as Q, render as R                       # noqa: E402

OUT = os.path.join(ROOT, "results", "q3")
FIG = os.path.join(ROOT, "results", "figures")
ANI = os.path.join(ROOT, "results", "animations")
for p in (OUT, FIG, ANI):
    os.makedirs(p, exist_ok=True)
VIDEO = "--no-video" not in sys.argv
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
LEGS = Q.LEGS
LEG_COL = {"FL": "C0", "FR": "C3", "RL": "C2", "RR": "C1"}
FEET = [f"{L}_foot" for L in LEGS]


class Sim:
    def __init__(self):
        self.m = M.robot()
        self.d = mujoco.MjData(self.m)
        Q.lying_state(self.m, self.d)
        self.c = Q.Go2Controller(self.m)
        self.rec = R.Recorder()
        self.geom = {L: self.m.geom(L).id for L in LEGS}
        self.floor = self.m.geom("floor").id
        self.grf, self.events = [], []

    def foot_forces(self):
        f = dict.fromkeys(LEGS, 0.0)
        inv = {g: L for L, g in self.geom.items()}
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            other = con.geom2 if con.geom1 == self.floor else con.geom1 if con.geom2 == self.floor else None
            if other in inv:
                ff = np.zeros(6)
                mujoco.mj_contactForce(self.m, self.d, i, ff)
                f[inv[other]] += ff[0]
        return [f[L] for L in LEGS]

    def run(self, T):
        for _ in range(int(round(T / self.m.opt.timestep))):
            self.c(self.m, self.d)
            self.rec(self.d)
            self.grf.append([self.d.time, *self.foot_forces()])

    def push(self, F, dur=0.1):
        self.events.append((self.d.time, F))
        self.d.xfrc_applied[1, :3] = F
        self.run(dur)
        self.d.xfrc_applied[1, :3] = 0

    def log(self):
        return np.array(self.c.log)


def fallen(d):
    Rb = d.xmat[1].reshape(3, 3)
    return d.qpos[2] < 0.2 or abs(Q.rpy(Rb)[0]) > np.radians(45) or abs(Q.rpy(Rb)[1]) > np.radians(45)


# -------------------------------------------------------------------------------------------------
def tour():
    s = Sim()
    c, d = s.c, s.d
    marks = {}
    s.run(0.6)
    marks["standup"] = d.time
    c.set_mode("standup", d.time)
    s.run(2.2)
    marks["trot"] = d.time
    c.start_walking(d.time)
    s.run(1.2)
    marks["ramp"] = d.time
    for k in range(40):                                   # speed ramp 0 -> 1.0 m/s in 2 s
        c.cmd.vx = 1.0 * (k + 1) / 40
        s.run(0.05)
    s.run(1.5)
    marks["slow"] = d.time
    for k in range(20):
        c.cmd.vx = 1.0 - 0.6 * (k + 1) / 20
        s.run(0.05)
    marks["turn"] = d.time
    c.cmd.yaw_rate = 1.0
    s.run(np.pi / 1.0)                                    # half a turn (180 deg)
    c.cmd.yaw_rate = 0.0
    marks["decel"] = d.time
    for k in range(20):
        c.cmd.vx = 0.4 * (1 - (k + 1) / 20)
        s.run(0.05)
    s.run(1.0)
    marks["stop"] = d.time
    c.stop_walking(d.time, d)
    s.run(1.5)
    marks["end"] = d.time
    return s, marks


def tour_figures(s, marks):
    L = s.log()
    t = L[:, 0]
    Rz = None
    fig, ax = plt.subplots(5, 1, figsize=(11, 11), sharex=True)
    # body-frame forward velocity
    yaw = L[:, 6]
    vfwd = np.cos(yaw) * L[:, 7] + np.sin(yaw) * L[:, 8]
    vcmd_f = np.cos(yaw) * L[:, 13] + np.sin(yaw) * L[:, 14]
    ax[0].plot(t, vcmd_f, "k--", lw=1, label="command")
    ax[0].plot(t, vfwd, color="C0", lw=1.2, label="forward speed")
    ax[0].set_ylabel("speed [m/s]"); ax[0].legend(fontsize=8, loc="upper left")
    ax[0].set_title("Go2 tour: stand-up, trot in place, speed ramp to 1 m/s, 180 deg turn, stop")
    ax[1].plot(t, L[:, 16], "k--", lw=1, label="command")
    ax[1].plot(t, L[:, 12], color="C2", lw=1.2, label="yaw rate")
    ax[1].set_ylabel("yaw rate [rad/s]"); ax[1].legend(fontsize=8, loc="upper left")
    ax[2].plot(t, L[:, 3], color="C4"); ax[2].set_ylabel("body height [m]")
    ax[3].plot(t, np.degrees(L[:, 4]), label="roll"); ax[3].plot(t, np.degrees(L[:, 5]), label="pitch")
    ax[3].set_ylabel("attitude [deg]"); ax[3].legend(fontsize=8, ncol=2)
    for k, Lg in enumerate(LEGS):                       # gait diagram
        st = L[:, 18 + k] > 0.5
        ax[4].fill_between(t, k + 0.1, k + 0.9, where=st, color=LEG_COL[Lg], step="mid", lw=0)
    ax[4].set_yticks(np.arange(4) + 0.5, LEGS); ax[4].set_ylabel("stance"); ax[4].set_xlabel("time [s]")
    for a in ax:
        for name, tm in marks.items():
            a.axvline(tm, color="0.6", lw=0.6)
    save(fig, "q3_tour.png")
    # top view: body path and footprints
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(L[:, 1], L[:, 2], "k-", lw=1.5, label="body path")
    G = np.array(s.grf)
    P = np.array(s.rec.qpos)
    m, dd = s.m, mujoco.MjData(s.m)
    for k, Lg in enumerate(LEGS):
        on = G[:, 1 + k] > 5
        start = np.where(on[1:] & ~on[:-1])[0][::1]
        pts = []
        for i in start:
            dd.qpos[:] = P[i + 1]
            mujoco.mj_kinematics(m, dd)
            pts.append(dd.geom_xpos[m.geom(Lg).id][:2].copy())
        pts = np.array(pts)
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=10, color=LEG_COL[Lg], label=f"{Lg} touchdowns")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Top view: body path and footholds (Raibert placement)"); ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    save(fig, "q3_path.png")
    # zoomed gait: foot forces in steady trot at 1 m/s
    t_a = marks["slow"] - 0.6
    k = (G[:, 0] > t_a) & (G[:, 0] < t_a + 0.6)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for j, Lg in enumerate(LEGS):
        ax.plot(G[k, 0], G[k, 1 + j], color=LEG_COL[Lg], label=Lg)
    ax.axhline(s.c.mass * 9.81 / 2, color="k", ls="--", lw=0.8, label="half weight")
    ax.set_xlabel("time [s]"); ax.set_ylabel("vertical foot force [N]")
    ax.set_title("Foot forces in a steady trot at 1 m/s (diagonal pairs alternate)")
    ax.legend(ncol=5, fontsize=8)
    save(fig, "q3_foot_forces.png")
    i1 = (t > marks["slow"] - 1.0) & (t < marks["slow"])
    i2 = (t > marks["turn"] + 1.0) & (t < marks["decel"])
    return {"speed_at_1ms_mean": float(vfwd[i1].mean()), "speed_at_1ms_std": float(vfwd[i1].std()),
            "yaw_rate_cmd": 1.0, "yaw_rate_mean": float(L[i2, 12].mean()),
            "roll_max_deg_trot": float(np.degrees(np.abs(L[t > marks["trot"] + 0.5, 4])).max()),
            "pitch_max_deg_trot": float(np.degrees(np.abs(L[t > marks["trot"] + 0.5, 5])).max()),
            "height_mean_walk": float(L[(t > marks["trot"]) & (t < marks["stop"]), 3].mean()),
            "heading_change_deg": float(np.degrees(L[-1, 6] - L[0, 6])),
            "standup_time_s": float(marks["trot"] - marks["standup"])}


def tour_videos(s, marks):
    m, rec = s.m, s.rec
    L = s.log()

    def over(title, slow):
        def f(d, i):
            Rb = d.xmat[1].reshape(3, 3)
            r = np.degrees(Q.rpy(Rb))
            vb = Rb.T @ d.qvel[:3]
            return (f"{title}\nslow motion x{slow}   t = {d.time:5.2f} s\n"
                    f"speed = {vb[0]:+.2f} m/s   yaw rate = {(Rb @ d.qvel[3:6])[2]:+.2f} rad/s\n"
                    f"height = {d.qpos[2]:.3f} m   roll {r[0]:+.1f}  pitch {r[1]:+.1f} deg")
        return f

    side = lambda d: np.degrees(Q.rpy(d.xmat[1].reshape(3, 3))[2]) + 75
    R.replay(m, rec, os.path.join(ANI, "q3_standup.mp4"), 0.3, marks["trot"] + 0.3, slowdown=1.5,
             camera=R.Camera(lookat=(0, 0, 0.15), distance=1.25, elevation=-15, az0=-150, az1=-60, follow_body="base"),
             overlay=over("Stand-up from lying", 1.5))
    R.replay(m, rec, os.path.join(ANI, "q3_trot.mp4"), marks["trot"], marks["slow"], slowdown=2.0,
             camera=R.Camera(lookat=(0, 0, 0.2), distance=1.3, elevation=-12, az0=side, follow_body="base"),
             overlay=over("Trot: in place, then speed ramp to 1.0 m/s", 2), trail_sites=FEET, trail_len=0.3)
    R.replay(m, rec, os.path.join(ANI, "q3_turn.mp4"), marks["turn"] - 0.3, marks["decel"] + 0.6, slowdown=1.5,
             camera=R.Camera(lookat=(0, 0, 0.1), distance=2.2, elevation=-42, az0=-120, az1=-40, follow_body="base"),
             overlay=over("Turning: 0.4 m/s with 1.0 rad/s yaw rate", 1.5), trail_sites=FEET, trail_len=1.5)


# -------------------------------------------------------------------------------------------------
def push_run(F, walking, t_push=1.5, t_after=3.0):
    s = Sim()
    s.run(0.6)
    s.c.set_mode("standup", s.d.time)
    s.run(2.2)
    if walking:
        s.c.start_walking(s.d.time)
    s.run(t_push)
    y0 = s.d.qpos[1]
    tp = s.d.time
    s.push(np.array([0.0, F, 0.0]))
    fell = False
    for _ in range(int(t_after / 0.1)):
        s.run(0.1)
        fell |= fallen(s.d)
    L = s.log()
    k = L[:, 0] >= tp
    return s, tp, {"force_N": F, "walking": walking, "fell": bool(fell),
                   "roll_max_deg": float(np.degrees(np.abs(L[k, 4])).max()),
                   "drift_m": float(np.abs(L[k, 2] - y0).max())}


def push_study():
    forces = np.arange(40, 341, 20)
    res = {"stand": [], "trot": []}
    for F in forces:
        for key, walk in (("stand", False), ("trot", True)):
            res[key].append(push_run(float(F), walk)[2])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for key, col in (("stand", "C3"), ("trot", "C0")):
        r = res[key]
        f = [x["force_N"] for x in r]
        rm = [x["roll_max_deg"] if not x["fell"] else np.nan for x in r]
        dr = [x["drift_m"] if not x["fell"] else np.nan for x in r]
        ax[0].plot(f, rm, "o-", color=col, label=f"{key} (recovered)")
        ax[1].plot(f, dr, "o-", color=col, label=key)
        fall = [x["force_N"] for x in r if x["fell"]]
        if fall:
            ax[0].axvline(min(fall), color=col, ls="--", lw=1, label=f"{key}: falls from {min(fall):.0f} N")
    ax[0].set_xlabel("lateral push, 0.1 s [N]"); ax[0].set_ylabel("max roll [deg]"); ax[0].legend(fontsize=8)
    ax[0].set_title("Push recovery: standing vs trotting")
    ax[1].set_xlabel("lateral push, 0.1 s [N]"); ax[1].set_ylabel("max lateral drift [m]"); ax[1].legend(fontsize=8)
    ax[1].set_title("Stepping absorbs the impulse")
    save(fig, "q3_push_study.png")
    return res


def push_videos():
    out = {}
    for name, F, walk, title in (("q3_push_trot", 220.0, True, "Push recovery while trotting: 220 N for 0.1 s"),
                                 ("q3_push_stand", 150.0, False, "Standing without stepping: 150 N for 0.1 s")):
        s, tp, info = push_run(F, walk)
        out[name] = info
        if not VIDEO:
            continue

        def ov(d, i, title=title):
            Rb = d.xmat[1].reshape(3, 3)
            r = np.degrees(Q.rpy(Rb))
            push = np.linalg.norm(d.xfrc_applied[1, :3])
            return (f"{title}\nslow motion x3   t = {d.time:5.2f} s\n"
                    f"push = {push:5.0f} N   roll = {r[0]:+6.1f} deg\n"
                    f"lateral velocity = {d.qvel[1]:+.2f} m/s")
        R.replay(s.m, s.rec, os.path.join(ANI, f"{name}.mp4"), tp - 0.4, tp + 1.8, slowdown=3.0,
                 camera=R.Camera(lookat=(0, 0, 0.18), distance=1.35, elevation=-10, az0=-20, az1=-20, follow_body="base"),
                 overlay=ov, trail_sites=FEET if walk else (), trail_len=0.4)
    return out


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


if __name__ == "__main__":
    s, marks = tour()
    summary = {"tour": tour_figures(s, marks), "marks": marks}
    print(json.dumps(summary["tour"], indent=1))
    if VIDEO:
        tour_videos(s, marks)
    summary["push_clips"] = push_videos()
    summary["push_study"] = push_study()
    st = summary["push_study"]
    for key in ("stand", "trot"):
        ok = [x["force_N"] for x in st[key] if not x["fell"]]
        summary[f"max_recovered_push_{key}_N"] = max(ok) if ok else 0
    print({k: v for k, v in summary.items() if k.startswith("max_")}, summary["push_clips"])
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
