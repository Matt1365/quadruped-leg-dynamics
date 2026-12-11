"""Phase Q2 — motion modes of the Go2 leg: swing tracking, squat, vertical jump, continuous hopping.

Each mode is simulated with the real Go2 leg (MuJoCo model), its motor torque limits and a torque-speed
envelope, then plotted and filmed in slow motion with the foot trajectory traced in 3D.

Usage:  python scripts/q2_motions.py [--no-video]
Outputs: results/q2/*.json|csv, results/figures/q2_*.png, results/animations/q2_*.mp4|gif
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
from go2leg import kinematics as K, model as M, motions as G, render as R      # noqa: E402

OUT = os.path.join(ROOT, "results", "q2")
FIG = os.path.join(ROOT, "results", "figures")
ANI = os.path.join(ROOT, "results", "animations")
for p in (OUT, FIG, ANI):
    os.makedirs(p, exist_ok=True)
VIDEO = "--no-video" not in sys.argv
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
JN = ["hip", "thigh", "knee"]
JC = ["C2", "C1", "C4"]
PHASE_COL = {1: "#e8eef7", 2: "#fde2d2", 3: "#e3f2e1", 4: "#f2e6f7", 5: "#fff3c4"}
PHASE_NAME = {1: "crouch", 2: "push / thrust", 3: "flight", 4: "landing", 5: "compression"}

# side view of the right legs, slowly orbiting so the 3D shape of the motion is visible
SIDE = dict(lookat=(0.19, -0.14, 0.22), distance=0.95, elevation=-8, az0=70, az1=115)


def shade(ax, t, ph):
    """Background colour per controller phase."""
    ph = ph.astype(int)
    start = 0
    for i in range(1, len(t) + 1):
        if i == len(t) or ph[i] != ph[start]:
            if ph[start] in PHASE_COL:
                ax.axvspan(t[start], t[i - 1], color=PHASE_COL[ph[start]], lw=0)
            start = i


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
def swing():
    res = {}
    logs = {}
    for name, mb in (("computed torque", True), ("joint PD", False)):
        m = M.fixed_leg(height=0.6)
        d = mujoco.MjData(m)
        qa, va = M.leg_dofs(m)
        c = G.SwingTracker(m, model_based=mb)
        q0, qd0, _ = c.q_ref(0.0)
        d.qpos[qa], d.qvel[va] = q0, qd0
        for _ in range(int(2.0 / m.opt.timestep)):
            c(m, d)
        L = np.array(c.log)
        e = np.linalg.norm(L[:, 1:4] - L[:, 4:7], axis=1)
        logs[name] = (L, e)
        res[name] = {"err_max_mm": float(1e3 * e.max()), "err_rms_mm": float(1e3 * np.sqrt((e ** 2).mean())),
                     "tau_max_Nm": np.abs(L[:, 7:10]).max(0).round(2).tolist(),
                     "qd_max_rad_s": np.abs(L[:, 10:13]).max(0).round(2).tolist()}
    res["gait"] = {"period_s": 0.5, "duty": 0.5, "stride_m": 0.20, "lift_m": 0.09,
                   "foot_speed_in_stance_m_s": 0.20 / 0.25}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    L, e = logs["computed torque"]
    k = L[:, 0] > 1.0
    ax[0].plot(L[k, 1] - K.HIP[0], L[k, 3], "k--", lw=1.2, label="reference")
    ax[0].plot(L[k, 4] - K.HIP[0], L[k, 6], color="C0", lw=2, alpha=0.8, label="computed torque")
    Lp, ep = logs["joint PD"]
    ax[0].plot(Lp[k, 4] - K.HIP[0], Lp[k, 6], color="C3", lw=1.2, alpha=0.8, label="joint PD")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x from hip [m]"); ax[0].set_ylabel("z from hip [m]")
    ax[0].set_title("Foot path in the sagittal plane"); ax[0].legend(fontsize=8, loc="lower right")
    ax[1].plot(L[:, 0], 1e3 * e, color="C0", label="computed torque (own dynamics)")
    ax[1].plot(Lp[:, 0], 1e3 * ep, color="C3", label="joint PD")
    ax[1].set_yscale("log"); ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("foot error [mm]")
    ax[1].set_title("Tracking error"); ax[1].legend(fontsize=8)
    for j in range(3):
        ax[2].plot(L[:, 0], L[:, 7 + j], color=JC[j], label=JN[j])
    ax[2].set_xlabel("time [s]"); ax[2].set_ylabel("torque [N m]"); ax[2].set_title("Motor torques (computed torque)")
    ax[2].legend(fontsize=8, ncol=3)
    save(fig, "q2_swing.png")
    if VIDEO:
        m = M.fixed_leg(height=0.45)
        d = mujoco.MjData(m)
        qa, va = M.leg_dofs(m)
        c = G.SwingTracker(m)
        d.qpos[qa], d.qvel[va] = c.q_ref(0.0)[:2]
        over = lambda dd: ("Mode 1: swing-leg tracking (body fixed)\n"
                           f"slow motion x2    t = {dd.time:4.2f} s\n"
                           f"foot error = {1e3 * np.linalg.norm(G.gait_foot(dd.time) - K.fk(dd.qpos[qa])):4.1f} mm\n"
                           f"tau = [{dd.ctrl[0]:5.1f} {dd.ctrl[1]:5.1f} {dd.ctrl[2]:5.1f}] N m")
        R.record(m, d, c, 3.0, os.path.join(ANI, "q2_swing.mp4"), slowdown=2.0, overlay=over,
                 trail_site="FR_foot", trail_len=0.5,
                 camera=R.Camera(lookat=(0.19, -0.14, 0.25), distance=0.9, elevation=-6, az0=80, az1=125))
    return res


# ------------------------------------------------------------------------------------------------
def squat():
    m = M.rail_leg()
    d = mujoco.MjData(m)
    G.rail_start(m, d, 0.0, K.ik(G.foot_target(0.245)))
    s = G.Squat(m)
    T = 4.0
    if VIDEO:
        over = lambda dd: ("Mode 2: squat on the rail bench\n"
                           f"slow motion x1.5   t = {dd.time:4.2f} s\n"
                           f"body height = {dd.qpos[0]:.3f} m (ref {s.ref(dd.time)[0]:.3f})\n"
                           f"ground force = {s.grf(dd):5.1f} N")
        R.record(m, d, s, T, os.path.join(ANI, "q2_squat.mp4"), slowdown=1.5, overlay=over,
                 contact_forces=True, camera=R.Camera(**SIDE))
    else:
        for _ in range(int(T / m.opt.timestep)):
            s(m, d)
    L = np.array(s.log)
    t, k = L[:, 0], L[:, 0] > 1.0
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 7), sharex=True)
    ax[0].plot(t, L[:, -1], "k--", lw=1, label="reference")
    ax[0].plot(t, L[:, 1], color="C0", lw=2, label="body (hip) height")
    ax[0].set_ylabel("height [m]"); ax[0].legend(loc="upper right", fontsize=8)
    ax[0].set_title("Squat: 0.8 Hz, hip height 0.17-0.32 m, foot impedance + inverse-dynamics feed-forward")
    ax[1].plot(t, L[:, 3], color="C3"); ax[1].axhline(s.W, color="k", ls="--", lw=0.8)
    ax[1].set_ylabel("ground force [N]")
    for j in range(3):
        ax[2].plot(t, L[:, 7 + j], color=JC[j], label=JN[j])
    ax[2].set_ylabel("torque [N m]"); ax[2].set_xlabel("time [s]"); ax[2].legend(ncol=3, fontsize=8)
    save(fig, "q2_squat.png")
    return {"freq_Hz": 0.8, "height_range_ref_m": [0.17, 0.32],
            "height_range_sim_m": [float(L[k, 1].min()), float(L[k, 1].max())],
            "err_max_mm": float(1e3 * np.abs(L[k, 1] - L[k, -1]).max()),
            "tau_max_Nm": np.abs(L[:, 7:10]).max(0).round(2).tolist()}


# ------------------------------------------------------------------------------------------------
def jump():
    m = M.rail_leg()
    d = mujoco.MjData(m)
    G.rail_start(m, d, 0.0, K.ik(G.foot_target(0.27)))
    j = G.Jump(m)
    t_pre, T = 0.9, 2.3
    for _ in range(int(t_pre / m.opt.timestep)):
        j(m, d)
    if VIDEO:
        over = lambda dd: (f"Mode 3: vertical jump - phase: {j.phase}\n"
                           f"slow motion x4    t = {dd.time:4.2f} s\n"
                           f"body height = {dd.qpos[0]:.3f} m   v = {dd.qvel[0]:+.2f} m/s\n"
                           f"knee torque = {dd.ctrl[2]:6.1f} / 45.4 N m")
        R.record(m, d, j, T, os.path.join(ANI, "q2_jump.mp4"), slowdown=4.0, overlay=over,
                 contact_forces=True, trail_site="FR_foot", trail_len=1.5,
                 camera=R.Camera(lookat=(0.19, -0.14, 0.33), distance=1.25, elevation=-6, az0=75, az1=110))
    else:
        for _ in range(int(T / m.opt.timestep)):
            j(m, d)
    L = np.array(j.log)
    t = L[:, 0]
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    for a in ax:
        shade(a, t, L[:, -1])
    ax[0].plot(t, L[:, 1], color="C0", lw=2); ax[0].set_ylabel("body height [m]")
    ax[0].set_title("Vertical jump of the Go2 leg on the rail bench")
    for code in (1, 2, 3, 4):
        ax[0].fill_between([], [], color=PHASE_COL[code], label=PHASE_NAME[code])
    ax[0].legend(ncol=4, fontsize=8, loc="upper left")
    ax[1].plot(t, L[:, 2], color="C0"); ax[1].set_ylabel("body velocity [m/s]")
    ax[2].plot(t, L[:, 3], color="C3"); ax[2].axhline(j.W, color="k", ls="--", lw=0.8)
    ax[2].set_ylabel("ground force [N]")
    lim = M.torque_limits(m)
    for i in range(3):
        ax[3].plot(t, L[:, 7 + i], color=JC[i], label=JN[i])
        ax[3].axhline(lim[i], color=JC[i], ls=":", lw=0.8); ax[3].axhline(-lim[i], color=JC[i], ls=":", lw=0.8)
    ax[3].set_ylabel("torque [N m]"); ax[3].set_xlabel("time [s]"); ax[3].legend(ncol=3, fontsize=8)
    ax[3].set_xlim(0.8, t[-1])
    save(fig, "q2_jump.png")
    # torque-speed operating points against the motor envelope
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    w = np.linspace(-32, 32, 600)
    for a, i in zip(ax, (1, 2)):
        env = j.motor.tau_peak[i] * np.clip((j.motor.w_free[i] - np.abs(w)) / (j.motor.w_free[i] - j.motor.w_knee[i]), 0, 1)
        a.fill_between(w, -env * (w < 0) - j.motor.tau_peak[i] * (w >= 0), env * (w > 0) + j.motor.tau_peak[i] * (w <= 0),
                       color="0.9", label="motor envelope")
        sc = a.scatter(L[:, 10 + i], L[:, 7 + i], c=L[:, -1], s=4, cmap="viridis")
        a.set_xlabel(f"{JN[i]} speed [rad/s]"); a.set_ylabel(f"{JN[i]} torque [N m]")
        a.set_title(f"{JN[i]} operating points during the jump")
    ax[0].legend(fontsize=8, loc="lower left")
    save(fig, "q2_jump_torque_speed.png")
    ev = j.events
    return {"stand_height_m": 0.27, "crouch_height_m": 0.17, "apex_height_m": float(L[:, 1].max()),
            "jump_height_m": float(L[:, 1].max() - 0.27), "takeoff_speed_m_s": ev.get("takeoff_speed"),
            "push_duration_s": ev["takeoff"] - ev["push"], "flight_time_s": ev["touchdown"] - ev["takeoff"],
            "peak_landing_force_N": float(L[t > ev["touchdown"], 3].max()),
            "peak_landing_force_over_weight": float(L[t > ev["touchdown"], 3].max() / j.W),
            "final_height_m": float(L[-1, 1]),
            "tau_max_Nm": np.abs(L[:, 7:10]).max(0).round(2).tolist(),
            "qd_max_rad_s": np.abs(L[:, 10:13]).max(0).round(2).tolist()}


# ------------------------------------------------------------------------------------------------
def hop():
    m = M.rail_leg()
    d = mujoco.MjData(m)
    G.rail_start(m, d, 0.03, K.ik(G.foot_target(0.33)))
    h = G.Hopper(m, gain=600.0)
    T_run, T_film = 6.0, 2.6
    for _ in range(int((T_run - T_film) / m.opt.timestep)):
        h(m, d)
    if VIDEO:
        over = lambda dd: ("Mode 4: continuous hopping\n"
                           f"slow motion x3    t = {dd.time:4.2f} s   phase: {h.phase}\n"
                           f"apex target {h.apex_target:.2f} m, last apex "
                           f"{(h.apexes[-1] if h.apexes else 0):.3f} m\n"
                           f"thrust = {h.thrust:5.1f} N")
        R.record(m, d, h, T_film, os.path.join(ANI, "q2_hop.mp4"), slowdown=3.0, overlay=over,
                 contact_forces=True, trail_site="FR_foot", trail_len=0.6,
                 camera=R.Camera(lookat=(0.19, -0.14, 0.3), distance=1.15, elevation=-6, az0=95, az1=60))
    else:
        for _ in range(int(T_film / m.opt.timestep)):
            h(m, d)
    L = np.array(h.log)
    t = L[:, 0]
    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 2)
    a0 = fig.add_subplot(gs[0, :])
    shade(a0, t, L[:, -1])
    a0.plot(t, L[:, 1], color="C0", lw=1.6, label="body height")
    a0.axhline(h.apex_target, color="k", ls="--", lw=0.8, label="apex target")
    a0.plot(h.apex_times, h.apexes, "o", color="C3", ms=4, label="apex of each hop")
    a0.set_xlabel("time [s]"); a0.set_ylabel("height [m]"); a0.legend(ncol=3, fontsize=8, loc="lower right")
    a0.set_title("Continuous hopping with apex-height regulation (thrust adapted after every hop)")
    a1 = fig.add_subplot(gs[1, 0])
    n = np.arange(1, len(h.apexes) + 1)
    a1.plot(n, h.apexes, "o-", color="C3", label="apex height")
    a1.axhline(h.apex_target, color="k", ls="--", lw=0.8)
    a1b = a1.twinx(); a1b.plot(n, h.thrusts, "s-", color="C2", ms=3, label="thrust"); a1b.set_ylabel("thrust [N]", color="C2")
    a1.set_xlabel("hop number"); a1.set_ylabel("apex [m]", color="C3"); a1.set_title("Convergence hop by hop")
    a2 = fig.add_subplot(gs[1, 1])
    k = t > 3.0
    sc = a2.scatter(L[k, 1], L[k, 2], c=L[k, -1], s=3, cmap="viridis")
    a2.set_xlabel("body height [m]"); a2.set_ylabel("body velocity [m/s]"); a2.set_title("Phase portrait (limit cycle)")
    save(fig, "q2_hop.png")
    ap = np.array(h.apexes)
    tail = ap[-6:]
    hop_t = np.diff(h.apex_times)[-6:]
    return {"apex_target_m": h.apex_target, "hops": len(ap), "apex_last6_mean_m": float(tail.mean()),
            "apex_last6_std_mm": float(1e3 * tail.std()), "hop_frequency_Hz": float(1 / hop_t.mean()),
            "peak_grf_N": float(L[:, 3].max()), "tau_max_Nm": np.abs(L[:, 7:10]).max(0).round(2).tolist(),
            "qd_max_rad_s": np.abs(L[:, 10:13]).max(0).round(2).tolist()}


if __name__ == "__main__":
    mot = G.Motor([23.7, 23.7, 45.43])
    summary = {"motor_model": {"tau_peak_Nm": [23.7, 23.7, 45.43], "w_free_rad_s": mot.w_free.round(2).tolist(),
                               "w_knee_rad_s": mot.w_knee.round(2).tolist(),
                               "note": "GO-M8010-6 data (23.7 N m, 30 rad/s); knee scaled by its extra reduction; "
                                       "break point at half speed assumed"}}
    for name, fn in (("swing", swing), ("squat", squat), ("jump", jump), ("hop", hop)):
        summary[name] = fn()
        print(name, json.dumps(summary[name]))
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
