"""Phase Q1 — verification of our own kinematics and dynamics against the official Go2 model in MuJoCo,
and the first test on the vertical rail bench (drop landing and standing under impedance control).

Outputs: results/q1/*.csv|json, results/figures/q1_*.png, results/animations/q1_*.mp4|gif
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
from go2leg import kinematics as K, model as M, render as R          # noqa: E402
from go2leg.control import CartesianImpedance, saturate              # noqa: E402
from go2leg.dynamics import LegChain                                 # noqa: E402

OUT = os.path.join(ROOT, "results", "q1")
FIG = os.path.join(ROOT, "results", "figures")
ANI = os.path.join(ROOT, "results", "animations")
for p in (OUT, FIG, ANI):
    os.makedirs(p, exist_ok=True)
JOINTS = ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"]
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def joint_ranges(m):
    return np.array([m.jnt_range[m.joint(n).id] for n in JOINTS])


def verify(n=2000, seed=0):
    m = M.fixed_leg()
    d = mujoco.MjData(m)
    qa, va = M.leg_dofs(m)
    sid, bid = m.site("FR_foot").id, m.body("base").id
    chain = LegChain(m, JOINTS)
    rng = np.random.default_rng(seed)
    rngs = joint_ranges(m)
    err = {k: [] for k in ("fk", "jac", "ik", "M", "bias", "grav")}
    Q = rng.uniform(rngs[:, 0], rngs[:, 1], size=(n, 3))
    for q in Q:
        qd = rng.normal(0, 8, 3)
        d.qpos[qa], d.qvel[va] = q, qd
        mujoco.mj_forward(m, d)
        Rb = d.xmat[bid].reshape(3, 3)
        p_mj = Rb.T @ (d.site_xpos[sid] - d.xpos[bid])
        err["fk"].append(np.linalg.norm(p_mj - K.fk(q)))
        Jp = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, Jp, None, sid)
        err["jac"].append(np.abs(Rb.T @ Jp[:, va] - K.jacobian(q)).max())
        qi = K.ik(p_mj)
        err["ik"].append(np.linalg.norm(K.fk(qi) - p_mj))
        Mf = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, Mf)
        Mmj = Mf[np.ix_(va, va)] - np.diag(chain.armature)
        err["M"].append(np.abs(Mmj - chain.mass_matrix(q)).max() / np.abs(Mmj).max())
        err["bias"].append(np.abs(d.qfrc_bias[va] - chain.bias(q, qd)).max())
        d.qvel[va] = 0
        mujoco.mj_forward(m, d)
        err["grav"].append(np.abs(d.qfrc_bias[va] - chain.gravity(q)).max())
    summary = {k: {"max": float(np.max(v)), "mean": float(np.mean(v))} for k, v in err.items()}
    summary["samples"] = n
    with open(os.path.join(OUT, "verification.json"), "w") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels = {"fk": "foot position [m]", "jac": "Jacobian [m/rad]", "ik": "IK round trip [m]",
              "M": "mass matrix (rel.)", "bias": "Coriolis + gravity [N m]", "grav": "gravity torque [N m]"}
    for i, (k, lab) in enumerate(labels.items()):
        v = np.maximum(np.asarray(err[k]), 1e-18)
        ax.scatter(np.full(len(v), i) + rng.uniform(-0.25, 0.25, len(v)), v, s=3, alpha=0.35)
    ax.set_yscale("log")
    ax.set_xticks(range(len(labels)), list(labels.values()), rotation=20, ha="right")
    ax.axhline(1e-12, color="k", lw=0.8, ls="--")
    ax.set_ylabel("error vs MuJoCo")
    ax.set_title(f"Own kinematics and dynamics vs MuJoCo Go2 model ({n} random states)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q1_verification.png"))
    plt.close(fig)
    return summary, m, chain


def workspace_and_gravity(m, chain):
    rng = np.random.default_rng(3)
    rngs = joint_ranges(m)
    Q = rng.uniform(rngs[:, 0], rngs[:, 1], size=(6000, 3))
    P = np.array([K.fk(q) for q in Q]) - K.HIP
    fig = plt.figure(figsize=(10, 4.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    sc = ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=P[:, 2], s=1.5, cmap="viridis", alpha=0.6)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title("Reachable foot workspace (FR leg, hip frame)")
    ax.view_init(18, -60)
    # gravity torque of the knee and thigh over the sagittal joint plane (hip abduction 0)
    ax2 = fig.add_subplot(1, 2, 2)
    q2 = np.linspace(rngs[1, 0], rngs[1, 1], 90)
    q3 = np.linspace(rngs[2, 0], rngs[2, 1], 90)
    T = np.array([[chain.gravity(np.array([0, a, b]))[1] for a in q2] for b in q3])
    cs = ax2.contourf(q2, q3, T, 21, cmap="RdBu_r")
    fig.colorbar(cs, ax=ax2, label="thigh gravity torque [N m]")
    ax2.plot(0.9, -1.8, "k*", ms=11, label="stand pose")
    ax2.set_xlabel("thigh angle q2 [rad]"); ax2.set_ylabel("knee angle q3 [rad]")
    ax2.set_title("Gravity load of the leg itself (body fixed)")
    ax2.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q1_workspace_gravity.png"))
    plt.close(fig)


class RailController:
    """Foot impedance + weight feed-forward on the rail bench, with motor torque saturation."""

    def __init__(self, m, kp=(600, 600, 900), kd=(25, 25, 35), height=None):
        self.m = m
        self.qa, self.va = M.leg_dofs(m)
        self.lim = M.torque_limits(m)
        self.ctl = CartesianImpedance(kp, kd)
        self.W = M.total_mass(m) * 9.81
        self.p_des = K.fk(np.array([0.0, 0.9, -1.8]))
        self.log = []
        self.floor = m.geom("floor").id

    def grf(self, d):
        fz = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if self.floor in (c.geom1, c.geom2):
                f = np.zeros(6)
                mujoco.mj_contactForce(self.m, d, i, f)
                fz += f[0]
        return fz

    def __call__(self, m, d):
        q, qd = d.qpos[self.qa], d.qvel[self.va]
        stance = self.grf(d) > 1.0
        ff = np.array([0, 0, -self.W]) if stance else np.zeros(3)
        tau, F = self.ctl(q, qd, self.p_des, f_ff=ff)
        tau_s = saturate(tau, self.lim)
        d.ctrl[:] = tau_s
        mujoco.mj_step(m, d)
        self.log.append([d.time, d.qpos[0], d.qvel[0], self.grf(d), *q, *tau_s])


def rail_drop(drop=0.12, duration=2.0):
    m = M.rail_leg()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    # place the foot `drop` metres above the floor with the leg in the stand pose
    mujoco.mj_forward(m, d)
    foot_z = d.site_xpos[m.site("FR_foot").id][2] - 0.022
    d.qpos[0] += drop - foot_z
    ctl = RailController(m)
    W = ctl.W
    over = lambda dd: (f"Drop landing on the rail bench\nslow motion x2.5   t = {dd.time:4.2f} s\n"
                       f"body z = {dd.qpos[0]:.3f} m\nGRF = {ctl.grf(dd):6.1f} N  (mg = {W:.1f} N)")
    R.record(m, d, ctl, duration, os.path.join(ANI, "q1_rail_drop.mp4"),
             camera=R.Camera(lookat=(0.19, -0.14, 0.25), distance=0.95, elevation=-8, az0=70, az1=115),
             overlay=over, contact_forces=True, slowdown=2.5, trail_site="FR_foot", trail_len=1.0)
    log = np.array(ctl.log)
    np.savetxt(os.path.join(OUT, "rail_drop.csv"), log, delimiter=",",
               header="t,z,zdot,grf,q1,q2,q3,tau1,tau2,tau3", comments="")
    t = log[:, 0]
    lim = ctl.lim
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 7), sharex=True)
    ax[0].plot(t, log[:, 1], color="C0")
    ax[0].set_ylabel("body height [m]")
    ax[0].set_title(f"Drop from {100 * drop:.0f} cm onto the floor — impedance landing (rail bench)")
    ax[1].plot(t, log[:, 3], color="C3", label="ground reaction")
    ax[1].axhline(W, color="k", ls="--", lw=0.8, label=f"weight {W:.1f} N")
    ax[1].set_ylabel("vertical force [N]"); ax[1].legend()
    for j, c in zip(range(3), ("C2", "C1", "C4")):
        ax[2].plot(t, log[:, 7 + j], color=c, label=["hip", "thigh", "knee"][j])
        ax[2].axhline(lim[j], color=c, ls=":", lw=0.8)
        ax[2].axhline(-lim[j], color=c, ls=":", lw=0.8)
    ax[2].set_ylabel("motor torque [N m]"); ax[2].set_xlabel("time [s]"); ax[2].legend(ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q1_rail_drop.png"))
    plt.close(fig)
    late = log[t > duration - 0.5]
    return {"drop_m": drop, "peak_grf_N": float(log[:, 3].max()), "peak_grf_over_weight": float(log[:, 3].max() / W),
            "steady_grf_N": float(late[:, 3].mean()), "weight_N": float(W),
            "steady_height_m": float(late[:, 1].mean()),
            "peak_knee_torque_Nm": float(np.abs(log[:, 9]).max()), "knee_limit_Nm": float(lim[2]),
            "settling_time_s": float(_settle(t, log[:, 1]))}


def _settle(t, z, tol=0.003):
    zf = z[-1]
    out = np.where(np.abs(z - zf) > tol)[0]
    return t[out[-1]] if len(out) else 0.0


def robot_still():
    m = M.robot()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    R.still(m, d, os.path.join(FIG, "q1_go2_model.png"),
            camera=R.Camera(lookat=(0, 0, 0.2), distance=1.15, elevation=-20, az0=-140, az1=-140))


if __name__ == "__main__":
    s, m, chain = verify()
    print(json.dumps(s, indent=1))
    workspace_and_gravity(m, chain)
    r = rail_drop()
    print(json.dumps(r, indent=1))
    with open(os.path.join(OUT, "rail_drop_summary.json"), "w") as f:
        json.dump(r, f, indent=2)
    robot_still()
