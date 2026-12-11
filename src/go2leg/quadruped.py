"""Whole-robot locomotion controller for the Go2 (12 motors), written from first principles.

Structure (the classical model-based architecture used on MIT Cheetah-type robots):

* gait scheduler   -- per-leg phase; trot = diagonal pairs (FL+RR, FR+RL) half a cycle apart
* stance control   -- desired body wrench from PD laws on height, attitude, velocity and yaw rate;
                      distributed over the stance feet by regularised least squares, clipped to the
                      friction cone; joint torques tau = -J^T R^T f
* swing control    -- Raibert foot placement (neutral point + velocity feedback + yaw term),
                      smooth swing trajectory, Cartesian impedance in the body frame
* stand-up         -- joint-space interpolation from the lying pose, then hand-over to stance control
* motor model      -- Go2 torque limits, torque-speed envelope, drive loss compensation

The state (body pose and twist) is read from the simulator, i.e. perfect state estimation is assumed.
"""
from __future__ import annotations

import mujoco
import numpy as np

from . import kinematics as K
from .motions import Motor

G = 9.81
LEGS = K.LEGS
TROT_OFFSET = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}
LIE_Q = np.array([0.0, 1.25, -2.70])
STAND_Q = np.array([0.0, 0.9, -1.8])


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rot_log(Rm):
    """Rotation vector of a rotation matrix."""
    c = np.clip((np.trace(Rm) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]])
    return th / (2 * np.sin(th)) * w


def rpy(Rm):
    return np.array([np.arctan2(Rm[2, 1], Rm[2, 2]), -np.arcsin(np.clip(Rm[2, 0], -1, 1)),
                     np.arctan2(Rm[1, 0], Rm[0, 0])])


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Command:
    def __init__(self, vx=0.0, vy=0.0, yaw_rate=0.0, height=0.30, gait="stand"):
        self.vx, self.vy, self.yaw_rate, self.height, self.gait = vx, vy, yaw_rate, height, gait


class Go2Controller:
    def __init__(self, m: mujoco.MjModel, period=0.30, duty=0.5, swing_height=0.08, mu=0.6):
        self.m = m
        self.base = m.body("base").id
        self.mass = float(m.body_subtreemass[self.base])
        self.motor = Motor(np.tile([23.7, 23.7, 45.43], 4))
        self.damp = m.dof_damping[6:].copy()
        self.fric = m.dof_frictionloss[6:].copy()
        self.period, self.duty, self.swing_height, self.mu = period, duty, swing_height, mu
        self.cmd = Command()
        self.mode = "lie"
        self.t_mode = 0.0
        self.gait_t0 = 0.0
        self.yaw_des = None
        self.xy_des = None
        self.swing_start = {leg: None for leg in LEGS}
        self.was_stance = {leg: True for leg in LEGS}
        self.I_body = None
        # gains
        self.kp_lin = np.array([0.0, 0.0, 400.0])
        self.kd_lin = np.array([30.0, 30.0, 40.0])
        self.kp_xy_stand = 120.0
        self.ki_v = 25.0
        self.v_int = np.zeros(2)
        self.kp_ang = np.array([600.0, 600.0, 150.0])
        self.kd_ang = np.array([50.0, 50.0, 20.0])
        self.kp_sw = np.diag([700.0, 700.0, 700.0])
        self.kd_sw = np.diag([18.0, 18.0, 18.0])
        self.log = []
        self.contact_log = []
        self.q_from = None

    # ---- helpers --------------------------------------------------------------------------------
    def composite_inertia(self, d):
        """Inertia of the whole robot about its centre of mass, expressed in the body frame."""
        com = d.subtree_com[self.base]
        Rb = d.xmat[self.base].reshape(3, 3)
        I = np.zeros((3, 3))
        for b in range(1, self.m.nbody):
            mb = self.m.body_mass[b]
            Rb_i = d.ximat[b].reshape(3, 3)
            Ii = Rb_i @ np.diag(self.m.body_inertia[b]) @ Rb_i.T
            r = d.xipos[b] - com
            I += Ii + mb * (r @ r * np.eye(3) - np.outer(r, r))
        return Rb.T @ I @ Rb

    def leg_state(self, d, i):
        q = d.qpos[7 + 3 * i: 10 + 3 * i]
        qd = d.qvel[6 + 3 * i: 9 + 3 * i]
        return q, qd

    def stance_mask(self, t):
        if self.cmd.gait == "stand" or self.mode != "walk":
            return {leg: True for leg in LEGS}, {leg: 0.0 for leg in LEGS}
        ph = {}
        st = {}
        for leg in LEGS:
            p = ((t - self.gait_t0) / self.period + TROT_OFFSET[leg]) % 1.0
            st[leg] = p < self.duty
            ph[leg] = p / self.duty if st[leg] else (p - self.duty) / (1 - self.duty)
        return st, ph

    def set_mode(self, mode, t):
        self.mode, self.t_mode = mode, t

    def start_walking(self, t):
        self.mode = "walk"
        self.gait_t0 = t
        self.cmd.gait = "trot"

    def stop_walking(self, t, d):
        self.mode = "stand"
        self.cmd.gait = "stand"
        self.xy_des = d.qpos[:2].copy()
        self.yaw_des = rpy(d.xmat[self.base].reshape(3, 3))[2]

    # ---- main --------------------------------------------------------------------------------
    def __call__(self, m, d):
        t = d.time
        tau = np.zeros(12)
        if self.mode in ("lie", "standup"):
            tau = self.joint_mode(d, t)
        else:
            tau = self.locomotion(d, t)
        qd = d.qvel[6:]
        tau = tau + self.damp * qd + self.fric * np.tanh(qd / 0.05)
        d.ctrl[:] = self.motor(tau, qd)
        mujoco.mj_step(m, d)

    def joint_mode(self, d, t):
        kp, kd = 60.0, 2.0
        if self.mode == "lie":
            q_des = np.tile(LIE_Q, 4)
        else:
            if self.q_from is None:
                self.q_from = d.qpos[7:].copy()
            u = min((t - self.t_mode) / 1.2, 1.0)
            s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            # stand pose matching the commanded height
            q_st = np.concatenate([K.ik(K.HIPS[L] + np.array([0, K.SIDE[L] * K.D, -(self.cmd.height - 0.022)]), L)
                                   for L in LEGS])
            q_des = self.q_from + s * (q_st - self.q_from)
            if u >= 1.0:
                self.mode = "stand"
                self.xy_des = d.qpos[:2].copy()
                self.yaw_des = rpy(d.xmat[self.base].reshape(3, 3))[2]
        q, qd = d.qpos[7:], d.qvel[6:]
        tau = kp * (q_des - q) - kd * qd
        # gravity assistance from the body weight shared by four legs
        return tau

    def locomotion(self, d, t):
        Rb = d.xmat[self.base].reshape(3, 3)
        if self.I_body is None:
            self.I_body = self.composite_inertia(d)
        p = d.subtree_com[self.base].copy()
        v = d.qvel[:3].copy()                       # world linear velocity of the base origin
        w_world = Rb @ d.qvel[3:6]                  # MuJoCo free joint: angular velocity in body frame
        ang = rpy(Rb)
        yaw = ang[2]
        c = self.cmd
        Ryaw = rotz(yaw)
        v_cmd = Ryaw @ np.array([c.vx, c.vy, 0.0])
        if self.yaw_des is None:
            self.yaw_des = yaw
        dt = self.m.opt.timestep
        self.yaw_des += c.yaw_rate * dt
        if self.mode == "walk" or self.xy_des is None:
            self.xy_des = p[:2].copy()
        # desired body (COM) acceleration
        foot_h = 0.022
        z_des = c.height
        a = np.zeros(3)
        a[2] = self.kp_lin[2] * (z_des - d.qpos[2]) + self.kd_lin[2] * (0 - v[2])
        if self.mode == "walk":           # velocity PI: removes the steady speed deficit of a pure D law
            self.v_int = np.clip(self.v_int + (v_cmd[:2] - v[:2]) * dt, -0.3, 0.3)
        else:
            self.v_int = np.zeros(2)
        a[:2] = self.kd_lin[:2] * (v_cmd[:2] - v[:2]) + self.ki_v * self.v_int
        if self.mode == "stand":
            a[:2] += self.kp_xy_stand * (self.xy_des - p[:2])
        R_des = rotz(self.yaw_des)
        e_R = rot_log(R_des @ Rb.T)
        w_des = np.array([0, 0, c.yaw_rate])
        alpha = self.kp_ang * e_R + self.kd_ang * (w_des - w_world)
        I_w = Rb @ self.I_body @ Rb.T
        F = self.mass * (a + np.array([0, 0, G]))
        Tq = I_w @ alpha
        stance, phase = self.stance_mask(t)
        feet_w, J_b, qs = {}, {}, {}
        for i, L in enumerate(LEGS):
            q, qd = self.leg_state(d, i)
            qs[L] = (q, qd)
            feet_w[L] = d.qpos[:3] + Rb @ K.fk(q, L)
            J_b[L] = K.jacobian(q, L)
        st_legs = [L for L in LEGS if stance[L]]
        f = self.distribute(F, Tq, [feet_w[L] - p for L in st_legs])
        tau = np.zeros(12)
        contacts = {}
        for i, L in enumerate(LEGS):
            q, qd = qs[L]
            if stance[L]:
                fi = f[st_legs.index(L)]
                tau[3 * i:3 * i + 3] = -J_b[L].T @ (Rb.T @ fi)
                self.was_stance[L] = True
                contacts[L] = fi
            else:
                if self.was_stance[L]:
                    self.swing_start[L] = feet_w[L].copy()
                    self.was_stance[L] = False
                tau[3 * i:3 * i + 3] = self.swing(L, q, qd, phase[L], Rb, d, v, v_cmd, w_world, foot_h)
        self.log.append([t, *d.qpos[:3], *ang, *v, *w_world, *v_cmd, c.yaw_rate, c.height,
                         *[float(stance[L]) for L in LEGS]])
        return tau

    def distribute(self, F, Tq, rs, alpha=1e-3, w_ang=100.0):
        n = len(rs)
        if n == 0:
            return []
        A = np.zeros((6, 3 * n))
        for k, r in enumerate(rs):
            A[:3, 3 * k:3 * k + 3] = np.eye(3)
            A[3:, 3 * k:3 * k + 3] = skew(r)
        Wt = np.diag([1, 1, 1, w_ang, w_ang, w_ang])
        b = np.concatenate([F, Tq])
        x = np.linalg.solve(A.T @ Wt @ A + alpha * np.eye(3 * n), A.T @ Wt @ b)
        out = []
        for k in range(n):
            fk = x[3 * k:3 * k + 3].copy()
            fk[2] = np.clip(fk[2], 5.0, 250.0)
            ft = np.linalg.norm(fk[:2])
            if ft > self.mu * fk[2]:
                fk[:2] *= self.mu * fk[2] / ft
            out.append(fk)
        return out

    def swing(self, L, q, qd, s, Rb, d, v, v_cmd, w_world, foot_h):
        T_st = self.period * self.duty
        T_sw = self.period * (1 - self.duty)
        hip_w = d.qpos[:3] + Rb @ (K.HIPS[L] + np.array([0, K.SIDE[L] * K.D, 0]))
        # Raibert placement: neutral point + velocity feedback + centripetal/yaw term
        yaw_term = np.cross(np.array([0, 0, self.cmd.yaw_rate]), hip_w - d.qpos[:3]) * T_st / 2
        target = hip_w + v * T_st / 2 + 0.08 * (v - v_cmd) + yaw_term
        target[2] = foot_h
        p0 = self.swing_start[L]
        u = np.clip(s, 0, 1)
        mj = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        mjd = (30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4) / T_sw
        pdes = p0 + (target - p0) * mj
        vdes = (target - p0) * mjd
        pdes[2] = foot_h + self.swing_height * np.sin(np.pi * u)
        vdes[2] = self.swing_height * np.pi * np.cos(np.pi * u) / T_sw
        # convert to body frame (relative to base origin)
        pb = Rb.T @ (pdes - d.qpos[:3])
        J = K.jacobian(q, L)
        vb_des = Rb.T @ (vdes - v) - np.cross(Rb.T @ w_world, pb)
        e = pb - K.fk(q, L)
        ed = vb_des - J @ qd
        Fb = self.kp_sw @ e + self.kd_sw @ ed
        return J.T @ Fb


def lying_state(m, d):
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.12
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[7:] = np.tile(LIE_Q, 4)
    mujoco.mj_forward(m, d)
