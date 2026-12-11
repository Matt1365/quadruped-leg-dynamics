"""Rigid-body dynamics of a fixed-base leg, implemented from scratch (recursive Newton-Euler).

The link parameters (joint placement, mass, centre of mass, inertia tensor) are read from the MuJoCo
model of the Go2, but the equations of motion are evaluated independently:

    tau = M(q) qdd + c(q, qd) + g(q)

* ``rnea(q, qd, qdd)``  inverse dynamics (Luh, Walker & Paul recursive Newton-Euler, world frame)
* ``mass_matrix(q)``    column-wise from rnea with unit accelerations and no gravity/velocity
* ``bias(q, qd)``       c + g = rnea(q, qd, 0)

The results are compared with MuJoCo's composite-rigid-body and bias computations in the tests.
MuJoCo adds the motor armature (rotor inertia reflected through the gearbox) to the diagonal of M;
it is returned separately by ``armature``.
"""
from __future__ import annotations

import mujoco
import numpy as np

G = np.array([0.0, 0.0, -9.81])


def _rot(quat):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    return R.reshape(3, 3)


def _axis_angle(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class LegChain:
    """Serial chain of the bodies that carry the given hinge joints (base fixed in the world)."""

    def __init__(self, m: mujoco.MjModel, joint_names):
        self.jid = [m.joint(n).id for n in joint_names]
        self.bid = [m.jnt_bodyid[j] for j in self.jid]
        base = m.body_parentid[self.bid[0]]
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.R0 = d.xmat[base].reshape(3, 3).copy()
        self.p0 = d.xpos[base].copy()
        self.pos = [m.body_pos[b].copy() for b in self.bid]
        self.Rb = [_rot(m.body_quat[b]) for b in self.bid]
        self.axis = [m.jnt_axis[j].copy() for j in self.jid]
        self.mass = [m.body_mass[b] for b in self.bid]
        self.com = [m.body_ipos[b].copy() for b in self.bid]
        Ri = [_rot(m.body_iquat[b]) for b in self.bid]
        self.I = [R @ np.diag(m.body_inertia[b]) @ R.T for R, b in zip(Ri, self.bid)]
        self.armature = np.array([m.dof_armature[m.jnt_dofadr[j]] for j in self.jid])
        # bodies attached to the chain without own joints (e.g. a foot) are not present in the Go2 leg

    def rnea(self, q, qd, qdd, gravity=True):
        n = len(q)
        R, p, z, w, dw, a, ac, c = [None] * n, [None] * n, [None] * n, [None] * n, [None] * n, [None] * n, [None] * n, [None] * n
        Rp, pp = self.R0, self.p0
        wp, dwp = np.zeros(3), np.zeros(3)
        ap = -G if gravity else np.zeros(3)
        for i in range(n):
            Rj = Rp @ self.Rb[i]
            z[i] = Rj @ self.axis[i]
            R[i] = Rj @ _axis_angle(self.axis[i], q[i])
            p[i] = pp + Rp @ self.pos[i]
            r = p[i] - pp
            a[i] = ap + np.cross(dwp, r) + np.cross(wp, np.cross(wp, r))
            w[i] = wp + z[i] * qd[i]
            dw[i] = dwp + z[i] * qdd[i] + np.cross(wp, z[i] * qd[i])
            c[i] = R[i] @ self.com[i]
            ac[i] = a[i] + np.cross(dw[i], c[i]) + np.cross(w[i], np.cross(w[i], c[i]))
            Rp, pp, wp, dwp, ap = R[i], p[i], w[i], dw[i], a[i]
        tau = np.zeros(n)
        f_next, n_next, p_next = np.zeros(3), np.zeros(3), None
        for i in reversed(range(n)):
            Iw = R[i] @ self.I[i] @ R[i].T
            f = self.mass[i] * ac[i] + f_next
            nn = Iw @ dw[i] + np.cross(w[i], Iw @ w[i]) + np.cross(c[i], self.mass[i] * ac[i]) + n_next
            if p_next is not None:
                nn = nn + np.cross(p_next - p[i], f_next)
            tau[i] = z[i] @ nn
            f_next, n_next, p_next = f, nn, p[i]
        return tau

    def mass_matrix(self, q):
        n = len(q)
        return np.column_stack([self.rnea(q, np.zeros(n), np.eye(n)[k], gravity=False) for k in range(n)])

    def bias(self, q, qd):
        return self.rnea(q, qd, np.zeros(len(q)))

    def gravity(self, q):
        return self.rnea(q, np.zeros(len(q)), np.zeros(len(q)))
