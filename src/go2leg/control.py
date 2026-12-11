"""Leg controllers. All torques are saturated at the Go2 motor limits (23.7, 23.7, 45.43 N m)."""
from __future__ import annotations

import numpy as np

from . import kinematics as K


class JointPD:
    def __init__(self, kp=(40, 40, 40), kd=(1.0, 1.0, 1.0)):
        self.kp, self.kd = np.asarray(kp, float), np.asarray(kd, float)

    def __call__(self, q, qd, q_des, qd_des=np.zeros(3), tau_ff=np.zeros(3)):
        return tau_ff + self.kp * (q_des - q) + self.kd * (qd_des - qd)


class CartesianImpedance:
    """Virtual spring-damper between the foot and a desired point in the body frame:

        F = Kp (p_des - p) + Kd (v_des - v) + F_ff,      tau = J(q)^T F

    F is the force that the leg applies to its foot (expressed in the body frame); in stance the
    ground reacts with -F on the foot, so a downward F lifts the body.
    """

    def __init__(self, kp=(500, 500, 800), kd=(20, 20, 30)):
        self.kp, self.kd = np.diag(kp), np.diag(kd)

    def __call__(self, q, qd, p_des, v_des=np.zeros(3), f_ff=np.zeros(3)):
        J = K.jacobian(q)
        p, v = K.fk(q), J @ qd
        F = self.kp @ (p_des - p) + self.kd @ (v_des - v) + f_ff
        return J.T @ F, F


def saturate(tau, limits):
    return np.clip(tau, -limits, limits)
