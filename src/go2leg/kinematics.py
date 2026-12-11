"""Closed-form kinematics of the Go2 legs (hip abduction, thigh, knee).

Geometry from the Unitree Go2 description: hip joints at (±0.1934, ±0.0465, 0) in the body frame,
thigh joint 0.0955 m outboard of the hip, thigh and calf length 0.213 m. Joint 1 rotates about the body
x axis, joints 2 and 3 about the (rotated) y axis; at q = 0 the leg points straight down.

All functions take an optional ``leg`` ("FL", "FR", "RL", "RR"); the default is the front-right leg.
"""
import numpy as np

D = 0.0955            # lateral hip offset
L1 = 0.213            # thigh
L2 = 0.213            # calf
LEGS = ("FL", "FR", "RL", "RR")
HIPS = {"FL": np.array([0.1934, 0.0465, 0.0]), "FR": np.array([0.1934, -0.0465, 0.0]),
        "RL": np.array([-0.1934, 0.0465, 0.0]), "RR": np.array([-0.1934, -0.0465, 0.0])}
SIDE = {"FL": 1.0, "FR": -1.0, "RL": 1.0, "RR": -1.0}
HIP = HIPS["FR"]


def _sagittal(q2, q3):
    a = -L1 * np.sin(q2) - L2 * np.sin(q2 + q3)
    c = -L1 * np.cos(q2) - L2 * np.cos(q2 + q3)
    return a, c


def fk(q, leg="FR"):
    """Foot position in the body frame."""
    q1, q2, q3 = q
    s = SIDE[leg] * D
    a, c = _sagittal(q2, q3)
    y = s * np.cos(q1) - c * np.sin(q1)
    z = s * np.sin(q1) + c * np.cos(q1)
    return HIPS[leg] + np.array([a, y, z])


def jacobian(q, leg="FR"):
    """Analytic 3x3 Jacobian d(foot position)/dq in the body frame."""
    q1, q2, q3 = q
    s = SIDE[leg] * D
    a, c = _sagittal(q2, q3)
    da2 = -L1 * np.cos(q2) - L2 * np.cos(q2 + q3)
    da3 = -L2 * np.cos(q2 + q3)
    dc2 = L1 * np.sin(q2) + L2 * np.sin(q2 + q3)
    dc3 = L2 * np.sin(q2 + q3)
    s1, c1 = np.sin(q1), np.cos(q1)
    return np.array([
        [0.0, da2, da3],
        [-s * s1 - c * c1, -dc2 * s1, -dc3 * s1],
        [s * c1 - c * s1, dc2 * c1, dc3 * c1],
    ])


def ik(p, leg="FR"):
    """Joint angles for a foot position p (body frame); knee-backward branch (q3 < 0)."""
    s = SIDE[leg] * D
    px, py, pz = np.asarray(p, float) - HIPS[leg]
    c = -np.sqrt(max(py ** 2 + pz ** 2 - D ** 2, 0.0))
    q1 = np.arctan2(pz, py) - np.arctan2(c, s)
    q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
    cos3 = np.clip((px ** 2 + c ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1.0, 1.0)
    q3 = -np.arccos(cos3)
    q2 = np.arctan2(-px, -c) - np.arctan2(L2 * np.sin(q3), L1 + L2 * np.cos(q3))
    return np.array([q1, q2, q3])
