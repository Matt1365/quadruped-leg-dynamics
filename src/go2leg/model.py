"""MuJoCo models built from the official Unitree Go2 description (third_party/unitree_go2, BSD-3-Clause).

Three variants are derived from the same file, so that every test uses the real geometry, masses,
inertias, joint limits and motor torque limits of the Go2:

* ``robot()``      the complete quadruped on a floor (floating base, 12 motors);
* ``fixed_leg()``  the front-right leg with the body welded in the air (verification of kinematics
                   and dynamics, swing-trajectory tests);
* ``rail_leg()``   the front-right leg carrying a sled that slides on a vertical rail: the classical
                   single-leg test bench for standing, squatting, landing and hopping. The sled mass
                   is one quarter of the robot's body mass (the load carried by one leg when the robot
                   stands on four legs).
"""
from __future__ import annotations

import os

import mujoco
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GO2_DIR = os.path.join(ROOT, "third_party", "unitree_go2")
LEG = "FR"
OTHER_LEGS = ("FL", "RL", "RR")
FOOT_OFFSET = np.array([0.0, 0.0, -0.213])        # foot centre in the calf frame


def _scene_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(os.path.join(GO2_DIR, "scene.xml"))
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    return spec


def robot() -> mujoco.MjModel:
    spec = _scene_spec()
    for leg in ("FL", "FR", "RL", "RR"):
        _add_foot_site(spec, leg)
    return spec.compile()


def _strip_other_legs(spec: mujoco.MjSpec, keep: str = LEG):
    for leg in ("FL", "FR", "RL", "RR"):
        if leg == keep:
            continue
        spec.delete(spec.body(f"{leg}_hip"))
    for act in list(spec.actuators):
        if not act.name.startswith(keep):
            spec.delete(act)
    for key in list(spec.keys):
        spec.delete(key)


def _add_foot_site(spec: mujoco.MjSpec, leg: str = LEG):
    calf = spec.body(f"{leg}_calf")
    s = calf.add_site()
    s.name = f"{leg}_foot"
    s.pos = FOOT_OFFSET
    s.size = [0.01, 0.01, 0.01]


def fixed_leg(height: float = 0.6) -> mujoco.MjModel:
    spec = _scene_spec()
    _strip_other_legs(spec)
    base = spec.body("base")
    for j in list(base.joints):
        spec.delete(j)
    base.pos = [0, 0, height]
    _add_foot_site(spec)
    return spec.compile()


def rail_leg(sled_mass: float | None = None, height: float = 0.45) -> mujoco.MjModel:
    """Front-right leg on a sled that can only move vertically (slide joint along z)."""
    spec = _scene_spec()
    full = spec.compile()
    body_mass = full.body_mass[full.body("base").id]
    _strip_other_legs(spec)
    base = spec.body("base")
    for j in list(base.joints):
        spec.delete(j)
    base.pos = [0, 0, 0]
    rail = base.add_joint()
    rail.name = "rail"
    rail.type = mujoco.mjtJoint.mjJNT_SLIDE
    rail.axis = [0, 0, 1]
    for attr, val in (("damping", 0.0), ("armature", 0.0), ("frictionloss", 0.0)):
        try:
            setattr(rail, attr, val)
        except TypeError:                       # newer MuJoCo: per-axis arrays
            setattr(rail, attr, [val] * len(np.atleast_1d(getattr(rail, attr))))
    base.mass = sled_mass if sled_mass is not None else body_mass / 4
    # keep the body's inertia tensor scaled with its mass (only the vertical motion is free anyway)
    base.fullinertia = [np.nan] * 6
    _add_foot_site(spec)
    # visual rail: a thin vertical post next to the leg (no collision)
    w = spec.worldbody
    g = w.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.size = [0.008, 0.6, 0]
    g.pos = [0.19, 0.17, 0.6]
    g.rgba = [0.55, 0.57, 0.6, 1]
    g.contype = 0
    g.conaffinity = 0
    k = spec.add_key()
    k.name = "stand"
    k.qpos = [height, 0.0, 0.9, -1.8]
    return spec.compile()


def leg_dofs(m: mujoco.MjModel, leg: str = LEG):
    """qpos and qvel addresses of the three joints of a leg (hip, thigh, calf)."""
    names = [f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"]
    qa = np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
    va = np.array([m.jnt_dofadr[m.joint(n).id] for n in names])
    return qa, va


def torque_limits(m: mujoco.MjModel, leg: str = LEG):
    ids = [m.actuator(f"{leg}_{p}").id for p in ("hip", "thigh", "calf")]
    return m.actuator_ctrlrange[ids, 1]


def total_mass(m: mujoco.MjModel) -> float:
    return float(m.body_mass.sum())
