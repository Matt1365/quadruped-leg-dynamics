import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from go2leg import kinematics as K, model as M, motions as G          # noqa: E402


def _run(ctrl, m, d, T):
    for _ in range(int(T / m.opt.timestep)):
        ctrl(m, d)
    return np.array(ctrl.log)


def test_motor_envelope():
    mot = G.Motor([10, 10, 20], w_free=[30, 30, 30], w_knee=[15, 15, 15])
    assert np.allclose(mot([50, 50, 50], np.array([0, 20, 40])), [10, 10 * 2 / 3, 0])
    assert np.allclose(mot([-50, -50, -50], np.array([0, 20, 40])), [-10, -10, -20])   # braking


def test_go2_motor_speed_limits():
    mot = G.Motor([23.7, 23.7, 45.43])
    assert np.allclose(mot.w_free, [30.0, 30.0, 30.0 * 23.7 / 45.43])


def test_swing_tracking_below_1cm():
    m = M.fixed_leg(); d = mujoco.MjData(m); qa, va = M.leg_dofs(m)
    c = G.SwingTracker(m); d.qpos[qa], d.qvel[va] = c.q_ref(0.0)[:2]
    L = _run(c, m, d, 1.0)
    assert np.linalg.norm(L[:, 1:4] - L[:, 4:7], axis=1).max() < 0.01


def test_jump_and_landing():
    m = M.rail_leg(); d = mujoco.MjData(m); G.rail_start(m, d, 0.0, K.ik(G.foot_target(0.27)))
    L = _run(G.Jump(m), m, d, 3.2)
    assert L[:, 1].max() - 0.27 > 0.2 and abs(L[-1, 1] - 0.27) < 0.02


def test_hopping_reaches_apex_target():
    m = M.rail_leg(); d = mujoco.MjData(m); G.rail_start(m, d, 0.03, K.ik(G.foot_target(0.33)))
    h = G.Hopper(m, gain=600.0); _run(h, m, d, 5.0)
    assert abs(np.mean(h.apexes[-5:]) - h.apex_target) < 0.02
