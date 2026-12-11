import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from go2leg import kinematics as K, model as M          # noqa: E402
from go2leg.dynamics import LegChain                     # noqa: E402

JOINTS = ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"]


def _states(m, n=50, seed=0):
    rng = np.random.default_rng(seed)
    r = np.array([m.jnt_range[m.joint(j).id] for j in JOINTS])
    return rng.uniform(r[:, 0], r[:, 1], (n, 3)), rng.normal(0, 5, (n, 3))


def test_model_matches_go2():
    m = M.robot()
    assert m.nu == 12 and abs(M.total_mass(m) - 15.206) < 1e-3
    np.testing.assert_allclose(M.torque_limits(M.fixed_leg()), [23.7, 23.7, 45.43])


def test_kinematics_against_mujoco():
    m = M.fixed_leg(); d = mujoco.MjData(m); qa, va = M.leg_dofs(m)
    sid, bid = m.site("FR_foot").id, m.body("base").id
    for q, _ in zip(*_states(m)):
        d.qpos[qa] = q; mujoco.mj_forward(m, d)
        p = d.xmat[bid].reshape(3, 3).T @ (d.site_xpos[sid] - d.xpos[bid])
        assert np.allclose(p, K.fk(q), atol=1e-12)
        J = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, J, None, sid)
        assert np.allclose(J[:, va], K.jacobian(q), atol=1e-12)
        assert np.allclose(K.fk(K.ik(p)), p, atol=1e-12)


def test_dynamics_against_mujoco():
    m = M.fixed_leg(); d = mujoco.MjData(m); qa, va = M.leg_dofs(m)
    ch = LegChain(m, JOINTS)
    for q, qd in zip(*_states(m)):
        d.qpos[qa], d.qvel[va] = q, qd; mujoco.mj_forward(m, d)
        Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, Mf)
        assert np.allclose(Mf[np.ix_(va, va)] - np.diag(ch.armature), ch.mass_matrix(q), atol=1e-12)
        assert np.allclose(d.qfrc_bias[va], ch.bias(q, qd), atol=1e-10)


def test_rail_standing_carries_weight():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from q1_verify import RailController
    m = M.rail_leg(); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    mujoco.mj_forward(m, d)
    d.qpos[0] -= d.site_xpos[m.site("FR_foot").id][2] - 0.022
    ctl = RailController(m)
    for _ in range(int(1.0 / m.opt.timestep)):
        ctl(m, d)
    assert abs(ctl.grf(d) - ctl.W) / ctl.W < 0.01
