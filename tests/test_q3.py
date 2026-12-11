import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from go2leg import kinematics as K, model as M, quadruped as Q          # noqa: E402


def test_all_leg_kinematics_against_mujoco():
    m = M.robot(); d = mujoco.MjData(m); rng = np.random.default_rng(2)
    for _ in range(30):
        d.qpos[7:] = rng.uniform(m.jnt_range[1:, 0], m.jnt_range[1:, 1])
        mujoco.mj_forward(m, d)
        Rb = d.xmat[1].reshape(3, 3)
        for i, L in enumerate(K.LEGS):
            q = d.qpos[7 + 3 * i:10 + 3 * i]
            sid = m.site(f"{L}_foot").id
            p = Rb.T @ (d.site_xpos[sid] - d.xpos[1])
            assert np.allclose(p, K.fk(q, L), atol=1e-12)
            J = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, J, None, sid)
            assert np.allclose(Rb.T @ J[:, 6 + 3 * i:9 + 3 * i], K.jacobian(q, L), atol=1e-12)
            assert np.allclose(K.fk(K.ik(p, L), L), p, atol=1e-12)


def test_standup_and_trot_tracks_speed():
    m = M.robot(); d = mujoco.MjData(m); Q.lying_state(m, d); c = Q.Go2Controller(m)
    run = lambda T: [c(m, d) for _ in range(int(T / m.opt.timestep))]
    run(0.6); c.set_mode("standup", d.time); run(2.2)
    assert abs(d.qpos[2] - 0.30) < 0.01
    c.start_walking(d.time); c.cmd.vx = 0.6; run(3.0)
    L = np.array(c.log); k = L[:, 0] > d.time - 1.0
    assert abs(L[k, 7].mean() - 0.6) < 0.05
    assert np.degrees(np.abs(L[k, 4:6])).max() < 5
