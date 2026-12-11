"""Effect of the moment weight w of the force distribution on the roll stability of the trot."""
import json
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from go2leg import model as M, quadruped as Q          # noqa: E402


def trial(w, push=120.0):
    m = M.robot(); d = mujoco.MjData(m); Q.lying_state(m, d)
    c = Q.Go2Controller(m)
    base = c.distribute
    c.distribute = lambda F, T, rs: base(F, T, rs, w_ang=w)
    run = lambda T: [c(m, d) for _ in range(int(T / m.opt.timestep))]
    run(0.6); c.set_mode("standup", d.time); run(2.5); c.start_walking(d.time); run(3.0)
    L = np.array(c.log); k = L[:, 0] > d.time - 2
    roll_place = float(np.degrees(np.abs(L[k, 4])).max())
    t0 = d.time
    d.xfrc_applied[1, 1] = push; run(0.1); d.xfrc_applied[1, 1] = 0
    fell = False
    for _ in range(20):
        run(0.1)
        Rb = d.xmat[1].reshape(3, 3)
        fell |= d.qpos[2] < 0.2 or abs(Q.rpy(Rb)[0]) > np.radians(45)
    L = np.array(c.log); k = L[:, 0] >= t0
    return {"w": w, "roll_place": roll_place, "roll_push": float(np.degrees(np.abs(L[k, 4])).max()), "fell": bool(fell)}


if __name__ == "__main__":
    res = [trial(w) for w in (1.0, 10.0, 30.0, 100.0)]
    for r in res:
        print(r)
    os.makedirs(os.path.join(ROOT, "results", "q3"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "q3", "weight_study.json"), "w") as f:
        json.dump(res, f, indent=2)
