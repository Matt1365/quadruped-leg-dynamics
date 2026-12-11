# Unitree Go2 — leg dynamics and motion modes

Simulation and control of one leg of the **Unitree Go2** quadruped. Kinematics, dynamics and all controllers
are implemented from first principles in Python; [MuJoCo](https://mujoco.org) with the official Go2 model
(real geometry, masses, inertias, joint limits and motor torque limits) serves as the physics engine and as an
independent reference for verification.

<p align="center"><img src="results/animations/q2_jump.gif" width="560"></p>

| Phase | Content |
|---|---|
| **Q1** Model and verification | closed-form FK / IK / Jacobian and recursive Newton–Euler dynamics, verified against MuJoCo; vertical-rail test bench |
| **Q2** Motion modes | swing tracking (computed torque), squat, maximal vertical jump, continuous hopping |

## Key results

| Test | Result |
|---|---|
| Own kinematics vs. MuJoCo (2000 random states) | foot position error < 3e-16 m, mass matrix < 2e-15 (relative) |
| Drop landing from 12 cm (rail) | settles in 0.59 s, ground force = weight ± 0.1 % |
| Swing tracking, 0.8 m/s foot speed | max error 5.0 mm (joint PD: 20.7 mm) |
| Squat 0.17–0.32 m at 0.8 Hz | max error 9.9 mm |
| Vertical jump (one leg, 3.8 kg) | **25 cm**, take-off 2.07 m/s, knee at its torque and speed limits |
| Continuous hopping | apex 0.421 m for a 0.42 m target (± 5 mm) |

All torques pass through an actuator model: Go2 torque limits (23.7 / 23.7 / 45.43 N m) and a
torque–speed envelope based on the GO-M8010-6 motor data (30 rad/s; knee scaled by its extra reduction).

## Gallery (slow motion, orange lines trace the foot)

| | |
|---|---|
| <img src="results/animations/q1_rail_drop.gif" width="400"><br>Drop landing on the rail (× 2.5 slower) | <img src="results/animations/q2_hop.gif" width="400"><br>Continuous hopping (× 3) |
| <img src="results/animations/q2_swing.gif" width="400"><br>Swing-leg tracking (× 2) | <img src="results/animations/q2_squat.gif" width="400"><br>Squat (× 1.5) |

## Method

**Kinematics.** Hip-abduction / thigh / knee chain with a lateral hip offset: forward kinematics, analytic
Jacobian and closed-form inverse kinematics (knee-backward branch) for all four legs with a single side sign.

**Dynamics.** Recursive Newton–Euler inverse dynamics in the world frame; the mass matrix from unit
accelerations, Coriolis + gravity from zero acceleration. Agreement with MuJoCo is at round-off level:

<p align="center"><img src="results/figures/q1_verification.png" width="640"></p>

**Control.** Cartesian impedance (τ = JᵀF) with inverse-dynamics feed-forward for landing, squatting and
jumping; computed torque with the own dynamics for swing tracking; a spring-mass hopper whose thrust is adapted
hop by hop to a target apex height. Drive losses (joint damping and friction) are compensated.

<p align="center"><img src="results/figures/q2_jump.png" width="560"></p>

## Repository layout

```
src/go2leg/        model.py, kinematics.py, dynamics.py, control.py, motions.py, render.py
scripts/           q1_verify.py, q2_motions.py
tests/             pytest suite (kinematics/dynamics vs. MuJoCo, motion modes)
results/           figures, animations (MP4 + GIF), JSON/CSV summaries
third_party/       official Unitree Go2 model (BSD-3-Clause, see NOTICE.md)
```

## Reproduce

```bash
pip install -r requirements.txt
export MUJOCO_GL=egl            # offscreen rendering; use --no-video to skip animations
python scripts/q1_verify.py
python scripts/q2_motions.py
pytest -q
```

## License

Code: MIT (see `LICENSE`). The Go2 model in `third_party/unitree_go2` is © Unitree Robotics, BSD-3-Clause.
