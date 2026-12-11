# Unitree Go2 — leg dynamics and model-based locomotion

Simulation and control of the **Unitree Go2** quadruped, from a single leg to the complete robot.
Kinematics, dynamics and all controllers are implemented from first principles in Python;
[MuJoCo](https://mujoco.org) with the official Go2 model (real geometry, masses, inertias, joint limits
and motor torque limits) serves as the physics engine and as an independent reference for verification.

<p align="center"><img src="results/animations/q3_trot.gif" width="640"></p>

| Phase | Content |
|---|---|
| **Q1** Model and verification | closed-form FK / IK / Jacobian and recursive Newton–Euler dynamics, verified against MuJoCo; vertical-rail test bench |
| **Q2** Single-leg motion modes | swing tracking (computed torque), squat, maximal vertical jump, continuous hopping |
| **Q3** Complete robot | stand-up, trot up to 1 m/s, turning, push recovery standing vs. trotting |
| **Q4** Documentation | slow-motion 3D animations, showreel, tests, technical report |

A 42-page technical report is in [`report/go2_dynamics_locomotion_report.docx`](report/go2_dynamics_locomotion_report.docx)
and a 85 s showreel of all experiments in [`results/animations/go2_showreel.mp4`](results/animations/go2_showreel.mp4).

## Key results

| Test | Result |
|---|---|
| Own kinematics vs. MuJoCo (2000 random states) | foot position error < 3e-16 m, mass matrix < 2e-15 (relative) |
| Drop landing from 12 cm (rail) | settles in 0.59 s, ground force = weight ± 0.1 % |
| Swing tracking, 0.8 m/s foot speed | max error 5.0 mm (joint PD: 20.7 mm) |
| Squat 0.17–0.32 m at 0.8 Hz | max error 9.9 mm |
| Vertical jump (one leg, 3.8 kg) | **25 cm**, take-off 2.07 m/s, knee at its torque and speed limits |
| Continuous hopping | apex 0.421 m for a 0.42 m target (± 5 mm) |
| Stand-up from lying | 2.2 s |
| Trot, 1 m/s command | 1.00 m/s, roll and pitch < 1.7° |
| Turn, 1 rad/s command | 1.00 rad/s, 180° heading change |
| Lateral push (0.1 s) | standing: up to **120 N**; trotting: up to **260 N** |

All torques pass through an actuator model: Go2 torque limits (23.7 / 23.7 / 45.43 N m) and a
torque–speed envelope based on the GO-M8010-6 motor data (30 rad/s; knee scaled by its extra reduction).

## Gallery (slow motion, orange lines trace the feet)

| | |
|---|---|
| <img src="results/animations/q2_jump.gif" width="400"><br>Vertical jump (× 4 slower) | <img src="results/animations/q2_hop.gif" width="400"><br>Continuous hopping (× 3) |
| <img src="results/animations/q2_swing.gif" width="400"><br>Swing-leg tracking (× 2) | <img src="results/animations/q2_squat.gif" width="400"><br>Squat (× 1.5) |
| <img src="results/animations/q3_standup.gif" width="400"><br>Stand-up from lying (× 1.5) | <img src="results/animations/q3_turn.gif" width="400"><br>Turning at 1 rad/s (× 1.5) |
| <img src="results/animations/q3_push_trot.gif" width="400"><br>220 N push while trotting — recovered (× 3) | <img src="results/animations/q3_push_stand.gif" width="400"><br>150 N push while standing — falls (× 3) |

## Method

**Kinematics.** Each leg is a hip-abduction / thigh / knee chain with a lateral hip offset. Forward kinematics,
the analytic Jacobian and the closed-form inverse kinematics (knee-backward branch) work for all four legs
with a single side sign.

**Dynamics.** Recursive Newton–Euler inverse dynamics in the world frame; the mass matrix from unit
accelerations, Coriolis + gravity from zero acceleration. Agreement with MuJoCo is at round-off level:

<p align="center"><img src="results/figures/q1_verification.png" width="640"></p>

**Single leg.** Cartesian impedance (τ = JᵀF) with inverse-dynamics feed-forward for landing, squatting and
jumping; computed torque with the own dynamics for swing tracking; a spring-mass hopper whose thrust is adapted
hop by hop to a target apex height.

**Complete robot.** Trot gait scheduler → body-wrench PD (height, attitude, velocity PI, yaw rate) →
weighted least-squares force distribution with friction-cone projection → τ = −JᵀRᵀf for stance legs;
Raibert foot placement with minimum-jerk swing and Cartesian impedance for swing legs. Weighting the moment
equations (w = 100) was the decisive step for roll stability in the trot.

<p align="center"><img src="results/figures/q4_architecture.png" width="720"></p>
<p align="center"><img src="results/figures/q3_tour.png" width="640"></p>
<p align="center"><img src="results/figures/q3_push_study.png" width="720"></p>

## Repository layout

```
src/go2leg/        model.py, kinematics.py, dynamics.py, control.py, motions.py, quadruped.py, render.py
scripts/           q1_verify.py, q2_motions.py, q3_robot.py, q3_weight_study.py, q4_media.py
tests/             pytest suite (kinematics/dynamics vs. MuJoCo, motion modes, locomotion)
results/           figures, animations (MP4 + GIF), JSON/CSV summaries
report/            technical report (Word) and its build scripts
third_party/       official Unitree Go2 model (BSD-3-Clause, see NOTICE.md)
```

## Reproduce

```bash
pip install -r requirements.txt
export MUJOCO_GL=egl            # offscreen rendering; use --no-video to skip animations
python scripts/q1_verify.py
python scripts/q2_motions.py
python scripts/q3_robot.py
python scripts/q3_weight_study.py
python scripts/q4_media.py
pytest -q
```

## Assumptions and limitations

- Body pose and velocity are read from the simulator (no state estimator).
- The knee speed limit is inferred from the gear ratio and the shape of the torque–speed envelope is assumed.
- Flat rigid ground; trot gait with scheduled (not detected) contacts; single-step force distribution (no MPC).

## License

Code: MIT (see `LICENSE`). The Go2 model in `third_party/unitree_go2` is © Unitree Robotics, BSD-3-Clause.
