"""Appendices: software, reproduction, tests."""


def build(doc, d):
    doc.chapter("Appendix A  Software structure")
    doc.p("The code is organised as a small Python package with scripts for each project phase:")
    doc.table([
        ["File", "Content"],
        ["src/go2leg/model.py", "robot, fixed-leg and rail-leg variants built from the official Go2 description"],
        ["src/go2leg/kinematics.py", "closed-form FK, IK and Jacobian for all four legs"],
        ["src/go2leg/dynamics.py", "recursive Newton–Euler inverse dynamics, mass matrix, bias and gravity torques"],
        ["src/go2leg/control.py", "joint PD and Cartesian impedance laws"],
        ["src/go2leg/motions.py", "actuator model; swing tracker, squat, jump and hopping controllers"],
        ["src/go2leg/quadruped.py", "whole-robot controller: gait, wrench PD, force distribution, swing, stand-up"],
        ["src/go2leg/render.py", "offscreen 3D rendering, slow motion, foot trails, replay of stored runs"],
        ["scripts/q1_verify.py", "verification against MuJoCo, workspace, drop landing"],
        ["scripts/q2_motions.py", "single-leg motion modes with figures and animations"],
        ["scripts/q3_robot.py", "tour, push clips and push study of the complete robot"],
        ["scripts/q3_weight_study.py", "effect of the moment weight on roll stability"],
        ["scripts/q4_media.py", "controller diagram, film strips, showreel"],
        ["tests/", "automated tests (pytest)"],
        ["third_party/unitree_go2/", "official Go2 model (BSD-3-Clause, Unitree Robotics) via the MuJoCo Menagerie"],
    ], "Files of the code base.", "files", widths=[3300, 5770])
    doc.chapter("Appendix B  Reproduction")
    doc.p("All results of this report are produced by the following commands (Python 3.10 or newer; the "
          "dependencies are listed in requirements.txt). Rendering uses EGL for offscreen OpenGL; the option "
          "--no-video skips the animations.")
    doc.code([
        "pip install -r requirements.txt",
        "export MUJOCO_GL=egl",
        "python scripts/q1_verify.py",
        "python scripts/q2_motions.py",
        "python scripts/q3_robot.py",
        "python scripts/q3_weight_study.py",
        "python scripts/q4_media.py",
        "pytest -q",
    ])
    doc.chapter("Appendix C  Automated tests")
    doc.table([
        ["Test", "Checks"],
        ["test_model_matches_go2", "mass and motor limits of the loaded model"],
        ["test_kinematics_against_mujoco", "FK, Jacobian and IK of the front-right leg (10⁻¹² m)"],
        ["test_dynamics_against_mujoco", "mass matrix and bias torques (10⁻¹⁰)"],
        ["test_all_leg_kinematics_against_mujoco", "FK, Jacobian and IK of all four legs, floating base"],
        ["test_rail_standing_carries_weight", "ground force equals weight within 1 %"],
        ["test_motor_envelope, test_go2_motor_speed_limits", "actuator model"],
        ["test_swing_tracking_below_1cm", "computed-torque tracking error below 10 mm"],
        ["test_jump_and_landing", "jump higher than 20 cm and return to the standing height"],
        ["test_hopping_reaches_apex_target", "apex height within 2 cm of the target"],
        ["test_standup_and_trot_tracks_speed", "stand-up height, speed tracking, roll and pitch below 5°"],
    ], "Automated tests.", "tests", widths=[4200, 4870])
