"""Build report/thesis.json for render_thesis.js from the chapter modules and the stored results."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from thesis_core import Doc, load  # noqa: E402
from thesis_refs import REFS  # noqa: E402
import thesis_part1  # noqa: E402
import thesis_part2  # noqa: E402
import thesis_part3  # noqa: E402
import thesis_appendix  # noqa: E402


def main():
    d = load()
    doc = Doc(REFS)
    thesis_part1.build(doc, d)
    thesis_part2.build(doc, d)
    thesis_part3.build(doc, d)
    refs = doc.resolve()
    unused = set(REFS) - set(k for k in REFS if REFS[k] in refs)
    if unused:
        print("unused references:", sorted(unused))
    doc.chapter("References")
    doc.blocks.append({"type": "refs", "items": refs})
    tail = Doc(REFS)
    thesis_appendix.build(tail, d)
    tail.labels["F"] = [None] * len(doc.labels["F"]) + tail.labels["F"]
    tail.labels["T"] = [None] * len(doc.labels["T"]) + tail.labels["T"]
    tail.resolve()
    doc.blocks += tail.blocks
    q2, q3 = d["q2_summary"], d["q3_summary"]
    t = q3["tour"]
    abstract = [
        "Dynamic quadruped robots such as the Unitree Go2 combine light, back-drivable legs with torque-controlled "
        "electric motors. Designing controllers for them requires an accurate dynamic model and a realistic "
        "description of the actuator limits. This report develops both for the Go2 and uses them to build and test "
        "controllers from a single leg up to the complete robot, simulated in MuJoCo with the official geometry, "
        "masses and inertias of the robot.",
        "Closed-form forward and inverse kinematics, an analytic Jacobian and a recursive Newton–Euler "
        "implementation of the leg dynamics are derived and verified against the physics engine to round-off "
        "precision for all four legs. An actuator model limits every torque to the Go2 motor ratings and to a "
        "torque–speed envelope based on the manufacturer's motor data.",
        f"On a single-leg rail bench, the leg lands from a 12 cm drop, tracks a swing cycle with computed-torque "
        f"control within {q2['swing']['computed torque']['err_max_mm']:.0f} mm, squats, jumps "
        f"{100 * q2['jump']['jump_height_m']:.0f} cm with the knee motor at its torque and speed limits, and hops "
        f"continuously at a regulated apex height. The jump height is shown to be governed by the speed limit of "
        "the knee drive.",
        f"For the complete robot, a model-based controller with gait scheduling, body-wrench control, force "
        f"distribution in the friction cone and Raibert foot placement lets the Go2 stand up from the floor in "
        f"{t['standup_time_s']:.1f} s, trot at {t['speed_at_1ms_mean']:.2f} m/s for a 1 m/s command and turn at "
        f"{t['yaw_rate_mean']:.2f} rad/s with body roll and pitch below 2°. The weighting of the moment equations "
        f"in the force distribution is identified as the decisive parameter for roll stability. A push study shows "
        f"that stepping more than doubles the lateral push the robot can absorb: "
        f"{q3['max_recovered_push_stand_N']:.0f} N standing against {q3['max_recovered_push_trot_N']:.0f} N "
        "trotting (0.1 s pushes).",
    ]
    content = {
        "kind": "Technical report",
        "title": "Dynamics and model-based locomotion control of the Unitree Go2",
        "subtitle": "From a verified single-leg model to trotting, turning and push recovery of the complete "
                    "quadruped in MuJoCo",
        "author": "Mahdi Asqarian",
        "location": "Bremen, Germany",
        "date": "December 2026",
        "running_head": "Dynamics and locomotion control of the Unitree Go2",
        "abstract": abstract,
        "keywords": "quadruped robot; Unitree Go2; legged locomotion; rigid-body dynamics; recursive Newton–Euler; "
                    "impedance control; force distribution; Raibert foot placement; push recovery; MuJoCo",
        "nomenclature": [
            ["a, c", "sagittal foot coordinates relative to the thigh joint"], ["A, b", "matrix and vector of the wrench equations"],
            ["B", "armature (reflected rotor inertia)"], ["c(q, q̇)", "Coriolis and centrifugal torques"],
            ["d", "lateral hip offset, 0.0955 m"], ["f_i", "ground force on foot i"], ["F, T", "body force and moment"],
            ["F_t", "hopping thrust force"], ["g(q)", "gravity torques"], ["h", "hip height above the floor"],
            ["I", "inertia tensor"], ["J", "foot Jacobian"], ["K_p, K_d", "stiffness and damping gains"],
            ["L₁, L₂", "thigh and calf length, 0.213 m"], ["m", "mass"], ["M(q)", "joint-space mass matrix"],
            ["p", "foot position"], ["q, q̇, q̈", "joint angles, velocities, accelerations"], ["R", "body rotation matrix"],
            ["s", "side sign (+1 left, −1 right)"], ["T, T_st", "gait period, stance duration"], ["v", "body velocity"],
            ["w", "moment weight in the force distribution"], ["α", "angular acceleration"], ["λ", "regularisation"],
            ["μ", "friction coefficient"], ["τ", "joint torque"], ["ω", "angular velocity; joint speed"],
            ["FK, IK", "forward / inverse kinematics"], ["MPC", "model predictive control"],
            ["RNEA", "recursive Newton–Euler algorithm"], ["GRF", "ground reaction force"],
        ],
        "blocks": doc.blocks,
    }
    with open(os.path.join(HERE, "thesis.json"), "w") as f:
        json.dump(content, f, ensure_ascii=False, indent=0)
    words = sum(len(b.get("text", "").split()) for b in doc.blocks if isinstance(b.get("text"), str))
    words += sum(len(" ".join(b.get("items", [])).split()) for b in doc.blocks if b["type"] != "refs")
    print("blocks", len(doc.blocks), "figures", sum(b["type"] == "fig" for b in doc.blocks),
          "tables", sum(b["type"] == "table" for b in doc.blocks), "words ~", words, "refs", len(refs))


if __name__ == "__main__":
    main()
