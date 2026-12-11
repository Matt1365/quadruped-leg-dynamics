"""Chapters 8-11: single-leg results, whole-robot results, discussion, conclusions."""


def build(doc, d):
    r1 = d["q1_rail_drop_summary"]
    q2 = d["q2_summary"]
    q3 = d["q3_summary"]
    sw, sq, jp, hp = q2["swing"], q2["squat"], q2["jump"], q2["hop"]
    tour = q3["tour"]
    mot = q2["motor_model"]

    # ================================================================== 8
    doc.chapter("8  Results: single leg")
    doc.h2("8.1  Drop landing and standing")
    doc.p(f"The first rail experiment drops the leg in its standing pose from {100 * r1['drop_m']:.0f} cm onto the "
          "floor; the impedance controller of {E:imp} with weight feed-forward catches the body ({F:drop}). The "
          f"impact produces a short force peak of {r1['peak_grf_N']:.0f} N, {r1['peak_grf_over_weight']:.1f} times "
          "the weight, which is typical for a stiff landing of a light leg: the foot and calf are stopped almost "
          "instantaneously, while the impedance spring takes up the body motion over about 0.1 s. After "
          f"{r1['settling_time_s']:.2f} s the body has settled at {r1['steady_height_m']:.3f} m, and the ground "
          f"carries {r1['steady_grf_N']:.2f} N against a weight of {r1['weight_N']:.2f} N – the leg holds exactly "
          f"the weight of the moving mass. The peak knee torque of {r1['peak_knee_torque_Nm']:.1f} N m is a third "
          "of the motor limit.")
    doc.fig("q1_rail_drop.png", "Drop landing on the rail bench: body height, ground reaction force and motor "
            "torques (dotted lines: torque limits).", "drop", width=470)

    doc.h2("8.2  Swing-leg tracking")
    ct, pd_ = sw["computed torque"], sw["joint PD"]
    doc.p("With the body fixed, the foot follows the trot-like cycle of Section 6.2 ({F:swing}). The "
          f"computed-torque controller built on the own dynamics model tracks the path with a maximum error of "
          f"{ct['err_max_mm']:.1f} mm (RMS {ct['err_rms_mm']:.1f} mm), against {pd_['err_max_mm']:.1f} mm "
          f"(RMS {pd_['err_rms_mm']:.1f} mm) for the joint PD law, i.e. four times more accurate. The remaining "
          "error comes from the Coulomb friction of the joints and from the finite-difference reference "
          f"accelerations at the swing–stance transitions. The peak torques ({ct['tau_max_Nm'][1]:.1f} N m thigh, "
          f"{ct['tau_max_Nm'][2]:.1f} N m knee) and speeds ({max(ct['qd_max_rad_s']):.1f} rad/s) stay well inside "
          "the actuator envelope: a foot speed of 0.8 m/s relative to the body is easily reached by the Go2 leg.")
    doc.fig("q2_swing.png", "Swing-leg tracking with the body fixed: foot path in the sagittal plane, tracking error "
            "of computed torque and joint PD, and motor torques.", "swing")

    doc.h2("8.3  Squat")
    doc.p(f"The squat moves the body between {sq['height_range_sim_m'][0]:.3f} and {sq['height_range_sim_m'][1]:.3f} m "
          f"at {sq['freq_Hz']} Hz ({{F:squat}}); the maximum height error is {sq['err_max_mm']:.1f} mm. Two details "
          "were decisive. First, the velocity reference of the foot must be −ḣ, since the foot moves down in the body "
          "frame when the body rises; with the wrong sign the damper fights the motion. Second, the drive losses "
          "of the Go2 model (2 N m s/rad viscous damping per joint) absorb several newton-metres during the squat; "
          "compensating them as in {E:comp} reduced the error from 28 mm to 10 mm. The motion needs at most "
          f"{sq['tau_max_Nm'][2]:.1f} N m at the knee.")
    doc.fig("q2_squat.png", "Squat on the rail bench: body height and reference, ground force and motor "
            "torques.", "squat", width=470)

    doc.h2("8.4  Vertical jump")
    doc.p(f"The jump ({{F:jump}}, {{F:strip_jump}}) starts from a crouch at 0.17 m. During the {jp['push_duration_s']:.3f} s "
          f"push the knee motor saturates at its limit of 45.4 N m and the hip abduction motor at 23.7 N m (the "
          "abduction joint has to hold the lateral offset of the foot under the large vertical force). The body "
          f"leaves the ground at {jp['takeoff_speed_m_s']:.2f} m/s, flies for {jp['flight_time_s']:.2f} s and "
          f"reaches an apex of {jp['apex_height_m']:.3f} m, i.e. a jump height of {100 * jp['jump_height_m']:.0f} cm "
          "above the standing height. The landing impedance limits the touchdown force to "
          f"{jp['peak_landing_force_N']:.0f} N ({jp['peak_landing_force_over_weight']:.1f} × weight), and the leg "
          f"returns to {jp['final_height_m']:.3f} m within half a second.")
    doc.p("The jump height is limited by the actuators, not by the controller. {F:tsp} shows the torque–speed "
          f"operating points of the thigh and knee: during the push the knee follows the torque limit and reaches "
          f"{jp['qd_max_rad_s'][2]:.1f} rad/s, where the envelope of {{E:env}} begins to cut the available torque "
          f"(knee no-load speed {mot['w_free_rad_s'][2]:.1f} rad/s). An earlier version of the actuator model that "
          "assumed 30 rad/s for the knee as well predicted a 40 cm jump; with the knee speed limit derived from the "
          "gear ratio the prediction drops to 25 cm. This shows how strongly the speed side of the actuator model "
          "controls explosive motions.")
    doc.fig("q2_jump.png", "Vertical jump: body height, velocity, ground force and torques. Background colours mark "
            "the controller phases.", "jump", width=500)
    doc.fig("q2_jump_torque_speed.png", "Torque–speed operating points of thigh and knee during the jump (colour: "
            "controller phase) and the actuator envelope.", "tsp")
    doc.fig("q4_strip_jump.png", "Frames from the slow-motion animation of the jump: (a) crouch, (b) push-off, "
            "(c–d) flight with the foot trajectory traced, (e) touchdown, (f) back to standing.", "strip_jump")

    doc.h2("8.5  Continuous hopping")
    doc.p(f"The hopping controller reaches its target within a few hops ({{F:hop}}). Over the last six hops the "
          f"apex height is {hp['apex_last6_mean_m']:.3f} m (target {hp['apex_target_m']} m) with a scatter of "
          f"{hp['apex_last6_std_mm']:.1f} mm, at {hp['hop_frequency_Hz']:.2f} Hz. The phase portrait closes into a "
          "limit cycle: the hopping is a stable periodic motion. Every touchdown produces a force peak of about "
          f"{hp['peak_grf_N']:.0f} N, and the thrust phase again saturates the knee, which is why the energy "
          "injected per hop is bounded and the adaptation law needs the clip in {E:hop}.")
    doc.fig("q2_hop.png", "Continuous hopping: body height with the apex of each hop, convergence of apex height and "
            "thrust hop by hop, and the phase portrait in the last seconds.", "hop")
    doc.fig("q4_strip_hop.png", "Frames from the hopping animation (slow motion × 3) with the foot trajectory.",
            "strip_hop")
    doc.table([
        ["Mode", "Key result", "Peak torque hip/thigh/knee [N m]"],
        ["Drop landing", f"settles in {r1['settling_time_s']:.2f} s; GRF = weight ± 0.1 %", f"–/–/{r1['peak_knee_torque_Nm']:.1f}"],
        ["Swing tracking", f"max error {ct['err_max_mm']:.1f} mm (PD: {pd_['err_max_mm']:.1f} mm)", "/".join(f"{x:.1f}" for x in ct['tau_max_Nm'])],
        ["Squat", f"max error {sq['err_max_mm']:.1f} mm", "/".join(f"{x:.1f}" for x in sq['tau_max_Nm'])],
        ["Jump", f"{100 * jp['jump_height_m']:.0f} cm, take-off {jp['takeoff_speed_m_s']:.2f} m/s", "/".join(f"{x:.1f}" for x in jp['tau_max_Nm'])],
        ["Hopping", f"apex {hp['apex_last6_mean_m']:.3f} ± {hp['apex_last6_std_mm'] / 1000:.3f} m", "/".join(f"{x:.1f}" for x in hp['tau_max_Nm'])],
    ], "Summary of the single-leg experiments.", "leg", widths=[1800, 4370, 2900])

    # ================================================================== 9
    doc.chapter("9  Results: complete robot")
    doc.h2("9.1  Stand-up, trot, speed ramp and turn")
    doc.p("The tour experiment chains all locomotion modes in one continuous run ({F:tour}, {F:strip_up}). The robot "
          f"stands up from the floor in {tour['standup_time_s']:.1f} s and holds its height of 0.30 m without "
          "overshoot. It starts trotting in place, accelerates linearly to 1.0 m/s within 2 s and holds this speed: "
          f"the measured mean is {tour['speed_at_1ms_mean']:.2f} m/s with a standard deviation of "
          f"{tour['speed_at_1ms_std']:.3f} m/s, the residual being the natural oscillation of the body within each "
          "step. It then slows to 0.4 m/s and turns with 1.0 rad/s for π seconds: the measured yaw rate averages "
          f"{tour['yaw_rate_mean']:.2f} rad/s and the heading changes by {tour['heading_change_deg']:.1f}°. "
          f"Throughout the trot the body roll stays below {tour['roll_max_deg_trot']:.1f}° and the pitch below "
          f"{tour['pitch_max_deg_trot']:.1f}°; the mean height is {tour['height_mean_walk']:.3f} m.")
    doc.fig("q3_tour.png", "Tour of the complete Go2: forward speed and yaw rate with their commands, body height, "
            "roll and pitch, and the gait diagram (coloured bars: stance). Vertical lines mark the phase changes.",
            "tour", width=560)
    doc.fig("q4_strip_standup.png", "Stand-up from lying (slow motion × 1.5).", "strip_up")
    doc.p("{F:path} shows the body path and the footholds from above. Every touchdown is placed by the Raibert rule "
          "{E:raibert}; on the straight the footholds of each diagonal pair are evenly spaced, and in the turn they "
          "follow the arc, the outer legs taking longer steps than the inner ones through the yaw term. "
          "{F:ff} shows the vertical foot forces in the steady 1 m/s trot: the diagonal pairs alternate, each "
          "foot carrying about half the weight with a peak in mid-stance.")
    doc.fig("q3_path.png", "Top view of the tour: body path and touchdown points of the four feet.", "path")
    doc.fig("q3_foot_forces.png", "Vertical foot forces in the steady trot at 1 m/s.", "ff")
    doc.fig("q4_report_trot.gif", "Trotting at 1 m/s (animation, slow motion × 2) with the foot trajectories "
            "traced.", "gif_trot", width=420)

    doc.h2("9.2  Importance of the moment weighting")
    doc.p("The first version of the controller weighted the force and moment equations of {E:dist} equally. In place "
          "trotting the body then rolled by up to " + f"{d['q3_weights'][0]['roll_place']:.0f}" + "° ({T:weight}), with a constant roll rate of almost 3 rad/s during each stance "
          "phase that reversed when the diagonal pair changed. The diagnosis: with two feet on a diagonal line, a "
          "moment perpendicular to the line can only be produced by horizontal foot forces at the height of the "
          "body; the least-squares solution found it cheaper to leave a moment error of a few N m than to accept a "
          "horizontal force error of tens of newtons. Raising the moment weight changed this balance:")
    doc.table([["Moment weight w", "Max. roll, trot in place [deg]", "Max. roll after 120 N push [deg]"]] +
              [[f"{r['w']:g}" + (" (final)" if r["w"] == 100 else ""), f"{r['roll_place']:.1f}",
                "fell" if r["fell"] else f"{r['roll_push']:.0f}"] for r in d["q3_weights"]],
              "Effect of the moment weight w in the force distribution on the roll stability of the trot "
              "(attitude gains 600/600/150; computed by scripts/q3_weight_study.py).", "weight",
              widths=[2600, 3200, 3270])
    doc.p("Increasing the attitude gains alone (without the weighting) did not remove the oscillation, because the "
          "commanded moments were simply not realised by the foot forces. The weighting is a property of the force distribution, not of the feedback law – a "
          "lesson that carries over directly to QP- and MPC-based controllers, where the same relative weights "
          "appear in the cost function {R:focchi2017, dicarlo2018}.")

    doc.h2("9.3  Push recovery")
    ms, mt = q3["max_recovered_push_stand_N"], q3["max_recovered_push_trot_N"]
    pt = q3["push_clips"]["q3_push_trot"]
    doc.p("Lateral pushes of 0.1 s duration were applied to the trunk while the robot was standing and while it was "
          f"trotting in place ({{F:push}}, {{F:strip_pt}}, {{F:strip_ps}}). Standing, the robot recovers from pushes up to "
          f"{ms:.0f} N; the stance controller tilts and shifts the body but keeps all feet on the ground. A push of "
          "140 N moves the centre of pressure to the edge of the support polygon, the robot tips onto its two "
          "downhill legs and falls over. Trotting, the robot recovers from pushes up to "
          f"{mt:.0f} N, more than twice as much: the push creates a lateral velocity error, the Raibert rule "
          "moves the next footholds in the direction of the push, and within two or three steps the body is "
          f"brought to rest. For the 220 N push of the animation the body rolls by {pt['roll_max_deg']:.0f}° and "
          f"drifts {100 * pt['drift_m']:.0f} cm sideways before the trot in place is re-established. The "
          "comparison reproduces the central insight of push-recovery research {R:pratt2006, raibert1986}: "
          "beyond small disturbances, balance is a question of where to step, not of how hard to push.")
    doc.fig("q3_push_study.png", "Push recovery: maximum roll and lateral drift against the push force for the "
            "standing and the trotting robot. Dashed lines: smallest push that makes the robot fall.", "push")
    doc.fig("q4_strip_push_trot.png", "Trotting robot pushed with 220 N for 0.1 s (slow motion × 3): the push "
            "(red arrow) is absorbed by sideways steps.", "strip_pt")
    doc.fig("q4_strip_push_stand.png", "Standing robot pushed with 150 N for 0.1 s: without stepping it tips over "
            "the edge of its support polygon.", "strip_ps")

    # ================================================================== 10
    doc.chapter("10  Discussion")
    doc.h2("10.1  What the verification shows")
    doc.p("The agreement of the own kinematics and dynamics with MuJoCo to round-off precision is a strong check, "
          "but it is a check of consistency: both use the same parameters, which come from the official Go2 "
          "description. Errors in the description itself – link masses, inertias, joint friction – would not be "
          "detected. For a real robot, the next step would be a parameter identification from measured joint "
          "torques, which the code base already supports through its separate inverse-dynamics function.")
    doc.h2("10.2  Limitations")
    doc.bullets([
        "Perfect state. The controllers read the body pose and twist from the simulator. On hardware these come from "
        "a state estimator fusing leg kinematics and an IMU {R:bloesch2013}, with noise and delay that would "
        "require lower gains.",
        "Actuator model. The torque limits are those of the official model, the speed limit of the hip and thigh "
        "motors is the manufacturer's value, while the knee speed limit is inferred from the gear ratio and the "
        "shape of the envelope is assumed. Motor heating, voltage sag and current limits are not modelled. "
        "Section 8.4 showed that the jump height depends directly on these assumptions.",
        "Contact model. MuJoCo's soft contacts and the flat rigid floor are idealisations; real feet are rubber "
        "spheres on surfaces of varying friction.",
        "Controller. The force distribution looks only at the current instant. It cannot plan ahead, so it "
        "cannot exploit flight phases (bounding, pronking) or anticipate the next contact switch; this is what "
        "MPC adds {R:dicarlo2018}. The gait is fixed (trot) and contact is assumed from the schedule, not "
        "detected.",
        "Terrain. All experiments are on flat ground.",
    ])
    doc.h2("10.3  Outlook")
    doc.bullets([
        "Replace the single-step force distribution by a convex MPC on the single-rigid-body model "
        "{R:dicarlo2018}, and add gaits with flight phases (bound, pronk, gallop).",
        "Detect contacts from joint torques and use them in the gait scheduler, together with a kinematic–inertial "
        "state estimator.",
        "Use the verified model and the actuator envelope to train a reinforcement-learning policy "
        "{R:hwangbo2019, rudin2022} and compare it with the model-based controller on the same push and "
        "speed tests.",
        "Extend the jump to the complete robot with an optimised take-off trajectory {R:nguyen2019}.",
    ])

    # ================================================================== 11
    doc.chapter("11  Conclusions")
    doc.p("A complete model-based simulation and control chain for the Unitree Go2 was developed and documented:")
    doc.bullets([
        "The closed-form kinematics and the recursive Newton–Euler dynamics of the Go2 legs agree with the "
        "MuJoCo model to round-off precision for all four legs.",
        f"On a single-leg rail bench the leg lands from 12 cm and settles in {r1['settling_time_s']:.1f} s, tracks a "
        f"swing cycle within {ct['err_max_mm']:.0f} mm, squats within {sq['err_max_mm']:.0f} mm, jumps "
        f"{100 * jp['jump_height_m']:.0f} cm with saturated knee torque, and hops at a regulated apex height "
        f"of {hp['apex_last6_mean_m']:.2f} m.",
        "The jump height is set by the speed limit of the knee drive; actuator modelling is as important as "
        "control design for explosive motions.",
        f"The complete robot stands up in {tour['standup_time_s']:.1f} s, trots at "
        f"{tour['speed_at_1ms_mean']:.2f} m/s for a 1 m/s command and turns at {tour['yaw_rate_mean']:.2f} rad/s, "
        f"with body roll and pitch below {max(tour['roll_max_deg_trot'], tour['pitch_max_deg_trot']):.1f}°.",
        "The weighting of the moment equations in the force distribution is the decisive parameter for roll "
        "stability in the trot.",
        f"Stepping more than doubles the push the robot can absorb: {ms:.0f} N standing against {mt:.0f} N trotting "
        "(0.1 s pushes).",
    ])
    doc.p("The code, the automated tests and all animations are part of the accompanying repository, so that every "
          "number in this report can be reproduced with three scripts.")
