"""Chapters 4-7: kinematics, dynamics, single-leg control, whole-robot control."""


def build(doc, d):
    v = d["q1_verification"]

    # ================================================================== 4
    doc.chapter("4  Leg kinematics")
    doc.h2("4.1  Forward kinematics")
    doc.p("Each leg is a serial chain of three revolute joints. The hip abduction joint q₁ rotates about the body x "
          "axis; the thigh joint q₂ and the knee joint q₃ rotate about the leg's own y axis, which is turned with "
          "q₁. Between the abduction axis and the thigh joint there is a lateral offset d = 0.0955 m, outwards for "
          "every leg, i.e. with sign s = +1 for left legs and s = −1 for right legs. In the sagittal plane of the "
          "leg the foot position follows from the planar two-link chain:")
    doc.eq("a = −L₁ sin q₂ − L₂ sin(q₂ + q₃),   c = −L₁ cos q₂ − L₂ cos(q₂ + q₃)", "sag")
    doc.p("where a is the forward and c the (negative) downward coordinate of the foot relative to the thigh joint. "
          "The abduction rotation then turns the vector (a, s·d, c) about the x axis, and the hip position p_hip of "
          "the leg is added:")
    doc.eq("p = p_hip + [ a,  s·d·cos q₁ − c·sin q₁,  s·d·sin q₁ + c·cos q₁ ]ᵀ", "fk")
    doc.p("{E:sag} and {E:fk} give the foot centre in the body frame for all four legs with the same code; only "
          "p_hip and s change.")
    doc.h2("4.2  Jacobian")
    doc.p("Differentiating {E:fk} gives the 3 × 3 Jacobian J(q) = ∂p/∂q, which maps joint velocities to foot "
          "velocities, v = J q̇, and – through its transpose – foot forces to joint torques, τ = Jᵀ F. With the "
          "abbreviations s₁ = sin q₁, c₁ = cos q₁ and the derivatives of a and c:")
    doc.eq("J = [ 0, ∂a/∂q₂, ∂a/∂q₃ ;  −s·d·s₁ − c·c₁, −(∂c/∂q₂)s₁, −(∂c/∂q₃)s₁ ;  s·d·c₁ − c·s₁, (∂c/∂q₂)c₁, (∂c/∂q₃)c₁ ]", "jac")
    doc.p("with ∂a/∂q₂ = −L₁cos q₂ − L₂cos(q₂+q₃), ∂a/∂q₃ = −L₂cos(q₂+q₃), ∂c/∂q₂ = L₁sin q₂ + L₂sin(q₂+q₃) "
          "and ∂c/∂q₃ = L₂sin(q₂+q₃). The analytic form is used in every control cycle, both for the stance force "
          "mapping and for the swing-leg impedance.")
    doc.h2("4.3  Inverse kinematics")
    doc.p("Given a foot position p relative to the hip, the inverse problem is solved in closed form. In the y–z "
          "plane the projected leg length satisfies p_y² + p_z² = d² + c², hence c = −√(p_y² + p_z² − d²) "
          "(foot below the hip). The abduction angle follows from the angle between the measured vector (p_y, p_z) "
          "and the vector (s·d, c) that the leg would have at q₁ = 0:")
    doc.eq("q₁ = atan2(p_z, p_y) − atan2(c, s·d)", "ik1")
    doc.p("The sagittal problem is the classical two-link solution; the law of cosines gives the knee angle, "
          "and the knee-backward branch q₃ < 0 is selected:")
    doc.eq("q₃ = −arccos[(a² + c² − L₁² − L₂²) / (2 L₁ L₂)],   q₂ = atan2(−a, −c) − atan2(L₂ sin q₃, L₁ + L₂ cos q₃)", "ik2")
    doc.p("Inverse kinematics is used to generate joint references for the swing-tracking experiment, to define the "
          "stand-up pose and to compute leg poses for the touchdown of jumps and hops.")
    doc.h2("4.4  Reachable workspace")
    doc.p("{F:ws} (left) shows the reachable foot positions of the front-right leg obtained by sampling the joint "
          "ranges. The workspace is a thick spherical shell around the hip with a maximum leg length of "
          "L₁ + L₂ = 0.426 m, limited in practice by the knee range: at the least-bent knee angle of −48° the "
          "hip-to-foot distance is 0.389 m, which bounds the hip height to about 0.41 m.")

    # ================================================================== 5
    doc.chapter("5  Leg dynamics")
    doc.h2("5.1  Equations of motion")
    doc.p("With the trunk fixed, the leg obeys the standard rigid-body equations of motion {R:siciliano2009, "
          "featherstone2008}:")
    doc.eq("M(q) q̈ + c(q, q̇) + g(q) = τ + Jᵀ F_ext", "eom")
    doc.p("where M is the 3 × 3 joint-space mass matrix, c contains the Coriolis and centrifugal torques, g the "
          "gravity torques and F_ext an external force at the foot. In MuJoCo the reflected rotor inertia "
          "(armature, 0.01 kg m² per joint) is added to the diagonal of M; it is a significant part of the effective "
          "inertia of the light calf.")
    doc.h2("5.2  Recursive Newton–Euler algorithm")
    doc.p("The inverse dynamics τ = ID(q, q̇, q̈) is computed with the recursive Newton–Euler algorithm "
          "{R:luh1980}, implemented in the world frame. A forward recursion from the trunk to the foot propagates "
          "the angular velocity ω_i, the angular acceleration ω̇_i and the linear acceleration a_i of each link "
          "origin:")
    doc.eq("ω_i = ω_{i−1} + z_i q̇_i,   ω̇_i = ω̇_{i−1} + z_i q̈_i + ω_{i−1} × z_i q̇_i", "rnea1")
    doc.eq("a_i = a_{i−1} + ω̇_{i−1} × r_i + ω_{i−1} × (ω_{i−1} × r_i)", "rnea2")
    doc.p("where z_i is the joint axis in world coordinates and r_i the vector from the previous link origin. "
          "Gravity enters as an upward acceleration of the base, a_0 = −g. The acceleration of each centre of mass "
          "follows from a_i and the offset c_i of the centre of mass. A backward recursion then accumulates the "
          "forces and moments that each link transmits to its parent:")
    doc.eq("f_i = m_i a_{c,i} + f_{i+1},   n_i = I_i ω̇_i + ω_i × I_i ω_i + c_i × m_i a_{c,i} + n_{i+1} + (p_{i+1} − p_i) × f_{i+1}", "rnea3")
    doc.p("and the joint torque is the projection of the moment on the joint axis, τ_i = z_iᵀ n_i. The link inertia "
          "tensors I_i are rotated to the world frame at every step. The mass matrix is obtained column by column "
          "from the inverse dynamics with unit accelerations and without gravity or velocity "
          "{R:walker1982}, and the bias vector c + g from the inverse dynamics with zero acceleration:")
    doc.eq("M e_k = ID(q, 0, e_k)|_{g=0},   c(q, q̇) + g(q) = ID(q, q̇, 0)", "mb")

    doc.h2("5.3  Verification against MuJoCo")
    doc.p(f"The implementation was verified on {v['samples']} random joint states drawn uniformly from the joint "
          "ranges with random joint velocities (standard deviation 8 rad/s). For every state the MuJoCo model was "
          "evaluated and compared with the own implementation ({F:verif}, {T:verif}). Foot positions, Jacobians "
          "and the inverse-kinematics round trip agree to within a few 10⁻¹⁶ m, and the mass matrix, the bias "
          "torques and the gravity torques agree to within 10⁻¹⁴. These differences are at the level of "
          "floating-point round-off: the analytic kinematics and the recursive dynamics describe exactly the "
          "same mechanical system as the physics engine.")
    doc.table([
        ["Quantity", "Max. error", "Mean error"],
        ["Foot position (FK) [m]", f"{v['fk']['max']:.1e}", f"{v['fk']['mean']:.1e}"],
        ["Jacobian [m/rad]", f"{v['jac']['max']:.1e}", f"{v['jac']['mean']:.1e}"],
        ["IK round trip [m]", f"{v['ik']['max']:.1e}", f"{v['ik']['mean']:.1e}"],
        ["Mass matrix (relative)", f"{v['M']['max']:.1e}", f"{v['M']['mean']:.1e}"],
        ["Coriolis + gravity [N m]", f"{v['bias']['max']:.1e}", f"{v['bias']['mean']:.1e}"],
        ["Gravity torque [N m]", f"{v['grav']['max']:.1e}", f"{v['grav']['mean']:.1e}"],
    ], f"Verification of the own kinematics and dynamics against MuJoCo ({v['samples']} random states).",
        "verif", widths=[4070, 2500, 2500])
    doc.fig("q1_verification.png", "Errors of the own kinematics and dynamics relative to MuJoCo for 2000 random "
            "states (logarithmic scale; the dashed line marks 10⁻¹²).", "verif")
    doc.p("The same check was repeated for all four legs of the complete robot with a floating, randomly rotated "
          "trunk (automated test test_all_leg_kinematics_against_mujoco), which confirms the sign conventions of "
          "the left and rear legs.")
    doc.h2("5.4  Static load of the leg")
    doc.p("{F:ws} (right) maps the thigh gravity torque of the leg alone over the sagittal joint plane. Even "
          "without carrying the body, the leg needs up to about 2 N m at the thigh when stretched horizontally; "
          "in stance this is small compared with the torques needed to carry the body (Chapter 8).")
    doc.fig("q1_workspace_gravity.png", "Left: reachable foot workspace of the front-right leg in the hip frame. "
            "Right: thigh gravity torque of the leg alone over thigh and knee angle (hip abduction zero); the star "
            "marks the standing pose.", "ws")

    # ================================================================== 6
    doc.chapter("6  Single-leg control")
    doc.h2("6.1  Cartesian impedance")
    doc.p("Most single-leg experiments use a Cartesian impedance law {R:hogan1985}: a virtual spring–damper acts "
          "between the foot and a desired point in the body frame,")
    doc.eq("F = K_p (p_des − p) + K_d (v_des − v) + F_ff,   τ = Jᵀ(q) F", "imp")
    doc.p("F is the force that the leg applies to its foot, expressed in the body frame. In stance the ground "
          "reacts with −F on the foot, so a downward F lifts the body. The feed-forward F_ff carries the known part "
          "of the load, e.g. the weight m·g of the moving mass. The law needs no inverse of the Jacobian and "
          "degrades gracefully near singular configurations.")
    doc.h2("6.2  Computed-torque swing tracking")
    doc.p("For the free-swinging leg a model-based joint controller is used. The foot reference is a trot-like cycle "
          "(period 0.5 s, duty factor 0.5): in the stance half the foot moves backwards along a straight line at "
          "0.8 m/s, in the swing half it returns along an arc of 9 cm height. The swing path is a cubic Hermite "
          "curve whose end slopes equal the stance velocity, so that the reference velocity is continuous and the "
          "joint accelerations stay finite at lift-off and touchdown; the lift follows sin^1.5(πu). Joint "
          "references (q_r, q̇_r, q̈_r) are obtained from the inverse kinematics by central differences, and the "
          "computed-torque law linearises the dynamics with the model of Chapter 5:")
    doc.eq("τ = (M(q) + B) [q̈_r + K_p(q_r − q) + K_d(q̇_r − q̇)] + c(q, q̇) + g(q)", "ct")
    doc.p("where B is the armature. With K_p = 900 s⁻² and K_d = 60 s⁻¹ the closed-loop error dynamics are "
          "critically damped at 30 rad/s. A plain joint PD law (K_p = 60 N m/rad, K_d = 2 N m s/rad) serves as "
          "comparison.")
    doc.h2("6.3  Squat")
    doc.p("On the rail bench the body height is moved sinusoidally between 0.17 and 0.32 m at 0.8 Hz. The foot "
          "reference in the body frame is p_des,z = −(h(t) − r_foot), so that the hip is at height h(t) above "
          "the floor; the feed-forward force contains the inverse dynamics of the moving mass, "
          "F_ff,z = −m(g + ḧ). The velocity reference of the foot is −ḣ, because the foot moves downwards in the "
          "body frame when the body rises.")
    doc.h2("6.4  Vertical jump")
    doc.p("The jump is a sequence of phases, switched by events ({F:jump} in Chapter 8):")
    doc.numbered([
        "Stand at 0.27 m hip height (impedance + weight feed-forward).",
        "Crouch to 0.17 m along a minimum-jerk profile within 0.6 s and wait 0.25 s.",
        "Push: a large downward feed-forward force (900 N) is commanded; the actuator model saturates the joints "
        "at their torque and speed limits, so the leg delivers the maximum force it can. The phase ends at "
        "lift-off or when the hip reaches 0.37 m.",
        "Flight: joint PD to the landing pose (hip height 0.33 m), which retracts the foot and prepares the leg "
        "for touchdown.",
        "Landing: a softer impedance (K_z = 900 N/m, D_z = 45 N s/m) with weight feed-forward brings the body back "
        "to the standing height.",
    ], instance=2)
    doc.h2("6.5  Continuous hopping")
    doc.p("The hopper anchors the spring-mass template {R:blickhan1989, raibert1984}. In stance the leg behaves as a "
          "stiff virtual spring (K_z = 2500 N/m) around a rest length slightly longer than the touchdown length. "
          "Stance is divided into compression (body moving down) and thrust (body moving up); during thrust an "
          "additional force F_t is applied along the leg. In flight, the leg is held at the touchdown pose with a "
          "joint PD law. Because losses in the impact and in the joints change from hop to hop, F_t is adapted "
          "after every flight phase from the measured apex height h_apex:")
    doc.eq("F_t,k+1 = clip[F_t,k + K_h (h_target − h_apex,k), 0, 600 N]", "hop")
    doc.p("with K_h = 600 N/m. This is a discrete integral controller on the hop energy and drives the apex height "
          "to h_target = 0.42 m.")

    # ================================================================== 7
    doc.chapter("7  Whole-robot locomotion controller")
    doc.p("The controller for the complete robot follows the classical architecture of model-based quadruped "
          "control {R:raibert1986, gehring2013, focchi2017, dicarlo2018}. Every 2 ms it reads the body pose and "
          "twist, decides which legs are in stance, computes stance foot forces and swing-leg torques, and sends "
          "the 12 torques through the actuator model ({F:arch}).")
    doc.h2("7.1  Gait scheduler")
    doc.p("A trot with period T = 0.30 s and duty factor 0.5 is used: the diagonal pairs FL+RR and FR+RL alternate, "
          "each in stance for 0.15 s. A phase variable φ = ((t − t₀)/T + φ_leg) mod 1 with φ_leg = 0 or 0.5 "
          "decides the contact state; stance and swing progress variables in [0, 1] are derived from it. When the "
          "robot stands, all four legs are in stance.")
    doc.h2("7.2  Desired body wrench")
    doc.p("The body is treated as a single rigid body with the total mass m = 15.2 kg and the composite inertia of "
          "the whole robot about its centre of mass, computed once from the link inertias in the standing pose. "
          "PD laws define the desired linear and angular accelerations:")
    doc.eq("a_des = [K_v(v_cmd − v) + K_I ∫(v_cmd − v) dt ;  K_z(z_des − z) − D_z ż]", "ades")
    doc.eq("α_des = K_R log(R_des Rᵀ) + K_ω(ω_des − ω)", "alpha")
    doc.p("where the horizontal velocity loop has a small integral term to remove the steady speed deficit, "
          "R_des is a pure yaw rotation whose angle integrates the commanded yaw rate and log(·) is the rotation "
          "vector of the attitude error. When standing, a position term holds the horizontal position. The "
          "desired wrench is")
    doc.eq("F_des = m(a_des + g),   T_des = I_world α_des", "wrench")
    doc.h2("7.3  Force distribution")
    doc.p("The stance feet at positions r_i relative to the centre of mass must produce the wrench:")
    doc.eq("Σ f_i = F_des,   Σ r_i × f_i = T_des", "dist")
    doc.p("With two feet in stance (trot) this system has six equations and six unknowns but is rank deficient – a "
          "line support cannot produce a moment about the line through the feet – and with four feet it is "
          "under-determined. The forces are therefore computed by regularised weighted least squares,")
    doc.eq("f = argmin ‖A f − b‖²_W + λ‖f‖²   ⇒   f = (AᵀWA + λI)⁻¹ AᵀW b", "ls")
    doc.p("with b = [F_des; T_des], W = diag(1, 1, 1, w, w, w) and λ = 10⁻³. Each force is then projected onto the "
          "friction cone (μ = 0.6) and its normal component limited to 5–250 N. Finally the joint torques are "
          "τ_leg = −Jᵀ Rᵀ f_i, the minus sign because f_i is the force of the ground on the robot. The weight w of "
          "the moment equations turned out to be the most important parameter of the whole controller: since "
          "forces are of the order of 100 N and moments of a few N m, an unweighted solution (w = 1) sacrifices "
          "the moments to match the forces, and the trotting robot rolls by up to 15° around the diagonal support "
          "line. With w = 100 the roll stays below 2° (Section 9.2).")
    doc.h2("7.4  Swing legs and foot placement")
    doc.p("At lift-off the swing start point is stored. The touchdown target follows Raibert's rule "
          "{R:raibert1986}: the foot is placed at the projection of its hip onto the ground plus half the distance "
          "that the body travels during stance, plus a velocity-error correction and a term for turning:")
    doc.eq("p_td = p_hip + v·T_st/2 + k_v (v − v_cmd) + (ω_cmd × r_hip)·T_st/2", "raibert")
    doc.p("with k_v = 0.08 s. The target is updated continuously during swing, which lets a swing leg react to a "
          "push that happens in mid-swing. The horizontal path from the start to the target follows a "
          "minimum-jerk profile, the vertical path a half sine of 8 cm height; the reference is converted to the "
          "body frame and tracked with a Cartesian impedance (700 N/m, 18 N s/m).")
    doc.h2("7.5  Stand-up")
    doc.p("The robot starts lying on the floor with folded legs (q = (0, 1.25, −2.70) rad per leg). A joint PD "
          "controller interpolates all twelve joints along a minimum-jerk profile within 1.2 s to the standing "
          "pose, whose joint angles follow from the inverse kinematics for a hip height of 0.30 m. Then the "
          "controller switches to stance control with all four feet on the ground.")
    doc.h2("7.6  Parameters")
    doc.table([
        ["Parameter", "Value"],
        ["Gait period / duty factor", "0.30 s / 0.5 (trot)"],
        ["Swing height", "0.08 m"],
        ["Height gains K_z, D_z", "400 s⁻², 40 s⁻¹"],
        ["Velocity gains K_v, K_I", "30 s⁻¹, 25 s⁻²"],
        ["Attitude gains K_R (roll, pitch, yaw)", "600, 600, 150 s⁻²"],
        ["Angular rate gains K_ω", "50, 50, 20 s⁻¹"],
        ["Moment weight w, regularisation λ", "100, 10⁻³"],
        ["Friction coefficient μ", "0.6"],
        ["Raibert gain k_v", "0.08 s"],
        ["Swing impedance", "700 N/m, 18 N s/m"],
        ["Control rate", "500 Hz"],
    ], "Parameters of the whole-robot controller.", "ctrl", widths=[5500, 3570])
    doc.fig("q4_architecture.png", "Architecture of the whole-robot controller. All blocks run at 500 Hz; the "
            "state is read from the simulator.", "arch")
