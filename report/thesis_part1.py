"""Chapters 1-3: introduction, literature survey, robot model."""


def build(doc, d):
    v = d["q1_verification"]

    # ================================================================== 1
    doc.chapter("1  Introduction")
    doc.h2("1.1  Motivation")
    doc.p("Legged robots move where wheels cannot: over stairs, rubble, steep slopes and soft ground. Four-legged "
          "robots have become the most mature class of such machines. Research platforms such as HyQ {R:semini2011}, "
          "ANYmal {R:hutter2016} and the MIT Cheetah family {R:seok2015, bledt2018, katz2019} demonstrated running, "
          "jumping and robust walking, and commercial robots such as the Unitree Go2 {R:unitree_go2} have since made "
          "dynamic quadrupeds affordable for laboratories, inspection services and education.")
    doc.p("The behaviour of these robots is decided by the interplay of three ingredients: the mechanics of the legs "
          "(geometry, masses, inertias), the limits of the actuators (torque, speed, bandwidth) and the controller "
          "that turns a desired motion into joint torques. A controller that ignores the first two ingredients "
          "either wastes the capability of the machine or demands torques and speeds that the motors cannot deliver. "
          "Engineering work on legged robots therefore starts with an accurate dynamic model and a simulation "
          "environment in which controllers can be developed and stress-tested before they touch hardware.")
    doc.p("This report documents such a model-based development for the Unitree Go2. It starts from a single leg, "
          "whose kinematics and dynamics are derived from first principles and verified against an independent "
          "physics engine, and ends with the complete robot standing up from the floor, trotting at 1 m/s, turning "
          "and recovering from lateral pushes. All motions respect the torque limits of the Go2 motors and a "
          "torque–speed envelope based on the manufacturer's motor data.")

    doc.h2("1.2  Objectives")
    doc.p("The work has four objectives, which also define the four phases of the project:")
    doc.numbered([
        "Q1 – Model and verification. Build simulation models of the Go2 from its official description, derive the "
        "closed-form kinematics and the recursive Newton–Euler dynamics of a leg, and verify both against the "
        "MuJoCo physics engine to machine precision. Establish the vertical-rail test bench for a single leg.",
        "Q2 – Single-leg motion modes. Design controllers for swing-leg tracking, squatting, a maximal vertical jump "
        "and continuous hopping, and analyse forces, torques and speeds against the actuator limits.",
        "Q3 – Whole-robot locomotion. Develop a model-based controller for the complete robot (stand-up, trot, "
        "speed changes, turning) and quantify its robustness to lateral pushes while standing and while trotting.",
        "Q4 – Documentation. Provide reproducible scripts, automated tests, three-dimensional animations and this "
        "report.",
    ])

    doc.h2("1.3  Approach and contributions")
    doc.p("The physics is simulated with MuJoCo {R:todorov2012}, using the Go2 model of the MuJoCo Menagerie "
          "{R:menagerie2022}, which provides the real geometry, link masses and inertias, joint ranges, motor torque "
          "limits and the identified drive losses of the robot. All controllers, the kinematics and the dynamics "
          "are implemented independently in Python; MuJoCo serves as the 'plant' and as an independent reference "
          "for verification. The main contributions are:")
    doc.bullets([
        f"closed-form forward and inverse kinematics and an analytic Jacobian for all four Go2 legs, and a recursive "
        f"Newton–Euler implementation of the leg dynamics, which agree with MuJoCo to round-off precision (below "
        f"10⁻¹⁵ m for the kinematics and 10⁻¹⁴ relative error for the mass matrix) over {v['samples']} random states;",
        "a single-leg test bench with four motion modes, including a torque- and speed-limited jump and a hopping "
        "controller that regulates its apex height hop by hop;",
        "a complete locomotion controller for the Go2 built from classical components – gait scheduler, "
        "body-wrench control with force distribution in the friction cone, Raibert foot placement and Cartesian "
        "swing impedance – and the identification of the weighting of the angular-momentum task as the decisive "
        "parameter for roll stability in the trot;",
        "a quantitative push-recovery study that compares a standing robot with a trotting robot;",
        "an open, tested code base with slow-motion 3D animations of every experiment.",
    ])
    doc.h2("1.4  Structure of the report")
    doc.p("Chapter 2 reviews legged locomotion research relevant to this work. Chapter 3 describes the Go2 and the "
          "simulation models. Chapters 4 and 5 derive the kinematics and dynamics and present their verification. "
          "Chapter 6 introduces the single-leg controllers and Chapter 7 the whole-robot controller. Results are "
          "presented in Chapters 8 (single leg) and 9 (complete robot), discussed in Chapter 10 and summarised in "
          "Chapter 11. The appendices describe the software and list all parameters.")

    # ================================================================== 2
    doc.chapter("2  Literature survey")
    doc.h2("2.1  Dynamic balance and the spring-mass template")
    doc.p("Modern dynamic legged locomotion goes back to Raibert's hopping machines {R:raibert1984, raibert1986}. "
          "Raibert decomposed the control of a running robot into three nearly independent tasks: the hopping "
          "height is controlled by the thrust delivered during stance, the forward speed by the placement of the "
          "foot at touchdown, and the body attitude by hip torques during stance. The foot placement rule – put "
          "the foot at the 'neutral point' that the body passes in the middle of stance, plus a correction "
          "proportional to the velocity error – remains the basis of most model-based quadruped controllers "
          "today and is also used in this work. Raibert and co-workers showed that the same decomposition "
          "transfers to quadrupeds when pairs of legs act as one 'virtual leg' {R:raibert1986b}; the trot used in "
          "Chapter 7 is exactly such a gait, with diagonal leg pairs.")
    doc.p("Biomechanics arrived at a compatible abstraction. The spring-loaded inverted pendulum, a point mass "
          "bouncing on a massless spring leg, reproduces the ground-reaction forces of running and hopping animals "
          "over a wide range of sizes {R:blickhan1989}. Full and Koditschek called such low-dimensional models "
          "'templates' and the detailed models that realise them 'anchors' {R:full1999}. The hopping controller "
          "of Section 6.5 anchors the spring-mass template on the real Go2 leg: a virtual spring acts between hip "
          "and foot, and energy is injected in the thrust phase to reach a commanded apex height.")

    doc.h2("2.2  Quadruped platforms and actuation")
    doc.p("Three families of robots shaped the field. HyQ uses hydraulic actuators for high power density and "
          "torque-controlled joints {R:semini2011}. ANYmal uses series-elastic electric actuators with high torque "
          "fidelity {R:hutter2016, pratt1995}. The MIT Cheetah robots introduced the 'proprioceptive' actuator: a "
          "large-diameter electric motor with a single low-ratio gear stage, so that the joint is back-drivable, "
          "the motor current is an accurate measure of the joint torque and impacts are absorbed without force "
          "sensors {R:seok2015, wensing2017}. Mini Cheetah brought this design to a small, inexpensive robot "
          "{R:katz2019}.")
    doc.p("The Unitree Go2 follows the proprioceptive design. Each of its 12 joints is driven by a motor with a "
          "planetary gear; according to the manufacturer, the GO-M8010-6 motor of this family delivers 23.7 N m "
          "and reaches 30 rad/s at a reduction of 6.33 {R:unitree_motor}, and the Go2 reaches a peak joint torque "
          "of about 45 N m at its largest joint {R:unitree_go2}. In the official model the knee is limited to "
          "45.43 N m, which corresponds to an additional knee reduction of 45.43/23.7 = 1.92. These numbers define "
          "the actuator model of Section 3.4.")

    doc.h2("2.3  Model-based control of quadrupeds")
    doc.p("Model-based controllers differ mainly in how they compute the forces at the stance feet. The simplest "
          "is virtual model control {R:pratt2001}: virtual springs and dampers attached to the body define a "
          "desired force, which is mapped to joint torques through the Jacobian transpose. Impedance control "
          "{R:hogan1985} and the operational-space formulation {R:khatib1987} provide the theory for prescribing "
          "the dynamic relationship between motion and force at an end-effector, and are used here for the swing "
          "legs and for the single-leg experiments. Hyun et al. used proprioceptive impedance control for "
          "high-speed trotting of the MIT Cheetah {R:hyun2014}, and Park et al. designed a bounding controller "
          "with impulse planning for the vertical forces {R:park2017}.")
    doc.p("When several feet are on the ground, the desired body wrench (net force and moment) can be produced by "
          "infinitely many combinations of foot forces. The usual approach is to solve a small optimisation "
          "problem in every control cycle: find foot forces that produce the desired wrench as closely as possible, "
          "stay inside the friction cones and remain small. Focchi et al. formulated this as a quadratic programme "
          "with friction-cone constraints for HyQ {R:focchi2017}; Gehring et al. used a similar virtual-model "
          "distribution on StarlETH {R:gehring2013}. The controller of Chapter 7 uses the unconstrained "
          "regularised least-squares form of this problem followed by a projection onto the friction cone, and "
          "Section 9.2 shows that the relative weighting of the force and moment equations is critical.")
    doc.p("Model predictive control (MPC) extends the force optimisation over a horizon. Di Carlo et al. showed "
          "that a convex MPC on a simplified single-rigid-body model stabilises a wide range of gaits on the "
          "MIT Cheetah 3 {R:dicarlo2018}, and Kim et al. combined it with whole-body impulse control for highly "
          "dynamic motions on Mini Cheetah {R:kim2019}. Nonlinear trajectory optimisation is used for motion "
          "planning {R:bellicoso2018, winkler2018} and for jumps {R:nguyen2019}; Ding et al. proposed a "
          "representation-free MPC for aggressive motions {R:ding2021}. The present work deliberately stays with "
          "the simpler single-step force distribution, because it is transparent, needs no solver and is "
          "sufficient for the trotting speeds and push magnitudes studied here; MPC is the natural next step "
          "(Chapter 10).")

    doc.h2("2.4  Learning-based control")
    doc.p("Since 2019, reinforcement learning in simulation has produced quadruped controllers of remarkable "
          "robustness. Hwangbo et al. trained a policy for ANYmal with a learned actuator model {R:hwangbo2019}, "
          "Lee et al. extended this to challenging natural terrain {R:lee2020}, Kumar et al. introduced rapid "
          "online adaptation {R:kumar2021}, and Rudin et al. showed that massively parallel simulation trains a "
          "walking policy in minutes {R:rudin2022}. These methods rely on exactly the kind of accurate dynamic "
          "model and actuator limits developed here; a verified model-based baseline is also the standard "
          "reference against which learned policies are judged.")

    doc.h2("2.5  Push recovery and state estimation")
    doc.p("A standing robot can resist a push only as long as the centre of pressure stays inside the support "
          "polygon; beyond that it must step. The capture point concept quantifies where a step has to be placed "
          "to come to rest {R:pratt2006}. In a trot, the Raibert placement rule plays the same role: a velocity "
          "error caused by a push shifts the next footholds in the direction of the push. Section 9.3 measures "
          "this effect directly. On real hardware, the body state used by all these controllers must be estimated "
          "from leg kinematics and an inertial measurement unit {R:bloesch2013}; in this study the state is taken "
          "from the simulator, which is discussed as a limitation in Chapter 10.")

    doc.h2("2.6  Simulation")
    doc.p("MuJoCo {R:todorov2012} computes the dynamics in generalised coordinates and resolves contacts with a "
          "convex formulation that is fast and stable at the millisecond time steps needed for control "
          "{R:todorov2014}. A comparison of physics engines for model-based robotics found it to be among the most "
          "accurate and fastest for such tasks {R:erez2015}. The MuJoCo Menagerie provides curated robot models, "
          "including the Go2 used here {R:menagerie2022}. The dynamics algorithms implemented in this work are the "
          "classical recursive Newton–Euler algorithm {R:luh1980} and the computation of the mass matrix from "
          "unit accelerations {R:walker1982}, as presented in standard texts {R:featherstone2008, siciliano2009, "
          "craig2005, murray1994}.")
    doc.table([
        ["Approach", "Examples", "Foot forces from", "Used here"],
        ["Raibert decomposition", "{R:raibert1986, raibert1986b}", "hopping height, placement, hip torque", "placement rule, hopping"],
        ["Virtual model / impedance", "{R:pratt2001, hogan1985, hyun2014}", "virtual spring-dampers", "swing legs, single leg"],
        ["Force distribution (QP)", "{R:focchi2017, gehring2013}", "optimal wrench distribution", "yes (least squares + cone)"],
        ["Convex MPC", "{R:dicarlo2018, kim2019}", "optimisation over a horizon", "outlook"],
        ["Trajectory optimisation", "{R:bellicoso2018, winkler2018, nguyen2019}", "offline / online NLP", "no"],
        ["Reinforcement learning", "{R:hwangbo2019, lee2020, rudin2022}", "learned policy", "outlook"],
    ], "Families of quadruped control methods and their use in this work.", "lit",
        widths=[2200, 2300, 2400, 2170])

    # ================================================================== 3
    doc.chapter("3  The Unitree Go2 and its simulation models")
    doc.h2("3.1  The robot")
    doc.p("The Go2 is a 15 kg quadruped with three actuated joints per leg: hip abduction/adduction (rotation about "
          "the body's longitudinal axis), hip flexion ('thigh') and knee flexion ('calf'). The numbers in "
          "{T:go2} are taken from the official MuJoCo description {R:menagerie2022}; the manufacturer gives a peak "
          "joint torque of about 45 N m and a maximum running speed of about 5 m/s in the laboratory "
          "{R:unitree_go2}. {F:go2} shows the model.")
    doc.fig("q1_go2_model.png", "The Unitree Go2 model used in this work (official geometry, masses and inertias "
            "from the MuJoCo Menagerie), rendered in its standing pose.", "go2", width=430)
    doc.table([
        ["Quantity", "Value"],
        ["Total mass", "15.206 kg"],
        ["Body (trunk) mass", "6.921 kg"],
        ["Hip, thigh, calf link masses", "0.678, 1.152, 0.241 kg"],
        ["Hip joint positions (body frame)", "(±0.1934, ±0.0465, 0) m"],
        ["Lateral offset hip → thigh", "0.0955 m"],
        ["Thigh length L₁ / calf length L₂", "0.213 m / 0.213 m"],
        ["Foot", "sphere, radius 0.022 m"],
        ["Hip abduction range", "±60°"],
        ["Thigh range (front / rear)", "−90° … 200° / −30° … 260°"],
        ["Knee range", "−156° … −48°"],
        ["Torque limits hip / thigh / knee", "23.7 / 23.7 / 45.43 N m"],
        ["Joint damping, Coulomb friction, armature", "2 N m s/rad, 0.2 N m, 0.01 kg m²"],
    ], "Main parameters of the Go2 model.", "go2", widths=[5000, 4070])

    doc.h2("3.2  Three model variants")
    doc.p("All experiments use the same description file, modified programmatically with MuJoCo's model-editing "
          "interface so that every variant keeps the real geometry and mass properties:")
    doc.bullets([
        "Robot – the complete quadruped with a floating base and 12 motors on a flat floor; foot sites are added "
        "at the centres of the foot spheres.",
        "Fixed leg – the front-right leg only, with the trunk welded in the air. It is used to verify kinematics "
        "and dynamics and for the swing-tracking experiment.",
        "Rail leg – the front-right leg carrying a sled that can only slide vertically. The sled has one quarter of "
        "the trunk mass (1.73 kg), the load carried by one leg when the robot stands on four legs, so that the "
        "total moving mass is 3.80 kg. This is the classical test bench for single legs of legged robots and is "
        "used for drop landing, squatting, jumping and hopping.",
    ])
    doc.p("The physics is integrated with a time step of 2 ms. The controllers run at the same rate (500 Hz), "
          "close to the control rates of real quadrupeds.")

    doc.h2("3.3  Coordinates and conventions")
    doc.p("The body frame has its x axis forward, y to the left and z up, with the origin at the geometric centre of "
          "the trunk at the height of the hip axes. Joint angles are zero when the leg points straight down. The "
          "knee angle q₃ is negative ('knee-backward' configuration). The legs are named FL, FR, RL and RR (front/rear, "
          "left/right). The state of the floating base consists of its position, orientation quaternion, linear "
          "velocity in the world frame and angular velocity in the body frame.")

    doc.h2("3.4  Actuator model")
    doc.p("Every commanded torque passes through an actuator model before it is applied. Each joint is limited to "
          "its peak torque τ_peak. In addition, a motor cannot deliver its peak torque at high speed: the back-EMF "
          "reduces the available current as the speed approaches the no-load speed. A linear torque–speed envelope "
          "is used:")
    doc.eq("τ_max(ω) = τ_peak · clip[(ω_free − |ω|) / (ω_free − ω_knee), 0, 1]", "env")
    doc.p("which applies when the torque drives the joint in its direction of motion (motoring); braking torque is "
          "always available up to τ_peak. The no-load speed is ω_free = 30 rad/s for the hip and thigh joints "
          "(the maximum speed of the GO-M8010-6 motor {R:unitree_motor}), and 30/1.92 = 15.7 rad/s for the knee, "
          "whose additional reduction is inferred from its torque limit. The break point ω_knee = ω_free/2 is an "
          "assumption, since no torque–speed curve is published. The model also compensates the viscous damping "
          "and Coulomb friction of the joints as identified in the Go2 description:")
    doc.eq("τ_cmd = τ_ctrl + b·q̇ + τ_c·tanh(q̇ / 0.05 rad/s)", "comp")
    doc.p("with b = 2 N m s/rad and τ_c = 0.2 N m. Section 8.3 shows that this compensation matters: without it, a "
          "squatting motion lags its reference by almost 3 cm.")
