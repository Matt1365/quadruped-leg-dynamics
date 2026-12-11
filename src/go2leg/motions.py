"""Motion modes of the Go2 front-right leg.

Every controller produces joint torques that pass through ``Motor`` (torque limits of the Go2 and a
linear torque-speed envelope) before they reach the simulation.

Modes
-----
* ``SwingTracker``  body fixed in the air; the foot follows a gait cycle (stance stroke + swing arc)
                    with computed-torque control built on our own dynamics (``LegChain``).
* ``Squat``         rail bench; the body is moved up and down through the foot impedance.
* ``Jump``          rail bench; crouch -> maximal push-off -> flight with leg retraction -> soft landing.
* ``Hopper``        rail bench; continuous hopping with apex-height regulation (energy injected in the
                    thrust phase, adapted hop by hop).
"""
from __future__ import annotations

import mujoco
import numpy as np

from . import kinematics as K
from . import model as M
from .control import CartesianImpedance, JointPD
from .dynamics import LegChain

JOINTS = ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"]
FOOT_R = 0.022
STAND_Q = np.array([0.0, 0.9, -1.8])


class Motor:
    """Torque limits of the Go2 motors with a linear torque-speed envelope.

    tau_max(w) = tau_peak * clip((w_free - |w|) / (w_free - w_knee), 0, 1)
    applied only when the torque drives the joint in the direction of its motion (motoring);
    braking torque is always available up to tau_peak.

    Data: the Unitree GO-M8010-6 joint motor reaches 23.7 N m and 30 rad/s (gear ratio 6.33). The Go2 knee
    limit of 45.43 N m in the official model implies an extra knee reduction of 45.43 / 23.7 = 1.92, so its
    speed limit is scaled by the same factor (30 / 1.92 = 15.7 rad/s). The break point at half the no-load
    speed (w_knee = w_free / 2) is a modelling assumption.
    """

    W_MOTOR = 30.0          # rad/s, GO-M8010-6 maximum speed
    TAU_MOTOR = 23.7        # N m, GO-M8010-6 maximum torque

    def __init__(self, tau_peak, w_free=None, w_knee=None):
        self.tau_peak = np.asarray(tau_peak, float)
        self.w_free = np.asarray(w_free if w_free is not None else self.W_MOTOR * self.TAU_MOTOR / self.tau_peak, float)
        self.w_knee = np.asarray(w_knee if w_knee is not None else 0.5 * self.w_free, float)

    def limit(self, qd):
        fac = np.clip((self.w_free - np.abs(qd)) / (self.w_free - self.w_knee), 0.0, 1.0)
        return self.tau_peak * fac

    def __call__(self, tau, qd):
        tau = np.asarray(tau, float)
        motoring = tau * qd > 0
        lim = np.where(motoring, self.limit(qd), self.tau_peak)
        return np.clip(tau, -lim, lim)


class Bench:
    """Common bookkeeping for a leg model: joint addresses, motor, contact force, logging."""

    def __init__(self, m):
        self.m = m
        self.qa, self.va = M.leg_dofs(m)
        self.motor = Motor(M.torque_limits(m))
        self.floor = m.geom("floor").id
        self.foot = m.site("FR_foot").id
        self.log = []
        self.phase = ""
        self.damp = m.dof_damping[self.va].copy()
        self.fric = m.dof_frictionloss[self.va].copy()

    def grf(self, d):
        fz = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if self.floor in (c.geom1, c.geom2):
                f = np.zeros(6)
                mujoco.mj_contactForce(self.m, d, i, f)
                fz += f[0]
        return fz

    def apply(self, d, tau, compensate=True):
        """Send torques through the motor model. The joint viscous damping and Coulomb friction of the
        Go2 model (identified drive losses) are compensated feed-forward, as on the real controller."""
        qd = d.qvel[self.va]
        if compensate:
            tau = tau + self.damp * qd + self.fric * np.tanh(qd / 0.05)
        d.ctrl[:] = self.motor(tau, qd)
        return d.ctrl.copy()


# ---------------------------------------------------------------------------------------------------
# 1. swing-leg tracking (body fixed)
# ---------------------------------------------------------------------------------------------------
def gait_foot(t, period=0.5, duty=0.5, stride=0.20, lift=0.09, z0=-0.30):
    """Foot position in the body frame for a trot-like cycle: straight stance stroke, smooth swing arc."""
    x0, y0 = K.HIP[0], K.HIP[1] - K.D
    s = (t % period) / period
    if s < duty:                                   # stance: foot moves backwards at constant speed
        u = s / duty
        x = x0 + stride / 2 - stride * u
        z = z0
    else:                                          # swing: minimum-jerk forward, sine-shaped lift
        u = (s - duty) / (1 - duty)
        # cubic Hermite: starts and ends with the stance velocity, so the joint accelerations stay finite
        v = -stride / duty * (1 - duty)            # stance velocity scaled to the swing time variable
        h00, h10, h01, h11 = 2*u**3 - 3*u**2 + 1, u**3 - 2*u**2 + u, -2*u**3 + 3*u**2, u**3 - u**2
        x = x0 + h00 * (-stride / 2) + h10 * v + h01 * (stride / 2) + h11 * v
        z = z0 + lift * np.sin(np.pi * u) ** 1.5
    return np.array([x, y0, z])


class SwingTracker(Bench):
    def __init__(self, m, period=0.5, stride=0.20, lift=0.09, z0=-0.30, kp=900.0, kd=60.0, model_based=True):
        super().__init__(m)
        self.chain = LegChain(m, JOINTS)
        self.args = dict(period=period, stride=stride, lift=lift, z0=z0)
        self.kp, self.kd, self.model_based = kp, kd, model_based
        self.pd = JointPD(kp=(60, 60, 60), kd=(2, 2, 2))

    def q_ref(self, t, h=1e-3):
        q0 = K.ik(gait_foot(t - h, **self.args))
        q1 = K.ik(gait_foot(t, **self.args))
        q2 = K.ik(gait_foot(t + h, **self.args))
        return q1, (q2 - q0) / (2 * h), (q2 - 2 * q1 + q0) / h ** 2

    def __call__(self, m, d):
        q, qd = d.qpos[self.qa].copy(), d.qvel[self.va].copy()
        qr, qdr, qddr = self.q_ref(d.time)
        if self.model_based:            # computed torque with our own M(q), c(q, qd), g(q)
            a = qddr + self.kp * (qr - q) + self.kd * (qdr - qd)
            Mq = self.chain.mass_matrix(q) + np.diag(self.chain.armature)
            tau = Mq @ a + self.chain.bias(q, qd)
        else:                           # plain joint PD for comparison
            tau = self.pd(q, qd, qr, qdr)
        tau_out = self.apply(d, tau)
        mujoco.mj_step(m, d)
        p = K.fk(d.qpos[self.qa])
        self.log.append([d.time, *gait_foot(d.time, **self.args), *p, *tau_out, *d.qvel[self.va]])


# ---------------------------------------------------------------------------------------------------
# rail bench helpers
# ---------------------------------------------------------------------------------------------------
def rail_start(m, d, foot_clearance=0.0, q=STAND_Q):
    """Put the leg in pose q with the foot `foot_clearance` above the floor."""
    mujoco.mj_resetData(m, d)
    qa, _ = M.leg_dofs(m)
    d.qpos[qa] = q
    d.qpos[0] = 0.0
    mujoco.mj_forward(m, d)
    d.qpos[0] = foot_clearance - (d.site_xpos[m.site("FR_foot").id][2] - FOOT_R)
    mujoco.mj_forward(m, d)


def foot_target(height, x_off=0.0):
    """Foot position in the body frame that puts the hip `height` above the floor."""
    return np.array([K.HIP[0] + x_off, K.HIP[1] - K.D, -(height - FOOT_R)])


class RailBench(Bench):
    def __init__(self, m):
        super().__init__(m)
        self.W = M.total_mass(m) * 9.81
        self.mass = M.total_mass(m)

    def record(self, d, tau, extra=()):
        self.log.append([d.time, d.qpos[0], d.qvel[0], self.grf(d), *d.qpos[self.qa], *tau,
                         *d.qvel[self.va], *extra])


# ---------------------------------------------------------------------------------------------------
# 2. squat
# ---------------------------------------------------------------------------------------------------
class Squat(RailBench):
    def __init__(self, m, h_mid=0.245, amp=0.075, freq=0.8, ramp=0.6):
        super().__init__(m)
        self.h_mid, self.amp, self.freq, self.ramp = h_mid, amp, freq, ramp
        self.imp = CartesianImpedance(kp=(800, 800, 1600), kd=(30, 30, 50))

    def ref(self, t):
        w = 2 * np.pi * self.freq
        env = min(t / self.ramp, 1.0)
        h = self.h_mid + env * self.amp * np.sin(w * t)
        hd = env * self.amp * w * np.cos(w * t)
        hdd = -env * self.amp * w * w * np.sin(w * t)
        return h, hd, hdd

    def __call__(self, m, d):
        q, qd = d.qpos[self.qa], d.qvel[self.va]
        h, hd, hdd = self.ref(d.time)
        ff = np.array([0, 0, -self.mass * (9.81 + hdd)])
        tau, _ = self.imp(q, qd, foot_target(h), np.array([0, 0, -hd]), ff)   # foot z = -(h - r)
        out = self.apply(d, tau)
        mujoco.mj_step(m, d)
        self.record(d, out, (h,))
        self.phase = "squat"


# ---------------------------------------------------------------------------------------------------
# 3. single vertical jump
# ---------------------------------------------------------------------------------------------------
class Jump(RailBench):
    """crouch -> push (maximal vertical force, torque-saturated) -> flight (retract) -> landing."""

    def __init__(self, m, h_stand=0.27, h_crouch=0.17, t_crouch=0.6, push_force=900.0, h_takeoff=0.37,
                 h_land=0.33):
        super().__init__(m)
        self.h_stand, self.h_crouch, self.t_crouch = h_stand, h_crouch, t_crouch
        self.push_force, self.h_takeoff, self.h_land = push_force, h_takeoff, h_land
        self.imp = CartesianImpedance(kp=(800, 800, 1600), kd=(30, 30, 50))
        self.land_imp = CartesianImpedance(kp=(800, 800, 900), kd=(30, 30, 45))
        self.pd = JointPD(kp=(40, 40, 40), kd=(1.2, 1.2, 1.2))
        self.phase, self.t0 = "stand", 0.0
        self.q_air = K.ik(foot_target(h_land))
        self.apex = -np.inf
        self.events = {}

    def __call__(self, m, d):
        q, qd = d.qpos[self.qa], d.qvel[self.va]
        t, z, zd = d.time, d.qpos[0], d.qvel[0]
        contact = self.grf(d) > 1.0
        hip_h = -(K.fk(q)[2]) + FOOT_R          # hip height above the foot contact point
        if self.phase == "stand" and t > 0.4:
            self.phase, self.t0 = "crouch", t
        if self.phase in ("stand", "crouch"):
            if self.phase == "crouch":
                u = min((t - self.t0) / self.t_crouch, 1.0)
                s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
                h = self.h_stand + (self.h_crouch - self.h_stand) * s
                if u >= 1.0 and t - self.t0 > self.t_crouch + 0.25:
                    self.phase, self.t0 = "push", t
                    self.events["push"] = t
            else:
                h = self.h_stand
            tau, _ = self.imp(q, qd, foot_target(h), f_ff=np.array([0, 0, -self.W]))
        elif self.phase == "push":
            tau, _ = self.imp(q, qd, foot_target(self.h_takeoff), f_ff=np.array([0, 0, -self.push_force]))
            if not contact or hip_h > self.h_takeoff:
                self.phase = "flight"
                self.events["takeoff"] = t
                self.events["takeoff_speed"] = float(zd)
        elif self.phase == "flight":
            tau = self.pd(q, qd, self.q_air)
            if zd < 0 and "apex_t" not in self.events:
                self.events["apex_t"] = t
            if contact and zd < 0:
                self.phase = "land"
                self.events["touchdown"] = t
        else:                                   # landing: soft impedance back to the stand height
            tau, _ = self.land_imp(q, qd, foot_target(self.h_stand), f_ff=np.array([0, 0, -self.W]))
        self.apex = max(self.apex, z) if self.phase in ("flight",) else self.apex
        out = self.apply(d, tau)
        mujoco.mj_step(m, d)
        self.record(d, out, ({"stand": 0, "crouch": 1, "push": 2, "flight": 3, "land": 4}[self.phase],))


# ---------------------------------------------------------------------------------------------------
# 4. continuous hopping with apex-height regulation
# ---------------------------------------------------------------------------------------------------
class Hopper(RailBench):
    """Spring-mass hopping: a stiff virtual leg spring in stance, extra thrust after the bottom of the
    stance phase, leg extended to the touchdown pose in flight. The thrust is adapted after every hop
    so that the apex height of the body reaches ``apex_target``.
    """

    def __init__(self, m, h_td=0.33, k_leg=2500.0, apex_target=0.42, thrust0=80.0, gain=900.0):
        super().__init__(m)
        self.h_td, self.apex_target, self.thrust, self.gain = h_td, apex_target, thrust0, gain
        self.spring = CartesianImpedance(kp=(800, 800, k_leg), kd=(30, 30, 8))
        self.pd = JointPD(kp=(45, 45, 45), kd=(1.2, 1.2, 1.2))
        self.q_td = K.ik(foot_target(h_td))
        self.phase = "flight"
        self.apex_now = -np.inf
        self.apexes, self.thrusts, self.apex_times = [], [], []

    def __call__(self, m, d):
        q, qd = d.qpos[self.qa], d.qvel[self.va]
        z, zd, t = d.qpos[0], d.qvel[0], d.time
        contact = self.grf(d) > 1.0
        if self.phase == "flight":
            self.apex_now = max(self.apex_now, z)
            if contact and zd <= 0:
                self.phase = "compress"
                # adapt thrust from the apex error of the flight that just ended
                if t > 0.05:
                    err = self.apex_target - self.apex_now
                    self.thrust = float(np.clip(self.thrust + self.gain * err, 0.0, 600.0))
                    self.apexes.append(self.apex_now)
                    self.apex_times.append(t)
                    self.thrusts.append(self.thrust)
                self.apex_now = -np.inf
        elif self.phase == "compress" and zd > 0:
            self.phase = "thrust"
        elif self.phase == "thrust" and (not contact or -(K.fk(q)[2]) + FOOT_R > self.h_td + 0.03):
            self.phase = "flight"
        if self.phase == "flight":
            tau = self.pd(q, qd, self.q_td)
        else:
            ff = np.array([0, 0, -self.thrust]) if self.phase == "thrust" else np.zeros(3)
            tau, _ = self.spring(q, qd, foot_target(self.h_td + 0.03), f_ff=ff)
        out = self.apply(d, tau)
        mujoco.mj_step(m, d)
        self.record(d, out, ({"flight": 3, "compress": 5, "thrust": 2}[self.phase],))
