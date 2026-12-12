import numpy as np
from scipy.integrate import solve_ivp

from drone_model import drone_dynamics
from controls import hover_control, flight_controller
from parameters import *


# PG1: Hover simulation
def run_simulation(duration=120):

    initial_state = np.zeros(16)
    initial_state[2] = 1.0
    initial_state[12:16] = omega_hover

    motor_torques = hover_control()

    solution = solve_ivp(
        lambda t, state: drone_dynamics(
            t, state, motor_torques, Ixx, Iyy, Izz, Jr
        ),
        [0, duration],
        initial_state,
        t_eval=np.linspace(0, duration, 1200)
    )

    return solution


# PG2: Circular flight reference
def circle_reference(t):

    radius = 2.0
    speed = 0.5
    angular_speed = speed / radius

    angle = angular_speed * t

    position = np.array([
        radius * np.cos(angle),
        radius * np.sin(angle),
        1.0
    ])

    velocity = np.array([
        -radius * angular_speed * np.sin(angle),
        radius * angular_speed * np.cos(angle),
        0.0
    ])

    acceleration = np.array([
        -radius * angular_speed**2 * np.cos(angle),
        -radius * angular_speed**2 * np.sin(angle),
        0.0
    ])

    return position, velocity, acceleration


# PG2: Circular flight simulation
def run_circle_simulation(duration=60):

    initial_state = np.zeros(16)

    # initial position, velocity, and rotor speeds
    initial_state[0] = 2.0
    initial_state[2] = 1.0
    initial_state[4] = 0.5
    initial_state[12:16] = omega_hover

    def equations(t, state):

        position, velocity, acceleration = circle_reference(t)

        motor_torques = flight_controller(
            state,
            position,
            velocity,
            desired_yaw=0.0,
            desired_acceleration=acceleration
        )

        return drone_dynamics(
            t, state, motor_torques, Ixx, Iyy, Izz, Jr
        )

    solution = solve_ivp(
        equations,
        [0, duration],
        initial_state,
        t_eval=np.linspace(0, duration, 1200),
        rtol=1e-6,
        atol=1e-8,
        max_step=0.01
    )

    return solution


# PG3: Full mission reference 
def smooth_path(s0, s1, T, t):
    tau = np.clip(t / T, 0.0, 1.0)
    d = s1 - s0
    pos = s0 + d * (10*tau**3 - 15*tau**4 + 6*tau**5)
    vel = d * (30*tau**2 - 60*tau**3 + 30*tau**4) / T
    acc = d * (60*tau - 180*tau**2 + 120*tau**3) / T**2
    return pos, vel, acc

# PG3: Mission waypoints
WP = [
    np.array([0., 0., 0.]),  # Ground / takeoff
    np.array([0., 0., 1.]),  # 1 m altitude
    np.array([5., 0., 1.]),  # End of first 5 m leg
    np.array([5., 5., 1.]),  # End of second 5 m leg
    np.array([5., 5., 0.])   # Touchdown
]

# (duration, start position, end position, start yaw, end yaw)
SEGMENTS = [
    (8.0,   WP[0], WP[1], 0.0,     0.0),       # Vertical takeoff
    (5.0,   WP[1], WP[2], 0.0,     0.0),       # First 5 m leg
    (4.0,   WP[2], WP[2], 0.0,     0.0),       # Hover
    (5.0,   WP[2], WP[2], 0.0,     np.pi/2),   # Yaw 90 degrees left
    (5.0,   WP[2], WP[3], np.pi/2, np.pi/2),   # Second 5 m leg
    (4.0,   WP[3], WP[3], np.pi/2, np.pi/2),   # Hover
    (240.0, WP[3], WP[4], np.pi/2, np.pi/2)    # Vertical landing (peak 1.875*1m/240s = 0.78 cm/s)
]

T_MISSION = sum(s[0] for s in SEGMENTS)

# start time of each segment (used by main.py / plots for requirement checks)
SEGMENT_STARTS = np.cumsum([0.0] + [s[0] for s in SEGMENTS[:-1]])
LEG1_START, LEG2_START, LANDING_START = SEGMENT_STARTS[1], SEGMENT_STARTS[4], SEGMENT_STARTS[6]


def mission_reference(t):
    t_start = 0.0
    for T, p0, p1, y0, y1 in SEGMENTS:
        if t < t_start + T:
            pos, vel, acc = smooth_path(p0, p1, T, t - t_start)
            yaw, _, _ = smooth_path(y0, y1, T, t - t_start)
            return pos, vel, acc, float(yaw)
        t_start += T
    return WP[4], np.zeros(3), np.zeros(3), np.pi/2

# PG3: Full mission simulation
def run_mission_simulation():

    initial_state = np.zeros(16)
    initial_state[12:16] = omega_hover

    def equations(t, state):

        position, velocity, acceleration, yaw = mission_reference(t)

        motor_torques = flight_controller(
            state,
            position,
            velocity,
            desired_yaw=yaw,
            desired_acceleration=acceleration
        )

        return drone_dynamics(
            t, state, motor_torques, Ixx, Iyy, Izz, Jr
        )

    solution = solve_ivp(
        equations,
        [0, T_MISSION],
        initial_state,
        t_eval=np.linspace(0, T_MISSION, 3000),
        rtol=1e-6,
        atol=1e-8,
        max_step=0.01
    )

    return solution