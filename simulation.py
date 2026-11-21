import numpy as np
from scipy.integrate import solve_ivp

from drone_model import drone_dynamics
from controls import hover_control, flight_controller
from parameters import *
from plots import plot_position, plot_orientation, plot_pg3_requirements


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

    # Initial position, velocity, and rotor speeds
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


# PG3: Full mission reference (minimum-jerk segments)
def min_jerk(s0, s1, T, t):
    tau = np.clip(t / T, 0.0, 1.0)
    d = s1 - s0
    pos = s0 + d * (10*tau**3 - 15*tau**4 + 6*tau**5)
    vel = d * (30*tau**2 - 60*tau**3 + 30*tau**4) / T
    acc = d * (60*tau - 180*tau**2 + 120*tau**3) / T**2
    return pos, vel, acc

WP = [np.array([0., 0., 0.]),    # 0: ground
      np.array([0., 0., 1.]),    # 1: 1 m up
      np.array([5., 0., 1.]),    # 2: after first 5 m leg
      np.array([5., 5., 1.]),    # 3: after second 5 m leg
      np.array([5., 5., 0.1]),   # 4: 10 cm above ground
      np.array([5., 5., 0.0])]   # 5: touchdown

# (duration, start pos, end pos, start yaw, end yaw)
SEGMENTS = [
    (8.0,  WP[0], WP[1], 0.0,     0.0),       # ascend
    (5.0,  WP[1], WP[2], 0.0,     0.0),       # 5 m at avg 1 m/s
    (4.0,  WP[2], WP[2], 0.0,     0.0),       # hover
    (5.0,  WP[2], WP[2], 0.0,     np.pi/2),   # yaw 90 deg left
    (5.0,  WP[2], WP[3], np.pi/2, np.pi/2),   # 5 m at avg 1 m/s
    (4.0,  WP[3], WP[3], np.pi/2, np.pi/2),   # hover
    (30.0, WP[3], WP[4], np.pi/2, np.pi/2),   # descend 1 -> 0.1 m
    (20.0, WP[4], WP[5], np.pi/2, np.pi/2),   # final 0.1 m, < 1 cm/s
]
T_MISSION = sum(s[0] for s in SEGMENTS)


def mission_reference(t):
    t_start = 0.0
    for T, p0, p1, y0, y1 in SEGMENTS:
        if t < t_start + T:
            pos, vel, acc = min_jerk(p0, p1, T, t - t_start)
            yaw, _, _ = min_jerk(y0, y1, T, t - t_start)
            return pos, vel, acc, float(yaw)
        t_start += T
    return WP[-1], np.zeros(3), np.zeros(3), np.pi/2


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
        t_eval=np.linspace(0, T_MISSION, 2000),
        rtol=1e-6,
        atol=1e-8,
        max_step=0.01
    )

    return solution


# Run PG1: Hover
hover_solution = run_simulation(120)

print("\nPG1: HOVER")
print("Simulation successful:", hover_solution.success)
print("Solver message:", hover_solution.message)
print("Final position:", hover_solution.y[0:3, -1])

plot_position(hover_solution, "pg1_hover")
plot_orientation(hover_solution, "pg1_hover")


# Run PG2: Circular flight
circle_solution = run_circle_simulation(60)

print("\nPG2: CIRCULAR FLIGHT")
print("Simulation successful:", circle_solution.success)
print("Solver message:", circle_solution.message)
print("Final position:", circle_solution.y[0:3, -1])
print("Maximum rotor speed:", np.max(circle_solution.y[12:16]))
print("Minimum rotor speed:", np.min(circle_solution.y[12:16]))
print("Maximum absolute roll:", np.max(np.abs(circle_solution.y[6])))
print("Maximum absolute pitch:", np.max(np.abs(circle_solution.y[7])))

plot_position(circle_solution, "pg2_circle")
plot_orientation(circle_solution, "pg2_circle")


# Run PG3: Full mission
mission_solution = run_mission_simulation()

print("\nPG3: FULL MISSION")
print("Simulation successful:", mission_solution.success)
print("Solver message:", mission_solution.message)
print("Final position:", mission_solution.y[0:3, -1])
print("Final yaw (deg):", np.degrees(mission_solution.y[8, -1]))
print("Final vertical speed (m/s):", mission_solution.y[5, -1])
print("Maximum rotor speed:", np.max(mission_solution.y[12:16]))
print("Minimum rotor speed:", np.min(mission_solution.y[12:16]))

# PG3 requirement checks
t_m = mission_solution.t
vx_m, vy_m, vz_m = mission_solution.y[3], mission_solution.y[4], mission_solution.y[5]
leg1 = (t_m >= 8) & (t_m <= 13)
leg2 = (t_m >= 22) & (t_m <= 27)
x_m, y_m = mission_solution.y[0], mission_solution.y[1]
avg1 = np.hypot(np.interp(13, t_m, x_m) - np.interp(8, t_m, x_m),
                np.interp(13, t_m, y_m) - np.interp(8, t_m, y_m)) / 5.0
avg2 = np.hypot(np.interp(27, t_m, x_m) - np.interp(22, t_m, x_m),
                np.interp(27, t_m, y_m) - np.interp(22, t_m, y_m)) / 5.0
print("Average speed, leg 1 (m/s):", avg1, "| peak:", np.max(np.hypot(vx_m, vy_m)[leg1]))
print("Average speed, leg 2 (m/s):", avg2, "| peak:", np.max(np.hypot(vx_m, vy_m)[leg2]))
print("Touchdown vertical speed (cm/s):", vz_m[-1] * 100)
print("Max descent speed in final 0.1 m (cm/s):", np.max(np.abs(vz_m[t_m >= 61])) * 100)

plot_position(mission_solution, "pg3_mission")
plot_orientation(mission_solution, "pg3_mission")
plot_pg3_requirements(mission_solution, "pg3_mission")