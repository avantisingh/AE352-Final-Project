import numpy as np

from parameters import *

def hover_control():
    # Returns motor torques for a stable hover.
    # All four motors receive equal torque.
    
    motor_torques = np.array([
        Q_hover,
        Q_hover,
        Q_hover,
        Q_hover
    ])

    return motor_torques

def position_control(state, desired_position, desired_velocity,
                     desired_acceleration=None):

    if desired_acceleration is None:
        desired_acceleration = np.zeros(3)

    position_error = desired_position - state[0:3]
    velocity_error = desired_velocity - state[3:6]

    Kp = np.array([2.5, 2.5, 5.0])
    Kd = np.array([3.2, 3.2, 3.0])   # ~critically damped horizontal (Kd = 2*sqrt(Kp))

    return desired_acceleration + Kp * position_error + Kd * velocity_error


def calculate_required_thrust(acceleration_command):
    force = np.array([
        acceleration_command[0],
        acceleration_command[1],
        acceleration_command[2] + g
    ])

    return m * np.linalg.norm(force)


def calculate_desired_attitude(acceleration_command, desired_yaw=0.0):

    # desired thrust direction
    thrust_direction = np.array([
        acceleration_command[0],
        acceleration_command[1],
        acceleration_command[2] + g
    ])

    thrust_direction = thrust_direction / np.linalg.norm(thrust_direction)

    bx, by, bz = thrust_direction

    #  desired yaw
    bx_rotated = (
        np.cos(desired_yaw) * bx
        + np.sin(desired_yaw) * by
    )

    by_rotated = (
        -np.sin(desired_yaw) * bx
        + np.cos(desired_yaw) * by
    )

    # desired roll and pitch
    desired_roll = np.arcsin(
        np.clip(-by_rotated, -1.0, 1.0)
    )

    desired_pitch = np.arctan2(bx_rotated, bz)

    return desired_roll, desired_pitch


def attitude_control(state, desired_roll, desired_pitch, desired_yaw):

    # Current Euler angles
    phi, theta, psi = state[6:9]

    # Current angular velocities
    p, q, r = state[9:12]

    # angle errors
    yaw_error = (desired_yaw - psi + np.pi) % (2 * np.pi) - np.pi

    attitude_error = np.array([
        desired_roll - phi,
        desired_pitch - theta,
        yaw_error
    ])

    angular_velocity = np.array([p, q, r])

    # attitude PD gains
    # roll/pitch loop ~10x faster than position loop so tilt tracks the command
    Kp = np.array([300.0, 300.0, 30.0])
    Kd = np.array([34.0, 34.0, 6.0])

    angular_acceleration_command = (
        Kp * attitude_error
        - Kd * angular_velocity
    )

    return angular_acceleration_command


def calculate_required_moments(state, angular_acceleration_command):

    # current angular velocities
    p, q, r = state[9:12]

    # current rotor speeds
    omega = state[12:16]

    # rotor angular momentum
    h = Jr * np.sum(spin_directions * omega)

    # desired angular accelerations
    p_dot, q_dot, r_dot = angular_acceleration_command

    # calculate required moments
    tau_x = (
        Ixx * p_dot
        - (Iyy - Izz) * q * r
        + q * h
    )

    tau_y = (
        Iyy * q_dot
        - (Izz - Ixx) * r * p
        - p * h
    )

    tau_z = (
        Izz * r_dot
        - (Ixx - Iyy) * p * q
    )

    return np.array([tau_x, tau_y, tau_z])

def allocate_rotor_speeds(total_thrust, moments):
    tau_x, tau_y, tau_z = moments

    motor_matrix = np.array([
        [kf, kf, kf, kf],
        [a*kf, -a*kf, -a*kf, a*kf],
        [-a*kf, -a*kf, a*kf, a*kf],
        [-kq, kq, -kq, kq]
    ])

    desired_wrench = np.array([
        total_thrust,
        tau_x,
        tau_y,
        tau_z
    ])

    rotor_speed_squared = np.linalg.solve(
        motor_matrix, desired_wrench
    )

    rotor_speed_squared = np.clip(
        rotor_speed_squared, 0, omega_max**2
    )

    desired_rotor_speeds = np.sqrt(rotor_speed_squared)

    return desired_rotor_speeds

def calculate_motor_torques(state, desired_rotor_speeds):

    # current rotor speeds
    current_omega = state[12:16]

    # rotor speed error
    speed_error = desired_rotor_speeds - current_omega

    # rotor speed controller gain
    K_omega = 200.0

    # desired rotor acceleration
    desired_omega_dot = K_omega * speed_error

    # calculate required motor torques
    motor_torques = (
        Jr * desired_omega_dot
        + kq * current_omega**2
    )

    # apply motor torque limits
    motor_torques = np.clip(motor_torques, 0, Q_max)

    return motor_torques

def flight_controller(
    state,
    desired_position,
    desired_velocity,
    desired_yaw=0.0,
    desired_acceleration = None
):
    # Step 1: Position control
    acceleration = position_control(state, desired_position, desired_velocity, desired_acceleration)

    # Step 2: Required thrust
    thrust = calculate_required_thrust(acceleration)

    # Step 3: Desired roll and pitch
    roll, pitch = calculate_desired_attitude(
        acceleration,
        desired_yaw
    )

    # Step 4: Attitude control
    angular_acceleration = attitude_control(
        state,
        roll,
        pitch,
        desired_yaw
    )

    # Step 5: Required rotational moments
    moments = calculate_required_moments(
        state,
        angular_acceleration
    )

    # Step 6: Desired rotor speeds
    rotor_speeds = allocate_rotor_speeds(
        thrust,
        moments
    )

    # Step 7: Motor torques
    motor_torques = calculate_motor_torques(
        state,
        rotor_speeds
    )

    return motor_torques