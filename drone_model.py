# libraries
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# import parameters
from parameters import *

# state vector
X, Y, Z = 0, 1, 2
VX, VY, VZ = 3, 4, 5
PHI, THETA, PSI = 6, 7, 8
P, Q, R = 9, 10, 11
W1, W2, W3, W4 = 12, 13, 14, 15
STATE_SIZE = 16

# coordinate transformation
def rotation_matrix(phi, theta, psi):
    # x-axis rotation (roll)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(phi), -np.sin(phi)],
        [0, np.sin(phi), np.cos(phi)]
    ])

    # y-axis rotation (pitch)
    Ry = np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)]
    ])

    # rotation about z-axis (yaw)
    Rz = np.array([
        [np.cos(psi), -np.sin(psi), 0],
        [np.sin(psi), np.cos(psi), 0],
        [0, 0, 1]
    ])

    # combine rotations
    R = Rz @ Ry @ Rx

    return R

# thrust
def calculate_thrust(omega):
    # thrust by each motor
    rotor_thrust = kf * omega**2

    #add thrust
    total_thrust = np.sum(rotor_thrust)

    return total_thrust    

# inertial frame
def calculate_inertial_force(phi, theta, psi, total_thrust):
    # calculate rotation matrix
    R = rotation_matrix(phi, theta, psi)

    # thrust vector in moving body frame
    thrust_body = np.array([0, 0, total_thrust])

    # thrust into fixed inertial frame
    thrust_inertial = R @ thrust_body

    return thrust_inertial

def calculate_acceleration(thrust_inertial):

    # acceleration in each direction
    ax = thrust_inertial[0] / m
    ay = thrust_inertial[1] / m
    az = (thrust_inertial[2] / m) - g

    # acceleration vector
    acceleration = np.array([ax, ay, az])

    return acceleration

# calculate moments

def calculate_moments(omega, motor_torques):

    # roll torque
    tau_x = a * kf * (
        omega[0]**2 - omega[1]**2
        - omega[2]**2 + omega[3]**2
    )

    # pitch torque
    tau_y = a * kf * (
        -omega[0]**2 - omega[1]**2
        + omega[2]**2 + omega[3]**2
    )

    # yaw torque
    tau_z = -np.sum(spin_directions * motor_torques)
    
    moments = np.array([tau_x, tau_y, tau_z])

    return moments

# angular acceleration
def calculate_angular_acceleration(omega, moments, p, q, r,Ixx, Iyy, Izz, Jr):

    # total rotor angular momentum
    h = Jr * np.sum(spin_directions * omega)

    tau_x, tau_y, tau_z = moments

    # angular acceleration about the x-axis
    p_dot = (
        tau_x + (Iyy - Izz) * q * r - q * h
    ) / Ixx

    # angular acceleration about the y-axis
    q_dot = (
        tau_y + (Izz - Ixx) * r * p + p * h
    ) / Iyy

    # angular acceleration about the z-axis
    r_dot = (
        tau_z + (Ixx - Iyy) * p * q
    ) / Izz

    return np.array([p_dot, q_dot, r_dot])

# euler angle rates
def calculate_euler_rates(phi, theta, p, q, r):

    # rate of change of each Euler angle
    phi_dot = p + q * np.sin(phi) * np.tan(theta) \
                + r * np.cos(phi) * np.tan(theta)

    theta_dot = q * np.cos(phi) - r * np.sin(phi)

    psi_dot = (q * np.sin(phi) + r * np.cos(phi)) \
                / np.cos(theta)

    return np.array([phi_dot, theta_dot, psi_dot])

# rotor acceleration

def calculate_rotor_acceleration(omega, motor_torques, Jr):

    # rate of change of each rotor's speed
    omega_dot = (
        motor_torques - kq * omega**2
    ) / Jr

    return omega_dot

# 16 state vector

def drone_dynamics(t, state, motor_torques, Ixx, Iyy, Izz, Jr):

    # current state variables
    x, y, z = state[0:3]
    vx, vy, vz = state[3:6]
    phi, theta, psi = state[6:9]
    p, q, r = state[9:12]
    omega = state[12:16]

    # translational dynamics
    total_thrust = calculate_thrust(omega)
    thrust_inertial = calculate_inertial_force(
        phi, theta, psi, total_thrust
    )
    acceleration = calculate_acceleration(thrust_inertial)

    # rotational dynamics
    moments = calculate_moments(omega, motor_torques)

    angular_acceleration = calculate_angular_acceleration(
        omega, moments, p, q, r, Ixx, Iyy, Izz, Jr
    )

    # euler angle rates
    euler_rates = calculate_euler_rates(
        phi, theta, p, q, r
    )

    # rotor dynamics
    rotor_acceleration = calculate_rotor_acceleration(
        omega, motor_torques, Jr
    )

    # all 16 state derivatives
    state_dot = np.zeros(STATE_SIZE)

    state_dot[0:3] = [vx, vy, vz]
    state_dot[3:6] = acceleration
    state_dot[6:9] = euler_rates
    state_dot[9:12] = angular_acceleration
    state_dot[12:16] = rotor_acceleration

    return state_dot
