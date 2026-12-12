import numpy as np

from simulation import run_simulation, run_circle_simulation, run_mission_simulation, LEG1_START, LEG2_START, LANDING_START
from plots import plot_position, plot_orientation, plot_pg3_requirements, plot_xy_trajectory, plot_horizontal_speed, plot_altitude_error, plot_3d_trajectory
from controls import hover_control, flight_controller
from simulation import circle_reference, mission_reference
from parameters import *
import matplotlib.pyplot as plt
from simulation import circle_reference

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
plot_xy_trajectory(circle_solution, "pg2_circle")
plot_horizontal_speed(circle_solution, "pg2_circle")
plot_altitude_error(circle_solution, "pg2_circle")

# PG2: Combined performance figure

t = circle_solution.t
x = circle_solution.y[0]
y = circle_solution.y[1]
z = circle_solution.y[2]

vx = circle_solution.y[3]
vy = circle_solution.y[4]
ground_speed = np.sqrt(vx**2 + vy**2)

# Generate reference trajectory
reference = np.array([circle_reference(time)[0] for time in t])

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# (a) XY trajectory
axes[0].plot(reference[:, 0], reference[:, 1],
             '--', label='Reference trajectory')
axes[0].plot(x, y, label='Simulated trajectory')
axes[0].scatter(x[0], y[0], marker='o', s=60,
                label='Start', zorder=3)
axes[0].scatter(x[-1], y[-1], marker='X', s=70,
                label='End', zorder=3)
axes[0].set_xlabel('X Position (m)')
axes[0].set_ylabel('Y Position (m)')
axes[0].set_title('(a) Horizontal Trajectory')
axes[0].axis('equal')
axes[0].grid(True)
axes[0].legend(fontsize=8)

# (b) Altitude
axes[1].plot(t, z, label='Simulated altitude')
axes[1].axhline(1.0, linestyle='--',
                label='Reference altitude')
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Altitude (m)')
axes[1].set_title('(b) Altitude Tracking')
axes[1].grid(True)
axes[1].legend(fontsize=8)

# (c) Ground speed
axes[2].plot(t, ground_speed, label='Simulated speed')
axes[2].axhline(0.5, linestyle='--',
                label='Reference speed')
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Ground Speed (m/s)')
axes[2].set_title('(c) Ground Speed Tracking')
axes[2].grid(True)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig('pg2_circle_performance.png',
            dpi=300, bbox_inches='tight')
plt.show()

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
x_m, y_m, z_m = mission_solution.y[0], mission_solution.y[1], mission_solution.y[2]
vx_m, vy_m, vz_m = mission_solution.y[3], mission_solution.y[4], mission_solution.y[5]
ground_speed = np.hypot(vx_m, vy_m)

def leg_average_speed(t0, T=5.0):
    dx = np.interp(t0 + T, t_m, x_m) - np.interp(t0, t_m, x_m)
    dy = np.interp(t0 + T, t_m, y_m) - np.interp(t0, t_m, y_m)
    return np.hypot(dx, dy) / T

for name, t0 in [("leg 1", LEG1_START), ("leg 2", LEG2_START)]:
    window = (t_m >= t0) & (t_m <= t0 + 5.0)
    print(f"Average speed, {name} (m/s):", leg_average_speed(t0),
          "| peak:", np.max(ground_speed[window]))

landing = t_m >= LANDING_START
print("Max descent speed during landing (cm/s):", np.max(np.abs(vz_m[landing])) * 100)
print("Touchdown vertical speed (cm/s):", vz_m[-1] * 100)


# ER3: Mechanical motor energy calculations
# Mechanical power = sum of (motor torque * rotor angular velocity)

def calculate_energy(solution, reference_type):
    t = solution.t
    power = []

    # PG1 uses constant hover motor torques
    if reference_type == "hover":
        motor_torques = hover_control()

        for i in range(len(t)):
            rotor_speeds = solution.y[12:16, i]
            power.append(np.sum(motor_torques * rotor_speeds))

    # PG2 and PG3 use the flight controller
    else:
        for i, time in enumerate(t):

            if reference_type == "circle":
                position, velocity, acceleration = circle_reference(time)
                yaw = 0.0

            elif reference_type == "mission":
                position, velocity, acceleration, yaw = mission_reference(time)

            motor_torques = flight_controller(
                solution.y[:, i],
                position,
                velocity,
                desired_yaw=yaw,
                desired_acceleration=acceleration
            )

            rotor_speeds = solution.y[12:16, i]
            power.append(np.sum(motor_torques * rotor_speeds))

    power = np.array(power)
    energy_Wh = np.trapezoid(power, t) / 3600

    return np.mean(power), energy_Wh


# Calculate energy for all three performance goals
pg1_mean_power, pg1_energy = calculate_energy(hover_solution, "hover")
pg2_mean_power, pg2_energy = calculate_energy(circle_solution, "circle")
pg3_mean_power, pg3_energy = calculate_energy(mission_solution, "mission")

print("\nER3: MECHANICAL ENERGY SUMMARY")
print(f"PG1 Hover:   Mean Power = {pg1_mean_power:.2f} W | Energy = {pg1_energy:.3f} Wh")
print(f"PG2 Circle:  Mean Power = {pg2_mean_power:.2f} W | Energy = {pg2_energy:.3f} Wh")
print(f"PG3 Mission: Mean Power = {pg3_mean_power:.2f} W | Energy = {pg3_energy:.3f} Wh")

total_mechanical_energy = pg1_energy + pg2_energy + pg3_energy
print(f"Total mechanical energy: {total_mechanical_energy:.3f} Wh")

plot_position(mission_solution, "pg3_mission")
plot_orientation(mission_solution, "pg3_mission")
plot_pg3_requirements(mission_solution, "pg3_mission")
plot_3d_trajectory(mission_solution, "pg3_mission")

# ER3: Motor operating limit checks

MAX_ROTOR_SPEED = omega_max  # rad/s
MAX_MOTOR_TORQUE = Q_max # Nm

simulations = {
    "PG1 Hover": hover_solution,
    "PG2 Circle": circle_solution,
    "PG3 Mission": mission_solution
}

print("\nMOTOR LIMIT VALIDATION")

for name, solution in simulations.items():
    rotor_speeds = solution.y[12:16, :]

    if name == "PG1 Hover":
        torques = np.tile(hover_control()[:, None], (1, len(solution.t)))
    else:
        torques = []

        for i, time in enumerate(solution.t):
            if name == "PG2 Circle":
                position, velocity, acceleration = circle_reference(time)
                yaw = 0.0
            else:
                position, velocity, acceleration, yaw = mission_reference(time)

            q = flight_controller(
                solution.y[:, i],
                position,
                velocity,
                desired_yaw=yaw,
                desired_acceleration=acceleration
            )
            torques.append(q)

        torques = np.array(torques).T

    max_speed = np.max(np.abs(rotor_speeds))
    max_torque = np.max(np.abs(torques))

    print(f"\n{name}")
    print(f"Maximum rotor speed: {max_speed:.2f} rad/s")
    print(f"Rotor speed limit: {MAX_ROTOR_SPEED:.2f} rad/s")
    print(f"Maximum motor torque: {max_torque:.4f} Nm")
    print(f"Motor torque limit: {MAX_MOTOR_TORQUE:.2f} Nm")
    print("Rotor speed:", "PASS" if max_speed <= MAX_ROTOR_SPEED else "FAIL")
    print("Motor torque:", "PASS" if max_torque <= MAX_MOTOR_TORQUE else "FAIL")