import matplotlib.pyplot as plt

def plot_position(solution, prefix="hover"):
    time = solution.t
    states = solution.y

    plt.figure(figsize=(10, 6))

    plt.plot(time, states[0], linestyle='-', linewidth=2.5, label="X")
    plt.plot(time, states[1], linestyle='--', linewidth=2.5, label="Y")
    plt.plot(time, states[2], linestyle=':', linewidth=2.5, label="Z")

    plt.xlabel("Time (s)")
    plt.ylabel("Position (m)")
    plt.title("Drone Position vs. Time")
    plt.legend()
    plt.grid()
    plt.savefig(f"{prefix}_position.png", dpi=300, bbox_inches="tight")
    plt.show()


def plot_orientation(solution, prefix="hover"):
    time = solution.t
    states = solution.y

    plt.figure(figsize=(10, 6))

    plt.plot(time, states[6], linestyle='-', linewidth = 2.5, label="Roll")
    plt.plot(time, states[7], linestyle='--', linewidth = 2.5, label="Pitch")
    plt.plot(time, states[8], linestyle=':', linewidth = 2.5, label="Yaw")

    plt.xlabel("Time (s)")
    plt.ylabel("Angle (rad)")
    plt.title("Drone Orientation vs. Time")
    plt.legend()
    plt.grid()
    plt.savefig(f"{prefix}_orientation.png", dpi=300, bbox_inches="tight")
    plt.show()


def plot_pg3_requirements(solution, prefix="pg3_mission"):
    import numpy as np
    from simulation import mission_reference, LEG1_START, LEG2_START, LANDING_START

    t = solution.t
    vx, vy, vz = solution.y[3], solution.y[4], solution.y[5]
    x, y = solution.y[0], solution.y[1]
    ground_speed = np.hypot(vx, vy)

    ref_vel = np.array([mission_reference(ti)[1] for ti in t])
    ref_ground = np.hypot(ref_vel[:, 0], ref_vel[:, 1])

    # Three horizontal panels
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Leg 1 (+x)
    ax = axes[0]
    t0 = LEG1_START
    win = (t >= t0 - 1) & (t <= t0 + 9)

    dist = np.hypot(
        np.interp(t0 + 5, t, x) - np.interp(t0, t, x),
        np.interp(t0 + 5, t, y) - np.interp(t0, t, y)
    )

    ax.plot(t[win], ref_ground[win], "--", color="gray",
            linewidth=2, label="Reference")
    ax.plot(t[win], ground_speed[win], linewidth=2.5, label="Actual")
    ax.axhline(1.0, color="k", linestyle=":",
               label="1 m/s average target")
    ax.axvspan(t0, t0 + 5, color="tab:blue",
               alpha=0.08, label="5 m leg window")
    ax.set_title(f"Leg 1 (+x): average speed = {dist / 5:.3f} m/s")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Ground speed (m/s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid()

    # Panel 2: Leg 2 (+y)
    ax = axes[1]
    t0 = LEG2_START
    win = (t >= t0 - 1) & (t <= t0 + 9)

    dist = np.hypot(
        np.interp(t0 + 5, t, x) - np.interp(t0, t, x),
        np.interp(t0 + 5, t, y) - np.interp(t0, t, y)
    )

    ax.plot(t[win], ref_ground[win], "--", color="gray",
            linewidth=2, label="Reference")
    ax.plot(t[win], ground_speed[win], linewidth=2.5, label="Actual")
    ax.axhline(1.0, color="k", linestyle=":",
               label="1 m/s average target")
    ax.axvspan(t0, t0 + 5, color="tab:blue",
               alpha=0.08, label="5 m leg window")
    ax.set_title(f"Leg 2 (+y): average speed = {dist / 5:.3f} m/s")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Ground speed (m/s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid()

    # Panel 3: Landing descent
    ax = axes[2]
    land = t >= LANDING_START

    ax.plot(t[land], -ref_vel[land, 2] * 100, "--",
            color="gray", linewidth=2, label="Reference")
    ax.plot(t[land], -vz[land] * 100,
            linewidth=2.5, label="Actual")
    ax.axhline(1.0, color="r", linestyle="--",
               label="1 cm/s limit")
    ax.set_title(
        f"Landing: max descent speed = {np.max(-vz[land]) * 100:.2f} cm/s"
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Descent speed (cm/s)")
    ax.set_ylim(0, 1.2)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid()

    fig.tight_layout()
    plt.savefig(f"{prefix}_requirements.png", dpi=300, bbox_inches="tight")
    plt.show()


def plot_xy_trajectory(solution, prefix="pg2_circle"):
    import numpy as np
    import matplotlib.pyplot as plt

    time = solution.t
    x_actual = solution.y[0]
    y_actual = solution.y[1]

    # Desired circular trajectory
    radius = 2.0
    angular_speed = 0.25
    angle = angular_speed * time

    x_desired = radius * np.cos(angle)
    y_desired = radius * np.sin(angle)

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.plot(x_desired, y_desired, "--",
            linewidth=2, label="Desired trajectory")

    ax.plot(x_actual, y_actual,
            linewidth=2, label="Actual trajectory")

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_title("PG2: Actual vs. Desired Circular Trajectory")

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.legend()

    plt.savefig(
        f"{prefix}_xy_trajectory.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

    
def plot_horizontal_speed(solution, prefix="pg2_circle"):
    import numpy as np
    import matplotlib.pyplot as plt

    time = solution.t
    vx = solution.y[3]
    vy = solution.y[4]

    horizontal_speed = np.sqrt(vx**2 + vy**2)

    plt.figure(figsize=(10, 5))
    plt.plot(time, horizontal_speed, label="Actual horizontal speed")
    plt.axhline(0.5, color="red", linestyle="--",
                label="Desired speed (0.5 m/s)")

    plt.xlabel("Time (s)")
    plt.ylabel("Horizontal Speed (m/s)")
    plt.title("PG2: Horizontal Speed vs. Time")
    plt.grid(True)
    plt.legend()

    plt.savefig(f"{prefix}_horizontal_speed.png",
                dpi=300, bbox_inches="tight")
    plt.show()


def plot_altitude_error(solution, prefix="pg2_circle"):
    import numpy as np
    import matplotlib.pyplot as plt

    time = solution.t
    actual_altitude = solution.y[2]
    desired_altitude = 1.0

    altitude_error = actual_altitude - desired_altitude

    plt.figure(figsize=(10, 5))
    plt.plot(time, altitude_error, label="Altitude tracking error")
    plt.axhline(0, color="red", linestyle="--",
                label="Zero error (perfect tracking)")

    plt.xlabel("Time (s)")
    plt.ylabel("Altitude Error (m)")
    plt.title("PG2: Altitude Tracking Error vs. Time")
    plt.grid(True)
    plt.legend()

    plt.savefig(f"{prefix}_altitude_error.png",
                dpi=300, bbox_inches="tight")
    plt.show()


def plot_3d_trajectory(solution, prefix="pg3_mission"):
    import matplotlib.pyplot as plt

    x = solution.y[0]
    y = solution.y[1]
    z = solution.y[2]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Actual drone trajectory
    ax.plot(x, y, z, linewidth=2, label="Actual trajectory")

    # Mission waypoints
    waypoints = [
        (0, 0, 0),
        (0, 0, 1),
        (5, 0, 1),
        (5, 5, 1),
        (5, 5, 0)
    ]

    wx, wy, wz = zip(*waypoints)

    ax.scatter(wx, wy, wz, color="red", s=45,
               label="Mission waypoints")

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Altitude (m)")
    ax.set_title("PG3: 3D Drone Mission Trajectory")

    ax.legend()
    ax.grid(True)

    plt.savefig(f"{prefix}_3d_trajectory.png",
                dpi=300, bbox_inches="tight")
    plt.show()