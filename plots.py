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
    time = solution.t
    states = solution.y

    vx, vy, vz = states[3], states[4], states[5]
    ground_speed = (vx**2 + vy**2) ** 0.5

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9))

    # Ground speed during the two 5 m legs
    ax1.plot(time, ground_speed, linewidth=2.5, label="Ground speed")
    ax1.axhline(1.0, color="k", linestyle="--", label="1 m/s target (average)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Ground speed (m/s)")
    ax1.set_title("Horizontal Speed vs. Time")
    ax1.legend()
    ax1.grid()

    # Vertical speed during landing (cm/s), limit is 1 cm/s at touchdown
    ax2.plot(time, vz * 100, linewidth=2.5, label="Vertical speed")
    ax2.axhline(-1.0, color="r", linestyle="--", label="-1 cm/s landing limit")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Vertical speed (cm/s)")
    ax2.set_title("Vertical Speed vs. Time")
    ax2.set_xlim(60, time[-1])
    ax2.set_ylim(-2, 1)
    ax2.legend()
    ax2.grid()

    fig.tight_layout()
    plt.savefig(f"{prefix}_requirements.png", dpi=300, bbox_inches="tight")
    plt.show()