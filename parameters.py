import numpy as np

# drone physical properties
m = 1.6017 # mass (kg)
g = 9.81 # gravity (m/s^2)

# moments of inertia
Ixx = 0.0225 # kg m^2
Iyy = 0.0218 # kg m^2
Izz = 0.0307 # kg m^2

# rotor configuration
L = 0.250
a = L/np.sqrt(2)

# rotor axial moment of inertia
Jr = 7.47e-5 # kg m^2 (estimated)

# aerodynamic coefficients
kf = 1.230e-5 # thrust
kq = 1.726e-7 # drag-torque coefficient

# rotor limits
omega_max = 955 # max rotor speed (rad/s)
Q_max = 0.17 # max motor torque (Nm)

# hover conditions
omega_hover = np.sqrt(m * g / (4 * kf)) # rotor speed for hover (rad/s)
Q_hover = kq * omega_hover**2 # motor torque to maintain hover speed (N m)

# rotor spin directions
spin_directions = np.array([1, -1, 1, -1])