import sympy
import numpy as np
import random
from core.particle import particle
from defs_tools.vectors import v3
from mechanics import classical
import json

# creating dwarf galaxies
n = 5  # number of masses in galaxy

# creating variables
t = sympy.symbols("time")
p = np.array(
    [
        np.array([sympy.Function(f"r_{partic}_{axis}")(t) for axis in range(1, 4)])
        for partic in range(1, n + 1)
    ]
)

v = np.array(
    [
        np.array([sympy.diff(p[partic, axis]) for axis in range(3)])
        for partic in range(n)
    ]
)

# parameters in 10^7 solar masses, 0.5 kiloparsecs, megayears
a = 1  # scale radius
M = 1  # mass of dwarf galaxy
G = 1  # gravitational constant
m = M / n  # mass of each particle
com = [1, 1, 1]  # center of mass of the dwarf galaxy
M_disc = 100  # Mass of disc
# Disc parameters
c = 2
d = 2

# position vectors
R = 10 * a  # Box length
den_max = 3 * M / (4 * np.pi * (a**3))  # maximum density at center

positions = []
velocities = []

for i in range(n):
    while True:
        x = com[0] + random.uniform(-a, a)
        y = com[1] + random.uniform(-a, a)
        z = com[2] + random.uniform(-a, a)
        r = np.sqrt(x**2 + y**2 + z**2)
        den = 3 * M * (a**2) / (4 * np.pi * (r**2 + a**2) ** (5 / 2))  # density at r
        ran_den = random.uniform(0, den_max)  # rejection method
        if ran_den < den:
            positions.append((x, y, z))
            # assigning velocity
            pot = -G * M / ((r**2 + a**2) ** 0.5)  # potential at r
            v_esc = (2 * abs(pot) / m) ** 0.5  # escape velocity
            g_max = 0.0431  # maximum value of velocity density function
            ve = 0
            while True:
                q = random.uniform(0, 1)  # q=v/v_esc
                w = random.uniform(0, g_max)
                if w > (q**2) * ((1 - q**2) ** 3.5):  # density for that q, rejection
                    ve = q * v_esc
                    break
            # randomize v
            velocities.append(
                ve
                * v3(
                    random.uniform(1, 10), random.uniform(1, 10), random.uniform(1, 10)
                )
                .unit()
                .v
            )
            break

# Creating particles
particles = np.array(
    [
        particle(
            m,
            v3(positions[i][0], positions[i][1], positions[i][2]),
            v3(velocities[i][0], velocities[i][1], velocities[i][2]),
            v3(0, 0, 0),
            0.01,
        )
        for i in range(n)
    ]
)

# Defining interaction potential
I_V = 0
for i in range(n):
    I_V += sum(
        [
            -G
            * m**2
            / (
                p[i, 0] ** 2
                + p[i, 1] ** 2
                + p[i, 2] ** 2
                - (p[j, 0] ** 2 + p[j, 1] ** 2 + p[j, 2] ** 2)
            )
            for j in range(i + 1, n)
        ]
    )

# Defining disc potential - Miyamoto_Nagai
M_N_V = sum(
    [
        -G
        * M_disc
        / (((p[i, 0] ** 2 + p[i, 1] ** 2) + (c + (p[i, 2] ** 2 + d**2))) ** 0.5)
        for i in range(n)
    ]
)

# Kinetic energy
KE = sum([m * (v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2) for i in range(n)])

# Lagrangian
L = KE - I_V - M_N_V


podu = classical.evolve(particles, -(I_V + M_N_V), 0, 20, p, v, t)
time_steps = 100
print("poda")
data = podu.run(n=time_steps)
print("dei")
trajectory = [[] for partic in range(n)]
# formatting
for partic in range(n):
    for t in range(time_steps):
        trajectory[partic].append(list(data[partic][t][0]))

print(trajectory)
json_object = json.dumps(trajectory, indent=None)


print(f"const rowData = '{json_object}';")
