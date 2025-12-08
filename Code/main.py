from defs_tools.vectors import v3
from core.particle import particle
import sympy
import numpy as np
from mechanics import classical
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


w = v3(0, 0, 0)
m = 5.9722e24
M = 1.989e30
G = 6.67430e-11
r = 1

part = particle(5, w, w, w, r)
n = 2  # mass=1, pos=(0,1,2) vel=(1,0,0), w=(0,0,0), r=1
particles = np.array(
    [particle(i + 1, v3(0, 0, 0), v3(0, -10, 0), v3(0, 0, 0), 1) for i in range(n)]
)
p1 = particle(
    2,
    v3(0, 1, 0),
    v3(-1, -1, 0),
    v3(7.2921159 * 10 ** (-5), np.pi, 0.4091, "p"),
    0.1,
)  # for earth inn summer
p2 = particle(1, v3(0, 0, 0), v3(1, 1, 0), w, 0.1)
p3 = particle(1, v3(1, 0, 0), v3(1, 1, 0), w, 0.1)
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


V = 0
test = classical.evolve([p2, p3], V, 0, 20, p, v, t)
yo = test.run(n=50)
print(yo)
xs = [[], []]
ts = [[], []]
