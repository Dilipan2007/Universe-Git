import numpy as np
import random
import matplotlib.pyplot as plt
from defs_tools.vectors import v3


class v2:
    def __init__(self, v1, v2):
        self.v1 = v1
        self.v2 = v2
        self.v = np.array([self.v1, self.v2])
        self.r = np.linalg.norm(self.v)
        if self.r == 0:
            self.theta = 0
        else:
            self.theta = np.arctan2(self.v2, self.v1)

    def __add__(self, o):
        return v2(self.v1 + o.v1, self.v2 + o.v2)

    def __sub__(self, o):
        return self + v2(-o.v1, -o.v2)


d = 1
holes = [5, 4, 6]
sheet = np.full((3, 3), dtype=object, fill_value=2)
for index in np.ndindex(sheet.shape):
    if index[0] > 0 and index[1] > 0:
        print(sheet[*(v2(*index) - v2(1, 1)).v])
for pixel in np.ndindex(sheet.shape):
    phase=0
    for hole in holes:
        if hole == pixel:
            phase += ((v2(*pixel)-v2(*hole)).r +d)**(1/2)
    sheet[pixel] = phase
