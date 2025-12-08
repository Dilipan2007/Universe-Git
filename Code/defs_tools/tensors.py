import sympy as sp
from itertools import product


class tensor:
    def __init__(self, *indices, rank: tuple, comp: sp.Array, var=None, metric=None):
        self.comp = comp
        self.metric = metric
        self.rank = rank
        self.var = var  # variables which the tensor comps are functions of
        self.indices = tuple(
            ["+" + chr(i) for i in range(97, 97 + rank[0])]
            + ["-" + chr(i) for i in range(97 + rank[0], 97 + sum(rank))]
        )
        self.dim = (self.comp.shape)[0]  # dimension of the vector space

        print(self.indices, self.dim, self.comp.shape)

    def __call__(self, *args, **kwds):
        self.indices = args
        print(self.indices, self.dim, self.comp.shape)
        return self

    def tensor_indices(self, inp):
        breaks = []
        ret = []
        for letter, index in enumerate(inp):
            if letter == chr(32):
                breaks.append(index)
        ret.append(inp[0 : breaks[0]])
        ret.extend([inp[breaks[k - 1] + 1 : breaks[k]] for k in range(1, len(breaks))])
        ret.append(inp[breaks[len(breaks) - 1] :])
        print(ret)

    def __mul__(self, other):
        result = []
        for i in self.indices:
            for j in other.indices:
                if i == "-" + j[1] or j == "-" + i[1]:
                    result.append([self.indices.index(i), other.indices.index(j)])
                elif i == j:
                    raise ValueError("Invalid free indices")
        idxs = list(product(range(self.dim), repeat=sum(self.rank + other.rank)))
        new_comp = sp.Array(
            [
                self.comp[tuple(i1)] * other.comp[tuple(i2)]
                for i1, i2 in [
                    (idx[: sum(self.rank)], idx[sum(self.rank) :]) for idx in idxs
                ]
            ],
            shape=self.comp.shape + other.comp.shape,
        )
        if len(result) != 0:
            # contraction
            pass

        return tensor(
            (self.rank[0] + other.rank[0], self.rank[1] + other.rank[1]), new_comp
        )

    def contract(self):
        pass


def tensor_indices(inp: str):
    breaks = []  # indices of spaces
    ret = []  # return value
    for index, letter in enumerate(inp):
        if letter == chr(32):
            breaks.append(index)
    print(breaks)
    ret.append(inp[0 : breaks[0]])
    ret.extend([inp[breaks[k - 1] + 1 : breaks[k]] for k in range(1, len(breaks))])
    ret.append(inp[breaks[len(breaks) - 1] :])

    indices = [indexx(i) for i in ret]
    print(ret, indices)
    return indices


class indexx:
    def __init__(self, name):
        self.name = name

    def __repr__(
        self,
    ):
        return self.name

    def __neg__(self):
        return "-" + self.name

    def __pos__(self):
        return "+" + self.name


iq = tensor_indices("p q y")
print(iq[0])
print(-iq[0])
