from .ops.arithmetic import Add, Sub, Mul, Pow, Neg
import numpy as np


class Tensor:

    def __init__(self, data, creator=None):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self.creator = creator

    def __add__(self, other):
        return Add().apply(self, self._to_tensor(other))

    def __mul__(self, other):
        return Mul().apply(self, self._to_tensor(other))

    def __sub__(self, other):
        return Sub().apply(self, self._to_tensor(other))

    def __pow__(self, other):
        return Pow().apply(self, self._to_tensor(other))

    def __neg__(self):
        return Neg().apply(self)

    @staticmethod
    def _to_tensor(value):
        if isinstance(value, Tensor):
            return value
        return Tensor(value)

    def backward(self):

        topo = []
        visited = set()

        def dfs(node):
            if node in visited:
                return

            visited.add(node)

            if node.creator is not None:
                for parent in node.creator.inputs:
                    dfs(parent)

            topo.append(node)

        dfs(self)

        self.grad = np.ones_like(self.data)

        for node in reversed(topo):
            if node.creator is not None:
                node.creator.backward(node.grad)
