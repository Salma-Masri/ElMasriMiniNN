from .ops.arithmetic import Add, Sub, Mul, Pow, Neg
from .ops.elementwise import Log
from .ops.reduction import Sum
from .ops.shape import Reshape
import numpy as np


def _unbroadcast(grad, shape):
    # Sum the gradient back down to the input's shape,
    # undoing the broadcasting numpy did in forward.
    # Works for ndarrays and Tensors (create_graph=True), both have .shape/.sum
    if grad.shape == shape:
        return grad

    # 1) Remove extra leading dims: (5, 2, 3) -> (2, 3)
    while len(grad.shape) > len(shape):
        grad = grad.sum(axis=0)

    # 2) Sum dims where the input had size 1: (2, 3) -> (1, 3)
    for axis, size in enumerate(shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad


class Tensor:

    def __init__(self, data, creator=None, requires_grad=True):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None  # becomes a Tensor after backward
        self.creator = creator
        # False: constant, backward never computes or stores a grad for it
        self.requires_grad = requires_grad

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

    def log(self):
        return Log().apply(self)

    @property  # not a part of basic operations, why to use it?
    def shape(self):
        return self.data.shape

    def item(self):  # not essential, look if you can remove it
        # Python float of a one-element Tensor
        return self.data.item()

    def sum(self, axis=None, keepdims=False):
        return Sum(axis, keepdims).apply(self)

    def reshape(self, *shape):
        # Accept both reshape(2, 3) and reshape((2, 3))
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        return Reshape(tuple(shape)).apply(self)

    @staticmethod
    def _to_tensor(value):
        if isinstance(value, Tensor):
            return value
        # Python numbers / arrays mixed into an expression are constants
        return Tensor(value, requires_grad=False)

    def _accumulate_grad(self, grad):
        if isinstance(grad, Tensor):
            # create_graph=True: grad is a Tensor with a graph
            if self.grad is None:
                self.grad = grad
            else:
                self.grad = self.grad + grad
        else:
            # create_graph=False: grad is a raw array, wrap it in a Tensor
            if self.grad is None:
                self.grad = Tensor(grad, requires_grad=False)
            else:
                self.grad = Tensor(self.grad.data + grad, requires_grad=False)

    def backward(self, retain_graph=False, create_graph=False):

        if not self.requires_grad:
            raise RuntimeError("backward() on a tensor that does not require grad")

        if create_graph:
            retain_graph = True

        # Topological order (parents before children), built with an
        # explicit stack instead of recursion, so deep graphs (long RNN
        # unrolls) don't hit Python's recursion limit.
        topo = []
        visited = set()
        stack = [(self, False)]

        while stack:
            node, parents_done = stack.pop()

            if parents_done:
                # All parents are already in topo, so node can go after them
                topo.append(node)
                continue

            if node in visited:
                continue
            visited.add(node)

            # Come back to this node after its parents are handled
            stack.append((node, True))
            if node.creator is not None:
                for parent in node.creator.inputs:
                    if parent not in visited:
                        stack.append((parent, False))

        # Start with gradient 1
        seed = np.ones_like(self.data)
        if create_graph:
            seed = Tensor(seed, requires_grad=False)

        # Gradients of all nodes during this pass
        grads = {self: seed}

        for node in reversed(topo):
            grad = grads.pop(node, None)
            if grad is None:
                continue

            # Leaf: save the gradient in .grad
            # A leaf is a starting Tensor in the computational graph, not necessarily a Tensor that has no children or uses.
            if node.creator is None:
                node._accumulate_grad(grad)
                continue

            input_grads = node.creator._backward(grad, create_graph)

            for parent, parent_grad in zip(node.creator.inputs, input_grads):
                # Constants get no grad (the op may also have returned None)
                if not parent.requires_grad or parent_grad is None:
                    continue
                parent_grad = _unbroadcast(parent_grad, parent.data.shape)
                if parent in grads:
                    grads[parent] = grads[parent] + parent_grad
                else:
                    grads[parent] = parent_grad

        # Free the graph
        if not retain_graph:
            for node in topo:
                node.creator = None
