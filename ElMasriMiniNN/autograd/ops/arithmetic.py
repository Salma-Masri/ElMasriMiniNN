from ..function import Function
import numpy as np


def log(x):
    # np.log for raw arrays, Log op for Tensors (create_graph=True)
    if isinstance(x, np.ndarray):
        return np.log(x)
    return x.log()


class Add(Function):
    def forward(self, a, b):
        return a + b

    def backward(self, grad_output, a, b):
        return grad_output, grad_output


class Sub(Function):

    def forward(self, a, b):
        return a - b

    def backward(self, grad_output, a, b):
        return grad_output, -grad_output


class Mul(Function):

    def forward(self, a, b):
        return a * b

    def backward(self, grad_output, a, b):
        grad_a = b * grad_output
        grad_b = a * grad_output
        return grad_a, grad_b


class Pow(Function):

    def forward(self, a, b):
        return a**b

    def backward(self, grad_output, a, b):
        grad_a = None
        grad_b = None
        if self.needs_input_grad[0]:
            grad_a = b * (a ** (b - 1)) * grad_output
        # Only when the exponent needs a grad: log(a) is nan for a <= 0
        if self.needs_input_grad[1]:
            grad_b = (a**b) * log(a) * grad_output
        return grad_a, grad_b


class Neg(Function):

    def forward(self, a):
        return -a

    def backward(self, grad_output, a):
        return (-grad_output,)
