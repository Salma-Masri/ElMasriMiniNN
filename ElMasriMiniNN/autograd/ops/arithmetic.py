from ..function import Function
import numpy as np


def accumulate_grad(tensor, grad):
    tensor.grad += grad


class Add(Function):
    def forward(self, a, b):
        return a + b

    def backward(self, grad_output):
        a, b = self.inputs

        accumulate_grad(a, grad_output)
        accumulate_grad(b, grad_output)


class Sub(Function):

    def forward(self, a, b):
        return a - b

    def backward(self, grad_output):
        a, b = self.inputs

        accumulate_grad(a, grad_output)
        accumulate_grad(b, -grad_output)


class Mul(Function):

    def forward(self, a, b):
        return a * b

    def backward(self, grad_output):
        a, b = self.inputs

        grad_a = b.data * grad_output
        grad_b = a.data * grad_output

        accumulate_grad(a, grad_a)
        accumulate_grad(b, grad_b)


class Pow(Function):

    def forward(self, a, b):
        return a**b

    def backward(self, grad_output):
        a, b = self.inputs

        grad_a = b.data * (a.data ** (b.data - 1)) * grad_output
        grad_b = (a.data**b.data) * np.log(a.data) * grad_output

        accumulate_grad(a, grad_a)
        accumulate_grad(b, grad_b)


class Neg(Function):

    def forward(self, a):
        return -a

    def backward(self, grad_output):
        a = self.inputs[0]

        accumulate_grad(a, -grad_output)
