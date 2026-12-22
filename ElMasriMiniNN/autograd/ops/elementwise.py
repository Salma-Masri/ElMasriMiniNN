from ..function import Function
import numpy as np


class Log(Function):

    def forward(self, a):
        return np.log(a)

    def backward(self, grad_output, a):
        # d(ln a)/da = 1/a
        return (grad_output * a**-1,)
