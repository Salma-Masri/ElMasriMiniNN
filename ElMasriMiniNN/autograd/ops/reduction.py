from ..function import Function
import numpy as np


class Sum(Function):

    def __init__(self, axis=None, keepdims=False):
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, a):
        self.input_shape = a.shape
        return np.sum(a, axis=self.axis, keepdims=self.keepdims)

    def backward(self, grad_output, a):
        from ..tensor import Tensor

        # Shape of the output if keepdims were True: summed axes become 1
        ndim = len(self.input_shape)
        if self.axis is None:
            axes = range(ndim)
        elif isinstance(self.axis, int):
            axes = [self.axis]
        else:
            axes = self.axis
        axes = [ax % ndim for ax in axes]  # handle negative axes
        kept_shape = tuple(
            1 if i in axes else size for i, size in enumerate(self.input_shape)
        )

        # Every input element gets the gradient of the sum it went into:
        # put the summed axes back as size 1, then broadcast to the input shape
        # grad = grad_output.reshape(kept_shape)

        # # return (grad * np.ones(self.input_shape),)
        grad = grad_output.reshape(kept_shape)

        ones = np.ones(self.input_shape)

        if isinstance(grad, Tensor):
            ones = Tensor(ones, requires_grad=False)

        return (grad * ones,)
