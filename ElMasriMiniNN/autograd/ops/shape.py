from ..function import Function


class Reshape(Function):

    def __init__(self, shape):
        self.shape = shape

    def forward(self, a):
        self.input_shape = a.shape
        return a.reshape(self.shape)

    def backward(self, grad_output, a):
        # Reshape only moves values around, so reshape the grad back
        return (grad_output.reshape(self.input_shape),)
