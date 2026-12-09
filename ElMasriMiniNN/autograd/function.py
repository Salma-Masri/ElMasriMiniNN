import weakref


class Function:

    def forward(self, *arrays):
        raise NotImplementedError

    def backward(self, grad_output):
        raise NotImplementedError

    def apply(self, *inputs):
        from .tensor import Tensor

        # Forward computation
        data_inputs = [tensor.data for tensor in inputs]
        output_data = self.forward(*data_inputs)

        # Create output Tensor and Connect output to its creator
        output = Tensor(data=output_data, creator=self)

        # Save inputs for backward
        self.inputs = inputs

        # Weak reference to output
        self.output = weakref.ref(output)

        return output
