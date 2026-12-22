import weakref


class Function:

    def forward(self, *arrays):
        raise NotImplementedError

    def backward(self, grad_output, *inputs):
        raise NotImplementedError

    def apply(self, *inputs):
        from .tensor import Tensor

        # Forward computation
        data_inputs = [tensor.data for tensor in inputs]
        output_data = self.forward(*data_inputs)

        # Which inputs need a grad; backward can skip the others
        self.needs_input_grad = tuple(tensor.requires_grad for tensor in inputs)
        requires_grad = any(self.needs_input_grad)

        # Create output Tensor and connect it to its creator.
        # If no input needs a grad, the output is a constant: no graph.
        output = Tensor(
            data=output_data,
            creator=self if requires_grad else None,
            requires_grad=requires_grad,
        )

        # Save inputs for backward
        self.inputs = inputs

        # Weak reference to output
        self.output = weakref.ref(output)

        return output

    def _backward(self, grad_output, create_graph):
        # create_graph=True: use Tensors, so the gradient gets a graph
        # create_graph=False: use raw arrays, no graph is built
        if create_graph:
            args = self.inputs
        else:
            args = [tensor.data for tensor in self.inputs]

        return self.backward(grad_output, *args)
