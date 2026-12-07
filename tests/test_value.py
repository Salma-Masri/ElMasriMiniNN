class Value:
    def __init__(self, data, creator=None):
        self.data = data
        self.grad = 0.0
        self.creator = creator

    def __add__(self, other):
        return Add(self, other).forward()

    def __mul__(self, other):
        return Mul(self, other).forward()

    def __pow__(self, exponent):
        return Pow(self, exponent).forward()

    def backward(self):
        # Build topological order using DFS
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

        # The output's gradient starts at 1
        self.grad = 1.0

        # Process graph from output to inputs
        for node in reversed(topo):
            if node.creator is not None:
                node.creator.backward()


class Add:
    def __init__(self, a, b):
        self.inputs = [a, b]

    def forward(self):
        a, b = self.inputs
        self.output = Value(a.data + b.data, creator=self)
        return self.output

    def backward(self):
        a, b = self.inputs
        grad = self.output.grad

        a.grad += grad
        b.grad += grad


class Mul:
    def __init__(self, a, b):
        self.inputs = [a, b]

    def forward(self):
        a, b = self.inputs
        self.output = Value(a.data * b.data, creator=self)
        return self.output

    def backward(self):
        a, b = self.inputs
        grad = self.output.grad

        a.grad += b.data * grad
        b.grad += a.data * grad


class Pow:
    def __init__(self, a, exponent):
        self.inputs = [a]
        self.exponent = exponent

    def forward(self):
        a = self.inputs[0]
        self.output = Value(a.data**self.exponent, creator=self)
        return self.output

    def backward(self):
        a = self.inputs[0]
        grad = self.output.grad

        a.grad += self.exponent * a.data ** (self.exponent - 1) * grad


def test_value():
    x = Value(5.0)

    assert x.data == 5.0
    assert x.grad == 0.0
    assert x.creator is None


def operation():
    pass


x = Value(5.0, creator=operation)
print(x.data)
print(x.creator)
print(x.grad)


def test_backward_and_grad_accumulation():
    x = Value(3.0)

    a = x * x
    b = a + x

    b.backward()

    assert a.data == 9.0
    assert b.data == 12.0

    # b = x*x + x
    # db/dx = 2*x + 1 = 7

    assert x.grad == 7.0
    assert a.grad == 1.0
    assert b.grad == 1.0
