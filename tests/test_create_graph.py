from ElMasriMiniNN.autograd.tensor import Tensor


def test_grad_is_tensor_without_graph():
    x = Tensor(3.0)
    y = x**3

    y.backward()

    assert isinstance(x.grad, Tensor)
    assert x.grad.creator is None
    assert x.grad.data == 27.0  # 3x^2


def test_grad_is_tensor_with_graph():
    x = Tensor(3.0)
    y = x**3

    y.backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    assert x.grad.creator is not None
    assert x.grad.data == 27.0


def test_second_derivative():
    x = Tensor(3.0)
    y = x**3

    y.backward(create_graph=True)
    dy_dx = x.grad
    x.grad = None

    dy_dx.backward()

    assert isinstance(x.grad, Tensor)
    assert x.grad.data == 18.0  # 6x


def test_retain_graph():
    x = Tensor(2.0)
    y = x * x

    y.backward(retain_graph=True)
    y.backward()

    assert x.grad.data == 8.0  # 2x + 2x
