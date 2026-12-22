import numpy as np

from ElMasriMiniNN.autograd.tensor import Tensor


def test_sum_all():
    x = Tensor(np.arange(6.0).reshape(2, 3))
    y = x.sum()

    y.backward()

    assert y.data == 15.0
    assert np.array_equal(x.grad.data, np.ones((2, 3)))


def test_sum_axis():
    x = Tensor(np.arange(6.0).reshape(2, 3))
    w = Tensor(np.array([1.0, 2.0]))
    y = (x.sum(axis=1) * w).sum()  # row sums weighted by w

    y.backward()

    assert np.array_equal(x.grad.data, [[1, 1, 1], [2, 2, 2]])


def test_sum_negative_axis_keepdims():
    x = Tensor(np.arange(6.0).reshape(2, 3))
    s = x.sum(axis=-1, keepdims=True)

    assert s.shape == (2, 1)

    (s * s).sum().backward()

    # d/dx of sum_i (row_i)^2 = 2 * row_i for every element of row i
    assert np.array_equal(x.grad.data, [[6, 6, 6], [24, 24, 24]])


def test_reshape():
    x = Tensor(np.arange(6.0))
    y = x.reshape(2, 3)

    assert y.shape == (2, 3)

    w = Tensor(np.arange(6.0).reshape(2, 3))
    (y * w).sum().backward()

    assert x.grad.shape == (6,)
    assert np.array_equal(x.grad.data, np.arange(6.0))


def test_reshape_accepts_tuple():
    x = Tensor(np.arange(6.0))
    assert x.reshape((3, 2)).shape == (3, 2)


def test_sum_second_derivative():
    x = Tensor(np.array([1.0, 2.0, 3.0]))
    y = (x**3).sum()

    y.backward(create_graph=True)
    assert np.array_equal(x.grad.data, [3, 12, 27])  # 3x^2

    g = x.grad
    x.grad = None
    g.sum().backward()
    assert np.array_equal(x.grad.data, [6, 12, 18])  # 6x
