import numpy as np

from ElMasriMiniNN.autograd.tensor import Tensor


def test_row_vector_broadcast():
    a = Tensor(np.ones((2, 3)))
    b = Tensor(np.array([[1.0, 2.0, 3.0]]))  # (1, 3)
    (a * b).sum().backward()

    assert a.grad.shape == (2, 3)
    assert b.grad.shape == (1, 3)
    assert np.array_equal(b.grad.data, [[2, 2, 2]])  # summed over 2 rows


def test_column_vector_broadcast():
    a = Tensor(np.ones((2, 3)))
    b = Tensor(np.array([[1.0], [2.0]]))  # (2, 1)
    (a + b).sum().backward()

    assert b.grad.shape == (2, 1)
    assert np.array_equal(b.grad.data, [[3], [3]])  # summed over 3 columns


def test_missing_leading_dims():
    a = Tensor(np.ones((4, 2, 3)))
    b = Tensor(np.array([1.0, 2.0, 3.0]))  # (3,)
    (a * b).sum().backward()

    assert b.grad.shape == (3,)
    assert np.array_equal(b.grad.data, [8, 8, 8])  # 4 * 2 copies


def test_scalar_tensor_broadcast():
    a = Tensor(np.array([1.0, 2.0, 3.0]))
    c = Tensor(2.0)  # shape ()
    (a * c).sum().backward()

    assert c.grad.shape == ()
    assert c.grad.item() == 6.0
    assert np.array_equal(a.grad.data, [2, 2, 2])


def test_both_sides_broadcast():
    a = Tensor(np.array([[1.0], [2.0]]))  # (2, 1)
    b = Tensor(np.array([[10.0, 20.0, 30.0]]))  # (1, 3)
    y = a + b  # (2, 3)
    assert y.shape == (2, 3)

    y.sum().backward()

    assert np.array_equal(a.grad.data, [[3], [3]])
    assert np.array_equal(b.grad.data, [[2, 2, 2]])


def test_broadcast_with_create_graph():
    x = Tensor(np.array([1.0, 2.0]))  # (2,)
    w = Tensor(np.array([[1.0], [1.0], [1.0]]))  # (3, 1)
    y = (x**2 * w).sum()  # = 3 * sum(x^2)

    y.backward(create_graph=True)
    assert np.array_equal(x.grad.data, [6, 12])  # 6x

    g = x.grad
    x.grad = None
    g.sum().backward()
    assert np.array_equal(x.grad.data, [6, 6])  # d/dx of 6x
