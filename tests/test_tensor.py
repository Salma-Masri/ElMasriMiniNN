from ElMasriMiniNN.autograd.tensor import Tensor


# def test_mul_and_add():
#     x = Tensor(3.0)

#     a = x * x
#     b = a + x

#     b.backward()

#     assert b.data == 12.0
#     assert x.grad == 7.0


# def test_pow():
#     x = Tensor(3.0)

#     y = x**2


# x = Tensor(3.0)

# a = x * x
# b = a + x

# b.backward()


# print(a.data)
# print(b.data)
# print(x.data)

# print(x.grad)
# print(a.grad)
# print(b.grad)

# print(x.creator.__str__)
# print(a.creator.__str__)
# print(b.creator.__str__)

# print(a.creator.inputs)
# print(b.creator.inputs)


# a = Tensor(1.0)
# b = Tensor(2.0)
# c = Tensor(3.0)

# z = a + b + c
# e = c - b
# d = z**e + 7
# d.backward()
# print(a.grad, b.grad, c.grad)  # ~1.0, ~-9.75, ~11.75


# import numpy as np
# from ElMasriMiniNN.autograd.tensor import Tensor


# def test_tensor_data_and_grad_shapes():

#     x = Tensor([[1, 2], [3, 4]])

#     assert isinstance(x.data, np.ndarray)
#     assert x.data.shape == (2, 2)
#     assert x.grad.shape == (2, 2)


# def test_array_add():

#     a = Tensor([[1, 2], [3, 4]])

#     b = Tensor([[5, 6], [7, 8]])

#     c = a + b

#     c.backward()

#     assert np.array_equal(c.data, [[6, 8], [10, 12]])
#     assert np.array_equal(a.grad, [[1, 1], [1, 1]])
#     assert np.array_equal(b.grad, [[1, 1], [1, 1]])


# def test_array_mul():

#     a = Tensor([[1, 2], [3, 4]])

#     b = Tensor([[5, 6], [7, 8]])

#     c = a * b

#     c.backward()

#     assert np.array_equal(a.grad, [[5, 6], [7, 8]])
#     assert np.array_equal(b.grad, [[1, 2], [3, 4]])


def test_backward_releases_graph_by_default():
    x = Tensor(3.0)
    y = x * x

    y.backward()

    assert isinstance(x.grad, Tensor)
    assert x.grad.item() == 6.0
    assert y.creator is None
    assert x.creator is None

    y.backward()

    assert x.grad.item() == 6.0


import numpy as np


def test_pow_constant_exponent():
    x = Tensor(-2.0)
    y = x**3

    y.backward()

    assert y.data == -8.0
    assert x.grad.item() == 12.0


def test_pow_tensor_exponent():
    x = Tensor(2.0)
    exponent = Tensor(3.0)

    y = x**exponent
    y.backward()

    assert y.data == 8.0
    assert x.grad.item() == 12.0
    assert np.isclose(exponent.grad.item(), 8.0 * np.log(2.0))


import pytest
from ElMasriMiniNN.autograd.tensor import Tensor


def test_power_with_constant_exponent():
    x = Tensor(-2.0)
    y = x**3

    assert y.data == -8.0


def test_power_with_tensor_exponent():
    x = Tensor(2.0)
    e = Tensor(3.0)
    y = x**e

    assert y.data == 8.0


def test_power_with_negative_base_and_tensor_exponent():
    x = Tensor(-2.0)
    e = Tensor(3.0)

    y = x**e

    # (-2)^3 is well defined; only d/de (needs log(-2)) is not
    assert y.data == -8.0
