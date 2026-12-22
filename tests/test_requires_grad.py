import warnings

import numpy as np
import pytest

from ElMasriMiniNN.autograd.tensor import Tensor


# ---------- flags ----------


def test_user_tensor_requires_grad_by_default():
    assert Tensor(1.0).requires_grad


def test_wrapped_constant_does_not_require_grad():
    x = Tensor(2.0)
    y = x * 3
    const = y.creator.inputs[1]

    assert const.requires_grad is False


def test_output_requires_grad_if_any_input_does():
    a = Tensor(1.0)
    b = Tensor(2.0, requires_grad=False)
    y = a + b

    assert y.requires_grad
    assert y.creator is not None


def test_output_of_constants_has_no_graph():
    a = Tensor(1.0, requires_grad=False)
    b = Tensor(2.0, requires_grad=False)
    y = a * b + 1

    assert y.requires_grad is False
    assert y.creator is None


def test_grad_tensors_do_not_require_grad():
    x = Tensor(3.0)
    (x * x).backward()

    assert x.grad.requires_grad is False


# ---------- backward skips constants ----------


def test_constant_gets_no_grad():
    x = Tensor(2.0)
    c = Tensor(5.0, requires_grad=False)
    (x * c).backward()

    assert x.grad.item() == 5.0
    assert c.grad is None


def test_backward_on_constant_raises():
    y = Tensor(2.0, requires_grad=False) * 3

    with pytest.raises(RuntimeError):
        y.backward()


def test_mixed_inputs_through_several_ops():
    x = Tensor(np.array([1.0, 2.0]))
    w = Tensor(np.array([3.0, 4.0]), requires_grad=False)
    ((x * w + 1).log()).sum().backward()

    assert np.allclose(x.grad.data, w.data / (x.data * w.data + 1))
    assert w.grad is None


# ---------- the RuntimeWarning case ----------


def test_negative_base_constant_exponent_no_warning():
    x = Tensor(-2.0)
    y = x**3

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any RuntimeWarning fails the test
        y.backward()

    assert x.grad.item() == 12.0  # 3x^2


def test_square_of_negative_difference_no_warning():
    # typical MSE term: (pred - target)^2 with pred < target
    pred = Tensor(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ((pred - 5) ** 2).backward()

    assert pred.grad.item() == -8.0  # 2 * (1 - 5)


def test_negative_base_learnable_exponent_gives_nan():
    # d/db a^b = a^b ln a is truly undefined for a < 0
    x = Tensor(-2.0)
    e = Tensor(3.0)
    with np.errstate(invalid="ignore"):
        (x**e).backward()

    assert x.grad.item() == 12.0
    assert np.isnan(e.grad.item())


def test_pow_only_base_constant():
    a = Tensor(2.0, requires_grad=False)
    b = Tensor(3.0)
    (a**b).backward()

    assert a.grad is None
    assert np.isclose(b.grad.item(), 8 * np.log(2))


# ---------- with create_graph ----------


def test_second_derivative_with_constant_coefficient():
    x = Tensor(2.0)
    c = Tensor(3.0, requires_grad=False)
    (c * x**3).backward(create_graph=True)  # 9x^2

    g = x.grad
    assert g.requires_grad
    x.grad = None
    g.backward()  # 18x

    assert x.grad.item() == 36.0
    assert c.grad is None


def test_gradient_of_linear_function_is_constant():
    # d/dx (3x) = 3 does not depend on x, so it has no graph
    x = Tensor(2.0)
    (x * 3).backward(create_graph=True)

    assert x.grad.item() == 3.0
    assert x.grad.requires_grad is False
