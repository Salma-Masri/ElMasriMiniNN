import numpy as np

from ElMasriMiniNN.autograd.tensor import Tensor


def derivatives(f, x, n):
    # Returns [f'(x), f''(x), ..., f^(n)(x)] by differentiating n times.
    # For elementwise f on an array x, each entry is the elementwise derivative.
    out = []
    y = f(x)
    for _ in range(n):
        x.grad = None
        y.backward(create_graph=True)
        y = x.grad
        out.append(y.data.copy())
    return out


# ---------- single variable, scalar ----------


def test_polynomial_all_derivatives():
    # f = x^4 -> 4x^3, 12x^2, 24x, 24
    x = Tensor(2.0)
    d1, d2, d3, d4 = derivatives(lambda t: t**4, x, 4)

    assert d1 == 32.0
    assert d2 == 48.0
    assert d3 == 48.0
    assert d4 == 24.0


def test_polynomial_with_add_sub_neg():
    # f = -x^3 + 2x^2 - x + 5 -> -3x^2 + 4x - 1, -6x + 4, -6
    x = Tensor(3.0)
    d1, d2, d3 = derivatives(lambda t: -(t**3) + t * t * 2 - t + 5, x, 3)

    assert d1 == -16.0
    assert d2 == -14.0
    assert d3 == -6.0


def test_log_derivatives():
    # f = ln x -> 1/x, -1/x^2, 2/x^3
    x = Tensor(2.0)
    d1, d2, d3 = derivatives(lambda t: t.log(), x, 3)

    assert np.isclose(d1, 0.5)
    assert np.isclose(d2, -0.25)
    assert np.isclose(d3, 0.25)


def test_product_rule_second_derivative():
    # f = x^2 * ln x
    # f'  = 2x ln x + x
    # f'' = 2 ln x + 3
    x = Tensor(3.0)
    d1, d2 = derivatives(lambda t: t**2 * t.log(), x, 2)

    assert np.isclose(d1, 2 * 3 * np.log(3) + 3)
    assert np.isclose(d2, 2 * np.log(3) + 3)


def test_tensor_exponent_second_derivative():
    # f = a^b, second derivative in b: a^b (ln a)^2
    a = Tensor(2.0)
    b = Tensor(3.0)
    d1, d2 = derivatives(lambda t: a**t, b, 2)

    assert np.isclose(d1, 8 * np.log(2))
    assert np.isclose(d2, 8 * np.log(2) ** 2)


# ---------- several variables ----------


def test_mixed_partials():
    # f = x^2 y
    # df/dx = 2xy,  df/dy = x^2
    # d2f/dx2 = 2y, d2f/dydx = 2x
    x, y = Tensor(3.0), Tensor(5.0)
    f = x**2 * y
    f.backward(create_graph=True)

    df_dx = x.grad
    assert df_dx.item() == 30.0
    assert y.grad.item() == 9.0

    x.grad, y.grad = None, None
    df_dx.backward()

    assert x.grad.item() == 10.0  # 2y
    assert y.grad.item() == 6.0  # 2x


def test_mixed_partials_are_symmetric():
    # d/dy (df/dx) == d/dx (df/dy) for f = x^3 y^2
    x, y = Tensor(2.0), Tensor(3.0)

    (x**3 * y**2).backward(create_graph=True)
    df_dx, df_dy = x.grad, y.grad

    x.grad, y.grad = None, None
    df_dx.backward(retain_graph=True)
    d_dy_of_dfdx = y.grad.item()

    x.grad, y.grad = None, None
    df_dy.backward()
    d_dx_of_dfdy = x.grad.item()

    assert d_dy_of_dfdx == d_dx_of_dfdy == 6 * 2**2 * 3  # 6 x^2 y


# ---------- arrays, broadcasting, sum, reshape ----------


def test_elementwise_second_derivative_on_array():
    # f = sum(x^3) -> 3x^2, 6x per element
    x = Tensor(np.array([1.0, 2.0, 3.0]))
    d1, d2 = derivatives(lambda t: (t**3).sum(), x, 2)

    assert np.array_equal(d1, [3, 12, 27])
    assert np.array_equal(d2, [6, 12, 18])


def test_second_derivative_through_reshape_and_sum():
    # f = sum over columns of (reshaped x)^3 -> same as sum(x^3)
    x = Tensor(np.arange(1.0, 7.0))
    d1, d2 = derivatives(lambda t: (t.reshape(2, 3) ** 3).sum(axis=0).sum(), x, 2)

    assert np.array_equal(d1, 3 * np.arange(1.0, 7.0) ** 2)
    assert np.array_equal(d2, 6 * np.arange(1.0, 7.0))


def test_second_derivative_with_broadcast_weight():
    # w (2,1) broadcast against x (3,): f = sum(w * x^2) = (w1 + w2) * sum(x^2)
    x = Tensor(np.array([1.0, 2.0, 3.0]))
    w = Tensor(np.array([[2.0], [3.0]]))
    d1, d2 = derivatives(lambda t: (w * t**2).sum(), x, 2)

    assert np.array_equal(d1, 10 * np.array([1, 2, 3]))  # 2 * 5 * x
    assert np.array_equal(d2, [10, 10, 10])


def test_hessian_of_quadratic_form():
    # f = (x0 + 2 x1)^2 -> H = [[2, 4], [4, 8]]
    # Row i of H is d(g_i)/dx, where g = grad f
    x = Tensor(np.array([1.0, 1.0]))
    c = Tensor(np.array([1.0, 2.0]))
    f = (x * c).sum() ** 2
    f.backward(create_graph=True)
    g = x.grad

    hessian = []
    for i in range(2):
        x.grad = None
        e_i = np.zeros(2)
        e_i[i] = 1.0
        (g * e_i).sum().backward(retain_graph=True)  # d(g_i)/dx
        hessian.append(x.grad.data.copy())

    assert np.array_equal(np.array(hessian), [[2, 4], [4, 8]])


# ---------- compare with finite differences ----------


def test_second_derivative_matches_finite_differences():
    def f(t):
        return (t * t + 1).log() * t

    def first_derivative(value):
        x = Tensor(value)
        f(x).backward()
        return x.grad.item()

    x0, eps = 1.5, 1e-5
    numeric = (first_derivative(x0 + eps) - first_derivative(x0 - eps)) / (2 * eps)

    x = Tensor(x0)
    _, d2 = derivatives(f, x, 2)

    assert np.isclose(d2, numeric, atol=1e-6)


# ---------- graph bookkeeping ----------


def test_every_order_has_a_graph():
    x = Tensor(2.0)
    y = x**4
    for _ in range(3):
        x.grad = None
        y.backward(create_graph=True)
        y = x.grad
        assert y.creator is not None  # can be differentiated again


def test_plain_backward_after_create_graph_has_no_graph():
    x = Tensor(2.0)
    (x**3).backward(create_graph=True)
    g = x.grad

    x.grad = None
    g.backward()  # second order, no create_graph

    assert x.grad.item() == 12.0  # 6x
    assert x.grad.creator is None
