import numpy as np

from ElMasriMiniNN.autograd.tensor import Tensor


def numerical_grad(f, x, eps=1e-6):
    # Central finite differences of scalar f with respect to array x
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        plus = f(x)
        x[i] = old - eps
        minus = f(x)
        x[i] = old
        grad[i] = (plus - minus) / (2 * eps)
    return grad


# ---------- single ops ----------


def test_add_backward():
    a, b = Tensor(2.0), Tensor(5.0)
    y = a + b
    y.backward()

    assert y.item() == 7.0
    assert a.grad.item() == 1.0
    assert b.grad.item() == 1.0


def test_sub_backward():
    a, b = Tensor(2.0), Tensor(5.0)
    y = a - b
    y.backward()

    assert y.item() == -3.0
    assert a.grad.item() == 1.0
    assert b.grad.item() == -1.0


def test_mul_backward():
    a, b = Tensor(3.0), Tensor(4.0)
    y = a * b
    y.backward()

    assert y.item() == 12.0
    assert a.grad.item() == 4.0
    assert b.grad.item() == 3.0


def test_neg_backward():
    a = Tensor(3.0)
    y = -a
    y.backward()

    assert y.item() == -3.0
    assert a.grad.item() == -1.0


def test_log_backward():
    a = Tensor(4.0)
    y = a.log()
    y.backward()

    assert np.isclose(y.item(), np.log(4.0))
    assert np.isclose(a.grad.item(), 0.25)  # 1/a


def test_python_number_on_the_right():
    a = Tensor(3.0)
    y = a * 2 + 1
    y.backward()

    assert y.item() == 7.0
    assert a.grad.item() == 2.0


def test_elementwise_on_arrays():
    a = Tensor(np.array([1.0, 2.0, 3.0]))
    b = Tensor(np.array([4.0, 5.0, 6.0]))
    (a * b).sum().backward()

    assert np.array_equal(a.grad.data, [4, 5, 6])
    assert np.array_equal(b.grad.data, [1, 2, 3])


# ---------- graph structure ----------


def test_same_tensor_used_twice():
    x = Tensor(3.0)
    y = x * x  # dy/dx = 2x
    y.backward()

    assert x.grad.item() == 6.0


def test_diamond_graph():
    # x feeds two branches that join again
    x = Tensor(2.0)
    a = x * 3
    b = x * x
    y = a + b  # dy/dx = 3 + 2x
    y.backward()

    assert x.grad.item() == 7.0


def test_intermediate_tensors_get_no_grad():
    x = Tensor(2.0)
    a = x * x
    y = a + x
    y.backward()

    assert a.grad is None  # only leaves keep .grad


def test_grads_accumulate_across_backward_calls():
    x = Tensor(3.0)
    (x * 2).backward()
    (x * 5).backward()

    assert x.grad.item() == 7.0


def test_backward_twice_needs_retain_graph():
    x = Tensor(3.0)
    y = x * x
    y.backward(retain_graph=True)
    y.backward()

    assert x.grad.item() == 12.0  # 6 + 6


# ---------- finite differences ----------


def test_composite_expression_matches_finite_differences():
    x0 = np.array([[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]])
    w0 = np.array([[1.0, 2.0, 0.5]])  # keeps the log argument positive

    def f(x, w):
        return (x * w + x**2 + 1).log().sum()

    x, w = Tensor(x0.copy()), Tensor(w0.copy())
    f(x, w).backward()

    def f_np(xv, wv):
        return np.log(xv * wv + xv**2 + 1).sum()

    num_x = numerical_grad(lambda xv: f_np(xv, w0), x0.copy())
    num_w = numerical_grad(lambda wv: f_np(x0, wv), w0.copy())

    assert np.allclose(x.grad.data, num_x, atol=1e-6)
    assert np.allclose(w.grad.data, num_w, atol=1e-6)


def test_reshape_sum_matches_finite_differences():
    x0 = np.arange(1.0, 7.0)

    def f_np(xv):
        return (xv.reshape(2, 3).sum(axis=0) ** 2).sum()

    x = Tensor(x0.copy())
    (x.reshape(2, 3).sum(axis=0) ** 2).sum().backward()

    assert np.allclose(x.grad.data, numerical_grad(f_np, x0.copy()), atol=1e-5)


def test_deep_graph_does_not_hit_recursion_limit():
    import sys

    depth = sys.getrecursionlimit() * 3  # recursive topo-sort would fail here
    x = Tensor(1.0)
    y = x
    for _ in range(depth):
        y = y * 1 + x  # x is shared by every step, like an RNN weight

    y.backward()

    assert x.grad.item() == depth + 1
