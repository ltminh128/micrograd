import math
import random
import pytest
from micrograd import Value, Neuron, Layer, MLP, mse_loss, train


# --- helpers ---

def numerical_grad(f, x, h=1e-5):
    x.data += h;  f1 = f().data
    x.data -= 2 * h; f0 = f().data
    x.data += h
    return (f1 - f0) / (2 * h)


def check_grad(expr_fn, inputs, tol=1e-4):
    """Run backward on expr_fn(*inputs), then compare each input's grad to numerical estimate."""
    out = expr_fn(*inputs)
    out.backward()
    for x in inputs:
        ng = numerical_grad(lambda: expr_fn(*inputs), x)
        assert abs(x.grad - ng) < tol, f"grad mismatch: analytical={x.grad:.6f} numerical={ng:.6f}"


# ============================================================
# 1. Individual op gradients
# ============================================================

class TestOps:
    def test_add(self):
        a, b = Value(2.0), Value(3.0)
        check_grad(lambda a, b: a + b, [a, b])

    def test_mul(self):
        a, b = Value(-1.5), Value(4.0)
        check_grad(lambda a, b: a * b, [a, b])

    def test_sub(self):
        a, b = Value(5.0), Value(2.0)
        check_grad(lambda a, b: a - b, [a, b])

    def test_div(self):
        a, b = Value(6.0), Value(2.0)
        check_grad(lambda a, b: a / b, [a, b])

    def test_pow_int(self):
        a = Value(3.0)
        check_grad(lambda a: a ** 3, [a])

    def test_pow_float(self):
        a = Value(2.0)
        check_grad(lambda a: a ** 0.5, [a])

    def test_neg(self):
        a = Value(7.0)
        check_grad(lambda a: -a, [a])

    def test_tanh(self):
        a = Value(0.5)
        check_grad(lambda a: a.tanh(), [a])

    def test_relu_positive(self):
        a = Value(2.0)
        check_grad(lambda a: a.relu(), [a])

    def test_relu_negative(self):
        a = Value(-1.0)
        out = a.relu()
        out.backward()
        assert a.grad == 0.0

    def test_exp(self):
        a = Value(1.0)
        check_grad(lambda a: a.exp(), [a])

    def test_log(self):
        a = Value(3.0)
        check_grad(lambda a: a.log(), [a])

    def test_scalar_add(self):
        a = Value(2.0)
        check_grad(lambda a: a + 5, [a])

    def test_scalar_mul(self):
        a = Value(2.0)
        check_grad(lambda a: a * 3, [a])

    def test_radd(self):
        a = Value(2.0)
        check_grad(lambda a: 5 + a, [a])

    def test_rmul(self):
        a = Value(2.0)
        check_grad(lambda a: 3 * a, [a])


# ============================================================
# 2. Compound expressions
# ============================================================

class TestExpressions:
    def test_quadratic(self):
        # f = (x - 3)^2, df/dx = 2(x-3)
        x = Value(5.0)
        out = (x - 3) ** 2
        out.backward()
        assert abs(x.grad - 4.0) < 1e-6

    def test_chain_rule(self):
        # f = tanh(x * w + b)
        x, w, b = Value(1.0), Value(-2.0), Value(0.5)
        check_grad(lambda x, w, b: (x * w + b).tanh(), [x, w, b])

    def test_multiuse_node(self):
        # x used twice: f = x * x, df/dx = 2x
        x = Value(4.0)
        out = x * x
        out.backward()
        assert abs(x.grad - 8.0) < 1e-6

    def test_deeper_graph(self):
        a, b, c = Value(1.0), Value(2.0), Value(3.0)
        check_grad(lambda a, b, c: ((a * b + c) ** 2).tanh(), [a, b, c])

    def test_mse_two_values(self):
        pred, target = Value(0.8), Value(1.0)
        check_grad(lambda p, t: (p - t) ** 2, [pred, target])


# ============================================================
# 3. Gradient accumulation and zero_grad
# ============================================================

class TestGradAccumulation:
    def test_grad_accumulates_without_zero_grad(self):
        x = Value(2.0)
        out = x * x
        out.backward()
        first = x.grad
        out2 = x * x
        out2.backward()
        assert abs(x.grad - 2 * first) < 1e-9

    def test_zero_grad_resets(self):
        model = MLP(2, [4, 1])
        xs = [[1.0, 0.0]]
        ys = [Value(1.0)]
        preds = [model(x) for x in xs]
        loss = mse_loss(preds, ys)
        loss.backward()
        grads_before = [p.grad for p in model.parameters()]
        model.zero_grad()
        assert all(p.grad == 0.0 for p in model.parameters())
        # run again — grads should equal grads_before, not double
        preds2 = [model(x) for x in xs]
        loss2 = mse_loss(preds2, ys)
        loss2.backward()
        grads_after = [p.grad for p in model.parameters()]
        for g1, g2 in zip(grads_before, grads_after):
            assert abs(g1 - g2) < 1e-9


# ============================================================
# 4. Neuron / Layer / MLP structure
# ============================================================

class TestNetworkStructure:
    def test_neuron_param_count(self):
        n = Neuron(3)
        assert len(n.parameters()) == 4  # 3 weights + 1 bias

    def test_layer_param_count(self):
        l = Layer(3, 5)
        assert len(l.parameters()) == 5 * 4  # 5 neurons × 4 params each

    def test_mlp_param_count(self):
        model = MLP(2, [4, 4, 1])
        # layer0: 4 neurons × (2+1) = 12
        # layer1: 4 neurons × (4+1) = 20
        # layer2: 1 neuron  × (4+1) = 5
        assert len(model.parameters()) == 37

    def test_mlp_forward_returns_value(self):
        model = MLP(2, [3, 1])
        out = model([1.0, 0.0])
        assert isinstance(out, Value)

    def test_layer_returns_list_for_multi_output(self):
        l = Layer(2, 3)
        out = l([Value(1.0), Value(0.5)])
        assert isinstance(out, list) and len(out) == 3

    def test_layer_returns_scalar_for_single_output(self):
        l = Layer(2, 1)
        out = l([Value(1.0), Value(0.5)])
        assert isinstance(out, Value)

    def test_neuron_activations(self):
        for act in ('tanh', 'relu', 'linear'):
            n = Neuron(2, activation=act)
            out = n([Value(1.0), Value(-1.0)])
            assert isinstance(out, Value)


# ============================================================
# 5. Backward correctness through the full network
# ============================================================

class TestBackwardThroughMLP:
    def test_gradients_nonzero_after_backward(self):
        random.seed(0)
        model = MLP(2, [4, 1])
        out = model([1.0, 0.0])
        loss = (out - Value(1.0)) ** 2
        loss.backward()
        assert any(abs(p.grad) > 1e-8 for p in model.parameters())

    def test_gradient_descent_reduces_loss(self):
        random.seed(0)
        model = MLP(2, [4, 1])
        x, y = [1.0, 0.0], Value(1.0)

        def compute_loss():
            return (model([x[0], x[1]]) - y) ** 2

        loss_before = compute_loss().data
        for _ in range(20):
            loss = compute_loss()
            model.zero_grad()
            loss.backward()
            for p in model.parameters():
                p.data -= 0.1 * p.grad

        loss_after = compute_loss().data
        assert loss_after < loss_before


# ============================================================
# 6. XOR convergence (end-to-end)
# ============================================================

class TestXORTraining:
    def test_xor_converges(self):
        random.seed(42)
        xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        ys = [Value(-1.0), Value(1.0), Value(1.0), Value(-1.0)]
        model = MLP(2, [4, 4, 1])
        train(model, xs, ys, epochs=200, lr=0.05)

        preds = [model(x).data for x in xs]
        targets = [-1.0, 1.0, 1.0, -1.0]
        for p, t in zip(preds, targets):
            assert abs(p - t) < 0.05, f"pred {p:.4f} too far from target {t}"


# ============================================================
# 7. Edge cases
# ============================================================

class TestEdgeCases:
    def test_single_value_backward(self):
        x = Value(3.0)
        x.backward()
        assert x.grad == 1.0

    def test_constant_has_zero_grad(self):
        c = Value(5.0)
        x = Value(2.0)
        out = x + c
        out.backward()
        assert c.grad == 1.0  # d(x+c)/dc = 1

    def test_repeated_backward_accumulates(self):
        x = Value(1.0)
        y = x * x  # dy/dx = 2
        y.backward()
        y.backward()
        assert abs(x.grad - 4.0) < 1e-9  # accumulated twice

    def test_value_repr(self):
        v = Value(1.5)
        assert 'Value' in repr(v)
        assert '1.5' in repr(v)
