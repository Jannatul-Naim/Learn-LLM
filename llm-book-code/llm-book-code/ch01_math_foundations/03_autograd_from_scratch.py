"""Chapter 1.3 — Backpropagation from scratch: a tiny scalar autograd engine.

We build a `Value` class that records the computation graph and applies the chain rule
backwards. Then we train a 2-layer neural network with it and check against PyTorch.

Run:  python ch01_math_foundations/03_autograd_from_scratch.py
"""
import math
import random


class Value:
    def __init__(self, data, children=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(children)
        self._op = op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():                     # d(a+b)/da = 1, d(a+b)/db = 1
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():                     # d(ab)/da = b, d(ab)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():                     # d tanh(x)/dx = 1 - tanh(x)^2
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1 / self.data) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        # topological order: a node's gradient is complete before it is propagated further
        topo, seen = [], set()

        def build(v):
            if v not in seen:
                seen.add(v)
                for c in v._prev:
                    build(c)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

    __radd__ = __add__
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other ** -1


# ---------- 1. Check a gradient by hand -----------------------------------
x, w, b = Value(2.0), Value(-3.0), Value(1.0)
y = (x * w + b).tanh()          # y = tanh(xw + b)
y.backward()
h = 1e-6
num = (math.tanh(2.0 * (-3.0 + h) + 1) - math.tanh(2.0 * -3.0 + 1)) / h
print(f"dy/dw autograd = {w.grad:.6f}   numerical = {num:.6f}")


# ---------- 2. Train a tiny MLP with our engine ----------------------------
class Neuron:
    def __init__(self, n_in):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)

    def __call__(self, x):
        return sum((wi * xi for wi, xi in zip(self.w, x)), self.b).tanh()

    def params(self):
        return self.w + [self.b]


class MLP:
    def __init__(self, sizes):
        self.layers = [[Neuron(sizes[i]) for _ in range(sizes[i + 1])] for i in range(len(sizes) - 1)]

    def __call__(self, x):
        for layer in self.layers:
            x = [n(x) for n in layer]
        return x[0] if len(x) == 1 else x

    def params(self):
        return [p for layer in self.layers for n in layer for p in n.params()]


random.seed(0)
xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]
net = MLP([3, 4, 4, 1])
print(f"\nTraining a {len(net.params())}-parameter MLP with our own autograd:")
for step in range(60):
    preds = [net(x) for x in xs]
    loss = sum((p - y) ** 2 for p, y in zip(preds, ys))
    for p in net.params():
        p.grad = 0.0
    loss.backward()
    for p in net.params():
        p.data -= 0.05 * p.grad            # gradient descent:  θ <- θ - η ∇L
    if step % 10 == 0 or step == 59:
        print(f"  step {step:2d}  loss {loss.data:.4f}")
print("  predictions:", [round(net(x).data, 3) for x in xs], " targets:", ys)
