"""Chapter 8.2 — AdamW from scratch, verified against torch.optim.AdamW.

  m_t = b1*m + (1-b1)*g                 (1st moment: momentum)
  v_t = b2*v + (1-b2)*g^2               (2nd moment: per-parameter scale)
  m_hat = m_t/(1-b1^t), v_hat = v_t/(1-b2^t)   (bias correction)
  θ <- θ - lr*wd*θ                      (decoupled weight decay)
  θ <- θ - lr * m_hat / (sqrt(v_hat) + eps)

Run:  python ch08_training_deep_dive/adamw_from_scratch.py
"""
import torch


class MyAdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.params = list(params)
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, *betas, eps, weight_decay
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p.mul_(1 - self.lr * self.wd)                       # decoupled weight decay
            p.addcdiv_(m_hat, v_hat.sqrt() + self.eps, value=-self.lr)

    def zero_grad(self):
        for p in self.params:
            p.grad = None


torch.manual_seed(0)
torch.set_default_dtype(torch.float64)   # float64 so rounding noise doesn't hide the comparison
net_a = torch.nn.Sequential(torch.nn.Linear(10, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
net_b = torch.nn.Sequential(torch.nn.Linear(10, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
net_b.load_state_dict(net_a.state_dict())
opt_a = MyAdamW(net_a.parameters(), lr=1e-2, weight_decay=0.1)
opt_b = torch.optim.AdamW(net_b.parameters(), lr=1e-2, weight_decay=0.1)

X, Y = torch.randn(256, 10), torch.randn(256, 1)
for step in range(100):
    for net, opt in [(net_a, opt_a), (net_b, opt_b)]:
        loss = ((net(X) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
diff = max((pa - pb).abs().max().item() for pa, pb in zip(net_a.parameters(), net_b.parameters()))
print(f"after 100 steps, max |ours - torch| = {diff:.2e}  ->  identical: {diff < 1e-10}")

# Optimizer memory: why Adam is expensive
n = 7.6e9
print(f"\nFor a 7.6B model, AdamW keeps m and v (fp32): {2 * 4 * n / 1024**3:.0f} GB of optimizer state alone.")
