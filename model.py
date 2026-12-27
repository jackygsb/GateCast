"""GateCast memory, global matching and frozen classifier adapters."""
import torch
from torch import nn
from torch.nn import functional as F


class Memory(nn.Module):
    """Cross-attention and position-wise feature updates."""

    def __init__(self, head, dim=768, side=16):
        super().__init__()
        self.head = head.requires_grad_(False)
        self.where = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1)
        )
        self.q, self.k, self.v = [nn.Linear(dim, 96) for _ in range(3)]
        self.gate = nn.Linear(192, 1)
        self.out = nn.Linear(96, dim, bias=False)
        grid = torch.cartesian_prod(*[torch.arange(float(side)) - (side - 1) / 2] * 2)
        self.register_buffer(
            "gauss", (-grid.square().sum(1) / (side ** 2 / 8)).softmax(0)
        )

    def forward(self, x, m):
        self.pre = x
        if isinstance(self.head, Anchor):
            self.head.anchor = (
                x[:, 0] if getattr(self.head, "avg", False) else x[:, 1:].mean(1)
            )
        q = self.q(x)
        k = self.k(m)
        c = F.scaled_dot_product_attention(q[:, None], k[:, None], self.v(m)[:, None])[
            :, 0
        ]
        self.open = self.gate(torch.cat([q, c], -1)).sigmoid()
        self.post = x + self.out(c) * self.open
        a = self.where(x[:, 1:]).squeeze(-1)
        b = self.where(m[:, 1:]).squeeze(-1)
        self.maps = {
            "pre": a.softmax(1),
            "post": b.softmax(1),
            "uniform": torch.ones_like(a) / a.shape[1],
            "other-image": b.softmax(1).roll(1, 0),
            "centered-Gaussian": self.gauss.expand_as(a),
        }
        return a, b

    def predict_with_swap(self, z_source, w_source, updated=False):
        z = {"pre": self.pre, "post": self.post}[z_source]
        pooled = (z[:, 1:] * self.maps[w_source][:, :, None]).sum(1)
        return self.head(torch.cat([(z if updated else self.pre)[:, 0], pooled], 1))


class GateCast(Memory):
    """Global compatibility scales both the feature update and spatial weights."""

    def __init__(self, head, dim=768, side=16):
        super().__init__(head, dim, side)
        self.match = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x, m):
        a, b = super().forward(x, m)
        u, v = x[:, 1:], m[:, 1:]

        def center(z):
            return z - z.mean(1, keepdim=True)

        sim = F.cosine_similarity(center(u), center(v), dim=-1)
        evidence = torch.stack(
            [
                sim.mean(1),
                sim.std(1),
                F.cosine_similarity(x[:, 0], m[:, 0]),
                F.cosine_similarity(u.mean(1), v.mean(1)),
            ],
            1,
        )
        self.match_logit = self.match(evidence * 10)
        confidence = self.match_logit.sigmoid()
        self.open = self.open * confidence[:, :, None]
        self.post = x + (self.post - x) * confidence[:, :, None]
        self.maps["post"] = (
            confidence * self.maps["post"] + (1 - confidence) * self.maps["pre"]
        )
        return a, b


class Anchor(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.base = head

    def forward(self, t):
        cls, patch = t.chunk(2, 1)
        return self.base(cls + patch - self.anchor)


class ClipHead(nn.Module):
    def __init__(self, back, text):
        super().__init__()
        self.proj = back.visual_projection
        self.register_buffer("text", text)

    def forward(self, x):
        return 100 * F.normalize(self.proj(x), dim=-1) @ self.text.T


def native(head, z):
    if isinstance(head, Anchor):
        return head.base(z[:, 1:].mean(1) if getattr(head, "avg", False) else z[:, 0])
    return head(torch.cat([z[:, 0], z[:, 1:].mean(1)], 1))


SPECS = {
    "dinov2": (768, 16),
    "clip": (768, 14),
    "vit": (768, 14),
    "mae": (768, 14),
    "convnext": (1024, 7),
    "cornet": (512, 7),
}


def load_memory(head, family, path, device="cpu"):
    net = GateCast(head, *SPECS[family])
    weights = torch.load(path, weights_only=True, map_location="cpu")
    expected = {k for k in net.state_dict() if not k.startswith("head.")}
    if set(weights) != expected:
        raise ValueError("Unexpected state dictionary")
    net.load_state_dict(weights, strict=False)
    return net.eval().to(device)
