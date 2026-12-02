"""Steps of the tests of useml.figure (operations between blocks)."""
from __future__ import annotations

import numpy as np

import useml
from useml import block

try:
    import torch
    from torch import nn
except ImportError:                       # the torch tests are skipped
    torch = None


# ── written in the code (numpy) ──
@block("encoder")
def encode(image):
    return image.reshape(-1)[:8].astype(float)


@block("pose head")
def pose_head(part):
    return float(part.sum())


@block("shape head")
def shape_head(part):
    return float(part.mean())


def written():
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    left, right = useml.figure.regions(image, left=(0, 0, 3, 4), right=(3, 0, 6, 4))
    z = useml.figure.concat({"left": encode(left), "right": encode(right)})
    pose, shape = useml.figure.split(z, [8, 8], names=("pose", "shape"))
    g = useml.figure.pool(z.reshape(2, 8), "mean", dim=0)
    return {"pose": pose_head(pose), "shape": shape_head(shape), "global": shape_head(g)}


# ── seen without writing anything (PyTorch) ──
if torch is not None:
    @block("encoder", role="encoder")
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(6, 8)

        def forward(self, x):
            h = self.lin(x)
            return torch.relu(h) + h.mean(1, keepdim=True)      # inside a leaf block: not drawn

    @block("head A", role="head")
    class HeadA(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 1)

        def forward(self, a):
            return self.lin(a)

    @block("head B", role="head")
    class HeadB(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 1)

        def forward(self, b):
            return self.lin(b)

    @block("model")
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.head_a, self.head_b = Encoder(), HeadA(), HeadB()

        def forward(self, x):
            z = self.encoder(x)
            a, b = z[:, :4], z[:, 4:]                 # a slice each: drawn
            return self.head_a(a.float()) + self.head_b(b)   # add of two blocks: drawn

    def seen():
        torch.manual_seed(0)
        model = Model()
        x = torch.randn(3, 6)
        for _ in range(3):
            y = model(x)
            loss = (y - 1).pow(2).mean()                # a loss: not drawn
            loss.backward()
        return {"loss": float(loss.detach())}


if torch is not None:
    @block("wrapper")
    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.head = Encoder(), HeadA()

        def forward(self, x):
            z = self.encoder(x.unsqueeze(1).repeat(1, 3, 1))        # 3×3×8
            return self.head(z.mean(1)[:, :4])                       # a pool, then a slice

    def pooled():
        model = Wrapper()
        return {"y": float(model(torch.randn(3, 6)).sum().detach())}


# ── a stage that returns several outputs, a tensor named, the truth ──
if torch is not None:
    @block("scorer", role="head")
    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 5)

        def forward(self, h):
            return self.lin(h).softmax(-1)

    @block("projector", role="head")
    class Projector(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, kept):
            e = self.lin(kept)
            return e, e.norm(dim=-1)

    @block("stage", outputs=("scores", "kept", "embedding", "size"), methods=("__call__",))
    class Stage:
        def __init__(self):
            self.scorer, self.head = Scorer(), Projector()

        def __call__(self, h):
            scores = self.scorer(h)
            kept = scores[..., :-1]
            embedding, size = self.head(kept)
            return scores, kept, embedding, size

    @block("reader", role="encoder")
    def reader(x):
        return x * 2

    def stages():
        x = useml.figure.tensor(reader(torch.randn(3, 4)), "Z")
        out = Stage()(x)
        useml.example(input={"x": np.zeros((2, 2))}, output={"found": np.ones((2, 2))},
                      truth={"true": np.ones((2, 2))})
        return {"n": int(out[2].shape[-1])}
