"""Optional tiny Spark-only supervised LoRA smoke. No base weight updates."""

from pathlib import Path

import torch
from torch import nn


class Delta(nn.Module):
    def __init__(self, base, rank=4):
        super().__init__()
        self.base = base
        self.a = nn.Linear(
            base.in_features, rank, bias=False, dtype=torch.float32, device="cuda"
        )
        self.b = nn.Linear(
            rank, base.out_features, bias=False, dtype=torch.float32, device="cuda"
        )
        nn.init.zeros_(self.b.weight)
        self.visits = []

    def forward(self, x):
        y = self.base(x)
        delta = self.b(self.a(x.float()))
        if torch.is_grad_enabled():
            delta.retain_grad()
            self.visits.append(delta)
        return y + delta.to(y.dtype)


def qualify(net, ids, outdir):
    torch.manual_seed(42)
    assert len(ids) == 32 and not any(p.requires_grad for p in net.parameters())
    projection = net.layers[17].self_attn.o_proj
    x = torch.tensor([ids], device="cuda")
    y = x.flatten() % 2
    head = nn.Linear(2304, 2, device="cuda", dtype=torch.float32)

    def classify():
        h = net(input_ids=x, use_cache=False).last_hidden_state.float()
        return head(torch.nn.functional.normalize(h, dim=-1) * 48)[0]

    def loss(logits):
        return torch.nn.functional.cross_entropy(logits, y)

    base = projection.linear
    with torch.no_grad():
        initial = classify()
    adapter = Delta(base)
    projection.linear = adapter
    try:
        with torch.no_grad():
            torch.testing.assert_close(initial, classify(), rtol=0, atol=0)
        # Fix the readout so any change in loss comes from LoRA alone.
        head.requires_grad_(False)
        params = [adapter.a.weight, adapter.b.weight]
        opt = torch.optim.AdamW(params, lr=0.0005, weight_decay=0)
        steps = []
        for _ in range(2):
            adapter.visits.clear()
            opt.zero_grad(set_to_none=True)
            objective = loss(classify())
            objective.backward()
            assert len(adapter.visits) == 3
            norms = [float(v.grad.float().norm().item()) for v in adapter.visits]
            assert all(0 < g < float("inf") for g in norms)
            steps.append(
                {
                    "loss": objective.item(),
                    "per_visit_gradient_norms": norms,
                    "a_grad": params[0].grad.norm().item(),
                    "b_grad": params[1].grad.norm().item(),
                }
            )
            assert all(torch.isfinite(p.grad).all() for p in params)
            opt.step()
        assert steps[0]["b_grad"] > 0 and steps[1]["a_grad"] > 0
        assert all(p.grad is None for p in base.parameters())
        with torch.no_grad():
            logits = classify()
            projection.linear = base
            unchanged = classify()
            torch.testing.assert_close(unchanged, initial, rtol=0, atol=0)
            assert not torch.equal(logits, initial) and torch.isfinite(logits).all()
            path = Path(outdir) / "synthetic-adapter.pt"
            torch.save(
                {"a": params[0].detach().cpu(), "b": params[1].detach().cpu()}, path
            )
            saved = torch.load(path, map_location="cpu", weights_only=True)
            restored = Delta(base)
            restored.a.weight.copy_(saved["a"])
            restored.b.weight.copy_(saved["b"])
            projection.linear = restored
            torch.testing.assert_close(classify(), logits, rtol=0, atol=0)
            return {
                "target": "layers.17.self_attn.o_proj.linear",
                "rank": 4,
                "steps": steps,
                "after": loss(logits).item(),
                "base_restored": True,
                "reload_equal": True,
                "parameters": sum(p.numel() for p in params),
                "tokens": len(ids),
            }
    finally:
        projection.linear = base
