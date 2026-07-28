"""Single-device Muon with auxiliary AdamW for nanoGPT.

Based on Keller Jordan's Muon reference implementation and the Muon recipes in
modded-nanogpt. Fused GPT-2 QKV projections are orthogonalized as three
independent square matrices.
"""

import torch


@torch.compile(dynamic=False, fullgraph=True)
def zeropower_via_newtonschulz5(gradient, steps=5, eps=1e-7):
    """Approximate the polar factor of a matrix or batch of matrices."""
    assert gradient.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = gradient.bfloat16()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        a_matrix = x @ x.mT
        b_matrix = b * a_matrix + c * (a_matrix @ a_matrix)
        x = a * x + b_matrix @ x
    if transpose:
        x = x.mT
    return x


def muon_update(gradient, momentum_buffer, beta=0.95, ns_steps=5,
                nesterov=True, split_count=1):
    """Build a Muon update using modern shape-aware scaling."""
    momentum_buffer.lerp_(gradient, 1 - beta)
    update = gradient.lerp(momentum_buffer, beta) if nesterov else momentum_buffer

    original_shape = update.shape
    if split_count > 1:
        assert update.ndim == 2
        assert update.size(0) % split_count == 0
        update = update.view(split_count, update.size(0) // split_count, update.size(1))
    elif update.ndim == 4:
        update = update.view(len(update), -1)

    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1.0, update.size(-2) / update.size(-1)) ** 0.5
    return update.reshape(original_shape)


def adam_update(gradient, exp_avg, exp_avg_sq, step, betas, eps):
    beta1, beta2 = betas
    exp_avg.lerp_(gradient, 1 - beta1)
    exp_avg_sq.lerp_(gradient.square(), 1 - beta2)
    bias_corrected_avg = exp_avg / (1 - beta1 ** step)
    bias_corrected_sq = exp_avg_sq / (1 - beta2 ** step)
    return bias_corrected_avg / (bias_corrected_sq.sqrt() + eps)


class SingleDeviceMuonWithAuxAdam(torch.optim.Optimizer):
    """Muon for hidden matrices and AdamW for all remaining parameters."""

    def __init__(self, param_groups):
        for group in param_groups:
            if "use_muon" not in group:
                raise ValueError("every parameter group must define use_muon")
            if group["use_muon"]:
                group.setdefault("lr", 0.02)
                group.setdefault("momentum", 0.95)
                group.setdefault("weight_decay", 0.0)
                group.setdefault("nesterov", True)
                group.setdefault("ns_steps", 5)
            else:
                group.setdefault("lr", 3e-4)
                group.setdefault("betas", (0.9, 0.95))
                group.setdefault("eps", 1e-10)
                group.setdefault("weight_decay", 0.0)
        super().__init__(param_groups, defaults={})
        self.group_base_lrs = [group["lr"] for group in self.param_groups]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                for parameter in group["params"]:
                    gradient = parameter.grad
                    if gradient is None:
                        continue
                    state = self.state[parameter]
                    if not state:
                        state["momentum_buffer"] = torch.zeros_like(parameter)
                    update = muon_update(
                        gradient,
                        state["momentum_buffer"],
                        beta=group["momentum"],
                        ns_steps=group["ns_steps"],
                        nesterov=group["nesterov"],
                        split_count=getattr(parameter, "muon_split_count", 1),
                    )
                    parameter.mul_(1 - group["lr"] * group["weight_decay"])
                    parameter.add_(update, alpha=-group["lr"])
            else:
                for parameter in group["params"]:
                    gradient = parameter.grad
                    if gradient is None:
                        continue
                    state = self.state[parameter]
                    if not state:
                        state["exp_avg"] = torch.zeros_like(parameter)
                        state["exp_avg_sq"] = torch.zeros_like(parameter)
                        state["step"] = 0
                    state["step"] += 1
                    update = adam_update(
                        gradient,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        state["step"],
                        group["betas"],
                        group["eps"],
                    )
                    parameter.mul_(1 - group["lr"] * group["weight_decay"])
                    parameter.add_(update, alpha=-group["lr"])
        return loss
