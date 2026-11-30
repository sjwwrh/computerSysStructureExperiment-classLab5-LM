import torch
import math
from typing import Optional
from collections.abc import Callable, Iterable


class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"invalid learning rate : {lr}")
        defaults = {"lr":lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for param in group["params"]:
                if param.grad is None:
                    continue

                state = self.state[param]
                t = state.get("t", 0)
                grad = param.grad.data
                param.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1

        return loss

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr < 0:
            raise ValueError(f"invalid learning rate : {lr}")
        if not 0.0 <= betas[0] < 1:
            raise ValueError(f"invalid beta for momentum : {betas[0]}")
        if not 0.0 <= betas[1] < 1:
            raise ValueError(f"invalid beta for grad square : {betas[1]}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group['eps']
            weight_decay = group["weight_decay"]
            for param in group['params']:
                if param.grad is None:
                    continue
                
                grad = param.grad.data
                state = self.state[param]
                if not "t" in state:
                    state["t"] = 1
                    state["m"] = torch.zeros_like(param.data)
                    state["v"] = torch.zeros_like(param.data)

                t = state["t"]
                m = state["m"]
                v = state["v"]

                param.data -= lr * weight_decay * param.data

                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad**2

                param.data -= lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t) * m / (v.sqrt() + eps)

                state["t"] = t + 1
                state["m"] = m
                state["v"] = v

        return loss

def lr_cosine_schedule(iteration : int, lr_max : float, lr_min : float, iteration_warmup : int, iteration_cos_cycle : int):
    if iteration < iteration_warmup:
        return lr_max * iteration / iteration_warmup
    elif iteration <= iteration_cos_cycle:
        return lr_min + 0.5 * (1 + math.cos((iteration - iteration_warmup) * math.pi / (iteration_cos_cycle - iteration_warmup))) * (lr_max - lr_min)
    else:
        return lr_min

def gradient_clipping(parameters : Iterable[torch.nn.Parameter], max_l2_norm : float, eps : float = 1e-6):
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return

    total_norm_sq = 0.0
    for param in params:
        total_norm_sq = total_norm_sq + param.grad.detach().pow(2).sum()
    total_norm = total_norm_sq.sqrt()

    clip_coef = torch.clamp(max_l2_norm / (total_norm + eps), max=1.0)
    with torch.no_grad():
        for param in params:
            param.grad.mul_(clip_coef)
