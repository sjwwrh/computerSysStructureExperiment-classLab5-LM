import torch

def softmax(x : torch.Tensor, dim : int = -1, temperature : float = 1.0) -> torch.Tensor:
    exp_x = torch.exp((x - torch.max(x, dim=dim, keepdim=True).values) / temperature)
    return exp_x / torch.sum(exp_x, dim=dim, keepdim=True)

def SiLU_func(x : torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

def cross_entropy_loss(logits : torch.Tensor, targets : torch.Tensor):
    shifted = logits - torch.max(logits, dim=-1, keepdim=True).values
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted), dim=-1, keepdim=True))
    target_logits = torch.gather(shifted, dim=-1, index=targets.unsqueeze(-1))
    return torch.mean(log_sum_exp - target_logits)