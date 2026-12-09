import torch
from jaxtyping import Float, Int
from cs336_basics.nn_utils import softmax


def top_p_sample(distribution : Float[torch.Tensor, "vocab_size"], threshold : float, generator : torch.Generator | None = None) -> int:
    if threshold is None or threshold > 1 or threshold <= 0:
        raise ValueError("[sample] threshold not exist or invalid")

    distribution_sorted, idx_sorted = torch.sort(distribution, descending=True)
    distribution_sum = 0.0
    distribution_kept = None
    idx_kept = None
    for i, q in enumerate(distribution_sorted):
        distribution_sum += q
        if distribution_sum >= threshold:
            distribution_kept = distribution_sorted[:i + 1]
            idx_kept = idx_sorted[:i + 1]
            break

    pos_sample = torch.multinomial(distribution_kept, num_samples=1, generator=generator)
    next_token = idx_kept[pos_sample]
    return next_token.item()

@torch.no_grad()
def generate_text(
    model : torch.nn.Module, 
    end_of_text_id : int,
    input_ids : Int[torch.Tensor, "seq_length"], 
    max_generate_nums : int, 
    temperature : float = 1.0, 
    threshold : float = 0.9,
    generator : torch.Generator | None = None
):
    text_ids = input_ids.clone()
    generated_token = []
    while True:
        logits = model(text_ids)
        last_logit = logits[-1, :]
        distribution = softmax(last_logit, temperature=temperature)
        next_token = top_p_sample(distribution, threshold, generator)
        generated_token.append(next_token)

        if next_token == end_of_text_id or len(generated_token) >= max_generate_nums:
            break

        next_token = torch.tensor([next_token], dtype=text_ids.dtype, device=text_ids.device)
        text_ids = torch.concat([text_ids, next_token], dim=0)

    return generated_token


