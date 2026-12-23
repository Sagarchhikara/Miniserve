"""Picks the next token for every row of a batch."""
import torch


def sample(logits: torch.Tensor, temperatures: list[float], top_ps: list[float], draws: list[float]) -> list[int]:
    """logits [B, vocab] -> one token per row. Temperature 0 is greedy.

    draws holds one random number in [0, 1) per row, from that request's own generator,
    so a seeded request does not depend on who shares its batch.
    """
    greedy = logits.argmax(-1)
    if not any(temperatures):
        return greedy.tolist()
    temperature, top_p, draw = torch.tensor([temperatures, top_ps, draws], device=logits.device)[..., None]
    scaled = logits.float() / torch.where(temperature > 0, temperature, 1.0)
    # subtracting the max first keeps very low temperatures from overflowing
    probs, order = (scaled - scaled.amax(-1, keepdim=True)).softmax(-1).sort(-1, descending=True)
    keep = probs.cumsum(-1) - probs < top_p  # the smallest set reaching top_p; always keeps the first
    cumulative = (probs * keep).cumsum(-1)
    index = torch.searchsorted(cumulative, draw * cumulative[:, -1:], right=True)
    index = torch.minimum(index, keep.sum(-1, keepdim=True) - 1)
    picked = order.gather(-1, index)
    return torch.where(temperature > 0, picked, greedy[:, None])[:, 0].tolist()
