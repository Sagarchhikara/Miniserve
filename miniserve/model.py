"""Loads the model and runs one forward pass through the slot cache."""
import torch
from transformers import AutoModelForCausalLM

from miniserve.cache import SlotCache


def load_model(name: str, dtype: torch.dtype, device: str = "cuda"):
    # sdpa is required: eager attention would add our True/False mask as numbers
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa").to(device).eval()


def make_cache(model, slots: int, max_len: int) -> SlotCache:
    c = model.config
    return SlotCache(c.num_hidden_layers, slots, c.num_key_value_heads, max_len, c.head_dim,
                     model.dtype, model.device)


@torch.inference_mode()
def forward(model, cache: SlotCache, rows: slice, input_ids: torch.Tensor, idle=()) -> torch.Tensor:
    """Feed input_ids [B, n] to the slots in rows; return last-token logits [B, vocab].

    The caller commits the slots whose tokens were real, and lists the slots nobody is using in idle.
    """
    position_ids, mask = cache.begin(rows, input_ids.shape[1], idle)
    return model(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask={"full_attention": mask},  # a dict stops transformers building its own mask
        cache=cache,
        use_cache=True,
        logits_to_keep=1,
    ).logits[:, -1]
