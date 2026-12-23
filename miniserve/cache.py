"""Fixed-slot KV cache. Each running request owns one slot (row) with its own length."""
import torch


class SlotCache:
    """Keys and values for every slot, allocated once and written in place.

    Attributes:
        keys, values: tensors of shape [layers, slots, kv_heads, max_len, head_dim]
        lengths: real tokens stored in each slot, one int per slot

    One forward pass goes: begin() once, update() once per layer, then commit()
    for each slot whose new tokens are real.
    """

    def __init__(self, layers: int, slots: int, kv_heads: int, max_len: int, head_dim: int,
                 dtype: torch.dtype, device: torch.device | str):
        """Allocate keys and values, and set every length to 0."""
        shape = (layers, slots, kv_heads, max_len, head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self.lengths = [0] * slots

    def begin(self, rows: slice, n: int, idle=()) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare a pass that feeds n tokens to each slot in rows (B slots).

        Slots listed in idle get a junk token. It goes to the last position, which no prompt
        reaches, so the old prompt in the slot stays usable by copy_prefix().

        Returns:
            position_ids: int64 [B, n]. Each row continues from its own length;
                idle rows use the last position.
            mask: bool [B, 1, n, view]. True where a token may look: the row's
                stored tokens, plus the new ones up to and including itself.
                view = longest length among these rows + n.

        update() is not told the rows or positions, so remember them here.
        Lengths do not change until commit().
        """
        lengths = self.lengths[rows]
        view = max(lengths) + n
        max_len = self.keys.shape[3]
        if view > max_len:  # an out-of-range write on the GPU would break the whole process
            raise ValueError(f"slot needs {view} tokens but holds {max_len}")
        device = self.keys.device
        starts = [max_len - 1 if slot in idle else length for slot, length in enumerate(lengths, rows.start)]
        starts = torch.tensor(starts, device=device)[:, None]          # [B, 1]
        positions = starts + torch.arange(n, device=device)            # [B, n]
        mask = torch.arange(view, device=device) <= positions[..., None]  # [B, n, view]
        self._rows, self._view, self._positions = rows, view, positions
        self._row_index = torch.arange(len(lengths), device=device)[:, None]  # [B, 1]
        return positions, mask[:, None]

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int,
               *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        """Store one layer's new k and v, each [B, kv_heads, n, head_dim].

        Each row is written at its own positions from begin(). Returns that
        layer's keys and values for these rows, [B, kv_heads, view, head_dim],
        as views of the storage and not copies.
        """
        keys = self.keys[layer_idx, self._rows]  # slicing gives views, so writes reach the storage
        values = self.values[layer_idx, self._rows]
        # Indexing with [B, 1] and [B, n] around a ":" puts B, n first: [B, n, kv_heads, head_dim]
        keys[self._row_index, :, self._positions] = k.transpose(1, 2)
        values[self._row_index, :, self._positions] = v.transpose(1, 2)
        return keys[:, :, :self._view], values[:, :, :self._view]

    def commit(self, slot: int, n: int) -> None:
        """Count n newly written tokens in this slot as real."""
        self.lengths[slot] += n

    def reset(self, slot: int) -> None:
        """Free the slot by setting its length to 0. Old data stays; the mask hides it."""
        self.lengths[slot] = 0

    def copy_prefix(self, source: int, target: int, n: int) -> None:
        """Start the target slot with the first n tokens stored in source, which may be the same slot."""
        if source != target:
            self.keys[:, target, :, :n] = self.keys[:, source, :, :n]
            self.values[:, target, :, :n] = self.values[:, source, :, :n]
        self.lengths[target] = n
