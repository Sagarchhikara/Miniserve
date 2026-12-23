"""Rules the slot cache must always hold. Small shapes, CPU only."""
import torch

from miniserve.cache import SlotCache

LAYERS, SLOTS, HEADS, MAX_LEN, DIM = 2, 4, 2, 16, 3


def make(max_len=MAX_LEN):
    return SlotCache(LAYERS, SLOTS, HEADS, max_len, DIM, torch.float32, "cpu")


def run(cache, rows, n, value, commit):
    """One fake forward pass: every layer stores `value` as keys and -value as values."""
    positions, mask = cache.begin(rows, n)
    k = torch.full((rows.stop - rows.start, HEADS, n, DIM), float(value))
    out = [cache.update(k, -k, layer) for layer in range(LAYERS)]
    for slot in commit:
        cache.commit(slot, n)
    return positions, mask, out


def fill(cache, slot, n, value):
    return run(cache, slice(slot, slot + 1), n, value, [slot])


def test_allocated_once_with_expected_shape():
    cache = make()
    assert cache.keys.shape == cache.values.shape == (LAYERS, SLOTS, HEADS, MAX_LEN, DIM)
    assert cache.keys.dtype == torch.float32
    assert cache.lengths == [0] * SLOTS


def test_prompt_mask_is_causal():
    positions, mask = make().begin(slice(1, 2), 3)
    assert positions.dtype == torch.int64 and mask.dtype == torch.bool
    assert positions.tolist() == [[0, 1, 2]]
    assert mask.shape == (1, 1, 3, 3)
    assert mask[0, 0].tolist() == [[True, False, False], [True, True, False], [True, True, True]]


def test_second_chunk_sees_the_first():
    cache = make()
    fill(cache, 0, 2, 1)
    positions, mask = cache.begin(slice(0, 1), 2)
    assert positions.tolist() == [[2, 3]]
    assert mask[0, 0].tolist() == [[True, True, True, False], [True, True, True, True]]


def test_each_row_has_its_own_positions_and_mask():
    cache = make()
    fill(cache, 0, 5, 1)
    fill(cache, 1, 2, 2)
    positions, mask = cache.begin(slice(0, 2), 1)
    assert positions.tolist() == [[5], [2]]
    assert mask.shape == (2, 1, 1, 6)
    assert mask[0, 0, 0].tolist() == [True] * 6
    assert mask[1, 0, 0].tolist() == [True] * 3 + [False] * 3


def test_only_commit_changes_lengths():
    cache = make()
    run(cache, slice(0, 2), 3, 1, commit=[1])
    assert cache.lengths == [0, 3, 0, 0]


def test_update_writes_each_row_at_its_own_position():
    cache = make()
    fill(cache, 1, 5, 1)
    fill(cache, 2, 2, 2)
    cache.begin(slice(1, 3), 1)
    k = torch.arange(2 * HEADS * DIM, dtype=torch.float32).view(2, HEADS, 1, DIM) + 100
    keys, values = cache.update(k, -k, 1)
    assert torch.equal(keys[0, :, 5], k[0, :, 0]) and torch.equal(keys[1, :, 2], k[1, :, 0])
    assert torch.equal(values[0, :, 5], -k[0, :, 0]) and torch.equal(values[1, :, 2], -k[1, :, 0])
    assert (keys[0, :, :5] == 1).all() and (keys[1, :, :2] == 2).all(), "old tokens were overwritten"
    assert (cache.keys[0] < 100).all(), "layer 1 wrote into layer 0"


def test_update_returns_views_not_copies():
    cache = make()
    _, _, out = run(cache, slice(1, 3), 4, 1, [1, 2])
    for layer, (keys, values) in enumerate(out):
        assert keys.shape == values.shape == (2, HEADS, 4, DIM)
        assert keys.data_ptr() == cache.keys[layer, 1].data_ptr()
        assert values.data_ptr() == cache.values[layer, 1].data_ptr()


def test_junk_write_is_hidden_then_replaced():
    cache = make()
    fill(cache, 0, 5, 1)
    fill(cache, 1, 2, 2)  # half-prefilled
    run(cache, slice(0, 2), 1, 99, commit=[0])  # decode pass: junk for slot 1
    assert cache.lengths == [6, 2, 0, 0]
    positions, mask, out = fill(cache, 1, 1, 3)
    assert positions.tolist() == [[2]] and mask[0, 0, 0].tolist() == [True] * 3
    assert out[0][0][0, 0, :, 0].tolist() == [2, 2, 3]


def test_view_covers_a_longer_half_prefilled_row():
    cache = make()
    fill(cache, 0, 2, 1)
    fill(cache, 1, 9, 2)  # not decoding yet, but longer than the row that is
    _, mask, out = run(cache, slice(0, 2), 1, 5, commit=[0])
    assert mask.shape[-1] == out[0][0].shape[2] == 10
    assert mask[:, 0, 0].sum(-1).tolist() == [3, 10]


def test_reset_frees_one_slot_only():
    cache = make()
    fill(cache, 0, 4, 1)
    fill(cache, 1, 6, 2)
    cache.reset(1)
    assert cache.lengths == [4, 0, 0, 0]
    positions, mask = cache.begin(slice(0, 2), 1)
    assert positions.tolist() == [[4], [0]]
    assert mask[1, 0, 0].tolist() == [True] + [False] * 4, "old tokens are visible after reset"
    assert (cache.keys[:, 0, :, :4] == 1).all()


def test_slot_fills_to_exactly_1024():
    cache = make(max_len=1024)
    for chunk in range(4):
        _, mask, out = fill(cache, 3, 256, chunk + 1)
    assert cache.lengths[3] == 1024
    assert mask.shape == (1, 1, 256, 1024) and mask[0, 0, -1].all()
    assert out[0][0][0, 0, ::256, 0].tolist() == [1, 2, 3, 4]
    cache.reset(3)
    run(cache, slice(0, 4), 1, 9, commit=[0])  # junk for slot 3 must stay in bounds
    assert cache.lengths == [1, 0, 0, 0]


def test_free_slot_keeps_its_prompt_through_decode_passes():
    cache = make()
    fill(cache, 0, 5, 1)
    fill(cache, 1, MAX_LEN - 1, 2)  # the longest prompt a request can have
    cache.reset(1)
    for _ in range(3):
        positions, mask = cache.begin(slice(0, 2), 1, idle=[1])
        k = torch.full((2, HEADS, 1, DIM), 99.0)
        for layer in range(LAYERS):
            cache.update(k, -k, layer)
        cache.commit(0, 1)
    assert positions.tolist() == [[7], [MAX_LEN - 1]] and mask.shape[-1] == 8
    assert (cache.keys[:, 1, :, :-1] == 2).all() and (cache.values[:, 1, :, :-1] == -2).all()


def test_copy_prefix():
    cache = make()
    fill(cache, 0, 6, 1)
    fill(cache, 2, 9, 2)
    cache.reset(2)
    cache.copy_prefix(0, 2, 4)
    assert cache.lengths == [6, 0, 4, 0]
    assert cache.keys[0, 2, 0, :9, 0].tolist() == [1] * 4 + [2] * 5
    assert cache.values[1, 2, 1, :9, 2].tolist() == [-1] * 4 + [-2] * 5
    cache.reset(0)
    cache.copy_prefix(0, 0, 3)  # a slot can reuse its own old prompt
    assert cache.lengths[0] == 3 and (cache.keys[:, 0, :, :6] == 1).all()
