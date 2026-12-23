"""The seeded workloads. The main one is random tokens, so no system gains from shared prefixes."""
import random


def make_workload(count: int = 200, seed: int = 0) -> list[tuple[list[int], int]]:
    """(prompt tokens, output length) pairs: prompts of 16 to 384 tokens, outputs of 32 to 256."""
    rng = random.Random(seed)
    return [
        ([rng.randrange(1000, 100_000) for _ in range(rng.randint(16, 384))], rng.randint(32, 256))
        for _ in range(count)
    ]


def make_shared_workload(count: int) -> list[tuple[list[int], int]]:
    """The same requests, but every prompt is one 512-token system prompt plus 16 to 128 tokens of its own."""
    rng = random.Random(1)
    system = [rng.randrange(1000, 100_000) for _ in range(512)]
    return [(system + prompt[:128], n) for prompt, n in make_workload(count)]
