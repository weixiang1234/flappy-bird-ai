"""Small deterministic open-loop candidates; linear work, no binary enumeration."""

from numbers import Integral


def generate_candidates(horizon: int = 30) -> tuple[tuple[int, ...], ...]:
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or not 1 <= horizon <= 300:
        raise ValueError('horizon must be an integer in [1, 300]')
    sequences = []

    def add(indices):
        sequence = tuple(int(i in indices) for i in range(horizon))
        if sequence not in sequences:
            sequences.append(sequence)

    add(())
    for delay in dict.fromkeys((0, horizon//4, horizon//2, 3*horizon//4, horizon-1)):
        add((delay,))
    for pair in ((0, horizon//2), (0, 3*horizon//4), (horizon//4, 3*horizon//4)):
        add(pair)
    period = max(1, horizon//2)
    for phase in (0, horizon//4):
        add(range(phase, horizon, period))
    return tuple(sequences)
