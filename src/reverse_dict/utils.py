
from typing import Dict, List


def select_lexemes_by_frequency_windows(
    data: List[Dict],
    min_freq: float | None,
    max_freq: float | None,
    growth_factor: float = 1.001,
    epsilon: float = 1e-7,
    max_per_window: int | None = None
) -> List[Dict]:
    """
    Select lexemes following zipf law.

    - min_freq, max_freq 
    - growth_factor : multiplicative growth factor of the lower bound
    - epsilon : stopping condition
    - max_per_window : to control the number of lexemes selected
    """
    if not min_freq : 
        min_freq = min(d["rel_freq"] for d in data if d["rel_freq"] > 0)
    if not max_freq : 
        max_freq = max(d["rel_freq"] for d in data)

    # Cleaning
    filtered = [
        d for d in data
        if d.get("rel_freq") is not None and d["rel_freq"] > 0
    ]

    # Gloabl sorting
    filtered.sort(key=lambda x: x["rel_freq"])

    selected = []
    cur_min = min_freq
    i = 0

    while cur_min < max_freq and (max_freq - cur_min) > epsilon:
        cur_max = min(cur_min * growth_factor, max_freq)

        window_items = [
            d for d in filtered
            if cur_min <= d["rel_freq"] < cur_max
        ]

        if max_per_window:
            window_items = window_items[:max_per_window]

        selected.extend(window_items)

        cur_min = cur_max
        i += 1

    return selected