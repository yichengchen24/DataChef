import random

from typing import Optional


def weighted_random_one(
    items: list,
    probs: list,
    random_seed: Optional[int] = None
):
    if len(items) != len(probs):
        raise ValueError("items 和 probs 的长度必须一致")
    if len(items) == 0:
        raise ValueError("items 不能为空")

    if type(probs[0]) == int:
        norm = sum(probs)
        probs = [float(i) / norm for i in probs]

    rng = random.Random(random_seed)
    return rng.choices(items, weights=probs, k=1)[0]


def random_subset(d: list, max_num: int = 6, random_seed: Optional[int] = None) -> list:
    assert len(d) > 0
    rng = random.Random(random_seed)
    n = rng.randint(3, len(d))
    n = min(n, max_num)
    sampled_items = rng.sample(d, n)
    return sampled_items


def random_select(data: list, select_num: int, random_seed: Optional[int] = None):
    if not isinstance(data, list):
        raise TypeError("data must be a list")
    if not isinstance(select_num, int) or select_num < 0:
        raise ValueError("select_num must be a non-negative integer")

    if random_seed is not None:
        random.seed(random_seed)

    if select_num <= len(data):
        return random.sample(data, select_num)

    result = []
    while len(result) < select_num:
        shuffled = data[:]
        random.shuffle(shuffled)
        result.extend(shuffled)
    
    return result[:select_num]
    
