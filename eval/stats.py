import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def mean_ci(xs: list[float], z: float = 1.96) -> tuple[float, float, float]:
    """Mean and normal 95% interval of a list of scores."""
    n = len(xs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    m = sum(xs) / n
    if n == 1:
        return (m, m, m)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    half = z * sd / math.sqrt(n)
    return (m, m - half, m + half)


def overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def brier(conf: list[float], right: list[bool]) -> float:
    return sum((c - r) ** 2 for c, r in zip(conf, right)) / len(conf)


def reliability(conf: list[float], right: list[bool], bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error and the table behind it (equal-width bins over the confidence)."""
    rows, ece, n = [], 0.0, len(conf)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if not idx:
            continue
        mc = sum(conf[i] for i in idx) / len(idx)
        acc = sum(right[i] for i in idx) / len(idx)
        ece += len(idx) / n * abs(mc - acc)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(idx), "confidence": mc, "accuracy": acc})
    return ece, rows


def auroc(conf: list[float], right: list[bool]) -> float | None:
    """Probability that a right answer has higher confidence than a wrong one (ties count half)."""
    pos = [c for c, r in zip(conf, right) if r]
    neg = [c for c, r in zip(conf, right) if not r]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def selective_accuracy(conf: list[float], right: list[bool], coverage: float = 0.8) -> float:
    order = sorted(range(len(conf)), key=lambda i: -conf[i])
    keep = order[: max(1, round(coverage * len(conf)))]
    return sum(right[i] for i in keep) / len(keep)


def bootstrap(fn, n_items: int, reps: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """95% percentile interval of fn(indices) over resamples of the items; None when fn is never defined."""
    import random
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        v = fn([rng.randrange(n_items) for _ in range(n_items)])
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test p-value; ties are left out by the caller."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)
