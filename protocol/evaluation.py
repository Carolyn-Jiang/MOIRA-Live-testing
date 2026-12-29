"""Score a single chronological decision stream with a known predecessor."""

import math
import statistics

import agents as a

COSTS = (0, 1, 4, 8, 15)


def evaluate(previous, actions):
    seq = [previous, *actions]
    if len(actions) < 3:
        raise ValueError("Need at least one fully settled action")
    if any(a.shift(x["t"], 1) != y["t"] for x, y in zip(actions, actions[1:])):
        raise ValueError("Nonconsecutive actions")
    paths = {(mode, bp): [1.0] for mode in ("raw", "fallback", "equal") for bp in COSTS}
    closes = {}
    for i in range(len(actions) - 2):
        x = actions[i]
        row = a.settle(*seq[i : i + 3])
        entry, exit = [a.prices[y["t"]] for y in actions[i + 1 : i + 3]]
        u, v = x["pair"].split("/")
        b = abs(a.stats(x["t"], x["pair"])["beta"])
        sign = {"LS": 1, "SL": -1, "F": 0}[x["action"]]
        gross = {
            "raw": sign
            * ((exit[u] - entry[u]) - b * (exit[v] - entry[v]))
            / (entry[u] + b * entry[v]),
            "fallback": a.gross(x["t"], x["pair"], x["action"], entry, exit),
            "equal": a.pair_return(a.native(x), entry, exit),
        }
        for (mode, bp), path in paths.items():
            path.append(path[-1] * (1 + gross[mode] - row["sides"] * bp / 10000))
        closes[row["exit"][:10]] = i + 1
    return {key: metrics(path, closes.values()) for key, path in paths.items()}


def metrics(path, closes):
    nav = [1.0, *(path[i] for i in closes)]
    excess = [y / x - 1.0437 ** (1 / 252) for x, y in zip(nav, nav[1:])]
    sd = statistics.stdev(excess) if len(excess) > 1 else 0.0
    high, dd = 1.0, 0.0
    for value in nav:
        high = max(high, value)
        dd = max(dd, 1 - value / high)
    return dict(
        path=path,
        cr=path[-1] - 1,
        mdd=dd,
        sharpe=statistics.mean(excess) * math.sqrt(252) / sd if sd > 1e-14 else None,
    )
