"""Private, per-agent pair reviews. This module has no network or file I/O."""

from collections import Counter
from copy import deepcopy
from math import isfinite, prod

from clock import aware


def new_memory(model, cutoff):
    """Use a cutoff before the first decision covered by this ledger."""
    aware(cutoff)
    return dict(model=model, cutoff=cutoff, episodes=[])


def validate(memory, model, at):
    if (
        not isinstance(memory, dict)
        or memory.get("model") != model
        or aware(memory["cutoff"]) >= aware(at)
    ):
        raise ValueError("Incorrect selection owner or cutoff")
    for event in memory["episodes"]:
        if event["owner"] != model or aware(event["start"]) > aware(at):
            raise ValueError("Foreign or future pair review")


def record(memory, model, action, review=None):
    """Append only the initial choice and explicit reviews, including retention."""
    t, pair = action["t"], action["pair"]
    validate(memory, model, t)
    events = memory["episodes"]
    if action.get("owner", model) != model:
        raise ValueError("Foreign action")
    event = dict(owner=model, start=t, pair=pair, trigger="initial")
    if review:
        if review["pair"] != pair or aware(review["at"]) != aware(t):
            raise ValueError("Review does not match the final decision")
        if not all(review[k] for k in ("review", "reason", "ranking")):
            raise ValueError("Incomplete selection evidence")
        event.update(
            {
                k: deepcopy(review[k])
                for k in ("previous", "ranking", "review", "reason", "trigger", "audit")
                if k in review
            }
        )
        event["trigger"] = review.get("trigger", action.get("trigger", "review"))
    if events and events[-1]["start"] == t:
        if events[-1] != event:
            raise ValueError("Conflicting sealed selection")
        return
    if events and not review:
        if pair != events[-1]["pair"]:
            raise ValueError("Missing pair review")
        return
    if events and event.get("previous") != events[-1]["pair"]:
        raise ValueError("Review predecessor differs from retained pair")
    events.append(event)


def snapshot(memory, model, actions, settled, at):
    """Assign delayed outcomes by decision time, never by the current pair."""
    validate(memory, model, at)
    now = aware(at)
    episodes = deepcopy(memory["episodes"])
    if not episodes:
        return []
    starts = [aware(e["start"]) for e in episodes]
    if any(a >= b for a, b in zip(starts, starts[1:])):
        raise ValueError("Reviews must be ordered and unique")
    decisions, outcomes = {}, {}
    for a in actions:
        t = aware(a["t"])
        if not starts[0] <= t <= now:
            continue
        if t in decisions or a.get("owner", model) != model:
            raise ValueError("Duplicate or foreign decision")
        decisions[t] = a
    for row in settled:
        t = aware(row["release"])
        if t < starts[0] or aware(row["exit"]) > now:
            continue
        action = decisions.get(t)
        if (
            action is None
            or t in outcomes
            or row.get("owner", model) != model
            or aware(row["exit"]) <= t
            or not isfinite(row["net"])
            or (row["ordered_pair"], row["action"])
            != (action["pair"], action["action"])
        ):
            raise ValueError("Settlement does not match exactly one decision")
        outcomes[t] = row
    for i, event in enumerate(episodes):
        times = [
            t
            for t in decisions
            if starts[i] <= t and (i + 1 == len(starts) or t < starts[i + 1])
        ]
        if any(decisions[t]["pair"] != event["pair"] for t in times):
            raise ValueError("Decision disagrees with selection")
        rows = [outcomes[t] for t in sorted(times) if t in outcomes]
        event.update(
            asof=at,
            decisions=dict(Counter(decisions[t]["action"] for t in times)),
            settled=len(rows),
            trades=sum(r["action"] != "F" for r in rows),
            net_cr_pct=100 * (prod(1 + r["net"] for r in rows) - 1) if rows else None,
        )
    return episodes


def before(memory, model, at):
    """Isolated training copy with a strict chronological boundary."""
    if memory["model"] != model:
        raise ValueError("Incorrect training owner")
    clone = new_memory(model, memory["cutoff"])
    clone["episodes"] = [
        deepcopy(e) for e in memory["episodes"] if aware(e["start"]) < aware(at)
    ]
    validate(clone, model, at)
    return clone
