import hashlib

from clock import NYSEMarketHoursClock, aware

MODEL = "text-embedding-3-large"
EMA = {"helpful": (1.0, 0.02), "harmful": (0.0, 0.04), "neutral": (0.5, 0.01)}
clock = NYSEMarketHoursClock()


def digest(x):
    return hashlib.sha256(
        json.dumps(
            x, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def embed(model, tag, texts):
    raise RuntimeError("Supply an embedding adapter")


def doc(r):
    return json.dumps(
        {
            k: r[k]
            for k in ("release", "exit", "ordered_pair", "action", "outcome_note")
        },
        sort_keys=True,
    )


import json
import math
from collections import defaultdict

import numpy as np

K = {
    "spr-1": 1,
    "spr-3": 3,
    "spr-5": 5,
    "spr-5-mini": 5,
    "spr-5-nano": 5,
    "fp-5": 5,
    "finmem": 5,
}


def rid(m, r):
    return digest([m, doc(r)])


def query(q):
    return json.dumps(
        dict(
            active_pair=q.get("pair", q.get("current")),
            spread_z=q.get("stats", {}).get("z"),
            prices=q["prices"],
            news=q["news"],
        ),
        sort_keys=True,
    )


def cosine(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))


def rank(m, tag, q, bank, k, epoch=None):
    t = q["t"]
    cut = aware(t)
    rows = [
        r
        for r in bank
        if aware(r["exit"]) <= cut and (not epoch or r.get("epoch", "prior") == epoch)
    ]
    if m == "moira":
        return sorted(rows, key=lambda r: r["exit"], reverse=True)[:k], []
    if not rows:
        return [], []
    ids = {rid(m, r): r for r in rows}
    assert len(ids) == len(rows)
    vec, *vs = embed(m, tag, [query(q)] + [doc(r) for r in rows])
    hits = []
    if m == "finmem":
        state = {}
        for r in sorted(rows, key=lambda u: u["exit"]):
            for key in list(state):
                a, i = state[key]
                i = (i + r.get("rri_feedback", {}).get(key, 0) * 18) * 0.98
                if i < 5 or math.exp(-(a + 1) / 365) < 0.05:
                    del state[key]
                else:
                    state[key] = (a + 1, i)
            state[rid(m, r)] = (0, 80.0)
        for key, v in zip(ids, vs):
            if key not in state:
                continue
            age, i = state[key]
            rec = math.exp(-age / 365)
            sim = cosine(vec, v)
            imp = min(100, i) / 100
            hits.append(
                dict(
                    id=key,
                    score=rec + sim + imp,
                    recency=rec,
                    relevance=sim,
                    importance=imp,
                )
            )
        hits = sorted(hits, key=lambda h: -h["score"])[:k]
    else:
        credit = defaultdict(list)
        for r in sorted(rows, key=lambda u: u["exit"]):
            for key, label in r.get("rri_feedback", {}).items():
                if key in ids and ids[key]["exit"] <= r["release"]:
                    credit[key].append((r["exit"], label))
        for key, v in zip(ids, vs):
            r = ids[key]
            exit_at = aware(r["exit"])
            importance = 0.5
            updated = r["exit"]
            for updated, label in credit[key]:
                target, eta = EMA[label]
                importance = (1 - eta) * importance + eta * target
            recency = math.exp(-clock.hours(exit_at, cut) / 409.5)
            relevance = (cosine(vec, v) + 1) / 2
            hits.append(
                dict(
                    id=key,
                    score=recency + relevance + importance,
                    recency=recency,
                    relevance=relevance,
                    importance=importance,
                    updates=len(credit[key]),
                )
            )
        hits.sort(
            key=lambda h: (
                -h["score"],
                -aware(ids[h["id"]]["exit"]).timestamp(),
                h["id"],
            )
        )
        hits = hits[:k]
    return [ids[h["id"]] for h in hits], hits


def layers(q, prior, feedback, tag):
    p = q["pair"].split("/")
    t = q["t"]
    pool = {}
    items = [[], [], []]
    for j, layer in enumerate(prior or []):
        for old in layer:
            x = dict(old)
            if x["ticker"] not in p or x["t"] >= t:
                continue
            key = digest([x["ticker"], x["text"]])
            age = x["age"] + 1
            imp = (x["importance"] + 18 * feedback.get(key, 0)) * [0.92, 0.96, 0.96][j]
            if imp < 5 or math.exp(-age / [3, 90, 365][j]) < 0.05:
                continue
            layer_id = 2 if imp >= 85 else 1 if imp >= 55 else 0
            x.update(age=0 if layer_id > j else age, importance=imp)
            pool[key] = (layer_id, x)
    for k in p:
        for text in q["news"][k]:
            if text:
                pool.setdefault(
                    digest([k, text]),
                    (0, dict(t=t, ticker=k, text=text, age=0, importance=50.0)),
                )
    for key, (j, x) in pool.items():
        items[j].append(dict(x, id=key))
    v, *vv = embed(
        "finmem", tag, [query(q)] + [x["text"] for layer in items for x in layer]
    )
    it = iter(vv)
    hits = []
    selected = []
    for j, layer in enumerate(items):
        scores = []
        for x in layer:
            rec = math.exp(-x["age"] / [3, 90, 365][j])
            sim = cosine(v, next(it))
            imp = min(x["importance"], 100) / 100
            scores.append(
                (
                    dict(
                        id=x["id"],
                        score=rec + sim + imp,
                        recency=rec,
                        relevance=sim,
                        importance=imp,
                        layer=j,
                    ),
                    x,
                )
            )
        top = sorted(scores, key=lambda a: -a[0]["score"])[:5]
        selected.append([[x["t"], x["ticker"], x["text"]] for h, x in top])
        hits.extend(h for h, x in top)
    return items, selected, hits


def choose(m, tag, q, bank, epoch, prior, call, prompt, schema):
    rows, hits = rank(m, tag, q, bank, K.get(m, 3), epoch)
    q["reflections"] = [[x["release"], x["exit"], x["outcome_note"]] for x in rows]
    if m == "moira":
        return call(m, tag, prompt, q, schema)
    if m == "finmem":
        state, q["news_layers"], more = layers(
            q,
            prior,
            bank[-1].get("rri_feedback", {})
            if bank
            and bank[-1]["exit"] == q["t"]
            and bank[-1].get("epoch", "prior") == (epoch or "prior")
            else {},
            tag,
        )
        hits += more
    q["memory_ids_in_order"] = ["M" + str(i + 1) for i in range(len(hits))]
    if hits:
        schema = dict(
            schema,
            used_memory_ids=dict(
                type="array", items=dict(type="string", enum=q["memory_ids_in_order"])
            ),
        )
        prompt += " Memory IDs follow reflections then news layers, in order. Cite only the IDs actually used to decide. Return [] if none."
    x = call(m, tag, prompt, q, schema)
    used = list(dict.fromkeys(x.get("used_memory_ids", [])))
    assert set(used) <= set(q["memory_ids_in_order"])
    x = dict(
        x,
        rri=dict(
            model=m,
            embedding=MODEL,
            query=digest(query(q)),
            hits=hits,
            used=[hits[int(i[1:]) - 1]["id"] for i in used],
        ),
    )
    if m == "finmem":
        x["_layers"] = state
    return x


def feedback(m, tag, bank, x, r, call):
    proof = x.get("rri")
    if not proof or not proof["used"]:
        return
    assert proof["model"] == m and r["release"] == x["t"] and r["exit"] > x["t"]
    used = proof["used"]
    assert set(used) <= {h["id"] for h in proof["hits"]}
    if m == "finmem":
        r["rri_feedback"] = {
            k: (1 if r["net"] > 0 else -1 if r["net"] < 0 else 0) for k in used
        }
        return
    refs = {rid(m, z): z["outcome_note"] for z in bank if z["exit"] <= x["t"]}
    cited = {"M" + str(i): refs[k] for i, k in enumerate(used)}
    fields = dict(
        label=dict(type="string", enum=list(EMA)), evidence=dict(type="string")
    )
    schema = {
        k: dict(
            type="object",
            properties=fields,
            required=list(fields),
            additionalProperties=False,
        )
        for k in cited
    }
    q = dict(cited=cited, reason=x["reason"], outcome=r.copy())
    result = call(
        m,
        tag + "-credit",
        "Attribute each cited reflection as helpful, harmful or neutral using the decision rationale and settled counterfactual. A loss alone does not establish harm. Give concise evidence within 512 tokens total.",
        q,
        schema,
    )
    assert all(z["label"] in EMA and z["evidence"].strip() for z in result.values())
    r["rri_feedback"] = {k: result["M" + str(i)]["label"] for i, k in enumerate(used)}
    r["rri_evidence"] = digest([q, result])
