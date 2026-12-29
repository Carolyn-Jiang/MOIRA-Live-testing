import unittest
from datetime import date, timedelta

import agents as a
from clock import session_nodes


def infer(m, tag, prompt, q, schema):
    if "stock1" in schema:
        return dict(stock1="AAA", stock2="BBB", action="LS")
    if "review" in schema:
        return dict(pair="AAA/BBB", review="ok", reason="example")
    if "lesson" in schema:
        return dict(analysis="example", lesson="example")
    return dict(
        action="LS",
        health="HEALTH",
        reason="example",
        strong=True,
        conclusion="LS",
        mechanism="continuation",
    )


def vector(m, tag, texts):
    return [[1.0, 0.0] for text in texts]


class Protocol(unittest.TestCase):
    def setUp(self):
        self.times = [
            t.isoformat()
            for i in range(14)
            for t in session_nodes(date(2026, 11, 2) + timedelta(days=i))
        ]
        self.context = dict(AAA="a", BBB="b", CCC="c", DDD="d")
        a.configure(
            {
                t: {s: 100 + i * (j + 1) * 0.1 for j, s in enumerate(self.context)}
                for i, t in enumerate(self.times)
            },
            {t: {s: [] for s in self.context} for t in self.times},
            self.context,
            infer,
            vector,
        )
        self.seq = [dict(t=t, action="LS", pair="AAA/BBB") for t in self.times[22:25]]

    def test_roster(self):
        self.assertEqual(len(a.BACKBONES), 9)
        for m in a.BACKBONES:
            x, _ = a.decision(
                m,
                self.times[25],
                self.seq,
                [],
                [],
                "trial",
                self.context,
                selection=a.pairs.new_memory(m, self.times[0]),
            )
            self.assertEqual(x["action"], "LS")

    def test_settlement(self):
        r = a.mature(self.seq, self.times[25])
        self.assertEqual(r["sides"], 0)
        self.assertEqual(r["exit"], self.times[25])
        for m in a.TRAINABLE:
            q = dict(pair="AAA/BBB", prices={}, news={}, t=self.times[24])
            self.assertFalse(a.rri.rank(m, "t", q, [r], 1)[0])
            q["t"] = self.times[25]
            self.assertEqual(a.rri.rank(m, "t", q, [r], 1)[0], [r])

    def test_revision(self):
        m = "spr-5"
        c = dict(
            actions=self.seq,
            memory=[],
            archive={},
            selection_memory=a.pairs.new_memory(m, self.times[0]),
        )
        log = [dict(x, feedback=None) for x in self.seq]
        review = a.review_rules(m, self.times[40], c, log, {m: [0, 0]})
        result = a.train_one(m, self.times[41], c, review, self.times[25:33], log)
        self.assertEqual(c["selection_memory"]["episodes"], [])
        self.assertEqual(len(result["cycles"]), 8)
        self.assertEqual(result["cycles"][0]["score"]["basis"], "beta_fallback_4bp")

    def test_controls(self):
        self.assertFalse(a.stopping(0, 2, [0, 0, 0]))
        self.assertTrue(a.stopping(1, 2, [0, 0.01, 0.02]))
        self.assertEqual(
            a.spr_pending([dict(action="F")] * 5, dict(action="F")), "flat6"
        )

    def test_evaluation(self):
        import evaluation

        before = dict(self.seq[0], action="F")
        scores = evaluation.evaluate(before, self.seq)
        self.assertEqual(len(scores), 15)
        self.assertAlmostEqual(
            scores["fallback", 4]["cr"], a.calc([before], self.seq)["cr"]
        )
        self.assertAlmostEqual(
            scores["equal", 0]["cr"] - scores["equal", 15]["cr"], 0.0015
        )

    def test_private_pair_review(self):
        import json

        requests = []

        def responder(m, tag, prompt, q, schema):
            requests.append(q)
            if "review" in schema:
                self.assertTrue(any("AAA/BBB:" in s for s in q["ranking"]))
                return dict(pair="AAA/CCC", review="check spread", reason="chosen")
            return dict(
                action="F",
                health="HEALTH",
                reason="example",
                strong=False,
                conclusion="F",
                mechanism="mixed_or_flat",
            )

        a.request = responder
        for model in a.TRAINABLE:
            memory = a.pairs.new_memory(model, self.times[0])
            seq = [dict(x, action="F") for x in self.seq]
            seq[-1]["flat_count"] = 5
            a.pairs.record(memory, model, seq[0])
            row, review = a.decision(
                model,
                self.times[25],
                seq,
                [],
                [],
                "trial",
                self.context,
                selection=memory,
            )
            self.assertEqual(review["trigger"], "flat6")
            self.assertEqual(row["pair"], "AAA/CCC")
            self.assertEqual(requests[-1]["pair"], row["pair"])
            self.assertNotIn("selection_history", requests[-1])
            self.assertEqual(requests[-2]["selection_history"][0]["settled"], 0)
            self.assertEqual(len(review["ranking"]), 5)
            self.assertNotIn("review", row)
            saved = json.loads(json.dumps(memory))
            a.pairs.record(memory, model, row, review)
            self.assertEqual(memory, saved)
            trial = a.pairs.before(memory, model, self.times[25])
            self.assertEqual(len(trial["episodes"]), 1)
            trial["episodes"].clear()
            self.assertEqual(memory, saved)
            with self.assertRaises(ValueError):
                a.pairs.validate(memory, "other-agent", self.times[26])
            with self.assertRaises(ValueError):
                a.pairs.record(memory, model, row, dict(review, reason="conflict"))

    def test_retention_and_delayed_credit(self):
        model = "spr-5"
        memory = a.pairs.new_memory(model, self.times[0])
        first, second, last = self.seq
        a.pairs.record(memory, model, first)
        a.pairs.record(
            memory,
            model,
            second,
            dict(
                at=second["t"],
                previous=first["pair"],
                pair=second["pair"],
                review="reassess",
                reason="retain",
                ranking=["AAA/BBB"],
                trigger="BREAK",
            ),
        )
        feedback = [
            dict(
                release=x["t"],
                exit=self.times[i + 24],
                ordered_pair=x["pair"],
                action=x["action"],
                net=0.01,
                outcome_note="excluded",
            )
            for i, x in enumerate(self.seq)
        ]
        result = a.pairs.snapshot(memory, model, self.seq, feedback, last["t"])
        self.assertEqual([r["settled"] for r in result], [1, 0])
        self.assertAlmostEqual(result[0]["net_cr_pct"], 1)
        self.assertIsNone(result[1]["net_cr_pct"])
        self.assertNotIn("excluded", str(result))
        with self.assertRaises(ValueError):
            a.pairs.snapshot(memory, model, self.seq, feedback * 2, last["t"])
