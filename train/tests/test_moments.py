"""Market history as rows to train on (door/moments.py): no network.

    python3 -m unittest tests.test_moments
"""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from door import moments as M  # noqa: E402

H, D = M.HOUR, M.DAY
T0 = 1_780_272_000_000 // D * D


def walk(seed: int, n: int, start: float = 100.0, drift: float = 0.0, step: int = H, at: int = T0) -> list:
    rng, price, out = random.Random(seed), start, []
    for i in range(n):
        o = price
        price *= math.exp(rng.gauss(drift, 0.01))
        out.append([at + i * step, o, max(o, price) * 1.002, min(o, price) * 0.998, price, 100 + rng.random() * 50])
    return out


def funding(n: int, rate: float = 0.0000125) -> list:
    return [[T0 + i * H, rate] for i in range(n)]


class MomentTests(unittest.TestCase):
    def setUp(self):
        self.n = 24 * 30
        self.btc, self.sol = walk(1, self.n), walk(2, self.n)
        self.series = {"BTC": M.Series("BTC", self.btc, funding(self.n)), "SOL": M.Series("SOL", self.sol, funding(self.n))}
        self.at = T0 + 10 * D

    def one(self, horizon=D, series=None):
        s = series or self.series
        return M.moment(s["SOL"], s.get("BTC"), self.at, horizon)

    def test_a_prompt_holds_what_was_known(self):
        m = self.one()
        close = lambda h: self.sol[10 * 24 - 1 - h][4]
        self.assertIn(f"1 hour {(close(0) / close(1) - 1) * 100:+.2f}%", m["prompt"])
        self.assertIn(f"1 day {(close(0) / close(24) - 1) * 100:+.2f}%", m["prompt"])
        self.assertIn("BTC moved:", m["prompt"])
        self.assertIn("Funding: +0.030% a day, longs pay shorts", m["prompt"])
        self.assertIn("Choose for the next 1 day: long, short or flat.", m["prompt"])
        self.assertTrue(m["prompt"].endswith("End with ANSWER: and your choice."))

    def test_nothing_later_reaches_a_prompt(self):
        """Every price and rate from the moment on made another: the prompt
        is the same, to the letter."""
        cut = 10 * 24
        later = [[c[0], *(x * 7 for x in c[1:5]), 1e9] for c in walk(9, self.n)[cut:]]
        other = {n: M.Series(n, rows[:cut] + later, funding(cut + 1)[:cut + 1] + [[T0 + i * H, 0.01] for i in range(cut + 1, self.n)])
                 for n, rows in (("BTC", self.btc), ("SOL", self.sol))}
        a, b = self.one(), self.one(series=other)
        self.assertEqual(a["prompt"], b["prompt"])
        self.assertNotEqual(a["percent"], b["percent"])

    def test_outcomes_start_at_the_next_open_and_pay_their_costs(self):
        m = self.one()
        entry, out = self.sol[10 * 24][1], self.sol[11 * 24 - 1][4]
        went, paid = (out / entry - 1) * 100, 24 * 0.0000125 * 100
        self.assertAlmostEqual(m["percent"]["long"], went - 0.14 - paid, 3)
        self.assertAlmostEqual(m["percent"]["short"], -went - 0.14 + paid, 3)
        self.assertEqual(m["percent"]["flat"], 0.0)
        self.assertGreater(m["outcomes"]["long"] * m["percent"]["long"], 0)

    def test_a_gap_gives_no_moment(self):
        for gone in (10 * 24 - 1, 10 * 24, 11 * 24 - 1):
            rows = [c for i, c in enumerate(self.sol) if i != gone]
            self.assertIsNone(self.one(series={"BTC": self.series["BTC"], "SOL": M.Series("SOL", rows)}), gone)
        rows = [c for i, c in enumerate(self.sol) if i != 10 * 24 - 25]
        m = self.one(series={"BTC": self.series["BTC"], "SOL": M.Series("SOL", rows)})
        self.assertNotIn("1 day", m["prompt"].split("\n")[1])  # the price a day before is not there: not said, never guessed

    def test_the_days_it_is_tested_on_are_apart(self):
        got = M.make(self.series, T0 + 8 * D, T0 + 30 * D, every=4 * H, horizon=D)
        self.assertEqual(got, sorted(got, key=lambda m: (m["at"], m["market"])))
        test_from = T0 + 20 * D
        train, test = M.split(got, test_from, D)
        self.assertTrue(train and test)
        self.assertLessEqual(max(m["at"] for m in train) + D, test_from)
        self.assertGreaterEqual(min(m["at"] for m in test), test_from)
        self.assertEqual(len(got) - len(train) - len(test), 2 * 5)  # their outcomes ended inside the test's days
        self.assertLessEqual(max(m["at"] for m in got) + D, T0 + 30 * D)

    def test_times_that_are_no_whole_candles(self):
        for bad in ({"every": H // 2, "horizon": D}, {"every": H, "horizon": H + 1}, {"every": 0, "horizon": H}):
            with self.assertRaises(M.MomentError):
                M.make(self.series, T0 + 8 * D, T0 + 9 * D, **bad)

    def test_rows_of_each_goal(self):
        def m(long, short, at=0):
            return {"at": at, "market": "X", "prompt": f"p{at}", "outcomes": {"long": long, "short": short, "flat": 0.0}, "percent": {}}

        up, down, still, between = m(1.2, -1.3, 1), m(-0.9, 0.8, 2), m(-0.1, -0.02, 3), m(0.2, -0.3, 4)
        self.assertEqual(M.rows_for("prefer", [up, down, between]), [{"prompt": "p1", "chosen": "ANSWER: long", "rejected": "ANSWER: short"}, {"prompt": "p2", "chosen": "ANSWER: short", "rejected": "ANSWER: long"}])
        [flat] = M.rows_for("prefer", [still])
        self.assertEqual(flat["chosen"], "ANSWER: flat")
        self.assertIn(flat["rejected"], ("ANSWER: long", "ANSWER: short"))
        self.assertEqual(M.rows_for("prefer", [still]), [flat])
        self.assertEqual([r["completion"] for r in M.rows_for("imitate", [up, down, still, between])], ["ANSWER: long", "ANSWER: short", "ANSWER: flat"])
        self.assertEqual(M.rows_for("reward", [between]), [{"prompt": "p4", "outcomes": between["outcomes"]}])
        with self.assertRaises(M.MomentError):
            M.rows_for("code", [up])

    def test_reading_a_choice(self):
        for text, want in (("ANSWER: long", "long"), ("I think so.\nAnswer: **Short**.", "short"), ("ANSWER: long, no: ANSWER: flat", "flat"), ("long", None), ("ANSWER: maybe", None), ("", None), (None, None), ("ANSWER:", None)):
            self.assertEqual(M.choice_in(text), want, text)

    def test_a_score_counts_a_stretch_of_time_once(self):
        ms = [{"at": T0 + d * D + h * H, "market": str(k), "percent": {"long": p, "short": -p, "flat": 0.0}} for d, p in ((0, 1.0), (3, -0.5)) for h in range(2) for k in range(50)]
        s = M.score(ms, ["long"] * 200, D)
        self.assertEqual((s["moments"], s["blocks"], s["percent"], s["won"]), (200, 2, 0.25, 0.5))
        self.assertAlmostEqual(s["high"] - s["percent"], 12.706 * 0.75, 2)  # two stretches, never two hundred
        self.assertEqual(M.score(ms, [None] * 200, D)["choices"]["none"], 200)
        self.assertEqual(M.score(ms, ["flat"] * 200, D)["percent"], 0.0)
        c = M.compare(ms, ["long"] * 200, ["flat"] * 200, D)
        self.assertEqual((c["blocks"], c["percent"]), (2, 0.25))
        self.assertEqual(M.compare(ms, ["long"] * 200, ["long"] * 200, D)["high"], 0.0)
        with self.assertRaises(M.MomentError):
            M.compare(ms[:100], ["long"] * 100, ["flat"] * 100, D)  # one stretch

    def test_with_no_edge_a_result_is_called_as_seldom_as_it_says(self):
        """Choices picked at random on prices that wander: the 95% range
        leaves zero out about one time in twenty, at a day's horizon and at a
        week's, with moments that overlap."""
        for horizon, every in ((D, 8 * H), (7 * D, D)):
            called = runs = 0
            for seed in range(120):
                rng = random.Random(seed)
                series = {str(k): M.Series(str(k), walk(seed * 10 + k, 6 * 130, step=4 * H)) for k in range(3)}
                got = M.make(series, T0 + 8 * D, T0 + 128 * D, every=every, horizon=horizon, cost=0.0)
                side = [rng.choice(("long", "short")) for _ in range(20)]
                picks = [side[(m["at"] - T0) // (7 * D)] for m in got]  # a choice kept for days, as a trader's is
                s = M.score(got, picks, horizon)
                runs += 1
                called += s["low"] > 0 or s["high"] < 0
            self.assertLessEqual(called / runs, 0.11, (horizon // D, called, runs))

    def test_student_s_t(self):
        self.assertEqual((M.t95(1), M.t95(2), M.t95(30)), (12.706, 4.303, 2.042))
        self.assertAlmostEqual(M.t95(60), 2.000, 3)
        self.assertAlmostEqual(M.t95(10**6), 1.96, 3)


if __name__ == "__main__":
    unittest.main()
