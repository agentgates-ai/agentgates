"""Market history as rows to train on: at each moment, what was known, and
what each choice then made.

A moment is a time and a market. Its prompt holds only what was known then:
how the price moved, how much it usually moves, where it stands in its week's
range, how much trades, the funding rate, and what bitcoin did. Its outcomes
are what each choice made from the next candle on, held for the horizon,
after the cost of trading and the funding paid: "long", "short", and "flat",
which makes nothing.

    make(candles, funding, ...) -> [{"at", "market", "prompt", "outcomes", "percent"}]
    rows_for(goal, moments)     -> rows of one of the trainer's goals

  reward   the prompt and its outcomes: the model learns by trying
  prefer   the choice that made money, and the one that lost it
  imitate  the choice that made the most

An outcome is counted in the market's own usual move over the horizon (its
volatility), so a quiet market teaches as much as a wild one; "percent" is
the same outcome in percent of the money at work, what a test is scored by.

Nothing later than a moment is in its prompt, and nothing of its outcome
starts before the next candle opens: a model never sees what it is asked to
foresee. `split` parts what it trains on from the days it is tested on, a
horizon's gap between them, so no outcome of the one is known in the other.

Pure: no network, no clock. Prices come as lists of
[start in ms, open, high, low, close, volume], oldest first, one list a
market, every market at the same interval; funding as [time in ms, rate].
"""

from __future__ import annotations

import bisect
import hashlib
import math

HOUR = 3_600_000
DAY = 24 * HOUR
CHOICES = ("long", "short", "flat")
LEADER = "BTC"
# The answer asked for is the one trained, and nothing before it: a pair
# teaches which answer is better, never how to write one. Asked to "end with"
# it, a model trained on 25,000 pairs went on reasoning as its original did,
# and named no choice in 400 words (Train your AI session 32).
ASKED = "Answer in one line, with nothing before it and nothing after: ANSWER: and your choice."
# What a round trip costs, percent of the position: the fee for taking a
# price, 0.055 in and 0.055 out, and 0.03 for the price itself moving away.
COST_PERCENT = 0.14
# A pair is made of a moment whose best choice made at least this much, in
# the market's usual moves: under it neither side was right.
CLEAR = 0.5
# A moment where neither side made this much teaches "flat".
STILL = 0.0


class MomentError(Exception):
    pass


class Series:
    """One market's candles, and what was known of it at a time."""

    def __init__(self, name: str, candles: list, funding: list | None = None):
        self.name = name
        rows = sorted((list(c[:6]) for c in candles), key=lambda c: c[0])
        self.rows = [r for i, r in enumerate(rows) if i == 0 or r[0] != rows[i - 1][0]]
        if len(self.rows) < 3:
            raise MomentError(f"{name}: too few candles")
        steps = sorted(b[0] - a[0] for a, b in zip(self.rows, self.rows[1:]))
        self.step = steps[len(steps) // 2]
        self.starts = [r[0] for r in self.rows]
        self.funding = sorted((int(t), float(r)) for t, r in funding or [])
        self.funding_at = [t for t, _ in self.funding]

    def last_closed(self, at: int) -> int | None:
        """The newest candle that had closed by `at`, or None."""
        i = bisect.bisect_right(self.starts, at - self.step) - 1
        return i if i >= 0 else None

    def at_start(self, start: int) -> int | None:
        i = bisect.bisect_left(self.starts, start)
        return i if i < len(self.starts) and self.starts[i] == start else None

    def close_before(self, i: int, span: int) -> float | None:
        """The close `span` ms before candle i closed, from a candle of that
        very time: a gap in the history gives None, never a nearby price."""
        j = self.at_start(self.starts[i] - span)
        return self.rows[j][4] if j is not None else None

    def move(self, i: int, span: int) -> float | None:
        then = self.close_before(i, span)
        return (self.rows[i][4] / then - 1) * 100 if then else None

    def usual_move(self, i: int, span: int) -> float | None:
        """How much one candle's close usually moves, percent: the square
        root of the mean square over the span before candle i closed."""
        first = bisect.bisect_left(self.starts, self.starts[i] - span)
        got = [math.log(self.rows[k][4] / self.rows[k - 1][4]) ** 2 for k in range(max(first, 1), i + 1)
               if self.rows[k][0] - self.rows[k - 1][0] == self.step and self.rows[k][4] > 0 and self.rows[k - 1][4] > 0]
        return math.sqrt(sum(got) / len(got)) * 100 if len(got) >= 24 else None

    def funding_paid(self, after: int, until: int) -> float:
        """The funding a long paid over (after, until], percent."""
        a, b = bisect.bisect_right(self.funding_at, after), bisect.bisect_right(self.funding_at, until)
        return sum(r for _, r in self.funding[a:b]) * 100

    def funding_mean(self, at: int, span: int) -> float | None:
        """The mean hourly funding rate known by `at`, percent."""
        a, b = bisect.bisect_right(self.funding_at, at - span), bisect.bisect_right(self.funding_at, at)
        return sum(r for _, r in self.funding[a:b]) / (b - a) * 100 if b > a else None


def span_words(ms: int) -> str:
    if ms % DAY == 0:
        return f"{ms // DAY} day{'s' if ms != DAY else ''}"
    if ms % HOUR == 0:
        return f"{ms // HOUR} hour{'s' if ms != HOUR else ''}"
    return f"{ms // 60_000} minutes"


def _signed(x: float, digits: int = 2) -> str:
    text = f"{x:+.{digits}f}"
    return text if float(text) else f"{0:.{digits}f}"


def _moves(s: Series, i: int, spans) -> str:
    said = [(span, s.move(i, span)) for span in spans if span % s.step == 0]
    return ", ".join(f"{span_words(span)} {_signed(m)}%" for span, m in said if m is not None)


def moment(s: Series, leader: Series | None, at: int, horizon: int, cost: float = COST_PERCENT) -> dict | None:
    """One moment, or None where the history does not hold it whole."""
    i = s.last_closed(at)
    if i is None or s.starts[i] + s.step != at:
        return None  # its newest candle closed earlier: the market was not trading, or the history has a gap
    week = s.usual_move(i, 7 * DAY)
    entry_at, exit_at = s.at_start(at), s.at_start(at + horizon - s.step)
    if not week or entry_at is None or exit_at is None:
        return None
    entry, out = s.rows[entry_at][1], s.rows[exit_at][4]
    if entry <= 0 or out <= 0:
        return None
    moves = _moves(s, i, (HOUR, 4 * HOUR, DAY, 7 * DAY))
    if not moves:
        return None
    lines = [f"Market: {s.name}.", f"Its price moved: {moves}.", f"It usually moves {week:.2f}% in {span_words(s.step)}."]
    first = bisect.bisect_left(s.starts, s.starts[i] - 7 * DAY)
    high, low = max(r[2] for r in s.rows[first:i + 1]), min(r[3] for r in s.rows[first:i + 1])
    if high > low:
        lines.append(f"It stands {(s.rows[i][4] - low) / (high - low) * 100:.0f}% of the way from its week's low to its high.")
    recent = [r[5] for r in s.rows[max(0, i + 1 - max(1, 4 * HOUR // s.step)):i + 1]]
    whole = [r[5] for r in s.rows[first:i + 1]]
    if sum(whole) > 0:
        lines.append(f"In the last {span_words(max(s.step, 4 * HOUR))} it traded {(sum(recent) / len(recent)) / (sum(whole) / len(whole)):.1f} times its usual.")
    now, usual = s.funding_mean(at, 8 * HOUR), s.funding_mean(at, 7 * DAY)
    if now is not None and usual is not None:
        who = "longs pay shorts" if now > 0 else "shorts pay longs" if now < 0 else "nobody pays"
        lines.append(f"Funding: {_signed(now * 24, 3)}% a day, {who}; over the week {_signed(usual * 24, 3)}%.")
    if leader is not None and leader is not s:
        j = leader.last_closed(at)
        if j is not None and leader.starts[j] + leader.step == at:
            said = _moves(leader, j, (HOUR, 4 * HOUR, DAY))
            if said:
                lines.append(f"{leader.name} moved: {said}.")
    lines.append(f"Choose for the next {span_words(horizon)}: long, short or flat. A trade costs {cost:.2f}% in all, funding aside.")
    lines.append(ASKED)
    paid = s.funding_paid(at, at + horizon)
    went = (out / entry - 1) * 100
    percent = {"long": went - cost - paid, "short": -went - cost + paid, "flat": 0.0}
    unit = week * math.sqrt(horizon / s.step)
    return {"at": at, "market": s.name, "prompt": "\n".join(lines), "percent": {k: round(v, 4) for k, v in percent.items()},
            "outcomes": {k: round(max(-5.0, min(5.0, v / unit)), 4) for k, v in percent.items()}}


def make(series: dict[str, Series], start: int, end: int, *, every: int, horizon: int, cost: float = COST_PERCENT, leader: str = LEADER) -> list[dict]:
    """Every moment of every market from `start` until an outcome would end
    after `end`, `every` ms apart, in time order. Markets are asked at
    different minutes of the span only as their own candles allow."""
    if every <= 0 or horizon <= 0:
        raise MomentError("the time between moments and the horizon are longer than nothing")
    lead = series.get(leader)
    out = []
    for s in series.values():
        if every % s.step or horizon % s.step:
            raise MomentError(f"{s.name}'s candles are {span_words(s.step)} long: the time between moments and the horizon are whole numbers of them")
        at = -(-start // every) * every
        while at + horizon <= end:
            m = moment(s, lead, at, horizon, cost)
            if m is not None:
                out.append(m)
            at += every
    return sorted(out, key=lambda m: (m["at"], m["market"]))


def split(moments: list[dict], test_from: int, horizon: int) -> tuple[list[dict], list[dict]]:
    """What a model trains on, and what it is tested on: the moments from
    `test_from` on. A moment whose outcome was not known by then is in
    neither."""
    return [m for m in moments if m["at"] + horizon <= test_from], [m for m in moments if m["at"] >= test_from]


def answer(choice: str) -> str:
    return f"ANSWER: {choice}"


def rows_for(goal: str, moments: list[dict]) -> list[dict]:
    """The moments as rows of one of the trainer's goals."""
    if goal == "reward":
        return [{"prompt": m["prompt"], "outcomes": m["outcomes"]} for m in moments]
    out = []
    for m in moments:
        o = m["outcomes"]
        best = max(("long", "short"), key=lambda k: o[k])
        other = "short" if best == "long" else "long"
        if o[best] >= CLEAR:
            right, wrong = best, other
        elif o[best] <= STILL:
            # Neither side made anything: flat was right. The side it is set
            # against is picked by the moment itself, the same every time.
            right, wrong = "flat", ("long", "short")[hashlib.sha256(f"{m['market']}{m['at']}".encode()).digest()[0] % 2]
        else:
            continue
        if goal == "prefer":
            out.append({"prompt": m["prompt"], "chosen": answer(right), "rejected": answer(wrong)})
        elif goal == "imitate":
            out.append({"prompt": m["prompt"], "completion": answer(right)})
        else:
            raise MomentError(f'"{goal}" takes no rows of market moments: imitate, prefer or reward')
    return out


def choice_in(text: str) -> str | None:
    """The choice an answer names after its last "ANSWER:", or None."""
    _, found, after = str(text or "").upper().rpartition("ANSWER:")
    if not found:
        return None
    words = after.replace("*", " ").replace(".", " ").replace(",", " ").split()
    return words[0].lower() if words and words[0].lower() in CHOICES else None


# Student's t, two sides, 95%, by the degrees of freedom from 1 on.
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def t95(freedom: int) -> float:
    """How many standard errors hold 95% of the cases, few cases needing
    more: the table, then its own expansion past thirty."""
    if freedom <= len(T95):
        return T95[freedom - 1]
    z = 1.959964
    return z + (z**3 + z) / (4 * freedom) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * freedom**2)


def _blocks(moments: list[dict], made: list[float], horizon: int) -> list[float]:
    """The mean of each stretch of time, one number each. Every market falls
    on a bad day, and an outcome held for days runs into the next moments':
    neither may count many times over. Stretches of three horizons, a day at
    least, keep them apart (measured on rows with no edge at all by the
    second model's review of Train your AI session 32: single days called 13%
    of them a result, and 50% at a week's horizon, where 5% are expected;
    these, 4 to 7%)."""
    length = max(DAY, 3 * horizon)
    out: dict[int, list[float]] = {}
    for m, x in zip(moments, made):
        out.setdefault(m["at"] // length, []).append(x)
    return [sum(v) / len(v) for _, v in sorted(out.items())]


def _mean(blocks: list[float]) -> tuple[float, float | None]:
    """The blocks' mean, and how far from it the truth may be, 95% sure;
    None for one block alone."""
    mean = sum(blocks) / len(blocks)
    if len(blocks) < 2:
        return mean, None
    error = math.sqrt(sum((b - mean) ** 2 for b in blocks) / (len(blocks) - 1) / len(blocks))
    return mean, t95(len(blocks) - 1) * error


def score(moments: list[dict], choices: list[str | None], horizon: int) -> dict:
    """What the choices made: percent of the money at work a decision, after
    costs, with the range it may be in, 95% sure. An answer that names no
    choice made nothing, and is counted."""
    if len(moments) != len(choices):
        raise MomentError("one choice a moment")
    if not moments:
        raise MomentError("nothing to score")
    count = {k: 0 for k in (*CHOICES, "none")}
    made, won = [], 0
    for m, c in zip(moments, choices):
        made.append(m["percent"].get(c or "flat", 0.0))
        count[c or "none"] += 1
        won += c in ("long", "short") and made[-1] > 0
    blocks = _blocks(moments, made, horizon)
    mean, give = _mean(blocks)
    traded = count["long"] + count["short"]
    return {"moments": len(moments), "blocks": len(blocks), "percent": round(mean, 4), "low": round(mean - give, 4) if give is not None else None,
            "high": round(mean + give, 4) if give is not None else None, "won": round(won / traded, 4) if traded else None, "choices": count}


def compare(moments: list[dict], a: list[str | None], b: list[str | None], horizon: int) -> dict:
    """How much more `a` made than `b` a decision, on the same moments: what
    the market did to both falls away. The range is 95% sure."""
    if not len(moments) == len(a) == len(b):
        raise MomentError("one choice a moment from each")
    blocks = _blocks(moments, [m["percent"].get(x or "flat", 0.0) - m["percent"].get(y or "flat", 0.0) for m, x, y in zip(moments, a, b)], horizon)
    if len(blocks) < 2:
        raise MomentError("two stretches of time or more are compared")
    mean, give = _mean(blocks)
    return {"blocks": len(blocks), "percent": round(mean, 4), "low": round(mean - give, 4), "high": round(mean + give, 4)}
