"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot JSON from /input/<id>.in and writes a ranked list of at
most 10 eligible game ids (visits < 25,000) to /output/<id>.out.

Method: a logistic-regression forecaster fitted on the 12 public practice
snapshots. Features per game: recent daily-visit level and log-linear growth
slope (14-day and 7-day), acceleration, favorites ratio, session length,
days since release, the gap between the daily visits needed to reach 100k
and the current level, launch velocity for new games, and two week-level
signals (platform drift and established-game drift). Games with fewer than
4 nonzero days get their slopes zeroed: a 2-3 point slope is noise.
A week whose platform and established games both drift down is treated as
a no-breakout week and answered with an empty list, as is a week where no
candidate even reaches a 0.25 breakout chance and fewer than 2.6 breakouts
are expected in total. The list holds the games
whose modelled breakout chance clears 0.15 (at least 3, at most 10): the
score divides by a sum that grows with the list length, so a low-chance pick
past the breakouts costs more than it can earn. Deterministic: no randomness.
Pure standard library, runs in milliseconds.
"""

import json
import math
import os
import sys

# Logistic-regression weights fitted on the 12 practice snapshots
# (leave-one-case-out total 6.81/12, 9 of 12 cases at or above the 0.4 bar).
# Feature order:
#   loglast7 slope14 slope7 accel fav sess logdays gap plat l3l7 spike
#   new newfav newsess logvisits launch loglast1 newlaunch
W = [0.091945, 0.945391, 0.402014, -0.750401, 0.479433, 0.187544,
     -0.253314, -0.062229, 0.411434, 0.484389, -0.849621, 0.290426,
     -0.113353, 0.227476, 0.132214, 0.36217, 0.778689, 0.102046]
B = -5.178404
MU = [4.624823, 0.015494, 0.015911, 0.009695, 0.052467, 1.389871,
      3.572775, 3.420962, 1.236141, 1.182269, 2.723915, 0.056344,
      0.030115, 0.081458, 8.060291, 4.527256, 4.727516, 0.966715]
SD = [1.50224, 0.081916, 0.125847, 0.121329, 0.029847, 0.774814,
      1.581743, 1.540534, 0.212167, 0.489785, 2.018574, 0.230585,
      0.145845, 0.388841, 1.31499, 1.598756, 1.571009, 2.213166]

ELIGIBLE_MAX = 25000
TARGET = 100000


def _logslope(days):
    """Slope of log(daily visits) over the given (index, value) pairs."""
    xs = []
    ys = []
    for i, v in days:
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _week_features(games):
    """Platform drift and established-game drift, first half vs last half."""
    def drift(gs):
        if not gs:
            return 1.0
        first = 0.0
        last = 0.0
        for g in gs:
            d = g["daily_visits"]
            h = len(d) // 2
            first += sum(d[:h])
            last += sum(d[h:])
        return last / first if first > 0 else 1.0

    plat = drift(games)
    big = [g for g in games if g["visits"] >= ELIGIBLE_MAX]
    return plat, drift(big)


def _features(g, plat):
    d = list(g["daily_visits"])
    n = len(d)
    last1 = d[-1]
    last3 = sum(d[-3:]) / min(3, n)
    last7 = sum(d[-7:]) / min(7, n)
    mean_all = sum(d) / n if n else 0.0
    nz = sum(1 for v in d if v > 0)
    slope14 = _logslope(list(enumerate(d)))
    slope7 = _logslope(list(enumerate(d[-7:], start=max(0, n - 7))))
    slope_first = _logslope(list(enumerate(d[:7])))
    accel = slope7 - slope_first
    if nz < 4:
        # A slope from 1-3 nonzero days is noise, not signal.
        slope14 = 0.0
        slope7 = 0.0
        accel = 0.0
    visits = g["visits"]
    fav = g["favorites"] / visits if visits > 0 else 0.0
    need = (TARGET - visits) / 30.0
    launch = math.log(visits / max(1, g["days_since_release"]) + 1)
    is_new = 1.0 if g["days_since_release"] <= 2 else 0.0
    return [
        math.log(last7 + 1),
        max(-0.3, min(0.45, slope14)),
        max(-0.3, min(0.45, slope7)),
        max(-0.4, min(0.4, accel)),
        fav,
        g["avg_session_min"] / 10.0,
        math.log(g["days_since_release"]),
        math.log(need) - math.log(last7 + 1),
        plat,
        last3 / max(1.0, last7),
        min(max(d) / max(1.0, mean_all), 8.0),
        is_new,
        is_new * fav * 10.0,
        is_new * g["avg_session_min"] / 10.0,
        math.log(visits + 1),
        launch,
        math.log(last1 + 1),
        (1.0 if g["days_since_release"] <= 7 else 0.0) * launch,
    ]


def _prob(feats):
    z = 0.0
    for w, mu, sd, x in zip(W, MU, SD, feats):
        z += w * (x - mu) / sd
    z += B
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    e = math.exp(z)
    return e / (1.0 + e)


def rank(snap):
    games = snap["games"]
    plat, bigr = _week_features(games)
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        scored.append((_prob(_features(g, plat)), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if plat < 1.08 and bigr < 1.0:
        # A week where the platform and the established games both drift
        # down: nothing in the practice set broke out in such a week.
        return []
    expected = sum(p for p, _ in scored)
    if scored and scored[0][0] < 0.25 and expected < 2.6:
        # Backup nothing-week signal: no candidate even reaches a 0.25
        # breakout chance and fewer than 2.6 breakouts are expected in
        # total. Every practice week with breakouts had a top chance of
        # at least 0.36 and an expected count of at least 3.1, so this
        # fires only where the whole candidate field looks dead. It guards
        # the thin margin of the drift rule above: a nothing-week whose
        # platform drift lands just above 1.08 would otherwise be answered
        # with a list and score 0.
        return []
    # List only the games whose modelled breakout chance clears 0.15.
    # The score divides by a sum that grows with the list length, so a
    # low-chance pick listed past the breakouts costs more than it can
    # earn; sizing the list at 1.5x the expected count listed too many.
    # Never list fewer than 3: in a week the model rates weakly, the
    # third pick is still a live chance at a breakout.
    picks = [gid for p, gid in scored if p >= 0.15][:10]
    if len(picks) < 3:
        picks = [gid for _, gid in scored[:3]]
    return picks


def _discover():
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        names = []
    ins = [n for n in names if n.endswith(".in")]
    if ins:
        cid = ins[0][:-3]
        return os.path.join("/input", ins[0]), os.path.join("/output", cid + ".out")
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) >= 2:
        return sys.argv[1], "out.out"
    raise SystemExit("no input snapshot found")


def main():
    in_path, out_path = _discover()
    with open(in_path, encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    picks = rank(snap)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
