"""Write data/lvr_stats/forecast.json: one-year-ahead resale forecast per district.

Forecast = the city's last year of growth
  + a market-wide adjustment from seven economic series (macro.py), the same for every district
  + a ridge adjustment from district price history and population.
On validation (2017-2023) the economic series cut the error from 4.56 to 4.17 points; on the
2024-2025 test period, which had already been looked at, they made no difference (9.38).
The 10-90 range comes from the errors of the same method on every past origin.

Usage: python src/make_forecast.py [prepared.pkl]
"""
import datetime
import json
import sys
import warnings

import numpy as np
import pandas as pd

import forecast as F
import macro
import price_index as P

OUT = P.ROOT / "data" / "lvr_stats" / "forecast.json"
H = 4
FEATURES = [("price", ["過去 1 年價格漲幅", "過去 3 年價格漲幅", "目前價位高低", "成交量變化", "成交坪數變化"]),
            ("people", ["戶數成長", "25–44 歲人口成長", "淨遷入率"])]


def fit(panel, t):
    """Ridge of the district's growth relative to its city, on outcomes known at quarter t."""
    x, y = [], []
    for s in range(7, t - H + 1):
        o = panel.outcome(s, H)
        ok = np.isfinite(o)
        x.append(design(panel, s)[0][ok])
        y.append((o - panel.by_city(o))[ok])
    x, y = np.vstack(x), np.concatenate(y)
    mean, sd = np.nanmean(x, 0), np.nanstd(x, 0)
    sd[~(sd > 0)] = 1
    z = lambda a: np.clip(np.nan_to_num((a - mean) / sd), -3, 3)
    beta = np.linalg.solve(z(x).T @ z(x) + F.RIDGE * np.eye(x.shape[1]), z(x).T @ y)
    return lambda a: z(a) * beta


def design(panel, t, cache={}):
    if t not in cache:
        f = panel.features(t)
        cache[t] = np.hstack([f[g] for g, _ in FEATURES]), panel.city_momentum(t)
    return cache[t]


def market(panel, table, t, cache={}):
    """Ridge of what city momentum missed on the economic series, over all past origins.
    Returns the intercept, the contribution of each series and their current values (log growth)."""
    def series(s):
        return macro.at_quarter(table, P.FIRST_YEAR + s // 4, s % 4)

    X, y = [], []
    for s in range(7, t - H + 1):
        if s not in cache:
            miss = panel.by_city(panel.outcome(s, H)) - panel.city_momentum(s)
            cache[s] = [v for v in (miss[panel.city == c][0] for c in np.unique(panel.city)) if np.isfinite(v)]
        X.extend([series(s)] * len(cache[s]))
        y.extend(cache[s])
    X, y = np.array(X), np.array(y)
    mean, sd = X.mean(0), X.std(0)
    sd[~(sd > 0)] = 1
    z = lambda a: np.clip((a - mean) / sd, -3, 3)
    A = np.c_[np.ones(len(y)), z(X)]
    penalty = np.diag([0] + [len(y) / 4] * X.shape[1])
    coef = np.linalg.solve(A.T @ A + penalty, A.T @ y)
    return float(coef[0]), coef[1:] * z(series(t)), series(t)


def main():
    warnings.simplefilter("ignore")
    panel = F.Panel(pd.read_pickle(sys.argv[1]) if len(sys.argv) > 1 else P.prepare())
    T = panel.full["upto"]
    table = macro.load()

    errors = []
    for t in range(F.VALIDATION.start, T - H + 1):
        x, momentum = design(panel, t)
        base, effects, _ = market(panel, table, t)
        miss = np.expm1(panel.outcome(t, H)) - np.expm1(momentum + base + effects.sum() + fit(panel, t)(x).sum(1))
        errors.extend(miss[np.isfinite(miss)])
    low, high = np.percentile(errors, [10, 90])

    x, momentum = design(panel, T)
    parts = fit(panel, T)(x)
    base, effects, economy = market(panel, table, T)

    # levels shown on the map: the latest four quarters of raw medians, as for actual months
    lvr = json.loads((P.ROOT / "data" / "lvr_stats" / "lvr.json").read_text(encoding="utf-8"))
    months = lvr["months"]
    last = f"{P.FIRST_YEAR + T // 4}-{T % 4 * 3 + 3:02d}"
    end = months.index(last)

    def year_of(rows, stop):
        rows = [r for r in rows if stop - 12 < r[0] <= stop and r[2] and r[3] and r[4]]
        n = sum(r[1] for r in rows)
        return (n, *(sum(r[i] * r[1] for r in rows) / n for i in (2, 3, 4))) if n else (0, None, None, None)

    size_growth = {}
    for key, rows in lvr["monthlyCity"]["resale"]["全部"].items():
        # average yearly change over five years: one year of size changes is mostly noise
        size_growth[key[:-1]] = (year_of(rows, end)[3] / year_of(rows, end - 60)[3]) ** (1 / 5) - 1

    index = json.loads(P.OUT.read_text(encoding="utf-8"))
    raw = panel.features(T)
    values = np.hstack([raw[g] for g, _ in FEATURES])
    names = [n for _, group in FEATURES for n in group]
    out = {}
    for i, (city, district) in enumerate(panel.keys):
        key = f"{city}|{district}"
        n, unit, total, area = year_of(lvr["monthly"]["resale"]["全部"].get(key, []), end)
        g = momentum[i] + base + effects.sum() + parts[i].sum()
        if n < 60 or not np.isfinite(g) or index["district"][key]["index"][-1] is None:
            continue
        growth = float(np.expm1(g))
        out[key] = {
            "n": n, "unit": round(unit, 2), "total": round(total), "area": round(area, 1),
            "g": round(growth, 4), "areaG": round(size_growth[city], 4), "city": round(float(np.expm1(momentum[i])), 4),
            # contribution of each variable (percentage points) and its gap to the city average
            "parts": [round(float(v) * 100, 2) for v in parts[i]],
            "values": [None if not np.isfinite(v) else round(float(v) * 100, 1) for v in values[i]],
            "index": index["district"][key]["index"],
        }
    OUT.write_text(json.dumps({
        "updated": datetime.date.today().isoformat(), "base": last, "low": round(float(low), 4),
        "high": round(float(high), 4), "names": names,
        "market": {"names": macro.NAMES, "base": round(base * 100, 2),
                   "parts": [round(float(v) * 100, 2) for v in effects],
                   # fractions become percentages; the signal score and policy rate are shown as they are
                   "values": [f"{economy[0]:+.0%}", f"{economy[1]:+.0%}", f"{economy[2]:+.1%}", f"{economy[3]:+.1%}",
                              f"{economy[4]:.0f} 分", f"{economy[5]:.2f}%", f"{economy[6]:+.2f}"]}, "quarters": index["quarters"], "district": out,
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    g = np.array([v["g"] for v in out.values()]) * 100
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB): {len(out)} districts, base {last}, "
          f"growth {g.min():+.1f}% to {g.max():+.1f}% (median {np.median(g):+.1f}%), range {low:+.1%} / {high:+.1%}")


if __name__ == "__main__":
    main()
