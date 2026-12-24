"""Quality-adjusted resale price index per district and quarter, from 實價登錄.

A raw median moves when the mix of homes sold moves (more new homes, smaller homes, one big
project registering). This removes that:

1. Per city, regress log(unit price) on home attributes within each district-quarter, so the
   coefficients come from homes sold in the same place at the same time.
2. Restate every sale as the district's currently typical home, and take the median per quarter.
3. Where a district has few sales in a quarter, lean on its own recent history and the city's
   movement (Kalman filter on the district's gap to the city).

Writes data/lvr_stats/index.json. `filtered` values use only data up to that quarter (for
forecasting and backtests); the published index is smoothed with all data (for charts).
"""
import datetime
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import lvr_aggregate as L

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "lvr_stats" / "index.json"
FIRST_YEAR = 2014
AGE_KNOTS = (5, 10, 20, 30, 40)
MIN_SALES = 30  # in the past two years, or the district gets no value for that quarter
DIGITS = {c: i for i, c in enumerate("一二三四五六七八九", 1)}


def chinese_number(s):
    """'五層' -> 5, '二十一層' -> 21, anything else -> None."""
    s = s.replace("層", "").strip()
    if not s or not re.fullmatch(r"[一二三四五六七八九十]+", s):
        return None
    if "十" not in s:
        return DIGITS.get(s)
    tens, _, ones = s.partition("十")
    return DIGITS.get(tens, 1) * 10 + DIGITS.get(ones, 0)


def quarter_name(q):
    return f"{FIRST_YEAR + q // 4}Q{q % 4 + 1}"


def prepare():
    """One row per sale: city, district, quarter index, log unit price, area and attributes (x_*)."""
    raw = L.load()["resale"]
    kept = L.clean("resale", raw)
    r = raw.loc[kept.index]
    del raw
    num = lambda c: L.num(r, c)

    out = pd.DataFrame({"city": kept["city"], "district": kept["district"],
                        "q": (kept["date"].dt.year - FIRST_YEAR) * 4 + (kept["date"].dt.month - 1) // 3,
                        "y": np.log(kept["unit"].astype(float)), "area": kept["area"].astype(float)})
    x = {}
    area = kept["area"].astype(float).clip(8, 150)
    x["size"] = np.log(area / 30)
    x["size2"] = x["size"] ** 2

    age = ((kept["date"] - L.parse_dates(r["建築完成年月"])).dt.days / 365.25).clip(0, 60)
    x["age_unknown"] = age.isna().astype(float)
    age = age.fillna(0)
    x["age"] = age / 10
    for k in AGE_KNOTS:
        x[f"age_over_{k}"] = (age - k).clip(lower=0) / 10

    form = r["建物型態"].fillna("")
    house = form.str.startswith("透天")
    for name, prefix in (("low_rise", "華廈"), ("walk_up", "公寓"), ("studio", "套房"), ("house", "透天")):
        x[name] = form.str.startswith(prefix).astype(float)
    land = (num("土地移轉總面積平方公尺") / L.PING / area).clip(0.1, 10)
    x["house_land"] = np.where(house, np.log(land.fillna(1)), 0.0)

    levels = r["移轉層次"].fillna("").str.split("，")
    lookup = {s: chinese_number(s) for s in set(levels.str[0]) | set(r["總樓層數"].fillna(""))}
    floor = levels.str[0].map(lookup).astype(float)
    total = r["總樓層數"].fillna("").map(lookup).astype(float)
    flat = ~house & floor.notna() & total.notna() & (floor <= total)
    x["ground"] = (~house & levels.map(lambda v: "一層" in v)).astype(float)
    x["fourth"] = (flat & (floor == 4)).astype(float)
    x["top"] = (flat & (floor == total) & (total > 1)).astype(float)
    x["height"] = np.where(flat, floor / total.clip(lower=1), 0.0)
    x["floors"] = np.log(total.fillna(5).clip(1, 50))

    rooms = num("建物現況格局-房").fillna(3)
    for name, mask in (("rooms0", rooms == 0), ("rooms1", rooms == 1), ("rooms2", rooms == 2),
                       ("rooms4", rooms == 4), ("rooms5", rooms >= 5)):
        x[name] = mask.astype(float)
    x["managed"] = (r["有無管理組織"] == "有").astype(float)

    # the parking column was renamed; older sales files have brackets in its name
    parking_m2 = num("車位移轉總面積平方公尺").fillna(num("車位移轉總面積(平方公尺)")).fillna(0)
    has_parking = r["車位類別"].notna() | (parking_m2 > 0)
    x["parking"] = has_parking.astype(float)
    x["parking_in_price"] = (has_parking & ~(num("車位總價元") > 0)).astype(float)

    inside = sum(num(c).fillna(0) for c in ("主建物面積", "附屬建物面積", "陽台面積"))
    shared = 1 - inside / (num("建物移轉總面積平方公尺") - parking_m2)
    usable = ~house & (num("主建物面積") > 0) & shared.between(0.05, 0.6)
    x["shared_area"] = np.where(usable, shared - 0.32, 0.0)
    x["shared_unknown"] = (~house & ~usable).astype(float)

    for name, value in x.items():
        out[f"x_{name}"] = np.asarray(value, dtype=float)
    return out.reset_index(drop=True)


def within(values, groups, size):
    """Subtract the group mean from every column."""
    count = np.bincount(groups, minlength=size)
    means = np.stack([np.bincount(groups, weights=col, minlength=size) for col in values.T], axis=1)
    return values - (means / np.maximum(count, 1)[:, None])[groups]


def hedonic(X, y, groups):
    """Attribute coefficients from within-group variation, refitted once without outliers."""
    size = groups.max() + 1
    Xd, yd = within(X, groups, size), within(y[:, None], groups, size)[:, 0]
    beta = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    res = yd - Xd @ beta
    scale = 1.4826 * np.median(np.abs(res - np.median(res)))
    ok = np.abs(res) <= 3 * scale
    Xd, yd = within(X[ok], groups[ok], size), within(y[ok, None], groups[ok], size)[:, 0]
    beta = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    return beta, scale


def city_path(est, n):
    """Weighted two-way fit est[d, t] = district[d] + city[t]; missing cells have n = 0."""
    z = np.where(n > 0, est, 0.0)
    district = np.zeros(len(z))
    for _ in range(50):
        city = (n * (z - district[:, None])).sum(0) / np.maximum(n.sum(0), 1)
        district = (n * (z - city)).sum(1) / np.maximum(n.sum(1), 1)
        shift = (district * n.sum(1)).sum() / n.sum()
        district, city = district - shift, city + shift
    return city


def kalman(gap, var, tau2):
    """Random-walk filter and smoother for one district; var is inf where there is no sale."""
    T = len(gap)
    m, P, pm, pP = (np.full(T, np.nan) for _ in range(4))
    loglik, mean, cov = 0.0, None, None
    for t in range(T):
        seen = np.isfinite(var[t])
        if mean is None:
            if seen:
                mean, cov = gap[t], var[t]
                m[t], P[t], pm[t], pP[t] = mean, cov, mean, cov
            continue
        cov = cov + tau2
        pm[t], pP[t] = mean, cov
        if seen:
            s = cov + var[t]
            loglik += -0.5 * (np.log(s) + (gap[t] - mean) ** 2 / s)
            k = cov / s
            mean, cov = mean + k * (gap[t] - mean), cov * (1 - k)
        m[t], P[t] = mean, cov
    smooth = m.copy()
    for t in range(T - 2, -1, -1):
        if np.isfinite(m[t]) and np.isfinite(pP[t + 1]):
            smooth[t] = m[t] + P[t] / pP[t + 1] * (smooth[t + 1] - pm[t + 1])
    return m, smooth, loglik


def build(df, upto=None):
    """Index from the sales up to quarter `upto` (inclusive). Returns arrays [district, quarter]."""
    upto = int(df["q"].max()) if upto is None else upto
    keys = sorted(set(zip(df["city"], df["district"])))  # same rows whatever `upto` is
    df = df[df["q"] <= upto]
    T = upto + 1
    D = len(keys)
    code = {k: i for i, k in enumerate(keys)}
    d = np.fromiter((code[k] for k in zip(df["city"], df["district"])), int, len(df))
    q = df["q"].to_numpy()
    y = df["y"].to_numpy()
    names = [c for c in df.columns if c.startswith("x_")]
    X = df[names].to_numpy()
    city_of = np.array([k[0] for k in keys])

    out = {k: np.full((D, T), np.nan) for k in ("raw", "adjusted", "filtered", "smoothed")}
    n = np.zeros((D, T))
    paths, info = {}, {}
    adjusted = np.empty(len(df))
    for city in sorted(set(city_of)):
        rows = city_of[d] == city
        groups = d[rows] * T + q[rows]
        _, groups = np.unique(groups, return_inverse=True)
        beta, sigma = hedonic(X[rows], y[rows], groups)
        idx = np.where(rows)[0]
        for i in np.where(city_of == city)[0]:
            mine = idx[d[idx] == i]
            if not len(mine):
                continue
            recent = mine[q[mine] > upto - 8]
            ref = X[recent if len(recent) >= 30 else mine].mean(0)
            adjusted[mine] = y[mine] - (X[mine] - ref) @ beta
        info[city] = {"beta": dict(zip((s[2:] for s in names), beta)), "sigma": sigma}

    cells = pd.DataFrame({"d": d, "q": q, "a": adjusted, "y": y}).groupby(["d", "q"]).agg(
        n=("a", "size"), a=("a", "median"), y=("y", "median"))
    ci, cq = cells.index.get_level_values(0), cells.index.get_level_values(1)
    n[ci, cq] = cells["n"]
    out["adjusted"][ci, cq] = cells["a"]
    out["raw"][ci, cq] = cells["y"]

    for city, meta in info.items():
        members = np.where(city_of == city)[0]
        path = city_path(out["adjusted"][members], n[members])
        paths[city] = path
        gap = out["adjusted"][members] - path
        # 1.57 = how much noisier a median is than a mean
        var = np.where(n[members] > 0, 1.57 * meta["sigma"] ** 2 / np.maximum(n[members], 1), np.inf)
        grid = np.geomspace(1e-5, 3e-2, 25)
        tau2 = max(grid, key=lambda g: sum(kalman(gap[j], var[j], g)[2] for j in range(len(members))))
        meta["tau"] = float(np.sqrt(tau2))
        for j, i in enumerate(members):
            filtered, smoothed, _ = kalman(gap[j], var[j], tau2)
            out["filtered"][i] = filtered + path
            out["smoothed"][i] = smoothed + path
    out.update(keys=keys, n=n, city=paths, info=info, upto=upto)
    return out


def last_full_quarter(df):
    """Sales are registered weeks after they happen, so a quarter counts 30 days after it ends."""
    today = datetime.date.today() - datetime.timedelta(days=30)
    current = (today.year - FIRST_YEAR) * 4 + (today.month - 1) // 3
    return min(int(df["q"].max()), current - 1)


def main():
    df = prepare()
    res = build(df, last_full_quarter(df))
    quarters = [quarter_name(q) for q in range(res["upto"] + 1)]
    level = lambda v: [None if not np.isfinite(a) else round(float(np.exp(a)), 2) for a in v]
    # without enough sales the filter would just repeat the city's movement as if it were the district's
    past = np.cumsum(res["n"], axis=1)
    recent = past - np.pad(past, ((0, 0), (8, 0)))[:, :past.shape[1]]
    shown = np.where(recent >= MIN_SALES, res["smoothed"], np.nan)
    out = {"updated": datetime.date.today().isoformat(), "quarters": quarters,
           "unit": "萬元/坪, the district's typical home as sold in the latest two years",
           "city": {c: level(p) for c, p in res["city"].items()},
           "district": {f"{c}|{t}": {"index": level(shown[i]), "n": [int(v) for v in res["n"][i]]}
                        for i, (c, t) in enumerate(res["keys"])},
           "model": {c: {"sigma": round(float(m["sigma"]), 4), "tau": round(m["tau"], 4),
                         "coefficients": {k: round(float(v), 4) for k, v in m["beta"].items()}}
                     for c, m in res["info"].items()}}
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB), {quarters[0]} to {quarters[-1]}; "
          f"{np.isfinite(shown[:, -1]).sum()} of {len(res['keys'])} districts have a current value")


if __name__ == "__main__":
    main()
