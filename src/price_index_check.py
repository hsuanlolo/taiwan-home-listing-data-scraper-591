"""Is the quality-adjusted index better than raw medians? Three checks.

1. Fit: how much price dispersion do the home attributes explain on sales not used for fitting?
2. Split half: cut the sales randomly in two, build each index separately, compare.
3. Forecast baselines: rolling-origin test of simple 1 and 3 year forecasts, with features from
   raw medians, the adjusted medians or the filtered index, all scored against the same outcome.

Optional argument: a pickle of price_index.prepare() to skip re-reading the zip files.
"""
import collections
import sys

import numpy as np
import pandas as pd

import price_index as P

RNG = np.random.default_rng(0)


def fit_check(df):
    names = [c for c in df.columns if c.startswith("x_")]
    plain, full = [], []
    for _, c in df.groupby("city"):
        cell = pd.factorize(c["district"] + "|" + c["q"].astype(str))[0]
        test = RNG.random(len(c)) < 0.2
        X, y = c[names].to_numpy(), c["y"].to_numpy()
        beta, _ = P.hedonic(X[~test], y[~test], np.unique(cell[~test], return_inverse=True)[1])
        train = pd.DataFrame(X[~test]).assign(y=y[~test], g=cell[~test]).groupby("g").mean()
        seen = np.isin(cell[test], train.index)
        base = train.loc[cell[test][seen]]
        plain.extend(y[test][seen] - base["y"].to_numpy())
        full.extend(y[test][seen] - base["y"].to_numpy() - (X[test][seen] - base.drop(columns="y").to_numpy()) @ beta)
    mad = lambda e: np.median(np.abs(e))
    print("\n1. Unit price of an unseen sale, given its district and quarter (median absolute error)")
    print(f"   district-quarter level only: {np.expm1(mad(plain)):.1%}   with home attributes: {np.expm1(mad(full)):.1%}")


def pooled(values, n, t, h=4):
    """Sales-weighted level over the h quarters ending at t."""
    w = n[:, t - h + 1:t + 1]
    v = values[:, t - h + 1:t + 1]
    w = np.where(np.isfinite(v), w, 0)
    total = w.sum(1)
    return np.where(total > 0, (np.where(w > 0, v, 0) * w).sum(1) / np.maximum(total, 1), np.nan), n[:, t - h + 1:t + 1].sum(1)


def split_half(df):
    half = RNG.random(len(df)) < 0.5
    # both halves must contain the same districts
    key = df["city"] + "|" + df["district"]
    both = set(key[half]) & set(key[~half])
    keep = key.isin(both).to_numpy()
    a, b = P.build(df[keep & half]), P.build(df[keep & ~half])
    assert a["keys"] == b["keys"]
    T = P.last_full_quarter(df)
    noise, error = collections.defaultdict(list), collections.defaultdict(list)
    for t in range(7, T + 1):
        change = {}
        for side, res in (("a", a), ("b", b)):
            for name in ("raw", "adjusted", "smoothed"):
                new, m = pooled(res[name], res["n"], t)
                old, k = pooled(res[name], res["n"], t - 4)
                new[m < 30], old[k < 30] = np.nan, np.nan
                change[side, name] = new - old
            city = np.array([res["city"][c][t - 3:t + 1].mean() - res["city"][c][t - 7:t - 3].mean() for c, _ in res["keys"]])
            change[side, "city only"] = np.where(np.isfinite(change[side, "adjusted"]), city, np.nan)
        ok = np.all([np.isfinite(v) for v in change.values()], axis=0)
        for name in ("raw", "adjusted", "smoothed"):
            noise[name].extend(np.abs(change["a", name] - change["b", name])[ok])
        for name in ("raw", "adjusted", "smoothed", "city only"):
            error[name].extend((change["a", name] - change["b", "adjusted"])[ok])
    print(f"\n2. District year-on-year change, two random halves ({len(noise['raw'])} district-years)")
    for name, v in noise.items():
        print(f"   {name:9s} halves disagree by {np.median(v) * 100:4.1f} pp (median)")
    print("   error predicting the other half's adjusted change (root mean square, pp)")
    for name, v in error.items():
        print(f"   {name:9s} {np.sqrt(np.mean(np.square(v))) * 100:5.1f}")


def backtest(df):
    T = P.last_full_quarter(df)
    full = P.build(df, T)
    city = np.array([c for c, _ in full["keys"]])
    n = full["n"]

    def outcome(t):  # one-year average level of adjusted medians: what really happened
        v, m = pooled(full["adjusted"], n, t)
        return np.where(m >= 60, v, np.nan)

    built = {}

    def as_of(t):  # the index as it could have been computed at quarter t
        if t not in built:
            built[t] = P.build(df, t)
        return built[t]

    def level(source, t, at):
        """One-year level ending at quarter `at`, computed with the information of quarter t."""
        res = as_of(t)
        v, m = pooled(res[source], res["n"], at)
        return np.where(m >= 60, v, np.nan)

    def features(source, t):
        now = level(source, t, t)
        last = now - level(source, t, t - 4)
        by_city = lambda v: np.array([np.nanmean(v[city == c]) if np.isfinite(v[city == c]).any() else np.nan for c in city])
        return np.c_[last, by_city(last), now - by_city(now)]

    origins = list(range(7, T + 1))
    cache = {}
    X = lambda s, t: cache.setdefault((s, t), features(s, t))
    print("\n3. Forecast baselines (mean absolute error, pp; same outcome for every row)")
    for H in (4, 12):
        score = collections.defaultdict(list)
        rank = collections.defaultdict(list)
        used = []
        for t in origins:
            train = [s for s in origins if s + H <= t]
            if t + H > T or len(train) < 4:
                continue
            used.append(t)
            y = outcome(t + H) - outcome(t)
            ytr = np.concatenate([outcome(s + H) - outcome(s) for s in train])
            past = ytr[np.isfinite(ytr)].mean()
            ok = np.isfinite(y)
            for source in ("raw", "adjusted", "filtered"):
                ok &= np.isfinite(X(source, t)).all(1)
            preds = {("-", "no change"): np.zeros(len(y)), ("-", "past average"): np.full(len(y), past)}
            for source in ("raw", "adjusted", "filtered"):
                now = X(source, t)
                Xtr = np.vstack([X(source, s) for s in train])
                k = np.isfinite(ytr) & np.isfinite(Xtr).all(1)
                beta = np.linalg.lstsq(np.c_[np.ones(k.sum()), Xtr[k]], ytr[k], rcond=None)[0]
                preds[source, "own last year"] = now[:, 0] * H / 4
                preds[source, "city last year"] = now[:, 1] * H / 4
                preds[source, "regression"] = np.c_[np.ones(len(y)), np.nan_to_num(now)] @ beta
                # city momentum times a discount learned only from outcomes already known
                x, z = Xtr[k, 1], ytr[k]
                preds[source, "city, discounted"] = now[:, 1] * (x @ z) / (x @ x)
            for key, p in preds.items():
                score[key].extend(np.abs(np.expm1(p[ok]) - np.expm1(y[ok])))
                if np.std(p[ok]) > 1e-9:
                    order = lambda v: np.argsort(np.argsort(v))
                    rank[key].append(np.corrcoef(order(p[ok]), order(y[ok]))[0, 1])
        print(f"\n   {H // 4} year ahead, {len(used)} origins {P.quarter_name(used[0])} to {P.quarter_name(used[-1])}, "
              f"{len(score['-', 'no change'])} district forecasts")
        for (source, name), v in score.items():
            r = f"{np.mean(rank[source, name]):.2f}" if rank[source, name] else "  - "
            print(f"   {source:9s} {name:17s} {np.mean(v) * 100:5.1f}   rank corr {r}")


def main():
    df = pd.read_pickle(sys.argv[1]) if len(sys.argv) > 1 else P.prepare()
    fit_check(df)
    split_half(df)
    backtest(df)


if __name__ == "__main__":
    main()
