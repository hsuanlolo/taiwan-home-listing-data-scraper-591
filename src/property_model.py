"""Experiment: learn growth sale by sale, then average to districts.

Label of one sale in the year after quarter s: its log unit price minus what the same home would
have fetched in its district in the year ending at s (hedonic attributes + district level).
A boosted-tree model predicts that from the home's attributes, district variables, city momentum
and (optionally) economy-wide series, all as known at s. A district forecast at t is the average
prediction over the homes sold there in the year ending at t.

Compared with the current method on the validation origins of forecast.py.

Usage: python src/property_model.py [prepared.pkl] [--test]
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import forecast as F
import macro
import make_forecast as M
import price_index as P

H = 4
PER_QUARTER = 25000


class Homes:
    def __init__(self, panel):
        self.panel = panel
        df = panel.df
        row = {k: i for i, k in enumerate(panel.keys)}
        self.d = np.array([row.get((c, d), -1) for c, d in zip(df["city"], df["district"])])
        keep = self.d >= 0
        self.d = self.d[keep]
        self.q = df["q"].to_numpy()[keep]
        self.y = df["y"].to_numpy()[keep]
        self.cols = [c for c in df.columns if c.startswith("x_")]
        self.x = df[self.cols].to_numpy(np.float32)[keep]
        self.cities = sorted(set(panel.city))
        self.city = np.array([self.cities.index(c) for c in panel.city])[self.d]
        self.table = macro.load()
        self.cache = {}

    def year_to(self, t):
        return np.flatnonzero((self.q > t - 4) & (self.q <= t))

    def at(self, s):
        """Hedonic coefficients, district levels and district variables as known at quarter s."""
        if s in self.cache:
            return self.cache[s]
        beta = np.zeros((len(self.cities), len(self.cols)))
        for c in range(len(self.cities)):
            rows = np.flatnonzero((self.city == c) & (self.q <= s))
            groups = np.unique(self.d[rows] * 1000 + self.q[rows], return_inverse=True)[1]
            beta[c] = P.hedonic(self.x[rows].astype(float), self.y[rows], groups)[0]
        now = self.year_to(s)
        resid = self.y[now] - np.einsum("ij,ij->i", self.x[now], beta[self.city[now]])
        n = np.bincount(self.d[now], minlength=len(self.panel.keys))
        total = np.bincount(self.d[now], np.clip(resid, resid.mean() - 3, resid.mean() + 3), len(n))
        base = np.where(n >= 60, total / np.maximum(n, 1), np.nan)
        district = np.hstack([M.design(self.panel, s)[0], M.design(self.panel, s)[1][:, None]])
        month = f"{P.FIRST_YEAR + s // 4}{s % 4 * 3 + 3:02d}"
        self.cache[s] = beta, base, district.astype(np.float32), self.table.loc[month].to_numpy(np.float32)
        return self.cache[s]

    def inputs(self, rows, s, with_macro):
        _, _, district, economy = self.at(s)
        parts = [self.x[rows], self.city[rows, None].astype(np.float32), district[self.d[rows]]]
        if with_macro:
            parts.append(np.tile(economy, (len(rows), 1)))
        return np.hstack(parts)

    def training(self, t, with_macro, rng):
        X, y = [], []
        for s in range(7, t - H + 1):
            beta, base, _, _ = self.at(s)
            rows = self.year_to(s + H)
            rows = rng.choice(rows, min(PER_QUARTER, len(rows)), replace=False)
            g = self.y[rows] - np.einsum("ij,ij->i", self.x[rows], beta[self.city[rows]]) - base[self.d[rows]]
            ok = np.isfinite(g) & (np.abs(g) < 0.8)
            X.append(self.inputs(rows[ok], s, with_macro))
            y.append(g[ok].astype(np.float32))
        return np.vstack(X), np.concatenate(y)

    def forecast(self, t, with_macro):
        X, y = self.training(t, with_macro, np.random.default_rng(t))
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=2000, l2_regularization=10.0, random_state=0)
        model.fit(X, y)
        rows = self.year_to(t)
        g = model.predict(self.inputs(rows, t, with_macro))
        n = np.bincount(self.d[rows], minlength=len(self.panel.keys))
        return np.where(n >= 60, np.bincount(self.d[rows], g, len(n)) / np.maximum(n, 1), np.nan)


def market_adjustment(homes, t):
    """Ridge of what city momentum missed on the economy-wide series, over all past origins."""
    panel = homes.panel
    X, y = [], []
    for s in range(7, t - H + 1):
        miss = panel.by_city(panel.outcome(s, H)) - panel.city_momentum(s)
        for c in np.unique(panel.city):
            value = miss[panel.city == c][0]
            if np.isfinite(value):
                X.append(homes.at(s)[3])
                y.append(value)
    X, y = np.array(X, float), np.array(y)
    mean, sd = X.mean(0), X.std(0)
    sd[~(sd > 0)] = 1
    z = lambda a: np.clip((a - mean) / sd, -3, 3)
    A = np.c_[np.ones(len(y)), z(X)]
    penalty = np.diag([0] + [len(y) / 4] * X.shape[1])
    coef = np.linalg.solve(A.T @ A + penalty, A.T @ y)
    return float(coef[0] + z(homes.at(t)[3].astype(float)) @ coef[1:])


def main():
    warnings.simplefilter("ignore")
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    panel = F.Panel(pd.read_pickle(paths[0]) if paths else P.prepare())
    homes = Homes(panel)
    origins = F.TEST if "--test" in sys.argv else F.VALIDATION
    names = ["只看全市漲幅", "目前模型（區層級 ridge）", "目前模型＋經濟變數", "逐筆樹模型", "逐筆樹模型＋經濟變數"]
    errors = {n: [] for n in names}
    for t in origins:
        actual = panel.outcome(t, H)
        momentum = panel.city_momentum(t)
        ridge = momentum + M.fit(panel, t)(M.design(panel, t)[0]).sum(1)
        preds = [momentum, ridge, ridge + market_adjustment(homes, t),
                 homes.forecast(t, False), homes.forecast(t, True)]
        ok = np.isfinite(actual) & np.all([np.isfinite(p) for p in preds], axis=0)
        for name, p in zip(names, preds):
            miss = np.abs(np.expm1(p[ok]) - np.expm1(actual[ok])) * 100
            # rank agreement within each city
            ranks = [pd.Series(p[ok][panel.city[ok] == c]).corr(pd.Series(actual[ok][panel.city[ok] == c]), "spearman")
                     for c in np.unique(panel.city[ok])]
            errors[name].append((miss.mean(), np.nanmean(ranks)))
        print(f"{P.FIRST_YEAR + t // 4}Q{t % 4 + 1} " + " ".join(f"{errors[n][-1][0]:.1f}" for n in names), flush=True)
    base = np.array(errors[names[0]])[:, 0]
    print(f"\n{'test' if '--test' in sys.argv else 'validation'}: {len(base)} origins")
    for name in names:
        e = np.array(errors[name])
        print(f"{name}: error {e[:, 0].mean():.2f} pp, better than city-only in {(e[:, 0] < base - 1e-9).sum()}/{len(base)}, "
              f"rank within city {np.nanmean(e[:, 1]):.2f}")


if __name__ == "__main__":
    main()
