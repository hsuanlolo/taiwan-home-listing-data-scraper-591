"""Which homes get sold changes from year to year, and that moves the median price and size.

The price index takes that out; the map shows actual medians, so the forecast puts it back:
two ridge regressions on each district's mix of recent sales predict, one year ahead,
  unit  how much the median unit price will move beyond the quality-adjusted index
  size  how much the median size will move
Against actual medians this was no worse than leaving the mix out, and only slightly better.
"""
import numpy as np
import pandas as pd

MIX = ("small", "two", "four", "age", "walk_up", "house", "parking")
PENALTY = 300.0


class Mix:
    def __init__(self, panel):
        self.panel = panel
        df = panel.df
        row = {k: i for i, k in enumerate(panel.keys)}
        d = np.array([row.get(k, -1) for k in zip(df["city"], df["district"])])
        keep = d >= 0
        sales = df[keep]
        q = sales["q"].to_numpy()
        frame = pd.DataFrame({
            "d": d[keep], "unit": sales["y"], "area": np.log(sales["area"]), "total": sales["y"] + np.log(sales["area"]),
            "small": sales["x_rooms0"] + sales["x_rooms1"], "two": sales["x_rooms2"],
            "four": sales["x_rooms4"] + sales["x_rooms5"],
            "age": np.where(sales["x_age_unknown"] > 0, np.nan, sales["x_age"] * 10),
            "walk_up": sales["x_walk_up"], "house": sales["x_house"], "parking": sales["x_parking"]})
        medians = ("unit", "total", "area")
        self.years = {}
        for t in range(3, panel.full["n"].shape[1]):
            g = frame[(q > t - 4) & (q <= t)].groupby("d")
            n = g.size().reindex(range(len(row))).to_numpy(float)
            self.years[t] = {}
            for k in medians + MIX:
                value = g[k].median() if k in medians else g[k].mean()
                self.years[t][k] = np.where(n >= 60, value.reindex(range(len(row))).to_numpy(float), np.nan)
        self.built = {}

    def get(self, name, t):
        """Median (unit, total, area: in logs) or share over the year ending at quarter t."""
        return self.years[t][name]

    def beyond_index(self, t):
        """Growth of the median unit price over the next year that the index does not show."""
        return self.get("unit", t + 4) - self.get("unit", t) - self.panel.outcome(t, 4)

    def size_change(self, t):
        return self.get("area", t + 4) - self.get("area", t)

    def features(self, t):
        if t not in self.built:
            rel = lambda v: v - self.panel.by_city(v)
            names = ("area",) + MIX
            past = self.get("unit", t) - self.get("unit", t - 4) - (self.panel.level(t, t) - self.panel.level(t, t - 4))
            self.built[t] = np.column_stack(
                [rel(self.get(k, t)) for k in names] +
                [rel(self.get(k, t) - self.get(k, t - 4)) for k in names] +
                [past, rel(self.get("area", t) - self.get("area", t - 4))])
        return self.built[t]

    def predict(self, target, t):
        """Ridge of `target` (beyond_index or size_change) on the mix, over outcomes known at t."""
        X, y = [], []
        for s in range(7, t - 3):
            value = target(s)
            ok = np.isfinite(value)
            X.append(self.features(s)[ok])
            y.append(value[ok])
        X, y = np.vstack(X), np.concatenate(y)
        mean = np.nan_to_num(np.nanmean(X, 0))
        sd = np.nan_to_num(np.nanstd(X, 0), nan=1)
        sd[~(sd > 0)] = 1
        z = lambda a: np.clip(np.nan_to_num((a - mean) / sd), -3, 3)
        A = np.c_[np.ones(len(y)), z(X)]
        penalty = PENALTY * np.eye(A.shape[1])
        penalty[0, 0] = 0
        coef = np.linalg.solve(A.T @ A + penalty, A.T @ y)
        return np.c_[np.ones(len(self.panel.keys)), z(self.features(t))] @ coef
