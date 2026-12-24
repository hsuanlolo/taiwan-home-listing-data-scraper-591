"""Phase 2: which variables improve district price forecasts?

Splits are by forecast origin (the quarter the forecast is made), never by random rows:
  validation  1-year forecasts made 2017Q3 to 2023Q3, used to choose variables
  test        1-year forecasts made 2024Q3 to 2025Q3, opened once with --test
Every forecast is fitted only on outcomes already known at its origin, and income is used only
after its publication date. 3-year forecasts have too little history for their own split and
are reported for the variables chosen on 1 year.

Forecast = the city's last year of growth (the best baseline so far) + a ridge regression for
how much the district will beat or trail its city.

Usage: python src/forecast.py [--test] [prepared.pkl]
"""
import datetime
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import lvr_aggregate as L
import population
import price_index as P
import price_index_check as C

ROOT = Path(__file__).resolve().parents[1]
INCOME = ROOT / "data" / "raw" / "income"
INCOME_URL = "https://www.fia.gov.tw/WEB/fia/ias/ias{y}/{y}_165-9.csv"  # 財政部財政資訊中心
INCOME_FIRST = 101
RIDGE = 2000.0  # chosen on validation: weaker shrinkage made every variable set worse


def q_of(name):
    year, quarter = name.split("Q")
    return (int(year) - P.FIRST_YEAR) * 4 + int(quarter) - 1


VALIDATION = range(q_of("2017Q3"), q_of("2023Q3") + 1)
TEST = range(q_of("2024Q3"), q_of("2025Q3") + 1)
THREE_YEAR = range(q_of("2019Q3"), q_of("2023Q3") + 1)


def download_income():
    """Fetch the tax years not on disk yet, including ones published after this was written."""
    INCOME.mkdir(parents=True, exist_ok=True)
    years = []
    for y in range(INCOME_FIRST, datetime.date.today().year - 1911):
        path = INCOME / f"income_{y}.csv"
        if not path.exists():
            r = requests.get(INCOME_URL.format(y=y), timeout=60)
            if r.status_code == 404 or "csv" not in r.headers.get("content-type", ""):
                break  # not published yet
            r.raise_for_status()
            path.write_bytes(r.content)
            time.sleep(2)
        years.append(y)
    return years


def load_income():
    """{(city, district): {tax year: mean income per filing household, 千元}}"""
    years = download_income()
    out = {}
    for y in years:
        t = pd.read_csv(INCOME / f"income_{y}.csv", encoding="utf-8-sig", dtype=str)
        # the first column is called 鄉鎮市區 up to tax year 109 and 縣市別 after, sometimes with a BOM
        place = t.iloc[:, 0].str.strip().str.replace("臺", "台")
        t = pd.DataFrame({"city": place.str[:3], "district": place.str[3:],
                          "households": pd.to_numeric(t["納稅單位(戶)"], errors="coerce"),
                          "total": pd.to_numeric(t["綜合所得總額"], errors="coerce")})
        for key, g in t.groupby(["city", "district"])[["households", "total"]].sum().iterrows():
            if g.households:
                out.setdefault(key, {})[y + 1911] = g.total / g.households
    return out


def latest_tax_year(t):
    """Tax year Y is published in August of Y+2."""
    year, quarter = P.FIRST_YEAR + t // 4, t % 4 + 1
    return year - 2 if quarter >= 3 else year - 3


def load_rent_and_presale(keys, quarters):
    """{'rent' or 'presale': (count, median unit price), each [district, quarter]}"""
    raw = L.load()
    row = {k: i for i, k in enumerate(keys)}
    out = {}
    for name, kind in (("rent", "rent"), ("presale", "newdev")):
        t = L.clean(kind, raw[kind])
        t["q"] = (t["date"].dt.year - P.FIRST_YEAR) * 4 + (t["date"].dt.month - 1) // 3
        n, unit = np.zeros((len(keys), quarters)), np.full((len(keys), quarters), np.nan)
        for (c, d, q), g in t[t["q"] < quarters].groupby(["city", "district", "q"])["unit"]:
            if (c, d) in row:
                n[row[c, d], q], unit[row[c, d], q] = g.count(), g.median()
        out[name] = n, unit
    return out


class Panel:
    def __init__(self, df):
        self.df, self.built = df, {}
        self.full = P.build(df, P.last_full_quarter(df))
        self.keys = self.full["keys"]
        self.city = np.array([c for c, _ in self.keys])
        self.income = load_income()
        self.people = population.load()
        self.other = load_rent_and_presale(self.keys, self.full["n"].shape[1])
        area = df.groupby(["city", "district", "q"])["area"].median()
        self.area = np.full(self.full["n"].shape, np.nan)
        row = {k: i for i, k in enumerate(self.keys)}
        for (c, d, q), v in area.items():
            if q < self.area.shape[1]:
                self.area[row[c, d], q] = v

    def as_of(self, t):
        if t not in self.built:
            self.built[t] = P.build(self.df, t)
        return self.built[t]

    def level(self, t, at, source="filtered"):
        """One-year level ending at quarter `at`, using only the sales known at quarter t."""
        res = self.as_of(t)
        if at < 3:
            return np.full(len(self.keys), np.nan)
        v, m = C.pooled(res[source], res["n"], at)
        return np.where(m >= 60, v, np.nan)

    def by_city(self, v):
        out = np.full(len(v), np.nan)
        for c in np.unique(self.city):
            mine = self.city == c
            if np.isfinite(v[mine]).any():
                out[mine] = np.nanmean(v[mine])
        return out

    def outcome(self, t, h):
        def level(at):
            v, m = C.pooled(self.full["adjusted"], self.full["n"], at)
            return np.where(m >= 60, v, np.nan)
        return level(t + h) - level(t)

    def city_momentum(self, t):
        return self.by_city(self.level(t, t, "raw") - self.level(t, t - 4, "raw"))

    def features(self, t):
        """{group: [district, column]}, each column relative to the district's city."""
        rel = lambda v: v - self.by_city(v)
        now = self.level(t, t)
        res = self.as_of(t)
        sales = lambda at: C.pooled(res["raw"], res["n"], at)[1]
        size = lambda at: np.log(np.nanmean(self.area[:, at - 3:at + 1], axis=1))
        price = np.c_[rel(now - self.level(t, t - 4)), rel(now - self.level(t, t - 12)), rel(now),
                      rel(np.log1p(sales(t)) - np.log1p(sales(t - 4))), rel(size(t) - size(t - 4))]

        y = latest_tax_year(t)
        log_income = lambda year: np.array([np.log(self.income[k][year]) if year in self.income.get(k, {})
                                            else np.nan for k in self.keys])
        inc = log_income(y)
        income = np.c_[rel(inc - log_income(y - 1)), rel(inc - log_income(y - 3)), rel(inc), rel(now - inc)]

        def year_of(kind, at, minimum):
            """Count and log level of rents or pre-sales over the year ending at quarter `at`."""
            count, unit = self.other[kind]
            v, m = C.pooled(unit, count, at)
            return m, np.where(m >= minimum, np.log(v), np.nan)

        rent_now, rent_then = year_of("rent", t, 30)[1], year_of("rent", t - 4, 30)[1]
        rent = np.c_[rel(rent_now - rent_then), rel(now - rent_now), rel((now - rent_now) - (self.level(t, t - 4) - rent_then))]
        pre_n, pre_price = year_of("presale", t, 30)
        pre_old = year_of("presale", t - 4, 30)[0]
        supply = lambda count, at: np.log1p(count) - np.log1p(sales(at))
        presale = np.c_[rel(supply(pre_n, t)), rel(supply(pre_n, t) - supply(pre_old, t - 4)), rel(pre_price - now)]

        def stock(name, at):
            """Population figure at the end of quarter `at`."""
            month = f"{P.FIRST_YEAR + at // 4}{at % 4 * 3 + 3:02d}"
            return np.array([self.people.get(k, {}).get(month, {}).get(name, np.nan) for k in self.keys])

        def net_moves(at):
            months = [f"{P.FIRST_YEAR + q // 4}{q % 4 * 3 + m:02d}" for q in range(at - 3, at + 1) for m in (1, 2, 3)]
            flow = lambda k: [self.people.get(k, {}).get(m, {}) for m in months]
            return np.array([sum(e["moved_in"] - e["moved_out"] for e in flow(k))
                             if all("moved_in" in e for e in flow(k)) else np.nan for k in self.keys])

        growth = lambda name: rel(np.log(stock(name, t)) - np.log(stock(name, t - 4)))
        people = np.c_[growth("households"), growth("adults_25_44"), rel(net_moves(t) / stock("people", t))]
        return {"price": price, "income": income, "rent": rent, "presale": presale, "people": people}


def evaluate(panel, origins, h, groups, ridge=RIDGE):
    """Rolling-origin forecasts. Returns error arrays and within-city rank correlations."""
    cache = evaluate.cache

    def X(t):
        if t not in cache:
            cache[t] = panel.features(t), panel.city_momentum(t)
        f, momentum = cache[t]
        cols = [f[g] for g in groups]
        return (np.hstack(cols) if cols else np.zeros((len(panel.keys), 0))), momentum

    errors, ranks = [], []
    for t in origins:
        train = [s for s in range(7, t - h + 1)]
        if len(train) < 4 or t + h > panel.full["upto"]:
            continue
        x_train, y_train = [], []
        for s in train:
            y = panel.outcome(s, h)
            x, _ = X(s)
            ok = np.isfinite(y)
            x_train.append(x[ok])
            y_train.append((y - panel.by_city(y))[ok])
        x_train, y_train = np.vstack(x_train), np.concatenate(y_train)
        x, momentum = X(t)
        relative = np.zeros(len(panel.keys))
        if x.shape[1]:
            mean, sd = np.nanmean(x_train, 0), np.nanstd(x_train, 0)
            sd[sd == 0] = 1
            z = lambda a: np.clip(np.nan_to_num((a - mean) / sd), -3, 3)
            Z = z(x_train)
            beta = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ y_train)
            relative = z(x) @ beta
        pred = momentum * h / 4 + relative
        y = panel.outcome(t, h)
        ok = np.isfinite(y) & np.isfinite(pred)
        errors.append(np.abs(np.expm1(pred[ok]) - np.expm1(y[ok])))
        if x.shape[1]:
            for c in np.unique(panel.city):
                mine = ok & (panel.city == c)
                if mine.sum() >= 8:
                    order = lambda v: np.argsort(np.argsort(v))
                    ranks.append(np.corrcoef(order(relative[mine]), order((y - panel.by_city(y))[mine]))[0, 1])
    return errors, ranks


evaluate.cache = {}

SETS = {"baseline: city momentum only": [], "+ district price history": ["price"],
        "+ income": ["income"], "+ rent": ["rent"], "+ pre-sales": ["presale"],
        "+ population and migration": ["people"], "+ price history and population": ["price", "people"],
        "+ everything": ["price", "income", "rent", "presale", "people"]}


CHOSEN = "+ price history and population"  # picked on validation before the test period was opened


def report(panel, title, origins, h, names=None):
    print(f"\n{title}")
    print(f"  {'variables':32s} {'error (pp)':>10s} {'vs baseline':>12s} {'within-city rank corr':>22s}")
    base = None
    for name, groups in ((n, g) for n, g in SETS.items() if names is None or n in names):
        errors, ranks = evaluate(panel, origins, h, groups)
        per_origin = np.array([e.mean() for e in errors])
        mae = np.concatenate(errors).mean() * 100
        if base is None:
            base, wins = per_origin, ""
        else:
            wins = f"better {int((per_origin < base).sum())}/{len(base)}"
        r = f"{np.mean(ranks):.2f}" if ranks else "-"
        print(f"  {name:32s} {mae:10.2f} {wins:>12s} {r:>22s}")


def main():
    warnings.simplefilter("ignore")  # empty columns in the earliest quarters are expected
    args = [a for a in sys.argv[1:] if a != "--test"]
    panel = Panel(pd.read_pickle(args[0]) if args else P.prepare())
    matched = sum(k in panel.income for k in panel.keys)
    print(f"income matched for {matched} of {len(panel.keys)} districts")
    report(panel, "VALIDATION, 1 year ahead, made 2017Q3 to 2023Q3", VALIDATION, 4)
    # population data starts in 2018, so also look only at forecasts that could use it
    report(panel, "VALIDATION, origins 2020Q1 to 2023Q3 only", range(q_of("2020Q1"), VALIDATION[-1] + 1), 4)
    if "--test" in sys.argv:
        final = ["baseline: city momentum only", CHOSEN]
        report(panel, "TEST, 1 year ahead, made 2024Q3 to 2025Q3", TEST, 4, final)
        report(panel, "3 years ahead, made 2019Q3 to 2023Q3 (no separate test period)", THREE_YEAR, 12, final)


if __name__ == "__main__":
    main()
