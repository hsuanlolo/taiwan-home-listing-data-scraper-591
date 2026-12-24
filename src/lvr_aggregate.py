"""Clean, de-duplicate and aggregate 實價登錄 transactions for the six cities.

Reads the zip files in data/raw/lvr/ and writes data/lvr_stats/lvr.json:
  windows: per month of the latest year, medians over the trailing 6 months of transactions
  history: quarterly medians since 2014
resale = 買賣 (_a), newdev = 預售屋 (_b), rent = 租賃 (_c),
land = 土地 and commercial = 登記用途為商業、辦公、工業 (both from _a).
  monthly: per district per month since 2014, for the map and table
Source: 內政部不動產成交案件實際資訊 (政府資料開放授權條款第1版).
"""
import csv
import datetime
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "lvr"
OUT = ROOT / "data" / "lvr_stats" / "lvr.json"
CITIES = {"a": "台北市", "f": "新北市", "h": "桃園市", "b": "台中市", "d": "台南市", "e": "高雄市"}
KINDS = {"a": "resale", "b": "newdev", "c": "rent"}
PING = 3.305785
WINDOW_MONTHS = 6
RENT_TYPES = ["全部", "整層住家", "獨立套房", "分租套房", "雅房"]
RENT_MAP = {"整棟(戶)出租": "整層住家", "分層出租": "整層住家", "獨立套房": "獨立套房",
            "分租套房": "分租套房", "分租雅房": "雅房"}
HOMES = r"住宅大樓|華廈|公寓|套房|透天厝"
# by registered use: recent files no longer label shops and offices in 建物型態
COMMERCIAL = r"商業用|辦公用|工業用"
LAND_TYPES = ["全部", "住宅", "商業", "工業", "農業", "非都市", "其他"]
ZONES = {"住": "住宅", "商": "商業", "工": "工業", "農": "農業"}
VARIANTS = {"rent": RENT_TYPES, "land": LAND_TYPES}
# remarks that mean the price is not a normal market price
SPECIAL = r"親友|特殊關係|親等|父子|父女|母子|母女|兄弟|姊妹|夫妻|員工|共有人|政府|拍賣|債權|債務|瑕疵|凶|急買|急賣|僅車位|毛胚"


def sources():
    """Oldest publication first, so a later correction of the same record wins."""
    seasons = sorted(RAW.glob("*S[1-4].zip"), key=lambda p: (int(p.stem.split("S")[0]), p.stem[-1]))
    extra = sorted(RAW.glob("batch-*.zip"), key=lambda p: p.stem) + sorted(RAW.glob("current-*.zip"), key=lambda p: p.stem)
    return seasons + extra


def parse(text):
    """Parse line by line: the source has stray quotes that would otherwise swallow later rows.
    The second line is an English header."""
    lines = [l for l in text.splitlines() if l.strip()]
    header = next(csv.reader(lines[:1]))
    rows, bad = [], 0
    for line in lines[2:]:
        row = next(csv.reader([line]))
        if len(row) == len(header):
            rows.append(row)
        else:
            bad += 1
    return pd.DataFrame(rows, columns=header).replace("", None), bad


def load():
    frames, skipped = {k: [] for k in KINDS.values()}, 0
    for path in sources():
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            for code, city in CITIES.items():
                for suffix, kind in KINDS.items():
                    name = f"{code}_lvr_land_{suffix}.csv"
                    if name not in names:
                        continue
                    text = z.read(name).decode("utf-8-sig", "replace")
                    df, bad = parse(text)
                    skipped += bad
                    if len(df):
                        frames[kind].append(df.assign(city=city))
    print(f"malformed lines skipped: {skipped}")
    out = {}
    for kind, parts in frames.items():
        df = pd.concat(parts, ignore_index=True)
        before = len(df)
        df = df.dropna(subset=["編號"]).drop_duplicates(subset=["city", "編號"], keep="last")
        print(f"{kind}: {before} rows read, {len(df)} after de-duplication")
        out[kind] = df
    return out


def num(df, col):
    return pd.to_numeric(df[col], errors="coerce") if col in df else pd.Series(float("nan"), index=df.index)


def parse_dates(s):
    s = s.fillna("").str.strip()
    s = s.where(s.str.fullmatch(r"\d{6,7}"), "")
    year = pd.to_numeric(s.str[:-4], errors="coerce") + 1911
    return pd.to_datetime(pd.DataFrame({"year": year, "month": pd.to_numeric(s.str[-4:-2], errors="coerce"),
                                        "day": pd.to_numeric(s.str[-2:], errors="coerce")}), errors="coerce")


def clean(kind, df):
    """kind: resale, newdev, rent, land or commercial (the last two are cut from the sales file)."""
    date_col = "租賃年月日" if kind == "rent" else "交易年月日"
    d = parse_dates(df[date_col])
    target, form, note = df["交易標的"].fillna(""), df["建物型態"].fillna(""), df["備註"].fillna("")
    keep = d.between("2014-01-01", pd.Timestamp.today()) & df["鄉鎮市區"].notna() & ~note.str.contains(SPECIAL)
    if kind == "land":
        # reserved public-facility land sells at a tiny fraction of market price
        keep &= (target == "土地") & ~note.str.contains("公共設施|道路用地")
    else:
        keep &= (target != "車位") & (target != "土地")
        keep &= df["主要用途"].fillna("").str.contains(COMMERCIAL) if kind == "commercial" else form.str.contains(HOMES)
    if kind == "resale":
        # new homes handed over years after their pre-sale contract are not second-hand sales
        keep &= ~note.str.contains("預售|分次登記|分件")
        # a home that was not built yet on the transaction date was bought as a pre-sale
        keep &= ~(parse_dates(df["建築完成年月"]) > d + pd.Timedelta(days=30))
    if kind == "newdev" and "解約情形" in df:
        keep &= df["解約情形"].fillna("").str.strip() == ""
    df = df[keep].copy()
    df["date"] = d[keep]
    df["district"] = df["鄉鎮市區"].str.strip()
    df["type"] = None
    if kind == "rent":
        rent = num(df, "總額元") - num(df, "車位總額元").fillna(0)
        area = (num(df, "建物總面積平方公尺") - num(df, "車位面積平方公尺").fillna(0)) / PING
        df["total"] = rent.where(rent.between(1000, 1_000_000))
        df["area"] = area.where(area.between(2, 300))
        df["unit"] = df["total"] / df["area"]
        df["type"] = df.get("出租型態", pd.Series(index=df.index, dtype=str)).map(RENT_MAP)
        df = df[df["total"].notna()]
    else:
        unit = num(df, "單價元平方公尺") * PING / 10000
        df["total"] = num(df, "總價元") / 10000
        if kind == "land":
            df["area"] = num(df, "土地移轉總面積平方公尺") / PING
            df["unit"] = unit.where(unit.between(0.01, 2000))
            zone = df["都市土地使用分區"].fillna("").str.strip().map(ZONES)
            rural = df["非都市土地使用分區"].fillna("").str.len() > 0
            df["type"] = zone.where(zone.notna(), rural.map({True: "非都市", False: "其他"}))
        else:
            # sales files up to 2017 put the parking area in a column with brackets in its name
            parking = num(df, "車位移轉總面積平方公尺").fillna(num(df, "車位移轉總面積(平方公尺)")).fillna(0)
            df["area"] = (num(df, "建物移轉總面積平方公尺") - parking) / PING
            df["unit"] = unit.where(unit.between(3, 600))
        df = df[df["unit"].notna()]
    return df[["city", "district", "date", "unit", "total", "area", "type"]]


def monthly(df, months, digits, by_district=True):
    """{'city|district' (or 'city|'): [[month index, n, median unit, median total, median area], ...]}"""
    df = df.assign(m=df["date"].dt.to_period("M").astype(str))
    index = {m: i for i, m in enumerate(months)}
    df = df[df["m"].isin(index)]
    if not by_district:
        df = df.assign(district="")
    t = df.groupby(["city", "district", "m"]).agg(n=("date", "size"), unit=("unit", "median"),
                                                  total=("total", "median"), area=("area", "median"))
    out = {}
    for (city, district, m), row in t.iterrows():
        out.setdefault(f"{city}|{district}", []).append(
            [index[m], int(row.n), None if pd.isna(row.unit) else round(float(row.unit), digits),
             None if pd.isna(row.total) else round(float(row.total)),
             None if pd.isna(row.area) else round(float(row.area), 1)])
    return out


def summarise(df, digits):
    """{'city|district': [n, median unit, median total]} plus 'city|' for the whole city."""
    out = {}
    for keys in (["city", "district"], ["city"]):
        g = df.groupby(keys)
        t = pd.DataFrame({"n": g.size(), "unit": g["unit"].median(), "total": g["total"].median()})
        for key, row in t.iterrows():
            name = "|".join(key) if len(keys) == 2 else f"{key[0] if isinstance(key, tuple) else key}|"
            out[name] = [int(row.n), None if pd.isna(row.unit) else round(float(row.unit), digits),
                         None if pd.isna(row.total) else round(float(row.total))]
    return out


def latest_month(df):
    """Last month with enough registrations; sales are reported up to weeks after they happen."""
    counts = df["date"].dt.to_period("M").value_counts().sort_index()
    for i in range(len(counts) - 1, 6, -1):
        if counts.iloc[i] >= 0.4 * counts.iloc[i - 6:i].median():
            return counts.index[i]
    return counts.index[-1]


def main():
    raw = load()
    data = {k: clean(k, v) for k, v in raw.items()}
    data["land"] = clean("land", raw["resale"])
    data["commercial"] = clean("commercial", raw["resale"])
    del raw
    last = latest_month(data["resale"])
    months = pd.period_range("2025-12", last, freq="M")  # every month the 591 weeks can point at
    quarters = [str(q) for q in pd.period_range("2014Q1", last.asfreq("Q"), freq="Q")]
    out = {"updated": datetime.date.today().isoformat(), "windowMonths": WINDOW_MONTHS,
           "latestMonth": str(last), "quarters": quarters, "windows": {}, "history": {}}
    for m in months:
        start, end = (m - WINDOW_MONTHS + 1).start_time, m.end_time
        block = {}
        for kind, df in data.items():
            if kind not in KINDS.values():
                continue
            sub = df[df["date"].between(start, end)]
            if kind == "rent":
                block[kind] = {t: summarise(sub if t == "全部" else sub[sub["type"] == t], 0) for t in RENT_TYPES}
            else:
                block[kind] = summarise(sub, 2)
        out["windows"][str(m)] = block
    all_months = [str(m) for m in pd.period_range("2014-01", last, freq="M")]
    out["months"] = all_months
    out["monthly"] = {kind: {t: monthly(df if t == "全部" else df[df["type"] == t], all_months,
                                        0 if kind == "rent" else 2)
                             for t in VARIANTS.get(kind, ["全部"])} for kind, df in data.items()}
    out["monthlyCity"] = {kind: {t: monthly(df if t == "全部" else df[df["type"] == t], all_months,
                                            0 if kind == "rent" else 2, by_district=False)
                                 for t in VARIANTS.get(kind, ["全部"])} for kind, df in data.items()}
    for kind, df in data.items():
        hist = {}
        q = df["date"].dt.to_period("Q").astype(str)
        for i, quarter in enumerate(quarters):
            for key, row in summarise(df[q == quarter], 0 if kind == "rent" else 2).items():
                entry = hist.setdefault(key, {"n": [0] * len(quarters), "unit": [None] * len(quarters)})
                entry["n"][i], entry["unit"][i] = row[0], row[1]
        out["history"][kind] = hist
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB); latest month {last}")
    for kind in KINDS.values():
        city = {k[:-1]: v[:2] for k, v in out["windows"][str(last)][kind].get("全部", out["windows"][str(last)][kind]).items() if k.endswith("|")}
        print(kind, city)


if __name__ == "__main__":
    main()
