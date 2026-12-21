#!/usr/bin/env python3
"""
Aggregate one weekly snapshot (or backfill all old ones) into a compact stats file.

The full listing snapshot is far too big for git, so only these statistics are
committed:  data/stats/{date}.json

  python src/aggregate_stats.py --date 2026-12-25 --input-dir path/to/csvs
  python src/aggregate_stats.py --backfill            # old capped snapshots in data/raw
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STATS_DIR = ROOT / "data" / "stats"
RENT_TYPES = ["全部", "整層住家", "獨立套房", "分租套房", "雅房"]
ROOM_CN = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5}
FULL_OK_RATIO = 0.85     # full scrape: a city counts as complete at >= 90% of its reported total
CAPPED_OK_RATIO = 0.5    # old capped scrape: >= 50% of the city's usual row count
MIN_SUB_N = 5            # roads / communities below this are not stored
SIX = ["台北市", "新北市", "桃園市", "台中市", "台南市", "高雄市"]


def r(x, n=1):
    return None if pd.isna(x) else round(float(x), n)


def room_buckets(rooms, living):
    rooms = pd.to_numeric(rooms, errors="coerce")
    living = pd.to_numeric(living, errors="coerce")
    return [int(((rooms == 1) & (living == 1)).sum()), int((rooms == 1).sum()),
            int((rooms == 2).sum()), int((rooms == 3).sum()),
            int((rooms == 4).sum()), int((rooms >= 5).sum())]


# ---------------------------------------------------------------- per-dataset stats

RESALE_FIELDS = ["n", "medUnit", "meanUnit", "medTotal", "meanTotal",
                 "r11", "r1", "r2", "r3", "r4", "r5", "a0", "a1", "a2", "a3",
                 "medArea", "down", "carport"]


def stats_resale(g):
    age = pd.to_numeric(g["building_age"], errors="coerce")
    return [len(g),
            r(g["unit_price_wan_per_ping"].median(), 2), r(g["unit_price_wan_per_ping"].mean(), 2),
            r(g["total_price_wan"].median()), r(g["total_price_wan"].mean()),
            *room_buckets(g["rooms"], g["living_rooms"]),
            int((age <= 5).sum()), int(((age > 5) & (age <= 20)).sum()),
            int(((age > 20) & (age <= 30)).sum()), int((age > 30).sum()),
            r(g["area_ping"].median()),
            int(g["is_down_price"].fillna(False).astype(bool).sum()),
            int(g["has_carport"].fillna(False).astype(bool).sum())]


RENT_FIELDS = ["n", "medPing", "meanPing", "med", "mean", "r11", "r1", "r2", "r3", "r4", "r5",
               "medArea", "pet", "elev", "metro"]


def stats_rent(g):
    return [len(g),
            r(g["rent_per_ping"].median(), 0), r(g["rent_per_ping"].mean(), 0),
            r(g["rent"].median(), 0), r(g["rent"].mean(), 0),
            *room_buckets(g["rooms"], g["living_rooms"]),
            r(g["area_ping"].median()),
            int(g["allows_pet"].sum()), int(g["has_elevator"].sum()), int(g["near_metro"].sum())]


NEWDEV_FIELDS = ["n", "med", "mean", "nAll", "done", "pre", "r1", "r2", "r3", "r4", "r5"]


def parse_newdev_rooms(s):
    found = set()
    if isinstance(s, str):
        for m in re.finditer(r"([一二三四五六七八九十]+)房", s):
            found.add(min(ROOM_CN.get(m.group(1), 6), 5))
    return found


def stats_newdev(g):
    price = g["price_mid"].dropna()
    rooms = g["room_config"].map(parse_newdev_rooms)
    status = g["construction_status"]
    return [len(price), r(price.median(), 1), r(price.mean(), 1), len(g),
            int((status == "新成屋").sum()), int((status != "新成屋").sum()),
            *[int(rooms.map(lambda s, k=k: k in s).sum()) for k in range(1, 6)]]


# ---------------------------------------------------------------- sub-district keys

_ROAD = re.compile(r"^(.+?(?:大道|路|街)(?:[一二三四五六七八九十]+段)?)")
_PREFIX = re.compile(r"^[^路街大道巷弄\-]{1,5}[區鄉鎮市]-?")


def road_of(addr):
    if not isinstance(addr, str):
        return None
    a = _PREFIX.sub("", addr.replace("臺", "台").strip())
    m = _ROAD.match(a)
    return m.group(1) if m else None


def sub_stats(df, value_cols, extra=None):
    """Per (city|district|name) -> [n, median(value), mean(value), ...] for n >= MIN_SUB_N."""
    out = {}
    for key, g in df.groupby("sub_key"):
        if len(g) < MIN_SUB_N:
            continue
        row = [len(g)]
        for c in value_cols:
            row += [r(g[c].median(), 2), r(g[c].mean(), 2)]
        out[key] = row
    return out


# ---------------------------------------------------------------- loading

def read_csvs(input_dir, prefix, date):
    files = sorted(glob.glob(str(Path(input_dir) / f"{prefix}_{date}*.csv")))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    id_col = "listing_id"
    df = df.dropna(subset=["city", "district"]).drop_duplicates(subset=[id_col])
    return df


def read_coverage(input_dir, tag, date):
    cov = {}
    for f in glob.glob(str(Path(input_dir) / f"coverage_{tag}_{date}*.json")):
        for city, v in json.loads(Path(f).read_text(encoding="utf-8")).items():
            cov[city] = {"total": max(v["total"], cov.get(city, {}).get("total", 0))}
    return cov


def by_district(df, fn):
    return {f"{c}|{d}": fn(g) for (c, d), g in df.groupby(["city", "district"])}


def aggregate_dataset(name, df, cov, legacy_usual):
    """Returns (block, incomplete_cities). cov: {city: {got,total}} for full scrapes."""
    cities = df["city"].value_counts().to_dict()
    if cov:
        for c in cov:
            cov[c]["got"] = int(cities.get(c, 0))
        incomplete = [c for c in SIX
                      if c not in cov or not cov[c]["total"] or cov[c]["got"] / cov[c]["total"] < FULL_OK_RATIO]
    else:
        incomplete = [c for c, usual in legacy_usual.items()
                      if cities.get(c, 0) < usual * CAPPED_OK_RATIO]
    df = df[~df["city"].isin(incomplete)].copy()

    if name == "resale":
        df = df[df["property_type"] != "車位"].copy()
        df["building_age"] = pd.to_numeric(df["building_age"], errors="coerce")
        block = {"fields": RESALE_FIELDS, "districts": by_district(df, stats_resale)}
        if cov:
            df["road"] = df["address"].map(road_of)
            roads = df.dropna(subset=["road"]).assign(sub_key=lambda d: d["city"] + "|" + d["district"] + "|" + d["road"])
            comm = df[df["community_name"].fillna("").str.len() > 0]
            comm = comm.assign(sub_key=lambda d: d["city"] + "|" + d["district"] + "|" + d["community_name"])
            block["roads"] = sub_stats(roads, ["unit_price_wan_per_ping", "total_price_wan"])
            block["comms"] = sub_stats(comm, ["unit_price_wan_per_ping", "total_price_wan"])
            block["subFields"] = ["n", "medUnit", "meanUnit", "medTotal", "meanTotal"]
    elif name == "rent":
        df = df[df["property_type"] != "車位"].copy()
        for c in ["allows_pet", "has_elevator", "near_metro"]:
            df[c] = df[c].fillna(False).astype(bool)
        area = pd.to_numeric(df["area_ping"], errors="coerce")
        df["rent_per_ping"] = np.where((area >= 2) & (area <= 300), df["rent"] / area, np.nan)
        variants = {}
        for t in RENT_TYPES:
            sub = df if t == "全部" else df[df["property_type"] == t]
            variants[t] = by_district(sub, stats_rent)
        block = {"fields": RENT_FIELDS, "variants": variants}
        if cov:
            df["road"] = df["address"].map(road_of)
            roads = df.dropna(subset=["road", "rent_per_ping"]).assign(
                sub_key=lambda d: d["city"] + "|" + d["district"] + "|" + d["road"])
            comm = df[(df["community_name"].fillna("").str.len() > 0)].dropna(subset=["rent_per_ping"])
            comm = comm.assign(sub_key=lambda d: d["city"] + "|" + d["district"] + "|" + d["community_name"])
            block["roads"] = sub_stats(roads, ["rent_per_ping", "rent"])
            block["comms"] = sub_stats(comm, ["rent_per_ping", "rent"])
            block["subFields"] = ["n", "medPing", "meanPing", "med", "mean"]
    else:
        per_ping = df["price_unit_display"].eq("萬/坪")
        df["price_mid"] = np.where(per_ping, (df["unit_price_min_wan"] + df["unit_price_max_wan"]) / 2, np.nan)
        block = {"fields": NEWDEV_FIELDS, "districts": by_district(df, stats_newdev)}
    block["cityRows"] = cities
    return block, incomplete


PREFIX = {"resale": "resales", "rent": "rentals", "newdev": "new_developments"}
TAG = {"resale": "resales", "rent": "rentals", "newdev": "newdev"}


def build_stats(date, input_dir, legacy_usual=None):
    out = {"date": date, "datasets": {}, "incomplete": {}, "mode": {}}
    for name, prefix in PREFIX.items():
        df = read_csvs(input_dir, prefix, date)
        if df is None:
            continue
        cov = read_coverage(input_dir, TAG[name], date)
        usual = (legacy_usual or {}).get(name, {})
        block, incomplete = aggregate_dataset(name, df, cov, usual)
        out["datasets"][name] = block
        out["incomplete"][name] = incomplete
        out["mode"][name] = "full" if cov else "capped"
        if cov:
            out.setdefault("coverage", {})[name] = cov
    return out


def write_stats(stats):
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    p = STATS_DIR / f"{stats['date']}.json"
    p.write_text(json.dumps(stats, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return p


def legacy_city_usual(raw_dir):
    """Median per-city row count across the old capped snapshots, per dataset."""
    usual = {}
    for name, prefix in PREFIX.items():
        counts = {}
        for f in sorted(glob.glob(str(Path(raw_dir) / f"{prefix}_*.csv"))):
            d = pd.read_csv(f, usecols=["city"])
            counts[f] = d["city"].value_counts()
        if counts:
            usual[name] = pd.DataFrame(counts).fillna(0).median(axis=1).to_dict()
    return usual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--input-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--backfill", action="store_true", help="aggregate every old snapshot in data/raw")
    args = ap.parse_args()

    if args.backfill:
        raw = Path(args.input_dir)
        usual = legacy_city_usual(raw)
        dates = sorted({re.search(r"_(\d{4}-\d{2}-\d{2})\.csv$", f).group(1)
                        for f in glob.glob(str(raw / "*_*.csv"))
                        if re.search(r"_(\d{4}-\d{2}-\d{2})\.csv$", f)})
        for d in dates:
            p = write_stats(build_stats(d, raw, usual))
            print(f"{d}: {p.name} ({p.stat().st_size / 1e3:.0f} KB)")
        return
    if not args.date:
        sys.exit("--date is required unless --backfill")
    stats = build_stats(args.date, args.input_dir)
    p = write_stats(stats)
    print(f"Wrote {p} ({p.stat().st_size / 1e3:.0f} KB); modes={stats['mode']}; incomplete={stats['incomplete']}")


if __name__ == "__main__":
    main()
