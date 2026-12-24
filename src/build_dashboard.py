#!/usr/bin/env python3
"""
Build the self-contained HTML dashboard from the committed weekly stats files.

Input : data/stats/{date}.json   (written by aggregate_stats.py)
Output: data/output/591_dashboard.html
"""

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
STATS_DIR = ROOT / "data" / "stats"
FIRST_MONDAY = dt.date.fromisocalendar(2026, 1, 1)  # week index 1 = first week of the 591 data
RECENT_SUB_WEEKS = 12   # road / community detail is embedded for this many latest full weeks
RENT_TYPES = ["全部", "整層住家", "獨立套房", "分租套房", "雅房"]
CITIES_N = 6


def week_index(date):
    """Running week number that keeps counting across years."""
    return (dt.date.fromisoformat(date) - FIRST_MONDAY).days // 7 + 1


def week_info(i):
    start = FIRST_MONDAY + dt.timedelta(weeks=i - 1)
    year, week, _ = start.isocalendar()
    return {"w": i, "year": year, "week": week, "start": start.isoformat(),
            "end": (start + dt.timedelta(days=6)).isoformat()}


def choose_weeks(stats, name):
    """week -> stats file. Prefer the snapshot with the most complete cities, then full mode, then latest."""
    chosen = {}
    for s in stats:
        block = s["datasets"].get(name)
        if not block:
            continue
        w = week_index(s["date"])
        if w < 1:
            continue
        inc = set(s["incomplete"].get(name, []))
        n_ok = len([c for c in block["cityRows"] if c not in inc])
        if n_ok == 0:
            continue
        rank = (n_ok, s["mode"][name] == "full", s["date"])
        if w not in chosen or rank > chosen[w][0]:
            chosen[w] = (rank, s)
    return {w: s for w, (_, s) in chosen.items()}


def main():
    stats = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(STATS_DIR.glob("20*.json"))]
    if not stats:
        sys.exit("No stats found. Run: python src/aggregate_stats.py --backfill")

    datasets = {}
    for name in ("resale", "rent", "newdev"):
        chosen = choose_weeks(stats, name)
        weeks = sorted(chosen)
        full_weeks = [w for w in weeks if chosen[w]["mode"][name] == "full"]
        recent_full = set(full_weeks[-RECENT_SUB_WEEKS:])
        first = chosen[weeks[0]]["datasets"][name]
        d = {
            "fields": first["fields"],
            "dates": {w: chosen[w]["date"] for w in weeks},
            "modes": {w: chosen[w]["mode"][name] for w in weeks},
            "incomplete": {w: chosen[w]["incomplete"].get(name, []) for w in weeks},
        }
        if name == "rent":
            d["data"] = {t: {w: chosen[w]["datasets"][name]["variants"][t] for w in weeks} for t in RENT_TYPES}
        else:
            d["data"] = {w: chosen[w]["datasets"][name]["districts"] for w in weeks}
        sub_fields = next((chosen[w]["datasets"][name]["subFields"] for w in full_weeks
                           if "subFields" in chosen[w]["datasets"][name]), None)
        if sub_fields:
            d["subFields"] = sub_fields
            d["roads"] = {w: chosen[w]["datasets"][name].get("roads", {}) for w in recent_full}
            d["comms"] = {w: chosen[w]["datasets"][name].get("comms", {}) for w in recent_full}
        datasets[name] = d

    last = max(max(d["dates"]) for d in datasets.values())
    weeks = [week_info(i) for i in range(1, max(53, last) + 1)]

    payload = {"weeks": weeks, "rentTypes": RENT_TYPES, "datasets": datasets,
               "generated": dt.date.today().isoformat()}
    lvr = ROOT / "data" / "lvr_stats" / "lvr.json"
    payload["lvr"] = json.loads(lvr.read_text(encoding="utf-8")) if lvr.exists() else None
    fc = ROOT / "data" / "lvr_stats" / "forecast.json"
    payload["forecast"] = json.loads(fc.read_text(encoding="utf-8")) if fc.exists() else None

    tpl = (SRC / "dashboard_template.html").read_text(encoding="utf-8")
    vendor = SRC / "vendor"
    html = (tpl
            .replace("/*__D3__*/", (vendor / "d3.min.js").read_text(encoding="utf-8"))
            .replace("/*__TOPOJSON_CLIENT__*/", (vendor / "topojson-client.min.js").read_text(encoding="utf-8"))
            .replace("/*__TOWNS__*/null", (vendor / "towns-10t.json").read_text(encoding="utf-8"))
            .replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))))

    out_path = ROOT / "data/output/591_dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    summary = {k: f"{len(v['dates'])} weeks ({sum(1 for m in v['modes'].values() if m == 'full')} full)"
               for k, v in datasets.items()}
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB); {summary}")


if __name__ == "__main__":
    main()
