"""Monthly population data from 內政部戶政司 (政府資料開放授權條款第1版), by village.

  遷入遷出統計表  data.gov.tw/dataset/77144  every month since 2018-01
  村里戶數人口    data.gov.tw/dataset/77132  quarter-end months only (a stock, not a flow)

Files go to data/raw/population/ (not in git); months already there are skipped.
Summed to districts of the six cities:
  load() -> {(city, district): {"YYYYMM" (AD): {"households", "people", "adults_25_44",
                                                "moved_in", "moved_out"}}}
"""
import re
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "population"
API = "https://data.gov.tw/api/v2/rest/dataset/{}"
SETS = {"migration": ("77144", None), "households": ("77132", ("03", "06", "09", "12"))}
CITIES = ("台北市", "新北市", "桃園市", "台中市", "台南市", "高雄市")
HEADERS = {"User-Agent": "591-data-pipeline"}


def fetch(url, tries=5):
    """The server drops connections now and then; wait a little longer each time."""
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=180)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(10 * (attempt + 1))


def download():
    for name, (dataset, months) in SETS.items():
        folder = RAW / name
        folder.mkdir(parents=True, exist_ok=True)
        meta = requests.get(API.format(dataset), headers=HEADERS, timeout=60).json()["result"]
        files = {}
        for item in meta["distribution"]:
            m = re.match(r"\s*(\d{3})(\d{2})", str(item.get("resourceDescription")))
            if m and (months is None or m[2] in months):
                files.setdefault(f"{int(m[1]) + 1911}{m[2]}", item["resourceDownloadUrl"])
        new = 0
        for month, url in sorted(files.items()):
            path = folder / f"{month}.csv"
            if path.exists():
                continue
            path.write_bytes(fetch(url))  # only complete downloads are written
            new += 1
            time.sleep(1.5)
        print(f"{name}: {len(files)} months listed, {new} downloaded", flush=True)


def read(path):
    """District totals of one monthly file: index (city, district), numeric columns summed."""
    t = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    place = t["區域別"].fillna("").str.replace("臺", "台").str.replace(r"\s", "", regex=True)
    # 三民 and 鳳山 in 高雄 were each two registration offices (一, 二) until mid 2020
    t = t.assign(city=place.str[:3], district=place.str[3:].str.replace(r"^(三民|鳳山)[一二]$", r"\1區", regex=True))
    return t[t["city"].isin(CITIES)]


def load():
    out = {}
    number = lambda t, cols: t[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    for path in sorted((RAW / "migration").glob("*.csv")):
        t = read(path)
        # moves inside the same district are counted as 住址變更, not here
        t = t.assign(moved_in=number(t, ["遷入人數_合計_男", "遷入人數_合計_女"]),
                     moved_out=number(t, ["遷出人數_合計_男", "遷出人數_合計_女"]))
        for key, row in t.groupby(["city", "district"])[["moved_in", "moved_out"]].sum().iterrows():
            out.setdefault(key, {}).setdefault(path.stem, {}).update(row.to_dict())
    for path in sorted((RAW / "households").glob("*.csv")):
        t = read(path)
        ages = [f"{a}歲-{s}" for a in range(25, 45) for s in "男女"]
        t = t.assign(households=number(t, ["戶數"]), people=number(t, ["人口數"]), adults_25_44=number(t, ages))
        cols = ["households", "people", "adults_25_44"]
        for key, row in t.groupby(["city", "district"])[cols].sum().iterrows():
            out.setdefault(key, {}).setdefault(path.stem, {}).update(row.to_dict())
    return out


if __name__ == "__main__":
    download()
