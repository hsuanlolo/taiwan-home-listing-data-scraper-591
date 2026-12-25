"""Economy-wide monthly series (政府資料開放授權條款第1版).

  國發會 景氣指標及燈號 (data.gov.tw/dataset/6099): TAIEX, M1B, leading index, signal score
  中央銀行 重貼現率 (cpx.cbc.gov.tw, EG2AM01)

Files go to data/raw/macro/ (not in git) and are downloaded again on every call to download(),
because the indicator history is revised each month.
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "macro"
NDC = "https://data.gov.tw/api/v2/rest/dataset/6099"
CBC = "https://cpx.cbc.gov.tw/API/DataAPI/Get?FileName=EG2AM01"
HEADERS = {"User-Agent": "591-data-pipeline"}
NAMES = ["股價指數近 1 年漲幅", "股價指數近 3 年漲幅", "M1B 年增率", "領先指標近 1 年變化", "景氣對策信號分數",
         "重貼現率", "重貼現率近 1 年變化"]


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    url = requests.get(NDC, headers=HEADERS, timeout=60).json()["result"]["distribution"][0]["resourceDownloadUrl"]
    archive = zipfile.ZipFile(io.BytesIO(requests.get(url, headers=HEADERS, timeout=180).content))
    for name in ("景氣指標與燈號.csv", "領先指標構成項目.csv"):
        (RAW / name).write_bytes(archive.read(name))
    rows = requests.get(CBC, headers=HEADERS, timeout=120).json()["data"]["dataSets"]
    pd.DataFrame([(r[0].replace("M", ""), r[1]) for r in rows], columns=["Date", "rate"]).to_csv(
        RAW / "rate.csv", index=False)


def load():
    """One row per month (index "YYYYMM") with the variables in NAMES."""
    if not (RAW / "rate.csv").exists():
        download()
    read = lambda name: pd.read_csv(RAW / name, encoding="utf-8-sig", dtype={"Date": str}).set_index("Date")
    signal = read("景氣指標與燈號.csv").apply(pd.to_numeric, errors="coerce")
    parts = read("領先指標構成項目.csv").apply(pd.to_numeric, errors="coerce")
    rate = read("rate.csv")["rate"].apply(pd.to_numeric, errors="coerce")
    stock = parts["股價指數(Index1966=100)"]
    m1b = parts["貨幣總計數M1B(百萬元)"]
    lead = signal["領先指標不含趨勢指數"]
    out = pd.DataFrame({
        NAMES[0]: stock / stock.shift(12) - 1,
        NAMES[1]: stock / stock.shift(36) - 1,
        NAMES[2]: m1b / m1b.shift(12) - 1,
        NAMES[3]: lead / lead.shift(12) - 1,
        NAMES[4]: signal["景氣對策信號綜合分數"],
    })
    rate = rate.reindex(out.index).ffill()
    out[NAMES[5]] = rate
    out[NAMES[6]] = rate - rate.shift(12)
    return out


def at_quarter(table, year, quarter):
    """The values at the end of a quarter (quarter 0-3), or the latest ones published before it."""
    return table.ffill().loc[:f"{year}{quarter * 3 + 3:02d}"].iloc[-1].to_numpy(float)


if __name__ == "__main__":
    download()
    print(f"macro series to {load().index[-1]}")
