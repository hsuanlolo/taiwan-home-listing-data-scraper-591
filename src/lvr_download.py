"""Download 實價登錄 open data (內政部, 政府資料開放授權條款第1版).

Quarterly archives hold everything registered in that quarter. The current batch
(published on the 1st, 11th and 21st) covers the part of the open quarter that has
no archive yet. Archives are stored unextracted in data/raw/lvr/.
"""
import argparse
import datetime
import io
import time
import zipfile
from pathlib import Path

import requests

BASE = "https://plvr.land.moi.gov.tw"
FIRST_SEASON = (103, 1)  # 2014 Q1
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "lvr"
DELAY = 3


def seasons(today):
    """ROC-calendar seasons from FIRST_SEASON up to the last finished quarter."""
    y, q = FIRST_SEASON
    end = (today.year - 1911, (today.month - 1) // 3 + 1)
    while (y, q) < end:
        yield f"{y}S{q}"
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)


def fetch(url, dest):
    """Save one archive; returns False when the server has no valid zip for it."""
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=180, headers={"User-Agent": "tw-home-listing-stats/1.0"})
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                if z.testzip() is not None or not any(n.endswith("_lvr_land_a.csv") for n in z.namelist()):
                    return False
            dest.write_bytes(r.content)
            return True
        except (requests.RequestException, zipfile.BadZipFile) as e:
            print(f"  attempt {attempt + 1} failed: {e}")
            time.sleep(DELAY * (attempt + 2))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recent", type=int, default=0, help="only the newest N seasons (0 = all)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = list(seasons(datetime.date.today()))
    if args.recent:
        wanted = wanted[-args.recent:]
    failed = []
    for s in wanted:
        dest = OUT / f"{s}.zip"
        if dest.exists():
            continue
        ok = fetch(f"{BASE}/DownloadSeason?season={s}&type=zip&fileName=lvr_landcsv.zip", dest)
        print(f"{s}: {f'{dest.stat().st_size / 1e6:.1f} MB' if ok else 'not available'}", flush=True)
        if not ok:
            failed.append(s)
        time.sleep(DELAY)
    # Batches published on the 1st, 11th and 21st fill the gap until the next quarterly file exists.
    today = datetime.date.today()
    have = [p.stem for p in OUT.glob("*S[1-4].zip")]
    if have:
        y, q = max((int(x.split("S")[0]), int(x.split("S")[1])) for x in have)
        day = datetime.date(y + 1911 + (q == 4), q * 3 % 12 + 1, 1)  # first day after that quarter
        while day <= today:
            dest = OUT / f"batch-{day:%Y%m%d}.zip"
            if not dest.exists():
                ok = fetch(f"{BASE}/DownloadHistory?type=history&fileName={day:%Y%m%d}", dest)
                print(f"batch {day}: {'ok' if ok else 'not available'}", flush=True)
                time.sleep(DELAY)
            day = day.replace(day=day.day + 10) if day.day < 21 else (day.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
    cur = OUT / f"current-{today:%Y%m%d}.zip"
    if not fetch(f"{BASE}/Download?type=zip&fileName=lvr_landcsv.zip", cur):
        failed.append("current")
    # the newest season may not be released yet in the first days of a quarter
    if [f for f in failed if f != wanted[-1]]:
        raise SystemExit(f"download failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
