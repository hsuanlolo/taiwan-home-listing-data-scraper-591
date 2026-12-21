#!/usr/bin/env python3
"""
Scrape 591.com.tw rental listings via the BFF JSON API.

API: GET https://bff-house.591.com.tw/v3/web/rent/list
     ?region={city}&firstRow={offset}&totalRows={total}

Outputs:
    data/raw/rentals_{date}.csv     – raw scraped data
    data/output/591_rentals.csv     – deduplicated final
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    Http591Client,
    ensure_dirs,
    load_config,
    normalize_area,
    normalize_price,
    paginate_city,
    clear_checkpoints,
    parse_scraper_args,
    parse_floor,
    parse_posttime,
    parse_room_str,
    setup_logging,
    today_str,
)

ROOT = Path(__file__).resolve().parent.parent


def scrape_city(client, cfg, region_id, city_name, logger):
    """Scrape all rental listings for one city (every page, resumable)."""
    r = cfg["rental"]
    return paginate_city(
        client, logger, tag="rentals", city_name=city_name, region_id=region_id, api=r,
        make_params=lambda i, total: {
            "regionid": region_id, "firstRow": i * r["items_per_page"],
            "totalRows": total, "order": "posttime", "orderType": "desc",
        },
        items_of=lambda inner: inner.get("items", []),
        id_of=lambda it: it.get("id"),
        page_size=r["items_per_page"], max_pages=r["max_pages"],
    )


def _extract_district(address: str) -> str:
    """Extract district name from address like '中山區-南京東路三段259號'."""
    import re
    if not address:
        return ""
    m = re.match(r"(.+?區)", address)
    return m.group(1) if m else ""


def normalize_rental(item: dict) -> dict:
    """Transform a raw API item into a flat row."""
    floor, total_floors = parse_floor(item.get("floor_name", ""))
    room_info = parse_room_str(item.get("room", "") or item.get("layoutStr", ""))
    posted = parse_posttime(item.get("posttime"))
    scrape = today_str()

    tags = item.get("tags", [])
    if not isinstance(tags, list):
        tags = []

    raw_address = (item.get("address") or "").replace("\\u002F", "/")
    district = item.get("section_name") or _extract_district(raw_address)

    return {
        "listing_id": item.get("id"),
        "listing_type": "rental",
        "title": item.get("title", ""),
        "city": item.get("_city_name", ""),
        "region_id": item.get("_region_id"),
        "district": district,
        "sectionid": item.get("sectionid"),
        "address": raw_address,
        "rent": normalize_price(item.get("price")),
        "price_unit": (item.get("price_unit") or "").replace("\\u002F", "/"),
        "area_ping": normalize_area(item.get("area")),
        "area_display": (item.get("area_name") or "").replace("\\u002F", "/"),
        "layout": item.get("layoutStr", ""),
        "floor": floor,
        "total_floors": total_floors,
        "floor_name": (item.get("floor_name") or "").replace("\\u002F", "/"),
        "rooms": room_info["rooms"],
        "living_rooms": room_info["living_rooms"],
        "bathrooms": room_info["bathrooms"],
        "property_type": item.get("kind_name", ""),
        "property_type_code": item.get("kind"),
        "fitment": item.get("fitment_name", ""),
        "community_name": item.get("community_name", ""),
        "role_name": item.get("role_name", ""),
        "has_elevator": "有電梯" in " ".join(tags),
        "allows_cooking": "可開伙" in " ".join(tags),
        "allows_pet": "可養寵物" in " ".join(tags),
        "near_metro": "近捷運" in " ".join(tags),
        "posted_date": posted,
        "scrape_date": scrape,
        "days_on_market": (
            (datetime.strptime(scrape, "%Y-%m-%d") - datetime.strptime(posted, "%Y-%m-%d")).days
            if posted else None
        ),
        "browse_count": item.get("browse_count"),
        "listing_url": item.get("url", ""),
        "photo_url": (item.get("cover") or "").replace("\\u002F", "/"),
    }


def main():
    os.chdir(ROOT)
    config = load_config()
    ensure_dirs(config)
    logger = setup_logging("scrape_rentals", config["paths"]["log_dir"])
    client = Http591Client(config, logger)

    active_cities, raw_dir, out_dir, suffix = parse_scraper_args(config)
    city_map = config["target_cities"]

    all_rows, problems, coverage = [], [], {}
    for region_id in active_cities:
        city_name = city_map.get(region_id, city_map.get(str(region_id), f"city_{region_id}"))
        logger.info("=== Scraping rentals for %s (region=%s) ===", city_name, region_id)
        items, stats = scrape_city(client, config, region_id, city_name, logger)
        coverage[city_name] = {"got": stats["got"], "total": stats["total"]}
        if stats["aborted"] or (stats["total"] and stats["got"] / stats["total"] < 0.98):
            problems.append(f"{city_name}: {stats['got']}/{stats['total']}")
        for item in items:
            try:
                all_rows.append(normalize_rental(item))
            except Exception as exc:
                logger.warning("Normalize error for listing %s: %s", item.get("id"), exc)

    df = pd.DataFrame(all_rows)
    if df.empty:
        logger.warning("No rental data collected.")
        return

    df.drop_duplicates(subset=["listing_id"], keep="first", inplace=True)
    logger.info("Total unique rental listings: %d", len(df))

    date = today_str()
    raw_path = raw_dir / f"rentals_{date}{suffix}.csv"
    df.to_csv(raw_path, index=False, encoding="utf-8-sig")
    logger.info("Raw data saved to %s", raw_path)

    output_path = out_dir / "591_rentals.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Output saved to %s", output_path)

    cov_path = raw_dir / f"coverage_rentals_{date}{suffix or '_all'}.json"
    cov_path.write_text(json.dumps(coverage, ensure_ascii=False), encoding="utf-8")
    clear_checkpoints("rentals")
    if problems:
        logger.warning("INCOMPLETE cities: %s", "; ".join(problems))
    logger.info("Rental scrape complete: %d listings across %d cities",
                len(df), len(active_cities))


if __name__ == "__main__":
    main()
