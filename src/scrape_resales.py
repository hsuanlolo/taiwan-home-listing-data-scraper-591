#!/usr/bin/env python3
"""
Scrape 591.com.tw resale (中古屋) listings via the BFF JSON API.

API: GET https://bff-house.591.com.tw/v1/web/sale/list
     ?type=2&shType=list&regionid={city}&firstRow={offset}&totalRows={total}

The response embeds both promoted new-development ads (type=8, is_newhouse=1)
and actual resale listings (type="2") in house_list.  We keep only resale rows.

Outputs:
    data/raw/resales_{date}.csv     – raw scraped data
    data/output/591_resales.csv     – deduplicated final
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
    """Scrape all resale listings for one city (every page, resumable)."""
    r = cfg["sale"]

    def walk(tag, extra):
        return paginate_city(
            client, logger, tag=tag, city_name=city_name, region_id=region_id, api=r,
            make_params=lambda i, total: {
                "type": 2, "shType": "list", "regionid": region_id, **extra,
                "firstRow": i * r["items_per_page"], "totalRows": total,
            },
            items_of=lambda inner: inner.get("house_list", inner.get("items", [])),
            id_of=lambda it: it.get("houseid"),
            # promoted new-development ads are embedded in sale results; skip them
            keep=lambda it: not (it.get("is_newhouse") or str(it.get("type")) == "8"),
            page_size=r["items_per_page"], max_pages=r["max_pages"],
        )

    sections = r.get("sections", {}).get(region_id)
    if not sections:
        return walk("resales", {})

    # 591 returns nothing past offset 60,000, so very large cities are walked district
    # by district. Parallel shards split the district list, not the pages.
    shard = os.environ.get("SCRAPE_SHARD", "0/1")
    k, n = (int(x) for x in shard.split("/"))
    city_total = int((client.get_json(
        r["api_base"], r["api_path"],
        params={"type": 2, "shType": "list", "regionid": region_id, "firstRow": 0, "totalRows": 0},
        referer=r["referer"], origin=r["origin"]).get("data") or {}).get("total") or 0)
    items, seen, missed, aborted = [], set(), [], False
    os.environ["SCRAPE_SHARD"] = "0/1"
    try:
        for sec in sections[k::n]:
            got, st = walk(f"resales_sec{sec}", {"section": sec})
            missed += st["missed"]
            aborted = aborted or st["aborted"]
            for it in got:
                if it.get("houseid") not in seen:
                    seen.add(it.get("houseid"))
                    items.append(it)
    finally:
        os.environ["SCRAPE_SHARD"] = shard
    return items, {"total": city_total, "got": len(items), "missed": missed, "aborted": aborted}


def normalize_resale(item: dict) -> dict:
    """Transform a raw API item into a flat row."""
    floor, total_floors = parse_floor(item.get("floor", ""))
    room_info = parse_room_str(item.get("room", ""))
    posted = parse_posttime(item.get("posttime"))
    scrape = today_str()

    tags = item.get("tag", [])
    if not isinstance(tags, list):
        tags = []

    # price is in 萬 (ten-thousands TWD)
    price_wan = normalize_price(item.get("price"))
    total_price = price_wan * 10000 if price_wan else None

    unitprice_raw = item.get("unitprice")
    unit_price = normalize_price(unitprice_raw)

    return {
        "listing_id": item.get("houseid"),
        "listing_type": "resale",
        "title": item.get("title", ""),
        "city": item.get("_city_name", item.get("region_name", "")),
        "region_id": item.get("_region_id", item.get("region_id")),
        "district": item.get("section_name", ""),
        "section_id": item.get("section_id"),
        "address": (item.get("address") or "").replace("\\u002F", "/"),
        "total_price_wan": price_wan,
        "total_price": total_price,
        "show_price": item.get("showprice", ""),
        "unit_price_wan_per_ping": unit_price,
        "unit_price_display": (item.get("unit_price") or "").replace("\\u002F", "/"),
        "price_has_carport": item.get("price_has_carport"),
        "area_ping": normalize_area(item.get("area")),
        "main_area_ping": normalize_area(item.get("mainarea")),
        "floor": floor,
        "total_floors": total_floors,
        "floor_display": (item.get("floor") or "").replace("\\u002F", "/"),
        "rooms": room_info["rooms"],
        "living_rooms": room_info["living_rooms"],
        "bathrooms": room_info["bathrooms"],
        "room_display": item.get("room", ""),
        "property_type": item.get("kind_name", ""),
        "property_type_code": item.get("kind"),
        "building_shape": item.get("shape_name", ""),
        "building_age": item.get("houseage"),
        "building_age_display": item.get("showhouseage", ""),
        "has_carport": bool(item.get("has_carport")),
        "cart_model": item.get("cartmodel", ""),
        "community_name": item.get("community_name", ""),
        "community_link": item.get("community_link", ""),
        "lister_name": item.get("nick_name", ""),
        "lister_type_code": item.get("housetype"),
        "sale_type": item.get("saletype"),
        "is_down_price": bool(item.get("is_down_price")),
        "posted_date": posted,
        "scrape_date": scrape,
        "days_on_market": (
            (datetime.strptime(scrape, "%Y-%m-%d") - datetime.strptime(posted, "%Y-%m-%d")).days
            if posted else None
        ),
        "browse_count": item.get("browsenum"),
        "listing_url": f"https://sale.591.com.tw/home/house/detail/2/{item.get('houseid', '')}.html",
        "photo_url": (item.get("photo_url") or "").replace("\\u002F", "/"),
    }


def main():
    os.chdir(ROOT)
    config = load_config()
    ensure_dirs(config)
    logger = setup_logging("scrape_resales", config["paths"]["log_dir"])
    client = Http591Client(config, logger)

    active_cities, raw_dir, out_dir, suffix = parse_scraper_args(config)
    city_map = config["target_cities"]

    all_rows, problems, coverage = [], [], {}
    for region_id in active_cities:
        city_name = city_map.get(region_id, city_map.get(str(region_id), f"city_{region_id}"))
        logger.info("=== Scraping resales for %s (region=%s) ===", city_name, region_id)
        items, stats = scrape_city(client, config, region_id, city_name, logger)
        coverage[city_name] = {"got": stats["got"], "total": stats["total"]}
        if stats["aborted"] or (stats["total"] and stats["got"] / stats["total"] < 0.98):
            problems.append(f"{city_name}: {stats['got']}/{stats['total']}")
        for item in items:
            try:
                all_rows.append(normalize_resale(item))
            except Exception as exc:
                logger.warning("Normalize error for listing %s: %s", item.get("houseid"), exc)

    df = pd.DataFrame(all_rows)
    if df.empty:
        logger.warning("No resale data collected.")
        return

    df.drop_duplicates(subset=["listing_id"], keep="first", inplace=True)
    logger.info("Total unique resale listings: %d", len(df))

    date = today_str()
    raw_path = raw_dir / f"resales_{date}{suffix}.csv"
    df.to_csv(raw_path, index=False, encoding="utf-8-sig")
    logger.info("Raw data saved to %s", raw_path)

    output_path = out_dir / "591_resales.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Output saved to %s", output_path)

    cov_path = raw_dir / f"coverage_resales_{date}{suffix or '_all'}.json"
    cov_path.write_text(json.dumps(coverage, ensure_ascii=False), encoding="utf-8")
    clear_checkpoints("resales")
    if problems:
        logger.warning("INCOMPLETE cities: %s", "; ".join(problems))
    logger.info("Resale scrape complete: %d listings across %d cities",
                len(df), len(active_cities))


if __name__ == "__main__":
    main()
