#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
water_overlap_list.py
ag4933@rit.edu

Create a CSV of all underfly events with key attributes.
"""

import csv
import time
from datetime import datetime, timedelta
from typing import Iterator, Tuple, Optional

import ee
import pandas as pd

# USER CONFIG
#PROJECT_ID = "ee-landsat-472417"

DATE_START = "2021-11-11"
DATE_END = "2021-11-17"

REGION_WKT = None
REQUIRE_SAME_WRS = False
UNDERFLY_MAX_MINUTES_DIFF = 10

MIN_OVERLAP_AREA_KM2 = 1.0

MIN_OVERLAP_FRAC_L9 = 0.70
MAX_CLOUD_PCT = 50.0
MIN_WATER_PCT = 40.0

REQUIRE_L2SP = True

OUTPUT_CSV = "L7_L8_overlaps.csv"

PAGE_SIZE = 100
MAX_RETRIES = 8
PAGE_SLEEP_S = 0.35


def init_ee():
    try:
        ee.Initialize(project="ee-landsat-472417")
    except Exception:
        ee.Authenticate()
        ee.Initialize(project="ee-landsat-472417")


def getinfo_retry(obj, what: str = "call"):
    delay = 1.5
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return obj.getInfo()
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"{what} failed after {MAX_RETRIES} retries: {e}")
            time.sleep(delay)
            delay *= 1.8


def day_chunks(start_iso: str, end_iso: Optional[str]) -> Iterator[Tuple[datetime, datetime]]:
    start_dt = datetime.strptime(start_iso, "%Y-%m-%d")
    end_dt = datetime.strptime(end_iso, "%Y-%m-%d") if end_iso else datetime.utcnow()

    cur = start_dt
    while cur <= end_dt:
        nxt = cur + timedelta(days=1)
        yield cur, nxt
        cur = nxt


def collections(day_start: ee.Date, day_end: ee.Date) -> Tuple[ee.ImageCollection, ee.ImageCollection]:
    props = [
        "LANDSAT_PRODUCT_ID",
        "system:index", "system:time_start",
        "WRS_PATH", "WRS_ROW",
    ]
    region = ee.Geometry(REGION_WKT) if REGION_WKT else None

    def keep_meta_and_qa(img):
        return img.select(["QA_PIXEL"]).copyProperties(img, props)

    L8 = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
          .merge(ee.ImageCollection("LANDSAT/LC08/C02/T2_L2"))
          .filterDate(day_start, day_end)
          .map(keep_meta_and_qa))

    L9 = (ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
          .merge(ee.ImageCollection("LANDSAT/LC09/C02/T2_L2"))
          .filterDate(day_start, day_end)
          .map(keep_meta_and_qa))

    if REQUIRE_L2SP:
        # This is the correct EE way (no map-to-null):
        L8 = L8.filter(ee.Filter.stringContains("LANDSAT_PRODUCT_ID", "_L2SP_"))
        L9 = L9.filter(ee.Filter.stringContains("LANDSAT_PRODUCT_ID", "_L2SP_"))

    if region:
        L8 = L8.filterBounds(region)
        L9 = L9.filterBounds(region)

    return L8, L9


def build_water_image_latest() -> ee.Image:
    coll = (ee.ImageCollection("MODIS/006/MOD44W")
            .select("water_mask")
            .sort("system:time_start", False))
    return ee.Image(coll.first()).select("water_mask")


def _clear_mask_from_qa(img: ee.Image) -> ee.Image:
    qa = img.select("QA_PIXEL")
    cloud_bits = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
    bad = qa.bitwiseAnd(cloud_bits).neq(0)
    return bad.Not().rename("clear")  # 1 clear, 0 bad


def build_underfly_fc_for_day(L8: ee.ImageCollection, L9: ee.ImageCollection, water_img: ee.Image) -> ee.FeatureCollection:
    spatial = ee.Filter.intersects(leftField=".geo", rightField=".geo", maxError=1)
    max_dt = ee.Filter.maxDifference(
        difference=UNDERFLY_MAX_MINUTES_DIFF * 60 * 1000,
        leftField="system:time_start",
        rightField="system:time_start"
    )
    join_filter = ee.Filter.And(spatial, max_dt)

    if REQUIRE_SAME_WRS:
        join_filter = ee.Filter.And(
            join_filter,
            ee.Filter.equals(leftField="WRS_PATH", rightField="WRS_PATH"),
            ee.Filter.equals(leftField="WRS_ROW", rightField="WRS_ROW"),
        )

    paired = ee.FeatureCollection(ee.Join.inner().apply(L8, L9, join_filter))

    def to_overlap_feat(f):
        f = ee.Feature(f)
        l8 = ee.Image(f.get("primary"))
        l9 = ee.Image(f.get("secondary"))

        g8 = l8.geometry()
        g9 = l9.geometry()
        inter = g8.intersection(g9, 1)

        inter_area = inter.area(1)
        l8_area = g8.area(1)
        l9_area = g9.area(1)
        union_area = l8_area.add(l9_area).subtract(inter_area)

        overlap_frac_l8 = inter_area.divide(l8_area)
        overlap_frac_l9 = inter_area.divide(l9_area)
        overlap_pct_union = inter_area.divide(union_area).multiply(100)

        abs_dt_min = ee.Number(l9.get("system:time_start")).subtract(
            ee.Number(l8.get("system:time_start"))
        ).abs().divide(1000 * 60)

        feat = ee.Feature(None, {
            "l8_id": l8.get("LANDSAT_PRODUCT_ID"),
            "l9_id": l9.get("LANDSAT_PRODUCT_ID"),
            "l8_idx": l8.get("system:index"),
            "l9_idx": l9.get("system:index"),
            "l8_path": l8.get("WRS_PATH"),
            "l8_row":  l8.get("WRS_ROW"),
            "l9_path": l9.get("WRS_PATH"),
            "l9_row":  l9.get("WRS_ROW"),
            "l8_time_start": ee.Date(l8.get("system:time_start")).format("YYYY-MM-dd HH:mm"),
            "l9_time_start": ee.Date(l9.get("system:time_start")).format("YYYY-MM-dd HH:mm"),
            "abs_dt_minutes": abs_dt_min,

            "overlap_area_km2": inter_area.divide(1e6),
            "overlap_frac_of_l8": overlap_frac_l8,
            "overlap_frac_of_l9": overlap_frac_l9,
            "overlap_pct_of_union": overlap_pct_union,

            "inter_geom": inter,
        })

        key = ee.String(feat.get("l8_idx")).cat("_").cat(ee.String(feat.get("l9_idx")))

        return feat.set("pair_key", key).set("primary", l8).set("secondary", l9)

    fc = ee.FeatureCollection(paired.map(to_overlap_feat)).distinct(["pair_key"])
    fc = fc.filter(ee.Filter.gte("overlap_area_km2", MIN_OVERLAP_AREA_KM2))
    fc = fc.filter(ee.Filter.gte("overlap_frac_of_l9", MIN_OVERLAP_FRAC_L9))


    def add_cloud_water(f):
        f = ee.Feature(f)
        l8 = ee.Image(f.get("primary"))
        l9 = ee.Image(f.get("secondary"))
        inter = ee.Geometry(f.get("inter_geom"))

        clear8 = _clear_mask_from_qa(l8).rename("clear8")
        clear9 = _clear_mask_from_qa(l9).rename("clear9")

        # water==1 in MOD44W
        water = water_img.eq(1).rename("water")

        # Clear means at 30m; water at 250m. Reduce separately but safely.
        s_clear = ee.Image.cat([clear8, clear9]).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=inter,
            scale=30,
            maxPixels=1e9,
            bestEffort=True
        )

        s_water = water.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=inter,
            scale=250,
            maxPixels=1e9,
            bestEffort=True
        )

        clear8_mean = ee.Number(s_clear.get("clear8"))
        clear9_mean = ee.Number(s_clear.get("clear9"))
        water_mean = ee.Number(s_water.get("water"))

        # If any are null, set impossible sentinel values so later filters drop them.
        # (This avoids returning null from map, which causes your crash.)
        cloud8_pct = ee.Number(ee.Algorithms.If(
            clear8_mean, ee.Number(1).subtract(clear8_mean).multiply(100), 9999
        ))
        cloud9_pct = ee.Number(ee.Algorithms.If(
            clear9_mean, ee.Number(1).subtract(clear9_mean).multiply(100), 9999
        ))
        water_pct = ee.Number(ee.Algorithms.If(
            water_mean, water_mean.multiply(100), -9999
        ))

        return f.set({
            "cloud_pct_l8_overlap": cloud8_pct,
            "cloud_pct_l9_overlap": cloud9_pct,
            "water_pct_mod44w": water_pct
        })

    fc = ee.FeatureCollection(fc.map(add_cloud_water))

    # Final filters
    fc = fc.filter(ee.Filter.lte("cloud_pct_l8_overlap", MAX_CLOUD_PCT))
    fc = fc.filter(ee.Filter.lte("cloud_pct_l9_overlap", MAX_CLOUD_PCT))
    fc = fc.filter(ee.Filter.gte("water_pct_mod44w", MIN_WATER_PCT))

    fc = fc.select([
        "l8_id", "l9_id", "l8_idx", "l9_idx",
        "l8_path", "l8_row", "l9_path", "l9_row",
        "l8_time_start", "l9_time_start",
        "abs_dt_minutes",
        "overlap_area_km2",
        "overlap_frac_of_l8", "overlap_frac_of_l9", "overlap_pct_of_union",
        "cloud_pct_l8_overlap", "cloud_pct_l9_overlap",
        "water_pct_mod44w",
        "pair_key"
    ])

    return fc


HEADER = [
    "l8_id", "l9_id", "l8_idx", "l9_idx",
    "l8_path", "l8_row", "l9_path", "l9_row",
    "l8_time_start", "l9_time_start",
    "abs_dt_minutes",
    "overlap_area_km2",
    "overlap_frac_of_l8", "overlap_frac_of_l9", "overlap_pct_of_union",
    "cloud_pct_l8_overlap", "cloud_pct_l9_overlap",
    "water_pct_mod44w",
]


def write_fc_append(fc: ee.FeatureCollection, writer: csv.writer) -> int:
    total_written = 0
    offset = 0

    while True:
        try:
            page_fc = ee.FeatureCollection(fc.toList(PAGE_SIZE, offset))
            page = page_fc.toList(PAGE_SIZE)
            feats = getinfo_retry(page, "page fetch")
        except Exception as e:
            time.sleep(2.5)
            continue

        if not feats:
            break

        for feat in feats:
            p = feat.get("properties", {})

            def ffloat(x):
                return float(x) if x is not None else None

            writer.writerow([
                p.get("l8_id"), p.get("l9_id"), p.get("l8_idx"), p.get("l9_idx"),
                p.get("l8_path"), p.get("l8_row"), p.get("l9_path"), p.get("l9_row"),
                p.get("l8_time_start"), p.get("l9_time_start"),
                ffloat(p.get("abs_dt_minutes")),
                ffloat(p.get("overlap_area_km2")),
                ffloat(p.get("overlap_frac_of_l8")),
                ffloat(p.get("overlap_frac_of_l9")),
                ffloat(p.get("overlap_pct_of_union")),
                ffloat(p.get("cloud_pct_l8_overlap")),
                ffloat(p.get("cloud_pct_l9_overlap")),
                ffloat(p.get("water_pct_mod44w")),
            ])
            total_written += 1

        offset += len(feats)
        time.sleep(PAGE_SLEEP_S)

    return total_written


def main():
    init_ee()
    water_img = build_water_image_latest()

    grand_total = 0
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)

        for d_start_dt, d_end_dt in day_chunks(DATE_START, DATE_END):
            d_start = ee.Date(d_start_dt.strftime("%Y-%m-%d"))
            d_end = ee.Date(d_end_dt.strftime("%Y-%m-%d"))

            L8, L9 = collections(d_start, d_end)

            try:
                l8n = getinfo_retry(L8.size(), "L8.size")
                l9n = getinfo_retry(L9.size(), "L9.size")
            except Exception:
                l8n, l9n = -1, -1
            print(f"[{d_start_dt.date()}] L8 scenes={l8n} | L9 scenes={l9n}")

            try:
                fc = build_underfly_fc_for_day(L8, L9, water_img)

                written = write_fc_append(fc, writer)
                grand_total += written
                print(f"[{d_start_dt.date()}] wrote={written} | cumulative={grand_total}")

            except Exception as e:
                print(f"[{d_start_dt.date()}] ERROR: {e}")
                continue

    print(f"Done. Wrote {grand_total} rows to {OUTPUT_CSV}")

    try:
        df = pd.read_csv(OUTPUT_CSV)
        print(df.head(min(10, len(df))))
    except Exception:
        pass


if __name__ == "__main__":
    main()
