"""
fortyguard_integration.py

Wraps FortyGuard's Temperature API for Heatline's use case: a single work
SITE (small polygon, likely smaller than one 60m tile — same problem the
FortyGuard parcel notebook solves), not a citywide AOI.

Reuses the same area-weighted-clip approach as their
parcel_site_due_diligence.ipynb notebook, since a job site behaves like a
small parcel: the temperature snapshot is nearly flat at this scale, but
exceedance/persistence (duration) carries the real signal.

Requires: pip install fortyguard-client shapely python-dotenv
(or vendor the `fortyguard/` package from the Quickstart repo directly —
recommended, since it already implements the submit-then-poll pattern
correctly and is MIT licensed.)
"""

import os
from typing import Optional
from shapely.geometry import shape, mapping, Polygon

from heat_reasoning import OSHA_HIGH_C, SiteAssessment

# Vendor this from FortyGuard-Tech/temperature-api-quickstart/fortyguard/
# (copy the fortyguard/ folder into this backend directory before running)
from fortyguard import FortyGuardClient


def _buffer_point_to_polygon(lat: float, lon: float, buffer_m: int = 200) -> dict:
    """
    A work site is often a point (a delivery stop, a small lot) rather than
    a surveyed polygon. Build a small square AOI around it, same idea as the
    parcel notebook's BUFFER_M ring, just simpler since we don't have a real
    boundary to start from.

    Uses a local equirectangular approximation — accurate to well under a
    metre at this scale, same justification the FortyGuard notebook gives
    for avoiding a full projection library dependency.
    """
    import math
    deg_lat = buffer_m / 111_320.0
    deg_lon = buffer_m / (111_320.0 * math.cos(math.radians(lat)))

    coords = [
        [lon - deg_lon, lat - deg_lat],
        [lon + deg_lon, lat - deg_lat],
        [lon + deg_lon, lat + deg_lat],
        [lon - deg_lon, lat + deg_lat],
        [lon - deg_lon, lat - deg_lat],
    ]
    return {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [coords]},
        }],
    }


def _area_weighted_clip(polys_and_values: list[tuple], site_poly: Polygon) -> Optional[float]:
    """Same method as the FortyGuard notebook's clip_to_parcel() — area-weighted
    mean over every tile the site boundary overlaps, weighted by overlap area."""
    num = den = 0.0
    for poly, value in polys_and_values:
        if value is None:
            continue
        inter = poly.intersection(site_poly)
        if inter.is_empty:
            continue
        w = inter.area
        if w <= 0:
            continue
        num += w * float(value)
        den += w
    return None if den == 0 else num / den


def fetch_site_assessment(
    client: FortyGuardClient,
    site_name: str,
    latitude: float,
    longitude: float,
    work_date: str,
    planned_start_hour: int,
    planned_end_hour: int,
    work_type: str,
    crew_size: int,
    window_start: str,
    window_end: str,
    granularity_m: int = 60,
) -> SiteAssessment:
    """
    Fetches everything Heatline's reasoning layer needs for one site:
      1. Daily tcm snapshot (peak/mean temperature, area-weighted to the site)
      2. Exceedance + persistence over the work window, at OSHA_HIGH_C
      3. Environmental parameters (apparent temperature series, wet-bulb peak)

    Mirrors the FortyGuard parcel notebook's Steps 3, 4, 5, and 8 — just
    retargeted from "parcel due diligence" to "crew schedule safety."
    """
    aoi_fc = _buffer_point_to_polygon(latitude, longitude)
    site_point = shape(aoi_fc["features"][0]["geometry"]).centroid  # simplified site geometry
    # For a real deployment, take an actual site boundary if the supervisor has one;
    # fall back to a small buffered point otherwise (as here).
    site_poly = shape(aoi_fc["features"][0]["geometry"])

    # 1. Daily snapshot (tcm)
    tcm = client.create_heatmap(
        polygon_aoi=aoi_fc, start_date=work_date, start_time="12:00",
        filter_type=3, granularity=granularity_m,
    )
    tcm_features = (tcm.get("result", {}).get("map_data") or {}).get("features", [])
    peak_tiles = [(shape(f["geometry"]), (f.get("properties") or {}).get("max_temperature"))
                  for f in tcm_features]
    mean_tiles = [(shape(f["geometry"]), (f.get("properties") or {}).get("average_temperature"))
                  for f in tcm_features]

    site_peak_c = _area_weighted_clip(peak_tiles, site_poly)
    site_mean_c = _area_weighted_clip(mean_tiles, site_poly)

    # 2. Exceedance + persistence over the work window, at OSHA threshold
    exc = client.create_heatmap(
        polygon_aoi=aoi_fc, start_date=window_start, end_date=window_end,
        filter_type=4, granularity=granularity_m,
        analytic_type="exceedance", threshold=OSHA_HIGH_C, direction="above",
    )
    per = client.create_heatmap(
        polygon_aoi=aoi_fc, start_date=window_start, end_date=window_end,
        filter_type=4, granularity=granularity_m,
        analytic_type="persistence", threshold=OSHA_HIGH_C, direction="above",
    )

    def _clip_analysis(res: dict) -> Optional[float]:
        feats = (res.get("result", {}).get("map_data") or {}).get("features", [])
        pairs = [(shape(f["geometry"]), (f.get("properties") or {}).get("value")) for f in feats]
        return _area_weighted_clip(pairs, site_poly)

    exceedance_hours = _clip_analysis(exc)
    persistence_hours = _clip_analysis(per)

    window_days = _days_between(window_start, window_end) + 1
    window_hours = window_days * 24

    # 3. Environmental parameters — anchor to the site's own peak (per notebook's Step 8)
    env = client.environmental_parameters(
        latitude=latitude, longitude=longitude,
        temperature=float(site_peak_c) if site_peak_c is not None else 30.0,
        start_date=work_date, start_time="12:00", filter_type=3,
        analysis=["apparent_temperature_celsius", "wet_bulb_temperature_celsius",
                  "relative_humidity_percent"],  # 3 params = Basic-tier limit
    )
    loc = (env.get("result", {}).get("locations") or [{}])[0]
    params = loc.get("parameters") or {}
    apparent_series = params.get("apparent_temperature_celsius") or []
    wet_bulb_series = params.get("wet_bulb_temperature_celsius") or []

    wet_bulb_peak_c = max((v for v in wet_bulb_series if v is not None), default=None)
    hot_hour = None
    valid_apparent = [v for v in apparent_series if v is not None]
    if valid_apparent:
        peak_apparent = max(valid_apparent)
        hot_hour = apparent_series.index(peak_apparent)

    return SiteAssessment(
        site_name=site_name, latitude=latitude, longitude=longitude,
        work_date=work_date, planned_start_hour=planned_start_hour,
        planned_end_hour=planned_end_hour, work_type=work_type, crew_size=crew_size,
        site_peak_c=site_peak_c, site_mean_c=site_mean_c,
        exceedance_hours=exceedance_hours, persistence_hours=persistence_hours,
        window_hours=window_hours,
        apparent_temp_series=apparent_series, wet_bulb_peak_c=wet_bulb_peak_c,
        hot_hour=hot_hour,
    )


def _days_between(start: str, end: str) -> int:
    from datetime import date
    y1, m1, d1 = map(int, start.split("-"))
    y2, m2, d2 = map(int, end.split("-"))
    return (date(y2, m2, d2) - date(y1, m1, d1)).days
