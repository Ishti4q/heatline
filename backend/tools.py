"""
tools.py

Granular, individually-callable wrappers around FortyGuard endpoints.
Unlike fortyguard_integration.py's fetch_site_assessment() (which always
calls everything in a fixed order), these are meant to be offered to the
LLM as tools it can choose to call or skip -- this is what makes Heatline
an actual agent for the Agentic track, not a fixed pipeline with an AI
summary bolted on the end.
"""

from shapely.geometry import shape, Polygon
from heat_reasoning import OSHA_HIGH_C


def _buffer_point_to_polygon(lat: float, lon: float, buffer_m: int = 200) -> dict:
    import math
    deg_lat = buffer_m / 111_320.0
    deg_lon = buffer_m / (111_320.0 * math.cos(math.radians(lat)))
    coords = [
        [lon - deg_lon, lat - deg_lat], [lon + deg_lon, lat - deg_lat],
        [lon + deg_lon, lat + deg_lat], [lon - deg_lon, lat + deg_lat],
        [lon - deg_lon, lat - deg_lat],
    ]
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {},
                       "geometry": {"type": "Polygon", "coordinates": [coords]}}],
    }


def _area_weighted_clip(polys_and_values, site_poly: Polygon):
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


class FortyGuardTools:
    """Holds the live client + site geometry, exposes tool methods the
    agent loop can call by name."""

    def __init__(self, client, latitude: float, longitude: float):
        self.client = client
        self.lat = latitude
        self.lon = longitude
        self.aoi_fc = _buffer_point_to_polygon(latitude, longitude)
        self.site_poly = shape(self.aoi_fc["features"][0]["geometry"])

    def get_daily_temperature_snapshot(self, date: str) -> dict:
        """Peak and mean temperature at the site for one specific day."""
        res = self.client.create_heatmap(
            polygon_aoi=self.aoi_fc, start_date=date, start_time="12:00",
            filter_type=3, granularity=60,
        )
        feats = (res.get("result", {}).get("map_data") or {}).get("features", [])
        peak_tiles = [(shape(f["geometry"]), (f.get("properties") or {}).get("max_temperature"))
                      for f in feats]
        mean_tiles = [(shape(f["geometry"]), (f.get("properties") or {}).get("average_temperature"))
                      for f in feats]
        return {
            "site_peak_c": _area_weighted_clip(peak_tiles, self.site_poly),
            "site_mean_c": _area_weighted_clip(mean_tiles, self.site_poly),
        }

    def get_exposure_duration(self, window_start: str, window_end: str,
                               threshold_c: float = OSHA_HIGH_C) -> dict:
        """Hours above threshold (exceedance) and longest unbroken run
        (persistence) over a date window. This is the primary risk signal
        at site scale -- use it whenever assessing multi-day risk."""
        exc = self.client.create_heatmap(
            polygon_aoi=self.aoi_fc, start_date=window_start, end_date=window_end,
            filter_type=4, granularity=60, analytic_type="exceedance",
            threshold=threshold_c, direction="above",
        )
        per = self.client.create_heatmap(
            polygon_aoi=self.aoi_fc, start_date=window_start, end_date=window_end,
            filter_type=4, granularity=60, analytic_type="persistence",
            threshold=threshold_c, direction="above",
        )

        def _clip(res):
            feats = (res.get("result", {}).get("map_data") or {}).get("features", [])
            pairs = [(shape(f["geometry"]), (f.get("properties") or {}).get("value")) for f in feats]
            return _area_weighted_clip(pairs, self.site_poly)

        from datetime import date as _date
        y1, m1, d1 = map(int, window_start.split("-"))
        y2, m2, d2 = map(int, window_end.split("-"))
        window_hours = ((_date(y2, m2, d2) - _date(y1, m1, d1)).days + 1) * 24

        return {
            "exceedance_hours": _clip(exc),
            "persistence_hours": _clip(per),
            "window_hours": window_hours,
            "threshold_c": threshold_c,
        }

    def get_comfort_profile(self, date: str, anchor_temp_c: float) -> dict:
        """Hour-by-hour apparent temperature (true diurnal cycle) and
        wet-bulb temperature for one day. Use this to find the specific
        safe/unsafe hours within a shift, not just the daily aggregate."""
        res = self.client.environmental_parameters(
            latitude=self.lat, longitude=self.lon, temperature=anchor_temp_c,
            start_date=date, start_time="12:00", filter_type=3,
            analysis=["apparent_temperature_celsius", "wet_bulb_temperature_celsius",
                      "relative_humidity_percent"],
        )
        loc = (res.get("result", {}).get("locations") or [{}])[0]
        params = loc.get("parameters") or {}
        apparent = params.get("apparent_temperature_celsius") or []
        wet_bulb = params.get("wet_bulb_temperature_celsius") or []
        return {
            "apparent_temperature_by_hour": apparent,
            "wet_bulb_peak_c": max((v for v in wet_bulb if v is not None), default=None),
        }


# ── Tool schemas the LLM sees (OpenAI/Groq function-calling format) ────────
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_daily_temperature_snapshot",
            "description": "Get peak and mean temperature at the site for one specific day. "
                            "Use this first to understand the baseline conditions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_exposure_duration",
            "description": "Get hours above threshold (exceedance) and longest unbroken "
                            "dangerous stretch (persistence) over a date window. This is the "
                            "PRIMARY risk signal for outdoor labor -- call this for any multi-day "
                            "safety assessment, since peak temperature alone is misleading at "
                            "site scale.",
            "parameters": {
                "type": "object",
                "properties": {
                    "window_start": {"type": "string", "description": "YYYY-MM-DD"},
                    "window_end": {"type": "string", "description": "YYYY-MM-DD"},
                    "threshold_c": {"type": "number",
                                    "description": "Temperature threshold in Celsius. "
                                                    "Use 32.2 (OSHA high-heat trigger) unless "
                                                    "told otherwise."},
                },
                "required": ["window_start", "window_end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_comfort_profile",
            "description": "Get hour-by-hour apparent temperature and peak wet-bulb temperature "
                            "for one day. Use this to determine which SPECIFIC hours within a "
                            "shift are safe vs unsafe, once you already know the day is a concern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "anchor_temp_c": {"type": "number",
                                       "description": "The site's peak temperature for that day "
                                                       "(from get_daily_temperature_snapshot), "
                                                       "used to anchor the comfort calculation."},
                },
                "required": ["date", "anchor_temp_c"],
            },
        },
    },
]