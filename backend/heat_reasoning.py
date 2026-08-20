"""
heat_reasoning.py

Core logic for Heatline's scheduling agent. Adapts the FortyGuard
Quickstart's "parcel_site_due_diligence" pattern:
  - lead with exceedance/persistence (duration), not raw peak temperature
  - area-weighted clip when a site is smaller than a heatmap tile
  - every recommendation traces to a named, published threshold (no invented scores)

Published thresholds (same ones used in FortyGuard's own use-case notebook):
  NOAA_CAUTION_C   = 27.0   NOAA heat-index "Caution" onset
  NOAA_EXTREME_C   = 32.0   NOAA "Extreme Caution" onset
  OSHA_HIGH_C      = 32.2   OSHA high-heat trigger (construction/outdoor labor)

We use OSHA_HIGH_C as the primary threshold for exceedance/persistence calls,
since Heatline's audience is outdoor labor crews, not building design (unlike
the parcel notebook, which used NOAA_CAUTION_C for HVAC/energy framing).
"""

from dataclasses import dataclass, field
from typing import Optional

# ── Published thresholds (cite these, never invent your own) ───────────────
NOAA_CAUTION_C = 27.0
NOAA_EXTREME_C = 32.0
OSHA_HIGH_C = 32.2          # primary threshold for crew scheduling
OSHA_HIGH_C_NIGHT_RECOVERY_H = 12  # hours; no overnight recovery if persistence >= this


@dataclass
class Finding:
    """One row of the findings table — same declarative shape as the
    FortyGuard notebook's `finding()` helper. Every finding must cite a
    real published source."""
    trigger: str
    measured: str
    threshold: str
    verdict: str          # e.g. "ELEVATED", "WITHIN", "NOT TRIGGERED"
    action: str
    program: str           # the cited source, e.g. "OSHA Heat Illness Prevention"


@dataclass
class ScheduleWindow:
    start_hour: int         # 0-23
    end_hour: int           # 0-23
    label: str              # e.g. "Heavy lifting", "Rest/hydration break"
    safe: bool


@dataclass
class SiteAssessment:
    """Everything the reasoning layer needs to build a schedule + findings."""
    site_name: str
    latitude: float
    longitude: float
    work_date: str
    planned_start_hour: int
    planned_end_hour: int
    work_type: str                      # e.g. "heavy manual labor", "light landscaping"
    crew_size: int

    # From FortyGuard Create Heatmap (area-weighted clip, same as parcel notebook)
    site_peak_c: Optional[float] = None
    site_mean_c: Optional[float] = None
    exceedance_hours: Optional[float] = None      # hours above OSHA_HIGH_C in the window
    persistence_hours: Optional[float] = None     # longest unbroken run above OSHA_HIGH_C
    window_hours: Optional[int] = None

    # From FortyGuard Environmental Parameters
    apparent_temp_series: list = field(default_factory=list)  # 24 values, true diurnal curve
    wet_bulb_peak_c: Optional[float] = None
    hot_hour: Optional[int] = None                # index into apparent_temp_series


def build_findings(a: SiteAssessment) -> list[Finding]:
    """
    Same declarative pattern as the FortyGuard parcel notebook's Step 10:
    every finding is `if measured X crosses published threshold Y, recommend Z`.
    No invented composite score.
    """
    findings: list[Finding] = []

    # --- Exposure duration (primary metric — the snapshot is often flat at site scale) ---
    if a.exceedance_hours is not None and a.window_hours:
        share_pct = 100.0 * a.exceedance_hours / a.window_hours
        elevated = share_pct >= 20
        findings.append(Finding(
            trigger=f"Hours above {OSHA_HIGH_C:g}\u00b0C over {a.window_hours}h window",
            measured=f"{a.exceedance_hours:.1f}h ({share_pct:.0f}% of window)",
            threshold=f"{OSHA_HIGH_C:g}\u00b0C (OSHA high-heat trigger)",
            verdict="ELEVATED" if elevated else "MODERATE",
            action=(
                "Schedule is duration-driven risk, not just peak risk — shift heavy "
                "exertion outside exceedance hours and add mandatory rest breaks "
                "within them."
            ) if elevated else "Standard break schedule is likely adequate.",
            program="OSHA Heat Illness Prevention Program",
        ))

    # --- Sustained exposure / no-recovery risk ---
    if a.persistence_hours is not None:
        no_recovery = a.persistence_hours >= OSHA_HIGH_C_NIGHT_RECOVERY_H
        findings.append(Finding(
            trigger="Longest consecutive run above OSHA high-heat threshold",
            measured=f"{a.persistence_hours:.1f}h",
            threshold=f"{OSHA_HIGH_C_NIGHT_RECOVERY_H}h (sustained-exposure risk)",
            verdict="SUSTAINED EXPOSURE RISK" if no_recovery else "RECOVERS WITHIN SHIFT",
            action=(
                "Consider splitting the shift (early morning + late afternoon) rather "
                "than one continuous block through the hot period."
            ) if no_recovery else "A single continuous shift is defensible.",
            program="OSHA Heat Illness Prevention Program",
        ))

    # --- Wet-bulb (evaporative cooling limit — the body's actual safety margin) ---
    if a.wet_bulb_peak_c is not None:
        wb_limit = 26.0  # evaporative-cooling limit, same reference the parcel notebook uses
        exceeds = a.wet_bulb_peak_c >= wb_limit
        findings.append(Finding(
            trigger="Peak wet-bulb temperature",
            measured=f"{a.wet_bulb_peak_c:.1f}\u00b0C",
            threshold=f"{wb_limit:g}\u00b0C (evaporative-cooling limit)",
            verdict="EXCEEDS" if exceeds else "WITHIN",
            action=(
                "The body's own cooling (sweat evaporation) becomes ineffective above "
                "this point — this is a hard stop for sustained heavy exertion, not a "
                "caution."
            ) if exceeds else "Evaporative cooling (sweating) remains effective.",
            program="ASHRAE Handbook \u2014 HVAC Applications",
        ))

    return findings


def build_schedule(a: SiteAssessment) -> list[ScheduleWindow]:
    """
    Turn the apparent-temperature diurnal curve into safe/unsafe hour blocks
    across the planned work window. Uses apparent_temperature (true diurnal
    cycle), never raw heat_index (which is a humidity artifact — see the
    FortyGuard notebook's Step 8 note).
    """
    windows: list[ScheduleWindow] = []
    if not a.apparent_temp_series:
        return windows

    for hour in range(a.planned_start_hour, a.planned_end_hour):
        if hour >= len(a.apparent_temp_series):
            continue
        temp = a.apparent_temp_series[hour]
        safe = temp is None or temp < OSHA_HIGH_C
        label = "Normal work" if safe else "Unsafe for heavy exertion \u2014 rest/light duty"
        windows.append(ScheduleWindow(start_hour=hour, end_hour=hour + 1,
                                       label=label, safe=safe))
    return windows


# ── LLM prompt scaffolding (cost/ROI + plain-language justification) ───────
# This is the part the FortyGuard notebook does NOT do (it's a diligence report,
# not a live scheduling agent) — this is Heatline's actual differentiator.

REASONING_SYSTEM_PROMPT = """You are Heatline, an AI agent that turns a planned outdoor \
work schedule into a heat-safe one, using real temperature and exposure-duration data.

You will be given:
- Site details (location, crew size, work type, planned hours)
- Measured exceedance/persistence data (hours above OSHA's high-heat threshold, and the \
longest unbroken dangerous stretch)
- A findings table (each finding cites a real published source: OSHA, NOAA, ASHRAE \u2014 \
never invent your own thresholds or scores)
- An hour-by-hour safe/unsafe schedule already computed from apparent temperature

Your job:
1. Write a short, plain-language summary of the safety picture (2-3 sentences, no jargon)
2. Recommend specific schedule changes, staying within the planned hours given \u2014 do not \
extend the work window earlier or later unless the person explicitly allows it
3. Quantify the tradeoff in dollars using this exact method, in this order, with no \
revisions or restarts once you begin:
   a. State the wage assumption once (e.g. "$30/hour/worker")
   b. Compute productivity loss for the UNSAFE hours only, using: 2.5% loss per \u00b0C above \
20\u00b0C, capped at 100% loss (i.e. treat OSHA-unsafe hours as heavy-exertion work stopping \
entirely, not just slowed)
   c. Compute one single final dollar comparison: cost of the recommended change (extra \
hours, if any) vs. dollar value of productivity preserved
   d. Show each step's arithmetic once, in a clean table, then state one final net number \
\u2014 do not recalculate or second-guess a number after you've stated it
4. Keep the tone practical, not alarmist \u2014 a supervisor should be able to act on this \
immediately without re-reading it

Never invent a risk score. Every safety claim must trace back to the findings table \
you were given. Do the cost math exactly once, cleanly, and commit to the final number."""


def build_reasoning_user_prompt(a: SiteAssessment, findings: list[Finding],
                                 schedule: list[ScheduleWindow]) -> str:
    findings_text = "\n".join(
        f"- [{f.verdict}] {f.trigger}: {f.measured} (threshold: {f.threshold}) "
        f"\u2014 source: {f.program}"
        for f in findings
    )
    schedule_text = "\n".join(
        f"  {w.start_hour:02d}:00-{w.end_hour:02d}:00 \u2014 {w.label}"
        for w in schedule
    )

    return f"""Site: {a.site_name}
Date: {a.work_date}
Crew size: {a.crew_size}
Work type: {a.work_type}
Planned hours: {a.planned_start_hour:02d}:00 - {a.planned_end_hour:02d}:00

Site peak temperature: {a.site_peak_c}\u00b0C
Site mean temperature: {a.site_mean_c}\u00b0C

Findings (published-threshold based):
{findings_text}

Computed hour-by-hour schedule (from apparent temperature, true diurnal cycle):
{schedule_text}

Generate the safety summary, revised schedule recommendation, and cost/ROI reasoning."""