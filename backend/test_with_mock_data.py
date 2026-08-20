"""
test_with_mock_data.py

Runs the full reasoning pipeline (findings + schedule) with realistic mock
data, shaped like what the real FortyGuard API would return, based on the
values actually seen in the cached parcel_site_due_diligence.ipynb run
(San Jose, July 2024).

This lets us validate the logic end-to-end BEFORE the API key arrives
(~Aug 18) and before the LLM prompt is wired up. Once the key lands, swap
this out for fetch_site_assessment() from fortyguard_integration.py.

Run: python test_with_mock_data.py
"""

from heat_reasoning import SiteAssessment, build_findings, build_schedule, \
    build_reasoning_user_prompt, REASONING_SYSTEM_PROMPT
from ai_reasoning import generate_safety_report

# Mock data shaped like the real cached response from the parcel notebook,
# adjusted upward slightly to represent a hotter climate (e.g. Phoenix, AZ,
# since that's FortyGuard's own headline example) so the OSHA threshold
# actually gets triggered — good for testing the "ELEVATED" branch, not just
# the safe branch.
mock_assessment = SiteAssessment(
    site_name="Downtown Construction Site — 4th & Jefferson",
    latitude=33.4484,
    longitude=-112.0740,     # Phoenix, AZ
    work_date="2024-07-15",
    planned_start_hour=7,
    planned_end_hour=16,      # 7am - 4pm planned shift
    work_type="heavy manual labor (concrete, framing)",
    crew_size=8,

    site_peak_c=41.2,
    site_mean_c=34.8,
    exceedance_hours=52.0,     # hours above OSHA_HIGH_C (32.2C) across the window
    persistence_hours=14.5,    # longest unbroken stretch — exceeds 12h recovery threshold
    window_hours=168,          # 7-day window, same as the notebook's WINDOW_START/END

    apparent_temp_series=[
        28, 27, 26, 26, 25, 26, 28, 31, 34, 37, 39,
        41, 42, 43, 43, 42, 40, 37, 34, 32, 30, 29, 28, 27,
    ],  # 24 hourly values, peaks mid-afternoon — realistic Phoenix July shape
    wet_bulb_peak_c=24.8,
    hot_hour=13,
)


def main():
    print("=" * 70)
    print("HEATLINE — Reasoning Pipeline Test (mock data)")
    print("=" * 70)

    findings = build_findings(mock_assessment)
    print(f"\n--- Findings ({len(findings)}) ---")
    for f in findings:
        print(f"\n[{f.verdict}] {f.trigger}")
        print(f"  measured : {f.measured}")
        print(f"  threshold: {f.threshold}")
        print(f"  action   : {f.action}")
        print(f"  source   : {f.program}")

    schedule = build_schedule(mock_assessment)
    print(f"\n--- Hour-by-hour schedule ({len(schedule)} windows) ---")
    for w in schedule:
        flag = "SAFE" if w.safe else "UNSAFE"
        print(f"  {w.start_hour:02d}:00-{w.end_hour:02d}:00  [{flag:6}]  {w.label}")

    user_prompt = build_reasoning_user_prompt(mock_assessment, findings, schedule)

    print("\n--- Calling AI (Groq) for the safety report ---")
    report = generate_safety_report(REASONING_SYSTEM_PROMPT, user_prompt)

    print("\n" + "=" * 70)
    print("HEATLINE SAFETY REPORT (AI-generated)")
    print("=" * 70)
    print(report)
    print("=" * 70)


if __name__ == "__main__":
    main()
