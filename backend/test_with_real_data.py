"""
test_with_real_data.py

Same pipeline as test_with_mock_data.py, but pulls real FortyGuard data
for one actual US site instead of using hardcoded mock numbers.
"""

from dotenv import load_dotenv
load_dotenv()

from fortyguard import FortyGuardClient
from fortyguard_integration import fetch_site_assessment
from heat_reasoning import build_findings, build_schedule, \
    build_reasoning_user_prompt, REASONING_SYSTEM_PROMPT
from ai_reasoning import generate_safety_report


def main():
    print("=" * 70)
    print("HEATLINE — Reasoning Pipeline Test (REAL FortyGuard data)")
    print("=" * 70)

    client = FortyGuardClient()  # reads FORTYGUARD_API_KEY from .env

    print("\nFetching real site data from FortyGuard (this takes a moment)...")
    assessment = fetch_site_assessment(
        client=client,
        site_name="Downtown Construction Site — Phoenix, AZ",
        latitude=33.4484,
        longitude=-112.0740,
        work_date="2024-07-15",
        planned_start_hour=7,
        planned_end_hour=16,
        work_type="heavy manual labor (concrete, framing)",
        crew_size=8,
        window_start="2024-07-12",
        window_end="2024-07-18",
    )

    print(f"\n  site peak temp   : {assessment.site_peak_c}")
    print(f"  site mean temp   : {assessment.site_mean_c}")
    print(f"  exceedance hours : {assessment.exceedance_hours}")
    print(f"  persistence hours: {assessment.persistence_hours}")
    print(f"  wet-bulb peak    : {assessment.wet_bulb_peak_c}")

    findings = build_findings(assessment)
    print(f"\n--- Findings ({len(findings)}) ---")
    for f in findings:
        print(f"\n[{f.verdict}] {f.trigger}")
        print(f"  measured : {f.measured}")
        print(f"  threshold: {f.threshold}")
        print(f"  action   : {f.action}")
        print(f"  source   : {f.program}")

    schedule = build_schedule(assessment)
    print(f"\n--- Hour-by-hour schedule ({len(schedule)} windows) ---")
    for w in schedule:
        flag = "SAFE" if w.safe else "UNSAFE"
        print(f"  {w.start_hour:02d}:00-{w.end_hour:02d}:00  [{flag:6}]  {w.label}")

    user_prompt = build_reasoning_user_prompt(assessment, findings, schedule)

    print("\n--- Calling AI (Groq) for the safety report ---")
    report = generate_safety_report(REASONING_SYSTEM_PROMPT, user_prompt)

    print("\n" + "=" * 70)
    print("HEATLINE SAFETY REPORT (real data + AI-generated)")
    print("=" * 70)
    print(report)
    print("=" * 70)


if __name__ == "__main__":
    main()