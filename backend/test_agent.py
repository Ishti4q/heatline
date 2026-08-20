"""
test_agent.py

Runs the real agentic loop (agent.py) against live FortyGuard data and
prints the agent's own tool-calling decisions alongside the final report.

This is the test to use for demo purposes -- it proves Heatline is an
actual agent (decides what data to fetch) rather than a fixed pipeline
with an AI summary at the end.

Run: python test_agent.py
"""

from dotenv import load_dotenv
load_dotenv()

from fortyguard import FortyGuardClient
from agent import run_agent


def main():
    print("=" * 70)
    print("HEATLINE AGENT — Autonomous Tool-Calling Test")
    print("=" * 70)

    client = FortyGuardClient()

    print("\nRunning agent (it will decide which FortyGuard endpoints to call)...\n")

    result = run_agent(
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
        client=client,
    )

    print("--- Agent's tool-calling decisions (in order) ---")
    if not result["tool_call_log"]:
        print("  (agent made no tool calls -- unexpected, check for errors)")
    for i, call in enumerate(result["tool_call_log"], 1):
        print(f"\n  {i}. {call['tool']}({call['args']})")

    print("\n" + "=" * 70)
    print("FINAL AGENT REPORT")
    print("=" * 70)
    print(result["report_text"])
    print("=" * 70)


if __name__ == "__main__":
    main()