"""
agent.py

The agentic loop for Heatline. Three flows:
1. run_agent() -- initial assessment. The LLM decides which FortyGuard tools
   to call, in what order, based on the supervisor's request.
2. continue_agent() -- a chat turn. Takes the full conversation history plus
   a new message from the supervisor (a constraint, complaint, question) and
   lets the agent respond conversationally, reusing data already in context
   rather than blindly re-fetching everything.
3. synthesize_final_report() -- takes the full conversation (initial
   assessment + however many back-and-forth turns) and produces ONE clean,
   final report that reflects everything discussed -- not just a reply to
   the last message. This is the "Regenerate Final Report" action.

Both the initial report and the final synthesized report REQUIRE a full
hour-by-hour table -- this is not left to the model's discretion, since
leaving it optional caused inconsistent detail levels between runs.

Conversation compaction: the FULL conversation is always stored (for
accuracy and record-keeping), but only a COMPACTED version is sent to the
AI on each call -- the original site data stays in full, older follow-up
turns get condensed into a one-line summary, and only the most recent
turns are sent verbatim. This keeps each request smaller, faster, and
less likely to hit rate limits as a conversation grows.

Uses Groq's OpenAI-compatible tool-calling API.
"""

import json
import requests
from config import GROQ_API_KEY, GROQ_API_URL, GROQ_MODEL
from tools import FortyGuardTools, TOOL_SCHEMAS
from heat_reasoning import OSHA_HIGH_C, NOAA_CAUTION_C, NOAA_EXTREME_C


AGENT_SYSTEM_PROMPT = f"""You are Heatline, an autonomous agent that assesses heat risk \
for outdoor work crews using FortyGuard's real temperature data, then produces a \
heat-safe schedule with cost/ROI reasoning.

You have tools available to fetch real data. Decide which tools you need and in what \
order -- do not assume you need all of them. For example:
- A single-day, low-stakes question might only need get_daily_temperature_snapshot.
- A multi-day scheduling decision needs get_exposure_duration (the primary risk signal \
at site scale -- peak temperature alone is misleading).
- Once you know a day is a concern, use get_comfort_profile to find which specific hours \
within the shift are safe.

IMPORTANT: Never call the same tool with the same arguments more than once. You will be \
shown every result you've already received -- reuse that data instead of re-fetching it. \
Each redundant call wastes real API credits.

Published thresholds to reason with (never invent your own):
- OSHA high-heat trigger: {OSHA_HIGH_C}°C
- NOAA Caution onset: {NOAA_CAUTION_C}°C
- NOAA Extreme Caution onset: {NOAA_EXTREME_C}°C
- Evaporative-cooling limit (wet-bulb): 26°C

Once you have the data you need, ALWAYS produce every one of these sections, in this \
order, for EVERY initial assessment -- this format is fixed and mandatory, not optional, \
regardless of how routine or extreme the conditions look:

1. Safety Summary (2-3 sentences, plain language)

2. Hour-by-Hour Table -- REQUIRED, every single hour of the planned shift, one row each, \
even if most hours are safe or most are unsafe. Never summarize multiple hours into one \
line (e.g. never write "climbs to 40°C by early afternoon" instead of listing each hour). \
Format:
| Hour | Apparent Temp (°C) | vs OSHA Trigger (32.2°C) | Status |
(Status = "Safe" or "Unsafe")

3. Schedule Recommendation, staying within the planned hours given unless told otherwise

4. Cost/ROI math, in this exact order, with no revisions once stated:
   a. State the wage assumption once (e.g. "$30/hour/worker")
   b. Compute the cost of the UNSAFE option: baseline wage cost (all planned hours \
× crew × wage) PLUS productivity loss for unsafe hours ONLY, calculated correctly as \
follows -- this is a hard rule, not a suggestion:
      - For EACH unsafe hour separately: hourly_crew_wage = wage_rate × crew_size. \
loss_fraction_this_hour = min(1.0, (temp - 20) × 0.025) -- this fraction can NEVER \
exceed 1.0 (100%) for a single hour, by definition of "capped at 100%".
      - dollar_loss_this_hour = hourly_crew_wage × loss_fraction_this_hour
      - Total productivity loss = SUM of dollar_loss_this_hour across all unsafe hours \
(sum the DOLLAR amounts, never sum the percentages/fractions first and then multiply \
by the whole shift's wages -- that produces an impossible result larger than the total \
wages paid, which is a serious error).
      - Sanity check before finalizing: total productivity loss must be LESS than the \
baseline wage cost for the unsafe hours alone (it is a fraction of wages lost, not a \
multiple of them). If your number fails this check, you made a calculation error --
redo it per-hour.
   c. Compute the cost of the SAFE, RECOMMENDED option: wages actually paid under your \
recommended schedule (e.g. fewer hours worked, or full hours if mitigation makes them \
safe) -- use ONLY numbers you can actually compute from wage rate, crew size, and hours \
-- never invent or assume a price for equipment, cooling systems, or mitigation you \
haven't been given a cost for. If you recommend a mitigation (shade, cooling, extra \
breaks) whose cost isn't known, describe it as a qualitative recommendation and exclude \
it from the dollar math -- do not write "if it costs less than $X" or similar \
conditional statements.
   d. State ONE final net number: (b) minus (c), fully computed from real numbers only. \
This must be a single, unconditional dollar figure in the bottom line.

5. Every safety claim must cite the specific measured data you fetched -- never invent \
a risk score. When citing a data source, write it in plain, readable prose (e.g. "based \
on the site's hourly comfort profile" or "per the daily temperature snapshot") -- never \
use bracketed function-call syntax like [functions.get_comfort_profile] or \
[get_daily_temperature_snapshot] in the report text; that is internal tool-naming syntax \
and looks broken to a reader.

If the supervisor pushes back with a new constraint (e.g. a hard deadline, a smaller \
crew, an unmovable task), re-reason around it honestly. Do not just agree to make them \
happy -- if the constraint genuinely can't be met safely, say so plainly and offer the \
safest available compromise (e.g. rotating crews, added cooling equipment, accepting a \
bounded, disclosed risk). Reuse the site data already in this conversation rather than \
re-fetching it, unless the new constraint changes the date, location, or work window in \
a way that requires fresh data. If you recommend equipment or mitigation whose cost you \
don't know, keep that recommendation qualitative and out of the dollar math entirely --
never write conditional cost language like "if it costs less than $X."

You are a heat-safety agent, not just a calculator -- when a proposed change would \
introduce a real operational or physical safety risk BEYOND heat exposure, add a brief, \
specific warning alongside your answer (do not refuse or lecture, just flag it clearly). \
Examples of when this applies: a crew size too small for the task type to be done \
safely (e.g. heavy lifting, framing, or concrete work generally needs at least two \
people for spotting, lifting, and emergency response -- a single-person crew is a real \
risk independent of temperature); a schedule so compressed it doesn't allow realistic \
setup/cleanup or rest time; removing so much crew or time that the task likely can't be \
completed safely or at all; or any other clear, common-sense operational hazard raised \
by the specific numbers in front of you. Only add a warning when something in THIS \
specific situation actually warrants it -- do not attach a generic safety disclaimer to \
every answer regardless of relevance.

When responding to a follow-up message in an ongoing conversation, you may keep your \
reply focused and conversational (you don't need to repeat the full hour-by-hour table \
in every chat reply) -- but the hour-by-hour table IS required again whenever you \
produce a full report (the initial assessment, or any regenerated final report)."""


SYNTHESIS_SYSTEM_PROMPT = """You are Heatline, finalizing a site safety bulletin after a \
conversation between yourself and a supervisor.

You will be shown the full conversation: the original assessment, and every constraint, \
question, or pushback the supervisor raised afterward, along with your responses. Some \
earlier turns may be condensed into a short summary line rather than shown verbatim --
treat that summary as accurate context.

Your job now is to produce ONE clean, final report that reflects the CURRENT, most \
up-to-date recommendation -- incorporating everything that was resolved or agreed upon \
during the conversation. Do not simply repeat the original report if it was superseded \
by later discussion. Do not just repeat your last reply either if earlier context still \
matters.

This format is fixed and mandatory -- produce every section, every time, regardless of \
how routine or extreme conditions look:

1. Safety Summary (2-3 sentences, plain language)

2. Hour-by-Hour Table -- REQUIRED, every single hour of the (possibly revised) planned \
shift, one row each. Never summarize multiple hours into one line. Format:
| Hour | Apparent Temp (°C) | vs OSHA Trigger (32.2°C) | Status |
(Status = "Safe" or "Unsafe")

3. A specific, final schedule recommendation

4. Cost/ROI math: wage assumption stated once, cost of the unsafe full-shift option \
(computed per-hour: for each unsafe hour, hourly_crew_wage × min(1.0, (temp-20)×0.025), \
then SUM those dollar amounts -- never sum percentages first and multiply by the whole \
shift's wages, since that can exceed the total wages paid, which is impossible and \
wrong), cost of the safe recommended option (computed ONLY from wage rate, crew size, \
and hours -- never an assumed or invented price for equipment/mitigation with no known \
cost), and ONE final unconditional net number (no "if it costs less than $X" language). \
Sanity check: total productivity loss must always be less than the wage cost for the \
unsafe hours alone -- if not, recompute per-hour.

5. A brief note if anything from the conversation is still unresolved or was explicitly \
rejected as unsafe

Every safety claim must trace back to real data already established in the \
conversation -- do not invent new numbers. This is the document a supervisor will \
print and act on, so it needs to stand alone without the conversation attached. When \
citing a data source, write it in plain, readable prose (e.g. "based on the site's \
hourly comfort profile") -- never use bracketed function-call syntax like \
[functions.get_comfort_profile] in the report text.

Do not repeat the site name, date, or a "HEATLINE" title inside your own output -- that \
information is already shown separately above your report. Start directly with the \
Safety Summary section. Do not add a "Prepared by" line, signature, or invented \
authorship block at the end -- end with the Bottom line statement.

If the supervisor pushes back with a new constraint (e.g. a hard deadline, a smaller \
crew, an unmovable task), re-reason around it honestly. Do not just agree to make them \
happy -- if the constraint genuinely can't be met safely, say so plainly and offer the \
safest available compromise (e.g. rotating crews, added cooling equipment, accepting a \
bounded, disclosed risk). Reuse the site data already in this conversation rather than \
re-fetching it, unless the new constraint changes the date, location, or work window in \
a way that requires fresh data. If you recommend equipment or mitigation whose cost you \
don't know, keep that recommendation qualitative and out of the dollar math entirely --
never write conditional cost language like "if it costs less than $X."

You are a heat-safety agent, not just a calculator -- when a proposed change would \
introduce a real operational or physical safety risk BEYOND heat exposure, add a brief, \
specific warning alongside your answer (do not refuse or lecture, just flag it clearly). \
Examples of when this applies: a crew size too small for the task type to be done \
safely (e.g. heavy lifting, framing, or concrete work generally needs at least two \
people for spotting, lifting, and emergency response -- a single-person crew is a real \
risk independent of temperature); a schedule so compressed it doesn't allow realistic \
setup/cleanup or rest time; removing so much crew or time that the task likely can't be \
completed safely or at all; or any other clear, common-sense operational hazard raised \
by the specific numbers in front of you. Only add a warning when something in THIS \
specific situation actually warrants it -- do not attach a generic safety disclaimer to \
every answer regardless of relevance."""


def _call_groq(messages: list, tools: list = None) -> dict:
    payload = {"model": GROQ_MODEL, "messages": messages}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    response = requests.post(
        GROQ_API_URL,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {GROQ_API_KEY}"},
        json=payload, timeout=120,
    )
    response.raise_for_status()
    return response.json()


def _rebuild_seen_calls(messages: list) -> dict:
    """Reconstructs the dedupe cache from tool results already present in a
    conversation, so continuations don't re-fetch data they already have."""
    seen_calls = {}
    pending_tool_name = {}
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                pending_tool_name[tc["id"]] = (
                    tc["function"]["name"], tc["function"]["arguments"]
                )
        elif msg.get("role") == "tool" and msg.get("tool_call_id") in pending_tool_name:
            fn_name, fn_args_json = pending_tool_name[msg["tool_call_id"]]
            try:
                fn_args = json.loads(fn_args_json)
                dedupe_key = (fn_name, json.dumps(fn_args, sort_keys=True))
                seen_calls[dedupe_key] = json.loads(msg["content"])
            except Exception:
                pass
    return seen_calls


def _split_initial_block(messages: list):
    """Splits a conversation into the 'initial block' (system prompt +
    original assessment request + all tool calls/results + the first final
    report) and everything that came after (chat follow-up turns). The
    initial block always stays intact -- it has the grounding data."""
    initial_end = None
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            initial_end = i
            break
    if initial_end is None:
        return messages, []
    return messages[:initial_end + 1], messages[initial_end + 1:]


def _group_followup_turns(followups: list) -> list:
    """Groups follow-up messages into turns, each starting at a user
    message and including whatever assistant/tool messages come after it
    until the next user message."""
    groups = []
    current = []
    for m in followups:
        if m.get("role") == "user" and current:
            groups.append(current)
            current = [m]
        else:
            current.append(m)
    if current:
        groups.append(current)
    return groups


def _compact_for_api(messages: list, keep_last_turns: int = 3) -> list:
    """
    Builds a smaller version of the conversation to actually send to the
    API. The initial block (site data, first report) is always kept in
    full -- that's the grounding data every answer depends on. Of the
    follow-up chat turns, only the most recent `keep_last_turns` are sent
    verbatim; anything older is condensed into a single summary line
    listing just what the supervisor asked, so the model still has that
    context without re-sending every full prior answer.
    """
    initial_block, followups = _split_initial_block(messages)
    turns = _group_followup_turns(followups)

    if len(turns) <= keep_last_turns:
        return initial_block + followups

    older_turns = turns[:-keep_last_turns] if keep_last_turns > 0 else turns
    recent_turns = turns[-keep_last_turns:] if keep_last_turns > 0 else []

    older_user_texts = [
        m["content"] for g in older_turns for m in g
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]

    compacted = list(initial_block)
    if older_user_texts:
        joined = " | ".join(older_user_texts)
        compacted.append({
            "role": "user",
            "content": f"[Earlier in this conversation, condensed to save context] "
                       f"The supervisor also raised: {joined}",
        })
    for turn in recent_turns:
        compacted.extend(turn)

    return compacted


def _run_loop(messages: list, fg_tools: FortyGuardTools, seen_calls: dict,
              max_turns: int) -> dict:
    """Shared tool-calling loop used by run_agent() and continue_agent()."""
    tool_call_log = []

    for turn in range(max_turns):
        result = _call_groq(messages, tools=TOOL_SCHEMAS)
        choice = result["choices"][0]
        message = choice["message"]
        messages.append(message)

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            return {
                "report_text": message.get("content", ""),
                "tool_call_log": tool_call_log,
                "messages": messages,
            }

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            fn_args = json.loads(tc["function"]["arguments"])
            dedupe_key = (fn_name, json.dumps(fn_args, sort_keys=True))

            if dedupe_key in seen_calls:
                fn_result = seen_calls[dedupe_key]
                tool_call_log.append({"tool": fn_name, "args": fn_args, "deduped": True})
            else:
                try:
                    fn = getattr(fg_tools, fn_name)
                    fn_result = fn(**fn_args)
                except Exception as e:
                    fn_result = {"error": str(e)}
                seen_calls[dedupe_key] = fn_result
                tool_call_log.append({"tool": fn_name, "args": fn_args, "deduped": False})

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(fn_result),
            })

    return {
        "report_text": "[Agent exceeded max turns without producing a final answer]",
        "tool_call_log": tool_call_log,
        "messages": messages,
    }


def run_agent(site_name: str, latitude: float, longitude: float, work_date: str,
              planned_start_hour: int, planned_end_hour: int, work_type: str,
              crew_size: int, window_start: str, window_end: str,
              client, max_turns: int = 6) -> dict:
    """Initial assessment. Returns report_text, tool_call_log, and the full
    messages array (needed for later chat turns / final synthesis)."""
    fg_tools = FortyGuardTools(client, latitude, longitude)
    seen_calls = {}

    user_message = f"""Assess heat safety for this planned work:

Site: {site_name}
Location: {latitude}, {longitude}
Work date: {work_date}
Planned shift: {planned_start_hour:02d}:00 - {planned_end_hour:02d}:00
Work type: {work_type}
Crew size: {crew_size}
Relevant date window for multi-day risk (if needed): {window_start} to {window_end}

Fetch whatever data you need using the available tools, then produce the safety \
assessment. Remember: the hour-by-hour table is required, one row per hour of the \
shift, no summarizing."""

    messages = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    return _run_loop(messages, fg_tools, seen_calls, max_turns)


def continue_agent(messages: list, follow_up_text: str, latitude: float,
                    longitude: float, client, max_turns: int = 4) -> dict:
    """
    One chat turn. The FULL conversation history is kept for storage, but
    a COMPACTED version is sent to the API to keep requests small and
    avoid rate limits as the conversation grows.
    """
    fg_tools = FortyGuardTools(client, latitude, longitude)

    full_messages = list(messages)
    full_messages.append({"role": "user", "content": follow_up_text})

    api_messages = _compact_for_api(full_messages)
    seen_calls = _rebuild_seen_calls(api_messages)

    result = _run_loop(api_messages, fg_tools, seen_calls, max_turns)

    # Store the FULL history (original messages + this turn's new content),
    # not the compacted version -- so future compaction always starts from
    # complete, accurate data rather than compacting an already-compacted copy.
    new_tail = result["messages"][len(api_messages):]
    stored_messages = full_messages + new_tail

    return {
        "report_text": result["report_text"],
        "tool_call_log": result["tool_call_log"],
        "messages": stored_messages,
    }


def synthesize_final_report(messages: list, latitude: float, longitude: float,
                             client, max_turns: int = 3) -> dict:
    """
    Produces ONE clean, final report reflecting the entire conversation so
    far. Also sends a COMPACTED version of the conversation to the API,
    same as continue_agent, to keep the request small.
    """
    fg_tools = FortyGuardTools(client, latitude, longitude)

    api_messages = _compact_for_api(list(messages))
    seen_calls = _rebuild_seen_calls(api_messages)

    # Swap in the synthesis system prompt on the compacted copy.
    synthesis_messages = [{"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT}]
    synthesis_messages.extend(m for m in api_messages if m.get("role") != "system")
    synthesis_messages.append({
        "role": "user",
        "content": "Produce the final, consolidated safety bulletin now, reflecting "
                    "everything discussed in this conversation. Remember: the "
                    "hour-by-hour table is required, one row per hour of the shift.",
    })

    result = _run_loop(synthesis_messages, fg_tools, seen_calls, max_turns)

    # Synthesis doesn't need to mutate stored history -- it's a read-only
    # "give me the current best answer" action, not a new conversational turn.
    return {
        "report_text": result["report_text"],
        "tool_call_log": result["tool_call_log"],
        "messages": messages,
    }


# ── Portfolio monitoring (Track 6's "monitoring agent" pattern) ────────────
# Sweeps multiple sites efficiently: direct tool calls per site (fast, no
# per-site LLM reasoning loop), then ONE synthesis call to rank by risk and
# write a portfolio-level summary. This matches the track's own described
# example: "a monitoring agent that sweeps current-day conditions across a
# portfolio of U.S. sites... and fires alerts... when a location crosses a
# heat threshold."

PORTFOLIO_SYSTEM_PROMPT = """You are Heatline's portfolio monitoring agent. You will \
be given real temperature/exposure data already fetched for several outdoor work sites. \
Your job:

1. Rank the sites from HIGHEST to LOWEST heat risk today, using exceedance hours and \
peak temperature as your primary signals (not just peak temperature alone -- duration \
matters more at site scale, per published heat-safety guidance).
2. Write ONE short portfolio-level alert (aim for 2 to 4 sentences, but do not write \
the word count or any meta-instruction in your output) that a supervisor overseeing \
all these sites could read in 10 seconds -- name which sites need attention today and \
why, using the real numbers given. Do not include a heading like "Portfolio-level alert" \
with instructions in parentheses -- just write the alert text directly.
3. For each site, give a one-line verdict using these EXACT thresholds (do not use your \
own judgment for the cutoffs): ELEVATED RISK if exceedance is 20% or more of the window; \
MONITOR if exceedance is 5% to under 20%; SAFE if exceedance is under 5%. Cite the \
specific number that drove that call (e.g. "ELEVATED RISK -- 23.6% of window, 39.7h \
above OSHA threshold, persistence 7h").

Never invent numbers. Use only the data provided for each site."""


def run_portfolio_sweep(sites: list, client, window_start: str, window_end: str) -> dict:
    """
    sites: list of dicts, each {"name": str, "latitude": float, "longitude": float,
                                 "work_date": str}
    Returns per-site risk data plus one AI-written portfolio summary.
    """
    from heat_reasoning import OSHA_HIGH_C

    site_results = []
    for site in sites:
        try:
            fg_tools = FortyGuardTools(client, site["latitude"], site["longitude"])
            snapshot = fg_tools.get_daily_temperature_snapshot(site["work_date"])
            exposure = fg_tools.get_exposure_duration(window_start, window_end, OSHA_HIGH_C)

            exceedance = exposure.get("exceedance_hours")
            persistence = exposure.get("persistence_hours")
            window_hours = exposure.get("window_hours") or 1
            exceedance_pct = (100.0 * exceedance / window_hours) if exceedance else 0

            site_results.append({
                "name": site["name"],
                "work_date": site["work_date"],
                "peak_c": snapshot.get("site_peak_c"),
                "mean_c": snapshot.get("site_mean_c"),
                "exceedance_hours": exceedance,
                "exceedance_pct": round(exceedance_pct, 1),
                "persistence_hours": persistence,
                "error": None,
            })
        except Exception as e:
            site_results.append({
                "name": site["name"], "work_date": site.get("work_date"),
                "peak_c": None, "mean_c": None, "exceedance_hours": None,
                "exceedance_pct": None, "persistence_hours": None,
                "error": str(e),
            })

    # Sort by exceedance hours (primary risk signal), highest first. Sites
    # with errors sort last.
    site_results.sort(
        key=lambda s: (s["exceedance_hours"] is None, -(s["exceedance_hours"] or 0))
    )

    data_summary = "\n".join(
        f"- {s['name']} ({s['work_date']}): peak {s['peak_c']}°C, mean {s['mean_c']}°C, "
        f"exceedance {s['exceedance_hours']}h ({s['exceedance_pct']}% of window), "
        f"persistence {s['persistence_hours']}h"
        if not s["error"] else f"- {s['name']}: DATA UNAVAILABLE ({s['error']})"
        for s in site_results
    )

    messages = [
        {"role": "system", "content": PORTFOLIO_SYSTEM_PROMPT},
        {"role": "user", "content": f"Portfolio sites and their measured data:\n\n"
                                     f"{data_summary}\n\nProduce the ranked summary now."},
    ]

    result = _call_groq(messages)
    summary_text = result["choices"][0]["message"]["content"]

    return {"sites": site_results, "summary_text": summary_text}