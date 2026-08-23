"""
app.py

Flask web frontend for Heatline. Wired to the real agentic loop (agent.py)
-- the AI decides which FortyGuard tools to call, not us. Includes address
geocoding, input validation, error handling, a natural chat thread where the
supervisor can push back, ask for a regenerated report, or ask for a PDF --
all detected from plain language, no separate buttons needed for those
actions -- plus a compact PDF download link.
"""

from flask import Flask, render_template, request, Response
from dotenv import load_dotenv
load_dotenv()

from datetime import date, timedelta
import io
import uuid
import requests as http_requests
import markdown as md
from xhtml2pdf import pisa
from fortyguard import FortyGuardClient
from agent import run_agent, continue_agent, synthesize_final_report, run_portfolio_sweep

app = Flask(__name__)

_conversation_store = {}
_report_html_store = {}

REGENERATE_KEYWORDS = ["regenerate", "final report", "update the report",
                        "finalize", "finalise", "consolidate"]
PDF_KEYWORDS = ["pdf", "download"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/geocode", methods=["POST"])
def api_geocode():
    data = request.get_json(silent=True)
    address = (data or {}).get("address", "").strip()
    if not address:
        return {"error": "Please enter an address or site location."}, 400

    try:
        resp = http_requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": address, "format": "json", "limit": 1, "countrycodes": "us"},
            headers={"User-Agent": "Heatline-Hackathon-App/1.0"},
            timeout=10,
        )
        resp.raise_for_status()
        results = resp.json()
    except Exception as e:
        return {"error": f"Location lookup failed: {e}"}, 502

    if not results:
        return {"error": "Couldn't find that location in the US. Try a more "
                          "specific address, or a nearby city/landmark."}, 404

    r = results[0]
    return {
        "latitude": float(r["lat"]),
        "longitude": float(r["lon"]),
        "display_name": r["display_name"],
    }


@app.route("/api/report", methods=["POST"])
def api_report():
    data = request.get_json(silent=True)
    if not data:
        return {"error": "No data received. Please check the form and try again."}, 400

    required_fields = ["site_name", "work_date", "latitude", "longitude",
                        "crew_size", "work_type", "start_hour", "end_hour"]
    missing = [f for f in required_fields if not data.get(f)]
    if missing:
        return {"error": f"Missing required field(s): {', '.join(missing)}."}, 400

    try:
        latitude = float(data["latitude"])
        longitude = float(data["longitude"])
    except (ValueError, TypeError):
        return {"error": "Latitude and longitude must be numbers."}, 400

    if not (18.0 <= latitude <= 72.0 and -180.0 <= longitude <= -65.0):
        return {"error": "This location looks outside the US. FortyGuard's "
                          "coverage is US-only -- please use a US location."}, 400

    try:
        crew_size = int(data["crew_size"])
        if crew_size < 1:
            raise ValueError
    except (ValueError, TypeError):
        return {"error": "Crew size must be a positive whole number."}, 400

    try:
        start_hour = int(data["start_hour"])
        end_hour = int(data["end_hour"])
        if not (0 <= start_hour <= 23) or not (1 <= end_hour <= 24):
            raise ValueError
    except (ValueError, TypeError):
        return {"error": "Shift start/end must be valid hours (0-24)."}, 400

    if end_hour <= start_hour:
        return {"error": "Shift end hour must be after shift start hour."}, 400

    try:
        d = date.fromisoformat(data["work_date"])
    except ValueError:
        return {"error": "Work date must be a valid date (YYYY-MM-DD)."}, 400

    if d < date(2021, 1, 1):
        return {"error": "FortyGuard's data starts 2021-01-01 -- please pick a "
                          "later date."}, 400
    if d > date.today() + timedelta(days=365):
        return {"error": "That date is too far in the future for reliable data."}, 400

    site_name = data["site_name"]
    work_type = data["work_type"]
    window_start = (d - timedelta(days=3)).isoformat()
    window_end = (d + timedelta(days=3)).isoformat()

    try:
        client = FortyGuardClient()
    except Exception as e:
        return {"error": f"Could not connect to FortyGuard (check API key): {e}"}, 502

    try:
        result = run_agent(
            site_name=site_name, latitude=latitude, longitude=longitude,
            work_date=data["work_date"], planned_start_hour=start_hour,
            planned_end_hour=end_hour, work_type=work_type, crew_size=crew_size,
            window_start=window_start, window_end=window_end, client=client,
        )
    except Exception as e:
        app.logger.error(f"Agent run failed: {e}")
        if "429" in str(e):
            return {"error": "The AI provider is temporarily rate-limited (too many "
                              "requests in a short time). Wait about 20-30 seconds "
                              "and try again."}, 429
        return {"error": "The assessment could not be completed. This can happen if "
                          "FortyGuard has no data for this exact location/date, or if "
                          "there was a temporary connection issue. Please try a "
                          "nearby location or a different date."}, 502

    if not result.get("report_text") or result["report_text"].startswith("[Agent exceeded"):
        return {"error": "The agent could not reach a final answer in time. "
                          "Please try again -- this is usually temporary."}, 502

    try:
        ai_report_html = md.markdown(result["report_text"], extensions=["tables"])
    except Exception:
        ai_report_html = f"<pre>{result['report_text']}</pre>"

    session_id = str(uuid.uuid4())
    _conversation_store[session_id] = result["messages"]
    _report_html_store[session_id] = {
        "html": ai_report_html, "site_name": site_name,
        "work_date": data["work_date"], "location": data.get("resolved_location", ""),
    }

    return {
        "site_name": site_name,
        "work_date": data["work_date"],
        "crew_size": crew_size,
        "work_type": work_type,
        "latitude": latitude,
        "longitude": longitude,
        "ai_report_html": ai_report_html,
        "tool_call_log": result.get("tool_call_log", []),
        "session_id": session_id,
    }


def _regenerate_and_store(session_id, latitude, longitude, client):
    """Shared helper: regenerates the final report and updates the PDF
    store. Used both by explicit regenerate requests detected in chat."""
    prior_messages = _conversation_store[session_id]
    result = synthesize_final_report(
        messages=prior_messages, latitude=latitude, longitude=longitude, client=client,
    )
    try:
        ai_report_html = md.markdown(result["report_text"], extensions=["tables"])
    except Exception:
        ai_report_html = f"<pre>{result['report_text']}</pre>"

    if session_id in _report_html_store:
        _report_html_store[session_id]["html"] = ai_report_html

    # Record that a regeneration happened, so future chat turns have that
    # context, without spending an extra LLM call just for bookkeeping.
    _conversation_store[session_id] = prior_messages + [
        {"role": "user", "content": "[System note: user requested the final report be "
                                     "regenerated/updated at this point.]"},
        {"role": "assistant", "content": "[System note: final report regenerated.]"},
    ]

    return ai_report_html, result.get("tool_call_log", [])


@app.route("/api/whatif", methods=["POST"])
def api_whatif():
    """A chat turn. Detects natural-language requests to regenerate the
    final report and/or prepare a PDF, without needing separate buttons for
    those actions -- otherwise behaves as a normal conversational reply."""
    data = request.get_json(silent=True)
    if not data:
        return {"error": "No data received."}, 400

    session_id = data.get("session_id")
    follow_up = (data.get("message") or "").strip()
    latitude = data.get("latitude")
    longitude = data.get("longitude")

    if not session_id or session_id not in _conversation_store:
        return {"error": "This session has expired -- please generate a new "
                          "assessment first."}, 400
    if not follow_up:
        return {"error": "Please enter a message."}, 400

    try:
        client = FortyGuardClient()
    except Exception as e:
        return {"error": f"Could not connect to FortyGuard: {e}"}, 502

    text_lower = follow_up.lower()
    wants_pdf = any(kw in text_lower for kw in PDF_KEYWORDS)
    wants_regenerate = wants_pdf or any(kw in text_lower for kw in REGENERATE_KEYWORDS)

    if wants_regenerate:
        try:
            ai_report_html, tool_call_log = _regenerate_and_store(
                session_id, float(latitude), float(longitude), client,
            )
        except Exception as e:
            app.logger.error(f"Regeneration via chat failed: {e}")
            if "429" in str(e):
                return {"error": "The AI provider is temporarily rate-limited "
                                  "(too many requests in a short time). Wait "
                                  "20-30 seconds and try again."}, 429
            return {"error": "Couldn't regenerate the report. Please try again."}, 502

        reply_text = "I've updated the final report below to reflect our conversation."
        if wants_pdf:
            reply_text += (f' <a href="/api/export-pdf/{session_id}" target="_blank" '
                            f'class="chat-pdf-link">Download the updated PDF &darr;</a>')

        return {
            "reply_html": f"<p>{reply_text}</p>",
            "tool_call_log": tool_call_log,
            "updated_report_html": ai_report_html,
        }

    prior_messages = _conversation_store[session_id]
    try:
        result = continue_agent(
            messages=prior_messages, follow_up_text=follow_up,
            latitude=float(latitude), longitude=float(longitude), client=client,
        )
    except Exception as e:
        app.logger.error(f"Chat turn failed: {e}")
        if "429" in str(e):
            return {"error": "The AI provider is temporarily rate-limited (too many "
                              "requests in a short time). This isn't a comprehension "
                              "issue -- just wait 20-30 seconds and ask again."}, 429
        return {"error": "Couldn't process that message. Please try rephrasing."}, 502

    _conversation_store[session_id] = result["messages"]

    try:
        reply_html = md.markdown(result["report_text"], extensions=["tables"])
    except Exception:
        reply_html = f"<pre>{result['report_text']}</pre>"

    return {
        "reply_html": reply_html,
        "tool_call_log": result.get("tool_call_log", []),
        "updated_report_html": None,
    }


def _sanitize_for_pdf(text: str) -> str:
    """xhtml2pdf's base font can't render most non-ASCII punctuation --
    they show as black squares. First swap common ones for clean ASCII
    equivalents, then catch anything else that slips through. Also strips
    a couple of content patterns the AI sometimes adds despite being told
    not to (duplicate title/header, invented signature blocks)."""
    replacements = {
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "--",
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u00a0": " ", "\u2026": "...",
        "\u3010": "[", "\u3011": "]",
        "\u2192": "->",
        "\u2264": "<=", "\u2265": ">=",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    text = text.encode("latin-1", errors="ignore").decode("latin-1")
    return text


def _strip_redundant_content(html: str) -> str:
    """Removes patterns the AI sometimes adds despite prompt instructions:
    a duplicate HEATLINE title/header line near the top, and a 'Prepared
    by' / signature block near the bottom."""
    import re
    # Strip a leading paragraph/heading that just re-states "HEATLINE" +
    # site name + date, if present as the very first block of content.
    html = re.sub(
        r'^\s*<(h[1-4]|p)[^>]*>\s*HEATLINE[^<]*</\1>\s*',
        '', html, count=1, flags=re.IGNORECASE,
    )
    html = re.sub(
        r'^\s*<p>\s*<em>[^<]*Downtown[^<]*-\s*\d{4}-\d{2}-\d{2}[^<]*</em>\s*</p>\s*',
        '', html, count=1, flags=re.IGNORECASE,
    )
    # Strip a trailing "Prepared by ... Date: ..." block, if present.
    html = re.sub(
        r'<p>\s*<strong>\s*Prepared by\s*:.*?</p>\s*(<p>\s*<strong>\s*Date\s*:.*?</p>\s*)?',
        '', html, flags=re.IGNORECASE | re.DOTALL,
    )
    return html


@app.route("/api/export-pdf/<session_id>", methods=["GET"])
def api_export_pdf(session_id):
    entry = _report_html_store.get(session_id)
    if not entry:
        return {"error": "No report found for this session. Please generate a "
                          "new assessment first."}, 404

    safe_html = _sanitize_for_pdf(_strip_redundant_content(entry["html"]))
    safe_site_name = _sanitize_for_pdf(entry["site_name"])
    safe_location = _sanitize_for_pdf(entry.get("location", ""))

    pdf_document = f"""
    <html>
    <head>
    <style>
        @page {{ size: letter; margin: 1.8cm; }}
        body {{ font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; color: #211d18; }}
        h1 {{ font-size: 19pt; color: #211d18; border-bottom: 2px solid #ff7a33; padding-bottom: 6px; }}
        h2, h3 {{ color: #211d18; }}
        .meta {{ color: #6b6355; font-size: 9pt; margin-bottom: 18px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 7.5pt;
                 table-layout: auto; }}
        th, td {{ border: 1px solid #cfc4a4; padding: 4px 5px; text-align: left;
                  word-wrap: break-word; overflow-wrap: break-word; white-space: normal; }}
        th {{ background: #211d18; color: #e9e2cd; }}
        table th:first-child, table td:first-child {{ width: 40%; }}
        table th:last-child, table td:last-child {{ width: 18%; }}
        .footer {{ margin-top: 26px; font-size: 7.5pt; color: #6b6355; border-top: 1px solid #cfc4a4; padding-top: 8px; }}
    </style>
    </head>
    <body>
        <h1>Heatline -- Site Safety Bulletin</h1>
        <p class="meta">
            <strong>{safe_site_name}</strong><br/>
            {entry['work_date']}{' - ' + safe_location if safe_location else ''}
        </p>
        {safe_html}
        <div class="footer">
            Generated by Heatline -- an AI agent built on FortyGuard's Temperature API,
            using published OSHA/NOAA/ASHRAE thresholds. This document reflects data and
            reasoning available at time of generation and does not replace professional
            safety judgment.
        </div>
    </body>
    </html>
    """

    pdf_buffer = io.BytesIO()
    pisa_status = pisa.CreatePDF(io.StringIO(pdf_document), dest=pdf_buffer)
    if pisa_status.err:
        return {"error": "Could not generate the PDF. Please try again."}, 502

    pdf_bytes = pdf_buffer.getvalue()
    filename = f"heatline_{safe_site_name.replace(' ', '_')}_{entry['work_date']}.pdf"

    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/portfolio")
def portfolio_page():
    return render_template("portfolio.html")


@app.route("/api/portfolio-sweep", methods=["POST"])
def api_portfolio_sweep():
    data = request.get_json(silent=True)
    if not data or not data.get("sites"):
        return {"error": "Add at least one site first."}, 400

    sites = data["sites"]
    if len(sites) > 10:
        return {"error": "Please limit a sweep to 10 sites at a time."}, 400

    for s in sites:
        if not all(k in s for k in ("name", "latitude", "longitude", "work_date")):
            return {"error": "Each site needs a name, location, and work date."}, 400

    try:
        d = date.fromisoformat(sites[0]["work_date"])
    except Exception:
        return {"error": "Invalid date on one of the sites."}, 400

    window_start = (d - timedelta(days=3)).isoformat()
    window_end = (d + timedelta(days=3)).isoformat()

    try:
        client = FortyGuardClient()
    except Exception as e:
        return {"error": f"Could not connect to FortyGuard: {e}"}, 502

    try:
        result = run_portfolio_sweep(sites, client, window_start, window_end)
    except Exception as e:
        app.logger.error(f"Portfolio sweep failed: {e}")
        if "429" in str(e):
            return {"error": "The AI provider is temporarily rate-limited. Wait "
                              "20-30 seconds and try again."}, 429
        return {"error": "The sweep could not be completed. Please try again."}, 502

    try:
        summary_html = md.markdown(result["summary_text"])
    except Exception:
        summary_html = f"<p>{result['summary_text']}</p>"

    return {"sites": result["sites"], "summary_html": summary_html}


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)