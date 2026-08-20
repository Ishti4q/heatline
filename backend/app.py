"""
app.py

Flask web frontend for Heatline. Wired to the real agentic loop (agent.py)
-- the AI decides which FortyGuard tools to call, not us. Includes address
geocoding, input validation, error handling, a chat-style follow-up thread
where a supervisor can push back or ask questions, and a "Regenerate Final
Report" action that synthesizes the whole conversation into one clean,
final safety bulletin. Rate-limit (429) errors from the AI provider are
surfaced with a clear "wait and retry" message instead of a generic failure.
"""

from flask import Flask, render_template, request
from dotenv import load_dotenv
load_dotenv()

from datetime import date, timedelta
import uuid
import requests as http_requests
import markdown as md
from fortyguard import FortyGuardClient
from agent import run_agent, continue_agent, synthesize_final_report

app = Flask(__name__)

# In-memory store of conversation history, keyed by a simple session id.
# Fine for a hackathon demo (single process); a real deployment would use
# a proper session store or database instead.
_conversation_store = {}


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


@app.route("/api/whatif", methods=["POST"])
def api_whatif():
    """A single chat turn -- returns the agent's conversational reply, does
    NOT overwrite the official report. The frontend appends this as a new
    chat bubble. Can be called again and again -- if the AI provider is
    rate-limited, the error clearly says so instead of failing silently."""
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
                              "requests in a short time). Wait about 20-30 seconds "
                              "and ask again."}, 429
        return {"error": "Couldn't process that message. Please try rephrasing."}, 502

    _conversation_store[session_id] = result["messages"]

    try:
        reply_html = md.markdown(result["report_text"], extensions=["tables"])
    except Exception:
        reply_html = f"<pre>{result['report_text']}</pre>"

    return {
        "reply_html": reply_html,
        "tool_call_log": result.get("tool_call_log", []),
    }


@app.route("/api/regenerate", methods=["POST"])
def api_regenerate():
    """Synthesizes the full conversation into one clean, final report. Can
    be clicked again and again -- if the AI provider is rate-limited, the
    error clearly says so and the user just retries after a short wait."""
    data = request.get_json(silent=True)
    if not data:
        return {"error": "No data received."}, 400

    session_id = data.get("session_id")
    latitude = data.get("latitude")
    longitude = data.get("longitude")

    if not session_id or session_id not in _conversation_store:
        return {"error": "This session has expired -- please generate a new "
                          "assessment first."}, 400

    try:
        client = FortyGuardClient()
    except Exception as e:
        return {"error": f"Could not connect to FortyGuard: {e}"}, 502

    prior_messages = _conversation_store[session_id]

    try:
        result = synthesize_final_report(
            messages=prior_messages, latitude=float(latitude),
            longitude=float(longitude), client=client,
        )
    except Exception as e:
        app.logger.error(f"Regeneration failed: {e}")
        if "429" in str(e):
            return {"error": "The AI provider is temporarily rate-limited (too many "
                              "requests in a short time). Wait about 20-30 seconds "
                              "and click Regenerate again."}, 429
        return {"error": "Couldn't regenerate the final report. Please try again."}, 502

    try:
        ai_report_html = md.markdown(result["report_text"], extensions=["tables"])
    except Exception:
        ai_report_html = f"<pre>{result['report_text']}</pre>"

    return {
        "ai_report_html": ai_report_html,
        "tool_call_log": result.get("tool_call_log", []),
    }


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)