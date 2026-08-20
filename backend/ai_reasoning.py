"""
ai_reasoning.py

Calls Groq (free tier, no billing needed) to generate Heatline's plain-language
safety summary, schedule recommendation, and cost/ROI reasoning.

Same provider and pattern used for Oneno's ai.js -- just ported to Python here
since the backend needs the API key to stay server-side (per FortyGuard's
hard rule confirmed in the hackathon FAQ), not client-side like a browser
extension.
"""

import requests
from config import GROQ_API_KEY, GROQ_API_URL, GROQ_MODEL


def call_ai(system_prompt: str, user_message: str) -> str | None:
    """Single funnel for every LLM call -- makes swapping providers later
    (e.g. if a hackathon partner track requires a specific model) a one-line
    change, same principle as Oneno's ai.js."""
    try:
        response = requests.post(
            GROQ_API_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {GROQ_API_KEY}",
            },
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        print(f"[Heatline] AI call failed: {e}")
        if hasattr(e, "response") and e.response is not None:
            print(f"[Heatline] Response body: {e.response.text}")
        return None
    except (KeyError, IndexError) as e:
        print(f"[Heatline] Unexpected response shape: {e}")
        return None


def generate_safety_report(system_prompt: str, user_prompt: str) -> str:
    """Wraps call_ai with a friendly failure message for the pipeline."""
    result = call_ai(system_prompt, user_prompt)
    if result is None:
        return (
            "[AI generation failed -- check your GROQ_API_KEY in config.py "
            "or the environment variable GROQ_API_KEY. See console output "
            "above for the exact error.]"
        )
    return result
