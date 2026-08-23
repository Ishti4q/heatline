<div align="center">

# 🌡️ Heatline

### An AI agent that plans your crew's day, defends it in dollars, and refuses to lie to protect a deadline.

[![Live Demo](https://img.shields.io/badge/demo-live-ff7a33?style=for-the-badge)](https://heatline.onrender.com)
[![Built with FortyGuard](https://img.shields.io/badge/built%20on-FortyGuard%20Temperature%20API-211d18?style=for-the-badge)](https://www.fortyguard.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-4c7a5e?style=for-the-badge)](./LICENSE)

**[🔗 Try it live](https://heatline.onrender.com)** &nbsp;•&nbsp; **[📊 Portfolio monitor](https://heatline.onrender.com/portfolio)** &nbsp;•&nbsp; Built solo for **FortyGuard Hackathon '26** — Agentic AI track

</div>

---

## The problem

Every summer, outdoor crews make the same silent bet: push through the heat because the schedule says so, or lose the day.

- 🌡️ **~45 million** U.S. workers face regular outdoor heat exposure
- ⚠️ Heat-related deaths among workers over 65 have risen **85%** in the last two decades
- 📉 Labor productivity drops **2–3% per degree** above 20°C

Most tools available to a supervisor are a weather app and a gut feeling. Neither one tells you what to actually *do*.

## What Heatline does

Heatline is an **autonomous agent**, not a scripted pipeline. Give it a site, date, crew size, and shift hours — it decides for itself which FortyGuard endpoints it needs, fetches real exposure data, and reasons through a full safety plan:

| Step | What happens |
|---|---|
| 🧭 **Decides its own data needs** | Calls `get_daily_temperature_snapshot`, `get_exposure_duration`, and `get_comfort_profile` — in whatever order the situation calls for, never re-fetching data it already has |
| 📋 **Builds the safety picture** | A full hour-by-hour table against the OSHA high-heat trigger — not just a single "is it hot today" number |
| 💵 **Defends the plan in dollars** | Cost/ROI computed correctly *per hour*, then summed — safe option vs. unsafe option, one final reconciled number |
| 💬 **Argues back** | Push it in live chat — "cut the crew," "give me max savings" — and it re-reasons honestly instead of just agreeing. It will flag a genuine safety risk (like an undersized crew) even while still giving you the numbers you asked for |
| 📄 **Hands you a real document** | One click exports a clean, printable PDF safety bulletin |
| 🗺️ **Watches your whole portfolio** | Sweep several job sites at once, ranked by risk — the exact "monitoring agent" pattern FortyGuard's own team named as an ideal use case |

## See it in action

> On a real, NWS-verified extreme-heat day in Phoenix, AZ (peak 40.5°C), Heatline correctly flagged **161 of 168 hours** as unsafe, recommended a 2-hour safe morning window instead of the full shift, and calculated a **$2,452.20** saving in wages and lost productivity — all cited back to the real data it fetched.

## Tech

- **Backend:** Flask
- **Agent reasoning:** Groq (LLM tool-calling)
- **Data:** FortyGuard Temperature API (real exposure data, not simulated)
- **PDF export:** xhtml2pdf
- **Geocoding:** OpenStreetMap Nominatim

## Known limitation

Heatline runs on Groq's **free** API tier to keep this project at $0 end-to-end. Under heavy use, you may occasionally see a brief "temporarily rate-limited" message — it resolves within 20–60 seconds and would not occur on a paid tier.

## Why I built this

Knowing something is dangerous and having a tool that tells you what to actually do about it, honestly, are two very different things. Heatline is my attempt to close that gap.

---

<div align="center">
<sub>Built solo by <a href="https://github.com/Ishti4q">Ishti4q</a> for FortyGuard Hackathon '26</sub>
</div>
