# services/service3_planner.py
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, List

# Structured input schema for the planner tool
# The LLM extracts these fields via function calling.
# All fields are optional so partial user requests still work.
@dataclass
class PlanInput:
    start_city: Optional[str] = None          # Starting location
    season: Optional[str] = None              # "winter", "spring", ...
    duration_hours: Optional[float] = None    # e.g. 3
    budget_cad: Optional[float] = None        # e.g. 40
    group_size: Optional[int] = None          # e.g. 2
    has_car: Optional[bool] = None            # False means transit-friendly
    vibe: Optional[str] = None                # "quiet", "adventurous", etc.
    constraints: Optional[str] = None         # any extra notes

# Deterministic planning function
# This function is intentionally NON-LLM:
# - The model calls it using function calling
# - Produces structured output consumed by the LLM afterward
def make_micro_adventure_plan(plan: PlanInput) -> Dict[str, Any]:
    city = plan.start_city or "your city"
    season = plan.season or "the current season"
    hours = plan.duration_hours or 3
    budget = plan.budget_cad or 40
    group = plan.group_size or 1
    has_car = plan.has_car
    vibe = plan.vibe or "balanced"

    # Transportation assumption
    transit_note = "Transit-friendly (no car needed)." if has_car is False else "Car optional."

    # Simple rule-based itinerary generation
    itinerary = [
        {"time": "T+0:00", "activity": f"Start in {city}. Quick warm drink + check gear ({season})."},
        {"time": "T+0:20", "activity": f"Head to a nearby park/trail/neighbourhood walk ({vibe} pace)."},
        {"time": "T+1:20", "activity": "Micro-mission: photos, scavenger hunt, or sketching stop."},
        {"time": "T+2:10", "activity": "Snack break + warm-up indoors briefly (library/café/community space)."},
        {"time": f"T+{hours:0.2f}", "activity": "Return and debrief: best moment + next micro-adventure idea."},
    ]

    # Packing recommendations (rule-based by season and method of transport)
    packing_list = [
        "Water bottle",
        "Snack",
        "Phone + power bank",
        "Tissues / hand sanitizer",
    ]
    if season.lower().startswith("win"):
        packing_list += ["Warm jacket", "Gloves", "Hat", "Warm socks", "Hand warmers (optional)"]
    if has_car is False:
        packing_list += ["Transit card / fare", "Offline map screenshot"]

    # Rough cost estimation
    budget_breakdown = [
        {"item": "Transit", "estimate_cad": 10 if has_car is False else 0},
        {"item": "Warm drink", "estimate_cad": 6 * group},
        {"item": "Snack", "estimate_cad": 5 * group},
        {"item": "Buffer", "estimate_cad": max(0, budget - (10 if has_car is False else 0) - (6 * group) - (5 * group))},
    ]

    # Basic safety reminders
    safety_notes = [
        "Tell someone your rough route and expected return time.",
        "Dress in layers; adjust if you start sweating.",
        "If conditions are icy, prioritize well-lit/maintained paths.",
    ]

    return {
        "inputs": asdict(plan),
        "summary": f"{hours}h {season} micro-adventure for {group} in/near {city}. {transit_note}",
        "itinerary": itinerary,
        "packing_list": packing_list,
        "budget_breakdown": budget_breakdown,
        "safety_notes": safety_notes,
    }