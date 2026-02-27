import json
import random
from pathlib import Path

# Output location
OUT = Path(__file__).resolve().parent.parent / "data" / "service2_dataset.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)

# Fixed seed to provide reproducible dataset generation
random.seed(7)

# The vocabulary for the dataset
# Avoiding restricted topics

REGIONS = [
    "Toronto", "York Region", "Durham Region", "Peel Region",
    "Halton Region", "Simcoe County", "Kawarthas", "Niagara",
    "Prince Edward County", "Muskoka", "Algonquin Gateway",
    "Bruce Peninsula", "Georgian Bay", "Ottawa Valley",
]

SEASONS = ["winter", "spring", "summer", "fall"]
VIBES = ["quiet", "scenic", "cozy", "windy", "misty", "bright", "crisp", "dramatic"]
ACTIVITIES = ["walk", "hike", "paddle", "picnic", "stroll", "cycle", "photo-spot", "lookout"]
DIFFICULTIES = ["easy", "moderate", "challenging"]
DURATIONS = ["30–45 minutes", "1–2 hours", "2–3 hours", "half day", "full day"]

# Environmental features used to diversify semantic embeddings
FEATURES = [
    "boardwalk", "river bend", "escarpment edge", "old-growth grove", "wide meadow",
    "stone ruins", "rail trail", "hidden staircase", "marsh overlook", "lighthouse view",
    "glacial boulder", "quiet inlet", "sunset ridge", "wildflower patch", "waterfall ledge",
]

SAFETY_TIPS = [
    "Bring traction if paths are icy.",
    "Check daylight hours and plan a turnaround time.",
    "Carry water even in cooler weather.",
    "Stay on marked paths to protect fragile areas.",
    "If winds pick up near open water, keep a safe distance from edges.",
    "Let someone know your plan when going off the main routes.",
]

PACKING = [
    "water bottle", "warm layer", "snacks", "light rain shell", "portable phone charger",
    "small first-aid kit", "headlamp", "map screenshot", "hand warmers",
]

ACCESS_NOTES = [
    "Mostly flat routes with a few gentle inclines.",
    "Short, steep segments near viewpoints.",
    "Packed gravel paths; suitable for many wheels.",
    "Narrow footpaths in sections; take care after rain.",
    "Stairs present at one entry point; alternate route available.",
]

# Names for fictional places
PLACE_PREFIX = ["Cedar", "Maple", "Birch", "Pine", "Iron", "Silver", "Golden", "Raven", "Granite", "Harbour", "Foxglove", "Drift"]
PLACE_SUFFIX = ["Ridge", "Point", "Glen", "Bluffs", "Landing", "Hollow", "Heights", "Lookout", "Marsh", "Creek", "Cove", "Meadow", "Falls"]

def make_place_name(i: int) -> str:
    return f"{random.choice(PLACE_PREFIX)} {random.choice(PLACE_SUFFIX)}"

# Creates semantically rich paragraphs for embedding retrieval
def make_doc(doc_id: str, title: str, region: str, season: str, tags: list[str]) -> dict:
    vibe = random.choice(VIBES)
    activity = random.choice(ACTIVITIES)
    feature = random.choice(FEATURES)
    difficulty = random.choice(DIFFICULTIES)
    duration = random.choice(DURATIONS)

    tip = random.choice(SAFETY_TIPS)
    pack = ", ".join(random.sample(PACKING, k=3))
    access = random.choice(ACCESS_NOTES)

    text = (
        f"{title} is a {vibe} {activity} in {region}, best in {season}. "
        f"Expect a {difficulty} route that usually takes {duration}. "
        f"Highlights include a {feature} and a few spots that are excellent for photos.\n\n"
        f"Why go: This micro-adventure works well when you want something simple but memorable—"
        f"enough variety to feel like a getaway without committing to a long drive.\n\n"
        f"Practical notes: {access} "
        f"Packing suggestion: {pack}. Safety note: {tip}"
    )

    return {
        "id": doc_id,
        "title": title,
        "text": text,
        "source": "ontario_micro_adventures_v1",
        "region": region,
        "season": season,
        "tags": tags,
    }

docs = []

# Main guide entries
N_GUIDE = 5000  # configurable to generate larger or smaller data set (the larger it is, the more semantically diverse the dataset is)
for i in range(1, N_GUIDE + 1):
    place = make_place_name(i)
    region = random.choice(REGIONS)
    season = random.choice(SEASONS)
    tags = ["guide", "micro-adventure", region.replace(" ", "-").lower(), season]
    docs.append(make_doc(f"guide_{i:04d}", f"{place} Micro-Adventure", region, season, tags))

# Packing mini-notes (keeping docs short to help answer focused questions)
N_PACK = 300
for i in range(1, N_PACK + 1):
    season = random.choice(SEASONS)
    title = f"{season.title()} Packing Notes #{i}"
    pack = ", ".join(random.sample(PACKING, k=5))
    tip = random.choice(SAFETY_TIPS)
    text = (
        f"Packing notes for {season}: recommended items include {pack}. "
        f"Field tip: {tip} "
        f"Use layers and plan for quick changes in conditions."
    )
    docs.append({
        "id": f"pack_{i:04d}",
        "title": title,
        "text": text,
        "source": "ontario_micro_adventures_v1",
        "region": "Ontario",
        "season": season,
        "tags": ["packing", season],
    })

# Decision helper docs (to answers questions for example “Do I need a jacket?”)
N_DECIDE = 200
for i in range(1, N_DECIDE + 1):
    title = f"Comfort & Clothing Heuristics #{i}"
    text = (
        "Clothing heuristics: If temperatures hover near freezing, use a warm outer layer and consider gloves. "
        "If wind is noticeable, add a wind-resistant shell. If conditions are damp, prioritize water-resistant footwear. "
        "For short outings, comfort matters more than minimal packing—bring one extra layer."
    )
    docs.append({
        "id": f"decide_{i:04d}",
        "title": title,
        "text": text,
        "source": "ontario_micro_adventures_v1",
        "region": "Ontario",
        "season": "all",
        "tags": ["comfort", "clothing", "heuristics"],
    })

# Write JSONL where each line is one doc
with OUT.open("w", encoding="utf-8") as f:
    for d in docs:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

size_mb = OUT.stat().st_size / (1024 * 1024)
print(f"Wrote {len(docs)} documents to {OUT} ({size_mb:.2f} MB)")