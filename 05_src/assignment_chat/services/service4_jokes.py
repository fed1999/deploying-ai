import random
from typing import Optional, Dict, Any

# Static joke dataset + avoiding assignment-restricted topics (cats/dogs, zodiac, Taylor Swift)
JOKES = [
    "I told my computer I needed a break… it said: 'No problem — I’ll go to sleep.'",
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "I tried to catch fog yesterday. Mist.",
    "Why did the scarecrow get promoted? He was outstanding in his field.",
    "I asked my GPS for directions… it said, 'Make a U-turn when possible.' Same, honestly.",
    "Parallel lines have so much in common. It’s a shame they’ll never meet.",
    "Why don’t eggs tell jokes? They’d crack each other up.",
    "I used to play piano by ear… now I use my hands.",
    "Why did the bicycle fall over? It was two-tired.",
    "I told a joke about time travel… but you didn’t like it.", 
]

# Optional: joke categories (still random within each)
CATEGORIES = {
    "tech": [
        "I told my computer I needed a break… it said: 'No problem — I’ll go to sleep.'",
        "Why do programmers prefer dark mode? Because light attracts bugs.",
    ],
    "general": JOKES,
}

# This function is exposed to the LLM via OpenAI function calling.
# The model selects when to call it; logic remains deterministic.
def get_random_joke(category: Optional[str] = None) -> Dict[str, Any]:
    """
    Service 4 function tool: returns a random joke (safe list).
    """
    cat = (category or "general").strip().lower()
    pool = CATEGORIES.get(cat, JOKES)
    return {"category": cat, "joke": random.choice(pool)}