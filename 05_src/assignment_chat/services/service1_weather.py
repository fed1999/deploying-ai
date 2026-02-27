from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import requests

# Data container returned by Service 1
# Keep the weather response structured (not just a string) so:
# - the UI / app layer can decide how to present it
# - structured fields are passed to the LLM rephraser
@dataclass
class WeatherData:
    place: str
    latitude: float
    longitude: float
    timezone: str
    current: Dict[str, Any]  # current_weather from Open-Meteo
    fetched_from: str        # URL for debugging

# This class encapsulates API calls so app.py stays clean.
class OpenMeteoClient:
    # Endpoint 1: resolve a place name (ex. "Toronto") to lat/long
    GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
    
    # Endpoint 2: fetch current weather/forecast fields for a given lat/long
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, timeout_s: float = 10.0):
        # Network timeout to protect the app from hanging on slow/unresponsive requests
        self.timeout_s = timeout_s

    # Geocode a place name to coordinates
    # Returns:
    # - dict with name/country/lat/lon if found
    # - None if the place can't be resolved
    # Request count=1 because we only need the top match.
    def geocode(self, place: str) -> Optional[Dict[str, Any]]:
        params = {"name": place, "count": 1, "language": "en", "format": "json"}
        r = requests.get(self.GEO_URL, params=params, timeout=self.timeout_s)
        r.raise_for_status()
        data = r.json()

        results = data.get("results") or []
        if not results:
            return None

        top = results[0]
        return {
            "name": top.get("name", place),
            "country": top.get("country", ""),
            "latitude": float(top["latitude"]),
            "longitude": float(top["longitude"]),
        }

    # Fetch current weather for a place name
    # 1) geocode place → lat/lon,
    # 2) call Open-Meteo forecast endpoint requesting "current" fields,
    # 3) return a WeatherData object (structured and easy to pass to the LLM rephraser).
    def get_current_weather(self, place: str) -> WeatherData:
        geo = self.geocode(place)
        if not geo:
            raise ValueError(f"I couldn’t find a location matching '{place}'. Try a larger nearby city.")

        params = {
            "latitude": geo["latitude"],
            "longitude": geo["longitude"],

            # Request specific current fields to help LLM justify its advice (ex. for jacket recmmendations based on rain)
            "current": (
                "temperature_2m,"
                "apparent_temperature,"
                "relative_humidity_2m,"
                "precipitation,"
                "rain,"
                "snowfall,"
                "cloud_cover,"
                "wind_speed_10m,"
                "wind_direction_10m,"
                "weather_code,"
                "is_day"
            ),
            # Unit and timezone settings
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",   # IMPORTANT: key is wind_speed_unit (not windspeed_unit)
            "timezone": "auto",
        }
        r = requests.get(self.FORECAST_URL, params=params, timeout=self.timeout_s)
        r.raise_for_status()
        data = r.json()

        # For compatibility with different versions of Open-Meteo as I ran into some issues
        current = data.get("current") or data.get("current_weather")

        if not current:
            raise RuntimeError("API returned no current weather data.")

        # User-friendly label for UI/LLM response
        place_label = geo["name"] + (f", {geo['country']}" if geo["country"] else "")

        return WeatherData(
            place=place_label,
            latitude=float(data.get("latitude", geo["latitude"])),
            longitude=float(data.get("longitude", geo["longitude"])),
            timezone=str(data.get("timezone", "auto")),
            current=dict(current),
            fetched_from=str(r.url),
        )

    # app.py uses this to pass weather data into the LLM as JSON.
    @staticmethod
    def to_dict(weather: WeatherData) -> Dict[str, Any]:
        return asdict(weather)