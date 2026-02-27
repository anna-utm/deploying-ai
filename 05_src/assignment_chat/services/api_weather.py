"""
Weather Service for Nova (Open‑Meteo Integration)

This module implements the weather query service used by Nova. It handles:
    - Extracting a geographic reference from free‑form user text.
    - Parsing direct coordinates such as "43.65, -79.38".
    - Geocoding place names using Open‑Meteo’s free geocoding API.
    - Fetching and summarizing current weather conditions from Open‑Meteo.
    - Returning a concise natural‑language summary with light advice.

Design principles:
    - Strict location resolution (fail fast if ambiguous).
    - No guessing or hallucinating locations.
    - Minimal transformation of API data to friendly, conversational summary.
    - Cache geocoding responses for performance and rate‑limit friendliness.
"""

import re
import requests
from functools import lru_cache
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Open-Meteo Endpoints
# ---------------------------------------------------------------------------

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"

# User-Agent for polite API use; helps API providers identify benign traffic
UA = "NovaAssignmentChat/1.0 (+https://github.com/anna-utm/deploying-ai) python-requests"
HDRS = {"User-Agent": UA}


# ---------------------------------------------------------------------------
# Coordinate Parsing
# ---------------------------------------------------------------------------

def _maybe_parse_latlon(text: str) -> Optional[Tuple[float, float]]:
    """
    Detect whether the user text contains direct 'lat, lon' coordinates.

    Examples:
        "43.65, -79.38"
        "Latitude 51.50 Longitude -0.12"

    Args:
        text: Raw user input.

    Returns:
        (lat, lon) if valid and within bounds, otherwise None.
    """
    m = re.search(r"([-+]?\d{1,3}(?:\.\d+)?)[,\s]+([-+]?\d{1,3}(?:\.\d+)?)", text)
    if not m:
        return None

    try:
        lat = float(m.group(1))
        lon = float(m.group(2))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return (lat, lon)
    except ValueError:
        pass
    return None


# ---------------------------------------------------------------------------
# Location Phrase Extraction
# ---------------------------------------------------------------------------

def _extract_place_query(user_input: str) -> Optional[str]:
    """
    Extract a place name from phrases like:
        'weather in Mississauga'
        'weather for Paris?'

    If no such pattern is found, return the input trimmed of punctuation.

    Args:
        user_input: Free‑form user text.

    Returns:
        A candidate location string or None if input was empty.
    """
    t = user_input.strip()
    if not t:
        return None

    m = re.search(r"weather (?:in|at|for)\s+(.+)", t, flags=re.IGNORECASE)
    return (m.group(1) if m else t).strip(" ?!.")


# ---------------------------------------------------------------------------
# Geocoding (cached)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=256)
def geocode_place(q: str) -> Optional[Tuple[float, float, dict]]:
    """
    Resolve a place name to coordinates using Open‑Meteo's free geocoder.

    Args:
        q: Location query (e.g., "Toronto", "Mississauga").

    Returns:
        (lat, lon, metadata) or None if the place is not found.
        metadata = { "name": ..., "country": ..., "admin1": ... }
    """
    if not q:
        return None

    try:
        resp = requests.get(
            GEOCODE_URL,
            params={"name": q, "count": 1, "format": "json"},
            timeout=10,
            headers=HDRS,
        )
        resp.raise_for_status()
        js = resp.json()

        matches = js.get("results") or []
        if not matches:
            return None

        r0 = matches[0]
        lat = float(r0["latitude"])
        lon = float(r0["longitude"])
        meta = {
            "name": r0.get("name"),
            "country": r0.get("country"),
            "admin1": r0.get("admin1"),
        }
        return (lat, lon, meta)

    except Exception:
        return None


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------

def _format_place(meta: dict, fallback_text: str) -> str:
    """
    Build a human-readable location name from geocoding metadata.
    Falls back to user-provided text if metadata is incomplete.
    """
    parts = [meta.get("name"), meta.get("admin1"), meta.get("country")]
    name = ", ".join([p for p in parts if p])
    return name or fallback_text


# ---------------------------------------------------------------------------
# Location Resolution
# ---------------------------------------------------------------------------

def resolve_location_strict(user_input: str) -> Tuple[str, float, float]:
    """
    Strict location resolution workflow:

      1. If the input contains direct 'lat,lon' coordinates, parse them.
      2. Otherwise, attempt geocoding using the extracted place name.
      3. If geocoding fails, raise ValueError with a helpful explanation.

    Args:
        user_input: Free-form text describing a location.

    Returns:
        (display_name, lat, lon)

    Raises:
        ValueError if no valid location can be confidently determined.
    """
    # 1) Check for direct coordinates
    latlon = _maybe_parse_latlon(user_input)
    if latlon:
        lat, lon = latlon
        return (f"{lat:.4f}, {lon:.4f}", lat, lon)

    # 2) Attempt geocoding
    place_q = _extract_place_query(user_input) or ""
    g = geocode_place(place_q.lower())
    if g:
        lat, lon, meta = g
        display = _format_place(meta, place_q)
        return (display, lat, lon)

    # 3) Fail fast, encourage user to clarify
    raise ValueError(
        "I couldn’t resolve that location with enough confidence. "
        "Please provide more detail (e.g., 'City, Country' or 'City, State, Country'), "
        "or share coordinates as 'lat, lon' (e.g., '43.6532, -79.3832')."
    )


# ---------------------------------------------------------------------------
# Weather Summary
# ---------------------------------------------------------------------------

def describe_weather(user_input: str) -> str:
    """
    Produce a friendly, human‑readable weather summary.

    Steps:
        1. Resolve location strictly (coordinates or geocoding).
        2. Call Open‑Meteo's weather API for:
            - current temperature
            - apparent temperature
            - relative humidity
            - weather code
            - wind speed
        3. Build a concise sentence-level summary with mild advice.

    Args:
        user_input: Free‑form user prompt referring to a location.

    Returns:
        A natural‑language weather summary, or an actionable error message.
    """
    # Resolve location (strictly)
    try:
        display_name, lat, lon = resolve_location_strict(user_input)
    except ValueError as e:
        return str(e)

    # Build weather API URL — no API key required
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m"
        "&hourly=temperature_2m,precipitation_probability"
        "&timezone=auto"
    )

    # Fetch and parse weather data
    try:
        resp = requests.get(url, timeout=10, headers=HDRS)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return (
            "I couldn’t reach the weather service just now. "
            "Please try again in a moment or provide coordinates to retry."
        )

    cur = data.get("current", {})
    temp = cur.get("temperature_2m")
    feels = cur.get("apparent_temperature")
    wind = cur.get("wind_speed_10m")
    rh = cur.get("relative_humidity_2m")
    code = cur.get("weather_code")

    # Simple advice generation
    advice = []
    if isinstance(temp, (int, float)):
        if temp <= 0:
            advice.append("bundle up")
        elif temp >= 28:
            advice.append("dress light and stay hydrated")

    if isinstance(wind, (int, float)) and wind >= 30:
        advice.append("expect a brisk breeze")

    # Light mapping of numerical weather codes
    conditions = {
        0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
        61: "light rain", 63: "rain", 65: "heavy rain",
        71: "snow", 80: "rain showers"
    }
    cond = conditions.get(code, "mixed conditions")

    # Construct user-friendly summary
    parts = [f"Weather in **{display_name}** right now: {cond}."]
    if temp is not None and feels is not None:
        parts.append(f"Temperature **{temp}°C** (feels like **{feels}°C**).")
    if rh is not None:
        parts.append(f"Humidity **{rh}%**.")
    if wind is not None:
        parts.append(f"Wind **{wind} km/h**.")
    if advice:
        parts.append("Tip: " + ", ".join(advice) + ".")

    return " ".join(parts)
