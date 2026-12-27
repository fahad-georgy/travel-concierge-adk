"""Strictly synthetic tools for the WanderWise Smart Travel Concierge (Google ADK).

All data in this module is fictional and held in-memory. Every tool validates inputs
with Pydantic v2 schemas, returns JSON-serializable dictionaries, and catches all
validation and domain errors so unhandled exceptions never reach the LLM agent.
"""

from __future__ import annotations

import hashlib
from typing import Any

from google.adk.tools import ToolContext
from pydantic import ValidationError

from travel_concierge.schemas import (
    BookingRequestInput,
    BookingRequestOutput,
    FlightOption,
    FlightSearchInput,
    FlightSearchOutput,
    HotelOption,
    HotelSearchInput,
    HotelSearchOutput,
    ToolErrorCode,
    ToolErrorResponse,
    TripBudgetBreakdown,
    TripBudgetInput,
    TripBudgetOutput,
)

SUPPORTED_AIRPORTS: dict[str, str] = {
    "JFK": "New York",
    "NRT": "Tokyo",
    "LHR": "London",
    "CDG": "Paris",
}

CITY_ALIASES: dict[str, str] = {
    "new york": "New York",
    "new york city": "New York",
    "nyc": "New York",
    "jfk": "New York",
    "tokyo": "Tokyo",
    "tyo": "Tokyo",
    "nrt": "Tokyo",
    "london": "London",
    "lon": "London",
    "lhr": "London",
    "paris": "Paris",
    "par": "Paris",
    "cdg": "Paris",
}

CONTINGENCY_RATES: dict[str, float] = {
    "budget": 0.05,
    "moderate": 0.10,
    "luxury": 0.15,
}

LODGING_TAX_RATE: float = 0.14
HIGH_VALUE_BOOKING_THRESHOLD_USD: float = 500.0

# Strictly fictional flight catalog covering all directional pairs among JFK, NRT, LHR, CDG.
SYNTHETIC_FLIGHT_CATALOG: tuple[dict[str, Any], ...] = (
    # JFK <-> NRT
    {
        "flight_id": "WW-101",
        "airline": "WanderAir",
        "origin": "JFK",
        "destination": "NRT",
        "departure_time": "10:30",
        "duration_hours": 14.2,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 890.0,
    },
    {
        "flight_id": "WW-102",
        "airline": "CloudNine Airways",
        "origin": "JFK",
        "destination": "NRT",
        "departure_time": "13:45",
        "duration_hours": 16.5,
        "stops": 1,
        "cabin_class": "economy",
        "price_usd": 720.0,
    },
    {
        "flight_id": "WW-103",
        "airline": "WanderAir",
        "origin": "JFK",
        "destination": "NRT",
        "departure_time": "10:30",
        "duration_hours": 14.2,
        "stops": 0,
        "cabin_class": "premium_economy",
        "price_usd": 1450.0,
    },
    {
        "flight_id": "WW-104",
        "airline": "Zephyr Express",
        "origin": "JFK",
        "destination": "NRT",
        "departure_time": "22:15",
        "duration_hours": 14.0,
        "stops": 0,
        "cabin_class": "business",
        "price_usd": 3400.0,
    },
    {
        "flight_id": "WW-105",
        "airline": "WanderAir",
        "origin": "NRT",
        "destination": "JFK",
        "departure_time": "17:00",
        "duration_hours": 13.0,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 860.0,
    },
    {
        "flight_id": "WW-106",
        "airline": "Zephyr Express",
        "origin": "NRT",
        "destination": "JFK",
        "departure_time": "19:20",
        "duration_hours": 12.8,
        "stops": 0,
        "cabin_class": "business",
        "price_usd": 3350.0,
    },
    # JFK <-> LHR
    {
        "flight_id": "WW-201",
        "airline": "Atlas Mock Air",
        "origin": "JFK",
        "destination": "LHR",
        "departure_time": "19:00",
        "duration_hours": 7.1,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 510.0,
    },
    {
        "flight_id": "WW-202",
        "airline": "WanderAir",
        "origin": "JFK",
        "destination": "LHR",
        "departure_time": "21:30",
        "duration_hours": 7.0,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 640.0,
    },
    {
        "flight_id": "WW-203",
        "airline": "WanderAir",
        "origin": "JFK",
        "destination": "LHR",
        "departure_time": "21:30",
        "duration_hours": 7.0,
        "stops": 0,
        "cabin_class": "premium_economy",
        "price_usd": 1080.0,
    },
    {
        "flight_id": "WW-204",
        "airline": "CloudNine Airways",
        "origin": "JFK",
        "destination": "LHR",
        "departure_time": "22:45",
        "duration_hours": 6.9,
        "stops": 0,
        "cabin_class": "business",
        "price_usd": 2450.0,
    },
    {
        "flight_id": "WW-205",
        "airline": "Atlas Mock Air",
        "origin": "LHR",
        "destination": "JFK",
        "departure_time": "11:15",
        "duration_hours": 8.0,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 530.0,
    },
    {
        "flight_id": "WW-206",
        "airline": "CloudNine Airways",
        "origin": "LHR",
        "destination": "JFK",
        "departure_time": "15:40",
        "duration_hours": 7.9,
        "stops": 0,
        "cabin_class": "business",
        "price_usd": 2500.0,
    },
    # JFK <-> CDG
    {
        "flight_id": "WW-301",
        "airline": "Horizon Synthetic",
        "origin": "JFK",
        "destination": "CDG",
        "departure_time": "18:20",
        "duration_hours": 7.4,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 560.0,
    },
    {
        "flight_id": "WW-302",
        "airline": "WanderAir",
        "origin": "JFK",
        "destination": "CDG",
        "departure_time": "20:50",
        "duration_hours": 7.3,
        "stops": 0,
        "cabin_class": "premium_economy",
        "price_usd": 1150.0,
    },
    {
        "flight_id": "WW-303",
        "airline": "Zephyr Express",
        "origin": "JFK",
        "destination": "CDG",
        "departure_time": "22:10",
        "duration_hours": 7.2,
        "stops": 0,
        "cabin_class": "business",
        "price_usd": 2620.0,
    },
    {
        "flight_id": "WW-304",
        "airline": "Horizon Synthetic",
        "origin": "CDG",
        "destination": "JFK",
        "departure_time": "10:45",
        "duration_hours": 8.3,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 575.0,
    },
    # LHR <-> CDG
    {
        "flight_id": "WW-401",
        "airline": "Horizon Synthetic",
        "origin": "LHR",
        "destination": "CDG",
        "departure_time": "08:30",
        "duration_hours": 1.3,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 145.0,
    },
    {
        "flight_id": "WW-402",
        "airline": "Horizon Synthetic",
        "origin": "LHR",
        "destination": "CDG",
        "departure_time": "14:00",
        "duration_hours": 1.3,
        "stops": 0,
        "cabin_class": "business",
        "price_usd": 420.0,
    },
    {
        "flight_id": "WW-403",
        "airline": "Atlas Mock Air",
        "origin": "CDG",
        "destination": "LHR",
        "departure_time": "09:45",
        "duration_hours": 1.3,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 150.0,
    },
    # LHR <-> NRT
    {
        "flight_id": "WW-501",
        "airline": "CloudNine Airways",
        "origin": "LHR",
        "destination": "NRT",
        "departure_time": "11:50",
        "duration_hours": 13.8,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 790.0,
    },
    {
        "flight_id": "WW-502",
        "airline": "CloudNine Airways",
        "origin": "LHR",
        "destination": "NRT",
        "departure_time": "11:50",
        "duration_hours": 13.8,
        "stops": 0,
        "cabin_class": "business",
        "price_usd": 3100.0,
    },
    {
        "flight_id": "WW-503",
        "airline": "WanderAir",
        "origin": "NRT",
        "destination": "LHR",
        "departure_time": "12:30",
        "duration_hours": 14.3,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 810.0,
    },
    # CDG <-> NRT
    {
        "flight_id": "WW-601",
        "airline": "Zephyr Express",
        "origin": "CDG",
        "destination": "NRT",
        "departure_time": "13:15",
        "duration_hours": 13.9,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 820.0,
    },
    {
        "flight_id": "WW-602",
        "airline": "Zephyr Express",
        "origin": "CDG",
        "destination": "NRT",
        "departure_time": "13:15",
        "duration_hours": 13.9,
        "stops": 0,
        "cabin_class": "business",
        "price_usd": 3250.0,
    },
    {
        "flight_id": "WW-603",
        "airline": "Horizon Synthetic",
        "origin": "NRT",
        "destination": "CDG",
        "departure_time": "10:55",
        "duration_hours": 14.4,
        "stops": 0,
        "cabin_class": "economy",
        "price_usd": 805.0,
    },
)

# Strictly fictional hotel catalog across New York, Tokyo, London, and Paris.
SYNTHETIC_HOTEL_CATALOG: tuple[dict[str, Any], ...] = (
    # New York
    {
        "hotel_id": "HTL-NYC1",
        "name": "Pod & Pine Midtown",
        "city": "New York",
        "neighborhood": "Midtown West",
        "stars": 3,
        "nightly_rate_usd": 185.0,
        "amenities": ["Free Wi-Fi", "24h Front Desk", "Luggage Storage"],
    },
    {
        "hotel_id": "HTL-NYC2",
        "name": "The Bryant Foundry Hotel",
        "city": "New York",
        "neighborhood": "Bryant Park",
        "stars": 4,
        "nightly_rate_usd": 310.0,
        "amenities": ["Free Wi-Fi", "Fitness Center", "Rooftop Lounge", "Breakfast Available"],
    },
    {
        "hotel_id": "HTL-NYC3",
        "name": "Grand Gotham Conservatory",
        "city": "New York",
        "neighborhood": "Upper East Side",
        "stars": 5,
        "nightly_rate_usd": 580.0,
        "amenities": ["Spa", "Concierge", "Fine Dining", "Fitness Center", "Valet"],
    },
    # Tokyo
    {
        "hotel_id": "HTL-TYO1",
        "name": "Sakura Transit Inn",
        "city": "Tokyo",
        "neighborhood": "Ueno",
        "stars": 3,
        "nightly_rate_usd": 135.0,
        "amenities": ["Free Wi-Fi", "Coin Laundry", "Express Check-in"],
    },
    {
        "hotel_id": "HTL-TYO2",
        "name": "Shibuya Lantern Boutique",
        "city": "Tokyo",
        "neighborhood": "Shibuya",
        "stars": 4,
        "nightly_rate_usd": 245.0,
        "amenities": ["Free Wi-Fi", "Onsen Bath", "Breakfast Buffet", "Lounge"],
    },
    {
        "hotel_id": "HTL-TYO3",
        "name": "Imperial Sky Gardens Tokyo",
        "city": "Tokyo",
        "neighborhood": "Marunouchi",
        "stars": 5,
        "nightly_rate_usd": 490.0,
        "amenities": ["Panoramic Spa", "Tea Lounge", "Concierge", "Indoor Pool"],
    },
    # London
    {
        "hotel_id": "HTL-LON1",
        "name": "Thames Brickhouse Inn",
        "city": "London",
        "neighborhood": "Southwark",
        "stars": 3,
        "nightly_rate_usd": 165.0,
        "amenities": ["Free Wi-Fi", "Continental Breakfast", "24h Reception"],
    },
    {
        "hotel_id": "HTL-LON2",
        "name": "Bloomsbury Literary Hotel",
        "city": "London",
        "neighborhood": "Bloomsbury",
        "stars": 4,
        "nightly_rate_usd": 285.0,
        "amenities": ["Free Wi-Fi", "Library Bar", "Afternoon Tea", "Gym"],
    },
    {
        "hotel_id": "HTL-LON3",
        "name": "The Mayfair Clocktower",
        "city": "London",
        "neighborhood": "Mayfair",
        "stars": 5,
        "nightly_rate_usd": 540.0,
        "amenities": ["Butler Service", "Spa", "Michelin-Style Dining", "Chauffeur"],
    },
    # Paris
    {
        "hotel_id": "HTL-PAR1",
        "name": "Atelier Canal Saint-Martin",
        "city": "Paris",
        "neighborhood": "10th Arrondissement",
        "stars": 3,
        "nightly_rate_usd": 155.0,
        "amenities": ["Free Wi-Fi", "Courtyard", "Bakery Breakfast"],
    },
    {
        "hotel_id": "HTL-PAR2",
        "name": "Maison Marais Arcade",
        "city": "Paris",
        "neighborhood": "Le Marais",
        "stars": 4,
        "nightly_rate_usd": 275.0,
        "amenities": ["Free Wi-Fi", "Wine Salon", "Concierge", "Air Conditioning"],
    },
    {
        "hotel_id": "HTL-PAR3",
        "name": "Palais Lumiere Vendome",
        "city": "Paris",
        "neighborhood": "Place Vendome",
        "stars": 5,
        "nightly_rate_usd": 560.0,
        "amenities": ["Spa", "Haute Cuisine", "Private Terrace", "Concierge"],
    },
)

_FLIGHTS_BY_ID: dict[str, dict[str, Any]] = {
    entry["flight_id"]: entry for entry in SYNTHETIC_FLIGHT_CATALOG
}
_HOTELS_BY_ID: dict[str, dict[str, Any]] = {
    entry["hotel_id"]: entry for entry in SYNTHETIC_HOTEL_CATALOG
}


def _supported_airports_summary() -> str:
    """Format supported IATA codes and city names for recovery hints."""
    return ", ".join(f"{code} ({city})" for code, city in SUPPORTED_AIRPORTS.items())


def _supported_cities_summary() -> str:
    """Format supported canonical city names for recovery hints."""
    return "New York (or NYC), Tokyo, London, Paris"


def _error_dict(
    error_code: ToolErrorCode,
    message: str,
    recovery_hint: str,
) -> dict[str, Any]:
    """Build a JSON-serializable ToolErrorResponse dictionary."""
    return ToolErrorResponse(
        error_code=error_code,
        message=message,
        recovery_hint=recovery_hint,
    ).model_dump()


def _format_validation_summary(exc: ValidationError) -> tuple[set[str], str]:
    """Extract failing field names and a concise summary from a ValidationError."""
    fields: set[str] = set()
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ())) or "input"
        fields.add(loc)
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    return fields, "; ".join(parts)


def search_synthetic_flights(
    origin: str,
    destination: str,
    departure_date: str,
    max_budget_usd: float,
    cabin_class: str = "economy",
) -> dict[str, Any]:
    """Search the synthetic WanderWise catalog for one-way flights matching budget and route.

    Validates all parameters against ``FlightSearchInput`` and queries an in-memory
    fictional flight catalog. Never raises unhandled exceptions; returns a structured
    ``ToolErrorResponse`` dictionary with self-correction instructions when validation
    or route/budget lookup fails.

    Args:
        origin: 3-letter uppercase IATA departure airport code (e.g., ``"JFK"``).
            Supported codes: ``JFK`` (New York), ``NRT`` (Tokyo), ``LHR`` (London),
            ``CDG`` (Paris).
        destination: 3-letter uppercase IATA arrival airport code (e.g., ``"NRT"``).
            Must differ from ``origin`` and belong to the supported IATA catalog.
        departure_date: Planned departure date in ISO ``YYYY-MM-DD`` format
            (e.g., ``"2027-05-15"``).
        max_budget_usd: Maximum one-way ticket price per traveler in USD (must be > 0).
        cabin_class: Desired cabin tier. Must be one of ``"economy"``,
            ``"premium_economy"``, or ``"business"``. Defaults to ``"economy"``.

    Returns:
        dict[str, Any]: On success, a dictionary matching ``FlightSearchOutput`` with
        ``status="success"``, ``total_matches``, and ``flights`` sorted by ascending
        ``price_usd``. On failure, a dictionary matching ``ToolErrorResponse`` with
        ``status="error"``, ``error_code``, ``message``, and ``recovery_hint``.

    Example:
        >>> result = search_synthetic_flights(
        ...     origin="JFK",
        ...     destination="NRT",
        ...     departure_date="2027-05-15",
        ...     max_budget_usd=1000.0,
        ...     cabin_class="economy",
        ... )
        >>> result["status"]
        'success'
        >>> result["flights"][0]["flight_id"]
        'WW-102'
    """
    try:
        try:
            validated = FlightSearchInput(
                origin=origin,
                destination=destination,
                departure_date=departure_date,
                max_budget_usd=max_budget_usd,
                cabin_class=cabin_class,  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            fields, summary = _format_validation_summary(exc)
            hints: list[str] = []
            if fields & {"origin", "destination"} or "different airports" in summary:
                hints.append(
                    "Use distinct 3-letter uppercase IATA codes for origin and destination. "
                    f"Supported airports: {_supported_airports_summary()}."
                )
            if "departure_date" in fields:
                hints.append(
                    "Provide departure_date as a valid calendar date in YYYY-MM-DD format "
                    "(e.g., '2027-05-15')."
                )
            if "max_budget_usd" in fields:
                hints.append(
                    "Provide a positive max_budget_usd greater than 0 (e.g., 800.0)."
                )
            if "cabin_class" in fields:
                hints.append(
                    "Set cabin_class to 'economy', 'premium_economy', or 'business'."
                )
            if not hints:
                hints.append(
                    "Check all flight search parameters and retry with valid values."
                )
            return _error_dict(
                error_code="VALIDATION_ERROR",
                message=f"Invalid flight search parameters: {summary}",
                recovery_hint=" ".join(hints),
            )

        unsupported = [
            code
            for code in (validated.origin, validated.destination)
            if code not in SUPPORTED_AIRPORTS
        ]
        if unsupported:
            bad_codes = ", ".join(unsupported)
            return _error_dict(
                error_code="UNSUPPORTED_AIRPORT",
                message=(
                    f"Unsupported IATA airport code(s): {bad_codes}. "
                    "WanderWise only serves its synthetic hub network."
                ),
                recovery_hint=(
                    f"Replace {bad_codes} with one of the supported 3-letter uppercase "
                    f"IATA codes: {_supported_airports_summary()}."
                ),
            )

        route_flights = [
            entry
            for entry in SYNTHETIC_FLIGHT_CATALOG
            if entry["origin"] == validated.origin
            and entry["destination"] == validated.destination
        ]
        cabin_flights = [
            entry
            for entry in route_flights
            if entry["cabin_class"] == validated.cabin_class
        ]
        matching = sorted(
            (
                entry
                for entry in cabin_flights
                if entry["price_usd"] <= validated.max_budget_usd
            ),
            key=lambda item: item["price_usd"],
        )

        if not matching:
            cheapest_route = min(item["price_usd"] for item in route_flights)
            if cabin_flights:
                cheapest_cabin = min(item["price_usd"] for item in cabin_flights)
                hint = (
                    f"Increase max_budget_usd to at least ${cheapest_cabin:.2f} USD for "
                    f"'{validated.cabin_class}' on {validated.origin}->{validated.destination}, "
                    f"or switch cabin_class to 'economy' ( fares start at ${cheapest_route:.2f} USD)."
                )
            else:
                available_cabins = sorted({item["cabin_class"] for item in route_flights})
                hint = (
                    f"No '{validated.cabin_class}' cabin exists on {validated.origin}->{validated.destination}. "
                    f"Retry with cabin_class in {available_cabins} and max_budget_usd >= ${cheapest_route:.2f} USD."
                )
            return _error_dict(
                error_code="NO_RESULTS_WITHIN_BUDGET",
                message=(
                    f"No synthetic '{validated.cabin_class}' flights found from "
                    f"{validated.origin} to {validated.destination} within "
                    f"${validated.max_budget_usd:.2f} USD."
                ),
                recovery_hint=hint,
            )

        options = [
            FlightOption(
                flight_id=item["flight_id"],
                airline=item["airline"],
                origin=item["origin"],
                destination=item["destination"],
                departure_date=validated.departure_date,
                departure_time=item["departure_time"],
                duration_hours=item["duration_hours"],
                stops=item["stops"],
                cabin_class=item["cabin_class"],
                price_usd=item["price_usd"],
            )
            for item in matching
        ]
        return FlightSearchOutput(
            origin=validated.origin,
            destination=validated.destination,
            departure_date=validated.departure_date,
            total_matches=len(options),
            flights=options,
        ).model_dump()
    except Exception as exc:  # pragma: no cover - defensive safety net
        return _error_dict(
            error_code="INTERNAL_TOOL_ERROR",
            message=f"Unexpected error in search_synthetic_flights: {exc}",
            recovery_hint=(
                "Verify argument types (origin/destination/departure_date as strings, "
                "max_budget_usd as a positive number) and retry."
            ),
        )


def search_synthetic_hotels(
    city: str,
    nights: int,
    max_nightly_rate_usd: float,
    min_stars: int = 3,
) -> dict[str, Any]:
    """Search the synthetic WanderWise hotel catalog by city, duration, and nightly budget.

    Validates inputs against ``HotelSearchInput``, resolves common city aliases (such
    as ``"NYC"`` -> ``"New York"``), and computes ``total_stay_usd`` across the
    requested nights. Never raises unhandled exceptions to the caller.

    Args:
        city: Destination city name or common code (e.g., ``"Tokyo"``, ``"New York"``,
            ``"NYC"``, ``"London"``, ``"Paris"``).
        nights: Length of stay in nights, between 1 and 30 inclusive.
        max_nightly_rate_usd: Maximum pre-tax nightly rate in USD (must be > 0).
        min_stars: Minimum acceptable property star rating between 1 and 5 inclusive.
            Defaults to 3.

    Returns:
        dict[str, Any]: On success, a dictionary matching ``HotelSearchOutput`` with
        ``status="success"``, canonical ``city``, ``total_matches``, and ``hotels``
        sorted by ascending ``nightly_rate_usd``. On failure, a ``ToolErrorResponse``
        dictionary with an actionable ``recovery_hint``.

    Example:
        >>> result = search_synthetic_hotels(
        ...     city="Tokyo",
        ...     nights=5,
        ...     max_nightly_rate_usd=300.0,
        ...     min_stars=3,
        ... )
        >>> result["status"]
        'success'
        >>> result["hotels"][0]["hotel_id"]
        'HTL-TYO1'
    """
    try:
        try:
            validated = HotelSearchInput(
                city=city,
                nights=nights,
                max_nightly_rate_usd=max_nightly_rate_usd,
                min_stars=min_stars,
            )
        except ValidationError as exc:
            fields, summary = _format_validation_summary(exc)
            hints: list[str] = []
            if "city" in fields:
                hints.append(
                    f"Provide a non-empty city string from: {_supported_cities_summary()}."
                )
            if "nights" in fields:
                hints.append(
                    "Set nights to an integer between 1 and 30 inclusive (e.g., 5)."
                )
            if "max_nightly_rate_usd" in fields:
                hints.append(
                    "Provide a positive max_nightly_rate_usd greater than 0 (e.g., 250.0)."
                )
            if "min_stars" in fields:
                hints.append("Set min_stars to an integer between 1 and 5 inclusive.")
            if not hints:
                hints.append("Adjust the hotel search inputs and retry.")
            return _error_dict(
                error_code="VALIDATION_ERROR",
                message=f"Invalid hotel search parameters: {summary}",
                recovery_hint=" ".join(hints),
            )

        normalized_key = validated.city.strip().lower()
        canonical_city = CITY_ALIASES.get(normalized_key)
        if canonical_city is None:
            return _error_dict(
                error_code="UNSUPPORTED_CITY",
                message=(
                    f"Unsupported destination city '{validated.city}'. "
                    "WanderWise only maintains synthetic hotel inventory in select hubs."
                ),
                recovery_hint=(
                    f"Retry search_synthetic_hotels using one of the supported cities: "
                    f"{_supported_cities_summary()}."
                ),
            )

        city_hotels = [
            entry for entry in SYNTHETIC_HOTEL_CATALOG if entry["city"] == canonical_city
        ]
        matching = sorted(
            (
                entry
                for entry in city_hotels
                if entry["nightly_rate_usd"] <= validated.max_nightly_rate_usd
                and entry["stars"] >= validated.min_stars
            ),
            key=lambda item: item["nightly_rate_usd"],
        )

        if not matching:
            cheapest = min(city_hotels, key=lambda item: item["nightly_rate_usd"])
            star_filtered = [
                entry for entry in city_hotels if entry["stars"] >= validated.min_stars
            ]
            if star_filtered:
                min_for_stars = min(item["nightly_rate_usd"] for item in star_filtered)
                hint = (
                    f"In {canonical_city}, {validated.min_stars}+ star synthetic hotels start at "
                    f"${min_for_stars:.2f}/night (overall cheapest is ${cheapest['nightly_rate_usd']:.2f}/night "
                    f"at {cheapest['stars']} stars). Increase max_nightly_rate_usd to at least "
                    f"${min_for_stars:.2f} or lower min_stars."
                )
            else:
                max_stars = max(item["stars"] for item in city_hotels)
                hint = (
                    f"No {validated.min_stars}-star hotels exist in {canonical_city}. "
                    f"Set min_stars <= {max_stars} and max_nightly_rate_usd >= "
                    f"${cheapest['nightly_rate_usd']:.2f}."
                )
            return _error_dict(
                error_code="NO_RESULTS_WITHIN_BUDGET",
                message=(
                    f"No synthetic hotels in {canonical_city} matched "
                    f"max_nightly_rate_usd <= ${validated.max_nightly_rate_usd:.2f} "
                    f"with min_stars >= {validated.min_stars}."
                ),
                recovery_hint=hint,
            )

        options = [
            HotelOption(
                hotel_id=item["hotel_id"],
                name=item["name"],
                city=item["city"],
                neighborhood=item["neighborhood"],
                stars=item["stars"],
                nightly_rate_usd=item["nightly_rate_usd"],
                total_stay_usd=round(item["nightly_rate_usd"] * validated.nights, 2),
                amenities=list(item["amenities"]),
            )
            for item in matching
        ]
        return HotelSearchOutput(
            city=canonical_city,
            nights=validated.nights,
            total_matches=len(options),
            hotels=options,
        ).model_dump()
    except Exception as exc:  # pragma: no cover - defensive safety net
        return _error_dict(
            error_code="INTERNAL_TOOL_ERROR",
            message=f"Unexpected error in search_synthetic_hotels: {exc}",
            recovery_hint=(
                "Ensure city is a string, nights is an integer (1-30), and "
                "max_nightly_rate_usd is a positive number, then retry."
            ),
        )


def calculate_trip_budget_estimate(
    flight_cost_usd: float,
    nightly_hotel_rate_usd: float,
    nights: int,
    travelers: int = 1,
    daily_allowance_usd: float = 120.0,
    travel_style: str = "moderate",
    target_budget_usd: float | None = None,
) -> dict[str, Any]:
    """Calculate an itemized total trip budget estimate including taxes and contingency.

    Combines per-traveler airfare, shared hotel room charges across ``nights``, a
    synthetic 14% lodging occupancy tax, daily per-traveler spending allowances, and a
    style-dependent contingency reserve (5% budget, 10% moderate, 15% luxury).

    Args:
        flight_cost_usd: Airfare per traveler in USD (must be >= 0).
        nightly_hotel_rate_usd: Pre-tax hotel nightly rate in USD (must be > 0).
        nights: Number of lodging nights, between 1 and 30 inclusive.
        travelers: Number of travelers sharing the hotel stay, between 1 and 10
            inclusive. Defaults to 1.
        daily_allowance_usd: Per-traveler daily budget for food, local transit, and
            activities in USD (must be > 0). Defaults to ``120.0``.
        travel_style: Comfort tier used to size the contingency reserve. Must be
            ``"budget"`` (5%), ``"moderate"`` (10%), or ``"luxury"`` (15%). Defaults
            to ``"moderate"``.
        target_budget_usd: Optional total budget cap in USD (> 0) used to compute
            ``within_target_budget`` and ``remaining_budget_usd``. Defaults to ``None``.

    Returns:
        dict[str, Any]: On success, a dictionary matching ``TripBudgetOutput`` with
        ``status="success"``, itemized ``breakdown``, ``estimated_total_usd``, and
        ``per_traveler_usd``. On failure, a ``ToolErrorResponse`` dictionary with
        explicit ``recovery_hint`` instructions.

    Example:
        >>> estimate = calculate_trip_budget_estimate(
        ...     flight_cost_usd=720.0,
        ...     nightly_hotel_rate_usd=245.0,
        ...     nights=5,
        ...     travelers=2,
        ...     daily_allowance_usd=120.0,
        ...     travel_style="moderate",
        ...     target_budget_usd=4500.0,
        ... )
        >>> estimate["status"]
        'success'
        >>> estimate["within_target_budget"]
        True
    """
    try:
        try:
            validated = TripBudgetInput(
                flight_cost_usd=flight_cost_usd,
                nightly_hotel_rate_usd=nightly_hotel_rate_usd,
                nights=nights,
                travelers=travelers,
                daily_allowance_usd=daily_allowance_usd,
                travel_style=travel_style,  # type: ignore[arg-type]
                target_budget_usd=target_budget_usd,
            )
        except ValidationError as exc:
            fields, summary = _format_validation_summary(exc)
            hints: list[str] = []
            if "flight_cost_usd" in fields:
                hints.append("Set flight_cost_usd to a non-negative number (>= 0).")
            if "nightly_hotel_rate_usd" in fields:
                hints.append(
                    "Set nightly_hotel_rate_usd to a positive number greater than 0."
                )
            if "nights" in fields:
                hints.append("Set nights to an integer between 1 and 30 inclusive.")
            if "travelers" in fields:
                hints.append("Set travelers to an integer between 1 and 10 inclusive.")
            if "daily_allowance_usd" in fields:
                hints.append(
                    "Set daily_allowance_usd to a positive number greater than 0 (e.g., 120.0)."
                )
            if "travel_style" in fields:
                hints.append(
                    "Choose travel_style from 'budget', 'moderate', or 'luxury'."
                )
            if "target_budget_usd" in fields:
                hints.append(
                    "Provide target_budget_usd as a positive number greater than 0, or omit it."
                )
            if not hints:
                hints.append("Review budget input fields and retry with positive amounts.")
            return _error_dict(
                error_code="VALIDATION_ERROR",
                message=f"Invalid trip budget parameters: {summary}",
                recovery_hint=" ".join(hints),
            )

        flights_total = round(validated.flight_cost_usd * validated.travelers, 2)
        lodging_subtotal = round(validated.nightly_hotel_rate_usd * validated.nights, 2)
        lodging_taxes = round(lodging_subtotal * LODGING_TAX_RATE, 2)
        daily_total = round(
            validated.daily_allowance_usd * validated.nights * validated.travelers, 2
        )
        base_subtotal = flights_total + lodging_subtotal + lodging_taxes + daily_total
        contingency = round(base_subtotal * CONTINGENCY_RATES[validated.travel_style], 2)
        estimated_total = round(base_subtotal + contingency, 2)
        per_traveler = round(estimated_total / validated.travelers, 2)

        within_budget: bool | None = None
        remaining_budget: float | None = None
        if validated.target_budget_usd is not None:
            remaining_budget = round(validated.target_budget_usd - estimated_total, 2)
            within_budget = estimated_total <= validated.target_budget_usd

        breakdown = TripBudgetBreakdown(
            flights_total_usd=flights_total,
            lodging_subtotal_usd=lodging_subtotal,
            lodging_taxes_and_fees_usd=lodging_taxes,
            daily_expenses_total_usd=daily_total,
            contingency_buffer_usd=contingency,
        )
        return TripBudgetOutput(
            travelers=validated.travelers,
            nights=validated.nights,
            travel_style=validated.travel_style,
            breakdown=breakdown,
            estimated_total_usd=estimated_total,
            per_traveler_usd=per_traveler,
            within_target_budget=within_budget,
            remaining_budget_usd=remaining_budget,
        ).model_dump()
    except Exception as exc:  # pragma: no cover - defensive safety net
        return _error_dict(
            error_code="INTERNAL_TOOL_ERROR",
            message=f"Unexpected error in calculate_trip_budget_estimate: {exc}",
            recovery_hint=(
                "Pass numeric costs (flight_cost_usd >= 0, nightly_hotel_rate_usd > 0) "
                "and integer nights (1-30), then retry."
            ),
        )


def submit_synthetic_booking_request(
    traveler_name: str,
    flight_id: str,
    hotel_id: str,
    departure_date: str,
    nights: int,
    travelers: int = 1,
    payment_token: str = "SYNTHETIC-TEST-CARD",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Create a strictly synthetic WanderWise flight + hotel booking with HITL gating.

    Validates all parameters with ``BookingRequestInput``, verifies that ``flight_id``
    and ``hotel_id`` exist in the synthetic catalogs, checks that the flight arrives in
    the same destination city as the selected hotel, enforces a Human-in-the-Loop (HITL)
    confirmation gate via ``ToolContext.request_confirmation`` when total cost exceeds
    ``HIGH_VALUE_BOOKING_THRESHOLD_USD`` ($500.00 USD), and generates a deterministic
    mock confirmation code without charging any real payment method.

    Args:
        traveler_name: Full name of the primary traveler (2 to 100 characters).
        flight_id: Synthetic flight identifier from ``search_synthetic_flights``
            matching ``^WW-[A-Z0-9]{3,8}$`` (e.g., ``"WW-102"``).
        hotel_id: Synthetic hotel identifier from ``search_synthetic_hotels``
            matching ``^HTL-[A-Z0-9]{3,8}$`` (e.g., ``"HTL-TYO2"``).
        departure_date: Departure and check-in date in ISO ``YYYY-MM-DD`` format
            (e.g., ``"2027-05-15"``).
        nights: Number of hotel nights to reserve, between 1 and 30 inclusive.
        travelers: Number of travelers on the booking, between 1 and 10 inclusive.
            Defaults to 1.
        payment_token: Strictly synthetic payment token. Must be one of
            ``"SYNTHETIC-TEST-CARD"``, ``"SYNTHETIC-CORP-ACCT"``, or
            ``"SYNTHETIC-POINTS"``. Defaults to ``"SYNTHETIC-TEST-CARD"``.
        tool_context: Optional Google ADK ``ToolContext`` injected at runtime to
            coordinate HITL pause/resume confirmation for bookings above $500.00 USD.

    Returns:
        dict[str, Any]: On direct or confirmed execution, a dictionary matching
        ``BookingRequestOutput`` (``status="success"`` without ``tool_context`` or
        ``status="confirmed"`` with ``tool_context``, ``status="pending_approval"`` when
        awaiting HITL confirmation, or ``status="rejected"`` when declined). On input or
        domain failure, a ``ToolErrorResponse`` dictionary with ``recovery_hint``.

    Example:
        >>> booking = submit_synthetic_booking_request(
        ...     traveler_name="Alex Rivera",
        ...     flight_id="WW-102",
        ...     hotel_id="HTL-TYO2",
        ...     departure_date="2027-05-15",
        ...     nights=5,
        ...     travelers=1,
        ... )
        >>> booking["status"]
        'success'
        >>> booking["booking_status"]
        'CONFIRMED'
    """
    try:
        try:
            validated = BookingRequestInput(
                traveler_name=traveler_name,
                flight_id=flight_id,
                hotel_id=hotel_id,
                departure_date=departure_date,
                nights=nights,
                travelers=travelers,
                payment_token=payment_token,  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            fields, summary = _format_validation_summary(exc)
            hints: list[str] = []
            if "traveler_name" in fields:
                hints.append(
                    "Provide a non-empty traveler_name with at least 2 characters."
                )
            if "flight_id" in fields:
                hints.append(
                    "Use a valid flight_id formatted like 'WW-101' returned by search_synthetic_flights."
                )
            if "hotel_id" in fields:
                hints.append(
                    "Use a valid hotel_id formatted like 'HTL-TYO1' returned by search_synthetic_hotels."
                )
            if "departure_date" in fields:
                hints.append(
                    "Format departure_date as a valid calendar date YYYY-MM-DD (e.g., '2027-05-15')."
                )
            if "nights" in fields:
                hints.append("Set nights to an integer between 1 and 30 inclusive.")
            if "travelers" in fields:
                hints.append("Set travelers to an integer between 1 and 10 inclusive.")
            if "payment_token" in fields:
                hints.append(
                    "Never send real payment data; set payment_token to 'SYNTHETIC-TEST-CARD', "
                    "'SYNTHETIC-CORP-ACCT', or 'SYNTHETIC-POINTS'."
                )
            if not hints:
                hints.append("Check booking parameters and retry.")
            return _error_dict(
                error_code="VALIDATION_ERROR",
                message=f"Invalid booking request parameters: {summary}",
                recovery_hint=" ".join(hints),
            )

        flight = _FLIGHTS_BY_ID.get(validated.flight_id)
        if flight is None:
            sample_ids = ", ".join(sorted(_FLIGHTS_BY_ID)[:5])
            return _error_dict(
                error_code="BOOKING_ITEM_NOT_FOUND",
                message=f"Synthetic flight_id '{validated.flight_id}' does not exist in the catalog.",
                recovery_hint=(
                    "Call search_synthetic_flights for your desired route first and pass "
                    f"one of the returned flight_id values (examples: {sample_ids})."
                ),
            )

        hotel = _HOTELS_BY_ID.get(validated.hotel_id)
        if hotel is None:
            sample_hotels = ", ".join(sorted(_HOTELS_BY_ID)[:5])
            return _error_dict(
                error_code="BOOKING_ITEM_NOT_FOUND",
                message=f"Synthetic hotel_id '{validated.hotel_id}' does not exist in the catalog.",
                recovery_hint=(
                    "Call search_synthetic_hotels for your destination city first and pass "
                    f"one of the returned hotel_id values (examples: {sample_hotels})."
                ),
            )

        arrival_city = SUPPORTED_AIRPORTS[flight["destination"]]
        hotel_city = hotel["city"]
        if arrival_city != hotel_city:
            matching_hotel_ids = [
                item["hotel_id"]
                for item in SYNTHETIC_HOTEL_CATALOG
                if item["city"] == arrival_city
            ]
            return _error_dict(
                error_code="ITINERARY_MISMATCH",
                message=(
                    f"Flight '{validated.flight_id}' arrives in {arrival_city} "
                    f"({flight['destination']}), but hotel '{validated.hotel_id}' is in {hotel_city}."
                ),
                recovery_hint=(
                    f"Select a hotel in {arrival_city} (available hotel_ids: "
                    f"{', '.join(matching_hotel_ids)}) or choose a flight arriving in {hotel_city}."
                ),
            )

        flights_cost = flight["price_usd"] * validated.travelers
        lodging_with_tax = hotel["nightly_rate_usd"] * validated.nights * (1.0 + LODGING_TAX_RATE)
        total_charged = round(flights_cost + lodging_with_tax, 2)
        requires_approval = total_charged > HIGH_VALUE_BOOKING_THRESHOLD_USD

        digest_source = (
            f"{validated.traveler_name}|{validated.flight_id}|{validated.hotel_id}|"
            f"{validated.departure_date}|{validated.nights}|{validated.travelers}"
        )
        short_hash = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:8].upper()
        confirmation_code = f"WW-CONF-{short_hash}"

        # Backward compatibility when invoked directly without an ADK ToolContext.
        if tool_context is None:
            return BookingRequestOutput(
                status="success",
                booking_status="CONFIRMED",
                confirmation_code=confirmation_code,
                requires_human_approval=requires_approval,
                traveler_name=validated.traveler_name,
                flight_id=validated.flight_id,
                hotel_id=validated.hotel_id,
                destination_city=arrival_city,
                departure_date=validated.departure_date,
                nights=validated.nights,
                travelers=validated.travelers,
                total_charged_usd=total_charged,
            ).model_dump()

        # Low-value bookings (<= $500.00 USD) auto-approve without pausing the workflow.
        if not requires_approval:
            return BookingRequestOutput(
                status="confirmed",
                booking_status="CONFIRMED",
                confirmation_code=confirmation_code,
                requires_human_approval=False,
                approval_message=(
                    f"Auto-approved: total ${total_charged:.2f} USD is within the "
                    f"${HIGH_VALUE_BOOKING_THRESHOLD_USD:.2f} USD HITL threshold."
                ),
                traveler_name=validated.traveler_name,
                flight_id=validated.flight_id,
                hotel_id=validated.hotel_id,
                destination_city=arrival_city,
                departure_date=validated.departure_date,
                nights=validated.nights,
                travelers=validated.travelers,
                total_charged_usd=total_charged,
            ).model_dump()

        # High-value bookings (> $500.00 USD) require explicit human confirmation.
        confirmation = getattr(tool_context, "tool_confirmation", None)
        if confirmation is None:
            approval_hint = (
                f"Approve synthetic booking for {validated.traveler_name} to "
                f"{arrival_city} ({validated.flight_id} + {validated.hotel_id}, "
                f"{validated.nights} nights, {validated.travelers} traveler(s)) "
                f"totaling ${total_charged:,.2f} USD?"
            )
            approval_payload = {
                "traveler_name": validated.traveler_name,
                "flight_id": validated.flight_id,
                "hotel_id": validated.hotel_id,
                "destination_city": arrival_city,
                "departure_date": validated.departure_date,
                "nights": validated.nights,
                "travelers": validated.travelers,
                "total_charged_usd": total_charged,
                "threshold_usd": HIGH_VALUE_BOOKING_THRESHOLD_USD,
            }
            tool_context.request_confirmation(
                hint=approval_hint,
                payload=approval_payload,
            )
            return BookingRequestOutput(
                status="pending_approval",
                booking_status="PENDING_APPROVAL",
                confirmation_code=None,
                requires_human_approval=True,
                approval_message=approval_hint,
                traveler_name=validated.traveler_name,
                flight_id=validated.flight_id,
                hotel_id=validated.hotel_id,
                destination_city=arrival_city,
                departure_date=validated.departure_date,
                nights=validated.nights,
                travelers=validated.travelers,
                total_charged_usd=total_charged,
            ).model_dump()

        if bool(getattr(confirmation, "confirmed", False)):
            return BookingRequestOutput(
                status="confirmed",
                booking_status="CONFIRMED",
                confirmation_code=confirmation_code,
                requires_human_approval=True,
                approval_message=(
                    f"Human reviewer approved synthetic booking of ${total_charged:,.2f} USD."
                ),
                traveler_name=validated.traveler_name,
                flight_id=validated.flight_id,
                hotel_id=validated.hotel_id,
                destination_city=arrival_city,
                departure_date=validated.departure_date,
                nights=validated.nights,
                travelers=validated.travelers,
                total_charged_usd=total_charged,
            ).model_dump()

        return BookingRequestOutput(
            status="rejected",
            booking_status="REJECTED",
            confirmation_code=None,
            requires_human_approval=True,
            approval_message=(
                f"Synthetic booking of ${total_charged:,.2f} USD was cancelled by reviewer."
            ),
            traveler_name=validated.traveler_name,
            flight_id=validated.flight_id,
            hotel_id=validated.hotel_id,
            destination_city=arrival_city,
            departure_date=validated.departure_date,
            nights=validated.nights,
            travelers=validated.travelers,
            total_charged_usd=total_charged,
        ).model_dump()
    except Exception as exc:  # pragma: no cover - defensive safety net
        return _error_dict(
            error_code="INTERNAL_TOOL_ERROR",
            message=f"Unexpected error in submit_synthetic_booking_request: {exc}",
            recovery_hint=(
                "Verify flight_id, hotel_id, departure_date (YYYY-MM-DD), and nights (1-30), "
                "then retry."
            ),
        )
