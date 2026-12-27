"""Pydantic v2 input, output, and error schemas for WanderWise synthetic tools."""

from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CabinClass = Literal["economy", "premium_economy", "business"]
TravelStyle = Literal["budget", "moderate", "luxury"]
PreferenceCategory = Literal[
    "seat_preference",
    "dietary_needs",
    "hotel_style",
    "preferred_budget",
    "cabin_class",
    "loyalty_tier",
    "accessibility",
    "general_notes",
]
PreferenceLookupCategory = Literal[
    "all",
    "seat_preference",
    "dietary_needs",
    "hotel_style",
    "preferred_budget",
    "cabin_class",
    "loyalty_tier",
    "accessibility",
    "general_notes",
]
PreferenceSource = Literal["session_state", "memory_store", "merged", "empty"]
SyntheticPaymentToken = Literal[
    "SYNTHETIC-TEST-CARD",
    "SYNTHETIC-CORP-ACCT",
    "SYNTHETIC-POINTS",
]
ToolErrorCode = Literal[
    "VALIDATION_ERROR",
    "UNSUPPORTED_AIRPORT",
    "UNSUPPORTED_CITY",
    "NO_RESULTS_WITHIN_BUDGET",
    "BOOKING_ITEM_NOT_FOUND",
    "ITINERARY_MISMATCH",
    "MISSING_CONTEXT",
    "SENSITIVE_PII_REJECTED",
    "POLICY_VIOLATION",
    "INTERNAL_TOOL_ERROR",
]

_CREDIT_CARD_LIKE_RE = re.compile(r"(?:\d[ -]*?){13,19}")


class ToolErrorResponse(BaseModel):
    """Structured error payload enabling an LLM agent to self-correct."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = Field(
        default="error",
        description="Constant discriminator indicating the tool call did not succeed.",
    )
    error_code: ToolErrorCode = Field(
        ...,
        description="Machine-readable category of the validation or domain failure.",
    )
    message: str = Field(
        ...,
        min_length=1,
        description="Clear explanation of what went wrong during tool execution.",
    )
    recovery_hint: str = Field(
        ...,
        min_length=1,
        description=(
            "Explicit, actionable instructions so the calling LLM can adjust "
            "parameters or ask the user for clarification on the next turn."
        ),
    )


class FlightSearchInput(BaseModel):
    """Validated parameters for searching synthetic flights."""

    model_config = ConfigDict(extra="forbid")

    origin: str = Field(
        ...,
        pattern=r"^[A-Z]{3}$",
        min_length=3,
        max_length=3,
        description="3-letter uppercase IATA departure airport code (e.g., 'JFK', 'LHR').",
    )
    destination: str = Field(
        ...,
        pattern=r"^[A-Z]{3}$",
        min_length=3,
        max_length=3,
        description="3-letter uppercase IATA arrival airport code (e.g., 'NRT', 'CDG').",
    )
    departure_date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Departure calendar date in YYYY-MM-DD format (e.g., '2027-05-15').",
    )
    max_budget_usd: float = Field(
        ...,
        gt=0,
        description="Maximum acceptable one-way ticket price per traveler in USD (> 0).",
    )
    cabin_class: CabinClass = Field(
        default="economy",
        description="Preferred cabin class ('economy', 'premium_economy', or 'business').",
    )

    @field_validator("departure_date")
    @classmethod
    def validate_calendar_date(cls, value: str) -> str:
        """Ensure departure_date represents a valid ISO calendar date."""
        try:
            date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"'{value}' is not a valid calendar date in YYYY-MM-DD format."
            ) from exc
        return value

    @model_validator(mode="after")
    def validate_distinct_airports(self) -> FlightSearchInput:
        """Ensure origin and destination airports differ."""
        if self.origin == self.destination:
            raise ValueError(
                f"origin ('{self.origin}') and destination ('{self.destination}') must be different airports."
            )
        return self


class FlightOption(BaseModel):
    """Single synthetic flight option returned by a search."""

    model_config = ConfigDict(extra="forbid")

    flight_id: str = Field(
        ...,
        pattern=r"^WW-[A-Z0-9]{3,8}$",
        description="Unique synthetic flight identifier (e.g., 'WW-101').",
    )
    airline: str = Field(
        ...,
        min_length=2,
        description="Fictional carrier operating the flight.",
    )
    origin: str = Field(
        ...,
        pattern=r"^[A-Z]{3}$",
        description="3-letter uppercase IATA origin code.",
    )
    destination: str = Field(
        ...,
        pattern=r"^[A-Z]{3}$",
        description="3-letter uppercase IATA destination code.",
    )
    departure_date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Scheduled departure date in YYYY-MM-DD format.",
    )
    departure_time: str = Field(
        ...,
        pattern=r"^\d{2}:\d{2}$",
        description="Scheduled local departure time in 24-hour HH:MM format.",
    )
    duration_hours: float = Field(
        ...,
        gt=0,
        description="Total flight duration in hours.",
    )
    stops: int = Field(
        ...,
        ge=0,
        le=3,
        description="Number of layover stops (0 indicates nonstop).",
    )
    cabin_class: CabinClass = Field(
        ...,
        description="Cabin class for this fare.",
    )
    price_usd: float = Field(
        ...,
        gt=0,
        description="One-way synthetic ticket price per traveler in USD.",
    )


class FlightSearchOutput(BaseModel):
    """Structured response containing matching synthetic flights."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = Field(
        default="success",
        description="Constant discriminator indicating a successful search.",
    )
    origin: str = Field(
        ...,
        pattern=r"^[A-Z]{3}$",
        description="3-letter uppercase IATA departure airport code.",
    )
    destination: str = Field(
        ...,
        pattern=r"^[A-Z]{3}$",
        description="3-letter uppercase IATA arrival airport code.",
    )
    departure_date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Requested departure date in YYYY-MM-DD format.",
    )
    currency: Literal["USD"] = Field(
        default="USD",
        description="ISO 4217 currency code for all prices.",
    )
    total_matches: int = Field(
        ...,
        ge=0,
        description="Count of synthetic flights matching the search filters.",
    )
    flights: list[FlightOption] = Field(
        ...,
        description="Matching flight options ordered by ascending price_usd.",
    )


class HotelSearchInput(BaseModel):
    """Validated parameters for searching synthetic hotels."""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Target destination city name (e.g., 'New York', 'Tokyo', 'London', 'Paris').",
    )
    nights: int = Field(
        ...,
        ge=1,
        le=30,
        description="Length of stay in nights, constrained between 1 and 30 inclusive.",
    )
    max_nightly_rate_usd: float = Field(
        ...,
        gt=0,
        description="Maximum acceptable nightly hotel rate in USD (> 0).",
    )
    min_stars: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Minimum hotel star rating between 1 and 5 inclusive.",
    )


class HotelOption(BaseModel):
    """Single synthetic hotel option returned by a search."""

    model_config = ConfigDict(extra="forbid")

    hotel_id: str = Field(
        ...,
        pattern=r"^HTL-[A-Z0-9]{3,8}$",
        description="Unique synthetic hotel identifier (e.g., 'HTL-TYO1').",
    )
    name: str = Field(
        ...,
        min_length=2,
        description="Fictional hotel property name.",
    )
    city: str = Field(
        ...,
        min_length=2,
        description="Canonical city name where the property is located.",
    )
    neighborhood: str = Field(
        ...,
        min_length=2,
        description="Local district or neighborhood of the property.",
    )
    stars: int = Field(
        ...,
        ge=1,
        le=5,
        description="Star rating from 1 to 5.",
    )
    nightly_rate_usd: float = Field(
        ...,
        gt=0,
        description="Nightly room rate in USD before taxes.",
    )
    total_stay_usd: float = Field(
        ...,
        gt=0,
        description="Total pre-tax room cost across all requested nights in USD.",
    )
    amenities: list[str] = Field(
        ...,
        description="List of synthetic property amenities.",
    )


class HotelSearchOutput(BaseModel):
    """Structured response containing matching synthetic hotels."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = Field(
        default="success",
        description="Constant discriminator indicating a successful search.",
    )
    city: str = Field(
        ...,
        min_length=2,
        description="Canonical destination city name.",
    )
    nights: int = Field(
        ...,
        ge=1,
        le=30,
        description="Requested number of nights.",
    )
    currency: Literal["USD"] = Field(
        default="USD",
        description="ISO 4217 currency code for all rates.",
    )
    total_matches: int = Field(
        ...,
        ge=0,
        description="Count of synthetic hotels matching the search filters.",
    )
    hotels: list[HotelOption] = Field(
        ...,
        description="Matching hotel options ordered by ascending nightly_rate_usd.",
    )


class TripBudgetInput(BaseModel):
    """Validated parameters for estimating end-to-end trip costs."""

    model_config = ConfigDict(extra="forbid")

    flight_cost_usd: float = Field(
        ...,
        ge=0,
        description="Per-traveler airfare cost in USD (>= 0).",
    )
    nightly_hotel_rate_usd: float = Field(
        ...,
        gt=0,
        description="Nightly hotel room rate in USD (> 0).",
    )
    nights: int = Field(
        ...,
        ge=1,
        le=30,
        description="Number of nights for the stay, between 1 and 30 inclusive.",
    )
    travelers: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Total number of travelers sharing the hotel stay, between 1 and 10.",
    )
    daily_allowance_usd: float = Field(
        default=120.0,
        gt=0,
        description="Daily per-traveler budget for meals, transit, and activities in USD (> 0).",
    )
    travel_style: TravelStyle = Field(
        default="moderate",
        description="Comfort tier ('budget', 'moderate', or 'luxury') controlling contingency buffer.",
    )
    target_budget_usd: float | None = Field(
        default=None,
        gt=0,
        description="Optional overall trip budget ceiling in USD (> 0) for affordability comparison.",
    )


class TripBudgetBreakdown(BaseModel):
    """Itemized cost breakdown for a synthetic trip estimate."""

    model_config = ConfigDict(extra="forbid")

    flights_total_usd: float = Field(
        ...,
        ge=0,
        description="Total airfare across all travelers in USD.",
    )
    lodging_subtotal_usd: float = Field(
        ...,
        gt=0,
        description="Pre-tax hotel subtotal across all nights in USD.",
    )
    lodging_taxes_and_fees_usd: float = Field(
        ...,
        ge=0,
        description="Synthetic 14% occupancy tax and resort fee estimate in USD.",
    )
    daily_expenses_total_usd: float = Field(
        ...,
        gt=0,
        description="Total meals, local transit, and activity allowance across travelers and days in USD.",
    )
    contingency_buffer_usd: float = Field(
        ...,
        ge=0,
        description="Recommended contingency reserve based on travel_style in USD.",
    )


class TripBudgetOutput(BaseModel):
    """Structured response containing an itemized synthetic trip budget estimate."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = Field(
        default="success",
        description="Constant discriminator indicating a successful budget calculation.",
    )
    currency: Literal["USD"] = Field(
        default="USD",
        description="ISO 4217 currency code for all amounts.",
    )
    travelers: int = Field(
        ...,
        ge=1,
        le=10,
        description="Number of travelers included in the estimate.",
    )
    nights: int = Field(
        ...,
        ge=1,
        le=30,
        description="Number of nights included in the estimate.",
    )
    travel_style: TravelStyle = Field(
        ...,
        description="Comfort tier applied to the estimate.",
    )
    breakdown: TripBudgetBreakdown = Field(
        ...,
        description="Itemized subtotals in USD.",
    )
    estimated_total_usd: float = Field(
        ...,
        gt=0,
        description="Grand total estimated trip cost including taxes and contingency in USD.",
    )
    per_traveler_usd: float = Field(
        ...,
        gt=0,
        description="Estimated total cost divided evenly per traveler in USD.",
    )
    within_target_budget: bool | None = Field(
        default=None,
        description="True if estimated_total_usd <= target_budget_usd, False if over, or None if no target was set.",
    )
    remaining_budget_usd: float | None = Field(
        default=None,
        description="Signed difference (target_budget_usd - estimated_total_usd), or None if no target was set.",
    )


class BookingRequestInput(BaseModel):
    """Validated parameters for submitting a synthetic flight + hotel booking."""

    model_config = ConfigDict(extra="forbid")

    traveler_name: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="Full name of the primary traveler on the synthetic itinerary.",
    )
    flight_id: str = Field(
        ...,
        pattern=r"^WW-[A-Z0-9]{3,8}$",
        description="Synthetic flight ID from search_synthetic_flights (e.g., 'WW-101').",
    )
    hotel_id: str = Field(
        ...,
        pattern=r"^HTL-[A-Z0-9]{3,8}$",
        description="Synthetic hotel ID from search_synthetic_hotels (e.g., 'HTL-TYO1').",
    )
    departure_date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Departure and hotel check-in date in YYYY-MM-DD format.",
    )
    nights: int = Field(
        ...,
        ge=1,
        le=30,
        description="Number of hotel nights to reserve, between 1 and 30 inclusive.",
    )
    travelers: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Number of travelers covered by the booking, between 1 and 10.",
    )
    payment_token: SyntheticPaymentToken = Field(
        default="SYNTHETIC-TEST-CARD",
        description="Mock payment method token; only synthetic test tokens are accepted.",
    )

    @field_validator("departure_date")
    @classmethod
    def validate_calendar_date(cls, value: str) -> str:
        """Ensure departure_date represents a valid ISO calendar date."""
        try:
            date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"'{value}' is not a valid calendar date in YYYY-MM-DD format."
            ) from exc
        return value

    @field_validator("traveler_name")
    @classmethod
    def validate_non_blank_name(cls, value: str) -> str:
        """Reject whitespace-only traveler names."""
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("traveler_name must contain at least 2 non-whitespace characters.")
        return cleaned


class BookingRequestOutput(BaseModel):
    """Structured confirmation or HITL approval payload for a synthetic travel booking."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "confirmed", "pending_approval", "rejected"] = Field(
        default="success",
        description=(
            "Execution outcome discriminator: 'success'/'confirmed' for completed "
            "bookings, 'pending_approval' when paused for HITL review, or 'rejected' "
            "when declined by the reviewer."
        ),
    )
    booking_status: Literal["CONFIRMED", "PENDING_APPROVAL", "REJECTED"] = Field(
        default="CONFIRMED",
        description="Synthetic reservation lifecycle status.",
    )
    confirmation_code: str | None = Field(
        default=None,
        pattern=r"^WW-CONF-[A-Z0-9]{6,12}$",
        description=(
            "Deterministic synthetic booking reference code when confirmed, or None "
            "while pending approval or rejected."
        ),
    )
    requires_human_approval: bool = Field(
        default=False,
        description="True when total_charged_usd exceeds the $500.00 HITL approval threshold.",
    )
    approval_message: str | None = Field(
        default=None,
        description="Human-readable explanation of auto-approval, pending HITL review, or rejection.",
    )
    traveler_name: str = Field(
        ...,
        min_length=2,
        description="Primary traveler full name.",
    )
    flight_id: str = Field(
        ...,
        pattern=r"^WW-[A-Z0-9]{3,8}$",
        description="Booked synthetic flight identifier.",
    )
    hotel_id: str = Field(
        ...,
        pattern=r"^HTL-[A-Z0-9]{3,8}$",
        description="Booked synthetic hotel identifier.",
    )
    destination_city: str = Field(
        ...,
        min_length=2,
        description="Destination city shared by the flight arrival airport and hotel.",
    )
    departure_date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Confirmed departure and check-in date in YYYY-MM-DD format.",
    )
    nights: int = Field(
        ...,
        ge=1,
        le=30,
        description="Confirmed number of hotel nights.",
    )
    travelers: int = Field(
        ...,
        ge=1,
        le=10,
        description="Confirmed number of travelers.",
    )
    currency: Literal["USD"] = Field(
        default="USD",
        description="ISO 4217 currency code for total_charged_usd.",
    )
    total_charged_usd: float = Field(
        ...,
        gt=0,
        description="Synthetic total charged (flights + lodging + 14% lodging tax) in USD.",
    )
    disclaimer: str = Field(
        default="Strictly synthetic WanderWise reservation; no real travel or payment was processed.",
        description="Explicit notice that this reservation is fictional.",
    )


class SavePreferenceInput(BaseModel):
    """Validated parameters for saving a durable traveler preference."""

    model_config = ConfigDict(extra="forbid")

    category: PreferenceCategory = Field(
        ...,
        description=(
            "Preference category key ('seat_preference', 'dietary_needs', "
            "'hotel_style', 'preferred_budget', 'cabin_class', 'loyalty_tier', "
            "'accessibility', or 'general_notes')."
        ),
    )
    value: str = Field(
        ...,
        min_length=1,
        max_length=250,
        description="Concise traveler preference value without sensitive PII.",
    )

    @field_validator("value")
    @classmethod
    def validate_clean_preference_value(cls, value: str) -> str:
        """Reject blank values and credit-card-like sensitive PII sequences."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Preference value must contain non-whitespace characters.")
        if _CREDIT_CARD_LIKE_RE.search(cleaned):
            raise ValueError(
                "Sensitive payment/card numbers must never be stored in traveler preferences."
            )
        return cleaned


class SavePreferenceOutput(BaseModel):
    """Structured response confirming a preference was staged and scheduled for persistence."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = Field(
        default="success",
        description="Constant discriminator indicating preference capture succeeded.",
    )
    user_id: str = Field(
        ...,
        min_length=1,
        description="Isolated user identifier owning this preference.",
    )
    category: PreferenceCategory = Field(
        ...,
        description="Validated preference category.",
    )
    value: str = Field(
        ...,
        min_length=1,
        description="Stored preference value.",
    )
    state_key: str = Field(
        ...,
        pattern=r"^user:pref:[a-z_]+$",
        description="ADK user-scoped session state key updated immediately.",
    )
    async_persistence_scheduled: bool = Field(
        ...,
        description="True when non-blocking background persistence to SQLite was scheduled.",
    )


class RetrievePreferencesInput(BaseModel):
    """Validated parameters for retrieving stored traveler preferences."""

    model_config = ConfigDict(extra="forbid")

    category: PreferenceLookupCategory = Field(
        default="all",
        description="Specific preference category to retrieve, or 'all' for every category.",
    )


class RetrievePreferencesOutput(BaseModel):
    """Structured response containing user-isolated traveler preferences."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = Field(
        default="success",
        description="Constant discriminator indicating preference lookup succeeded.",
    )
    user_id: str = Field(
        ...,
        min_length=1,
        description="Isolated user identifier whose preferences were queried.",
    )
    preferences: dict[str, str] = Field(
        ...,
        description="Mapping of preference category names to their stored values.",
    )
    total_preferences: int = Field(
        ...,
        ge=0,
        description="Number of preference entries returned.",
    )
    source: PreferenceSource = Field(
        ...,
        description="Where the returned preferences originated ('session_state', 'memory_store', 'merged', or 'empty').",
    )
