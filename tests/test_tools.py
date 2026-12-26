"""Unit tests for WanderWise synthetic tools, Pydantic schemas, and error recovery."""

from __future__ import annotations

import json

import pytest
from google.adk.tools import FunctionTool

from travel_concierge.schemas import (
    BookingRequestOutput,
    FlightSearchOutput,
    HotelSearchOutput,
    ToolErrorResponse,
    TripBudgetOutput,
)
from travel_concierge.tools import (
    calculate_trip_budget_estimate,
    search_synthetic_flights,
    search_synthetic_hotels,
    submit_synthetic_booking_request,
)


class TestValidToolOperations:
    """Verify happy-path tool execution and strict output schema compliance."""

    def test_search_synthetic_flights_valid_route_and_sorting(self) -> None:
        result = search_synthetic_flights(
            origin="JFK",
            destination="NRT",
            departure_date="2027-05-15",
            max_budget_usd=1000.0,
            cabin_class="economy",
        )

        parsed = FlightSearchOutput(**result)
        assert parsed.status == "success"
        assert parsed.origin == "JFK"
        assert parsed.destination == "NRT"
        assert parsed.total_matches == 2
        prices = [flight.price_usd for flight in parsed.flights]
        assert prices == sorted(prices)
        assert all(price <= 1000.0 for price in prices)
        assert json.loads(json.dumps(result)) == result

    def test_search_synthetic_flights_business_cabin(self) -> None:
        result = search_synthetic_flights(
            origin="JFK",
            destination="LHR",
            departure_date="2027-06-10",
            max_budget_usd=3000.0,
            cabin_class="business",
        )

        parsed = FlightSearchOutput(**result)
        assert parsed.total_matches == 1
        assert parsed.flights[0].cabin_class == "business"
        assert parsed.flights[0].flight_id == "WW-204"

    @pytest.mark.parametrize(
        ("city_query", "expected_city"),
        [
            ("Tokyo", "Tokyo"),
            ("nyc", "New York"),
            ("London", "London"),
            ("Paris", "Paris"),
        ],
    )
    def test_search_synthetic_hotels_valid_cities_and_aliases(
        self, city_query: str, expected_city: str
    ) -> None:
        result = search_synthetic_hotels(
            city=city_query,
            nights=4,
            max_nightly_rate_usd=350.0,
            min_stars=3,
        )

        parsed = HotelSearchOutput(**result)
        assert parsed.status == "success"
        assert parsed.city == expected_city
        assert parsed.nights == 4
        assert parsed.total_matches >= 2
        for hotel in parsed.hotels:
            assert hotel.nightly_rate_usd <= 350.0
            assert hotel.stars >= 3
            assert hotel.total_stay_usd == pytest.approx(hotel.nightly_rate_usd * 4)
        assert json.loads(json.dumps(result)) == result

    def test_calculate_trip_budget_estimate_within_and_over_target(self) -> None:
        within = calculate_trip_budget_estimate(
            flight_cost_usd=720.0,
            nightly_hotel_rate_usd=245.0,
            nights=5,
            travelers=2,
            daily_allowance_usd=100.0,
            travel_style="moderate",
            target_budget_usd=5000.0,
        )
        parsed_within = TripBudgetOutput(**within)
        assert parsed_within.status == "success"
        assert parsed_within.within_target_budget is True
        assert parsed_within.remaining_budget_usd is not None
        assert parsed_within.remaining_budget_usd > 0
        assert parsed_within.per_traveler_usd == pytest.approx(
            parsed_within.estimated_total_usd / 2, abs=0.01
        )

        over = calculate_trip_budget_estimate(
            flight_cost_usd=3400.0,
            nightly_hotel_rate_usd=490.0,
            nights=7,
            travelers=2,
            daily_allowance_usd=250.0,
            travel_style="luxury",
            target_budget_usd=8000.0,
        )
        parsed_over = TripBudgetOutput(**over)
        assert parsed_over.within_target_budget is False
        assert parsed_over.remaining_budget_usd is not None
        assert parsed_over.remaining_budget_usd < 0

    def test_end_to_end_search_and_synthetic_booking(self) -> None:
        flights = search_synthetic_flights(
            origin="LHR",
            destination="CDG",
            departure_date="2027-09-01",
            max_budget_usd=300.0,
        )
        hotels = search_synthetic_hotels(
            city="Paris",
            nights=3,
            max_nightly_rate_usd=300.0,
        )
        chosen_flight_id = flights["flights"][0]["flight_id"]
        chosen_hotel_id = hotels["hotels"][0]["hotel_id"]

        booking = submit_synthetic_booking_request(
            traveler_name="Jordan Taylor",
            flight_id=chosen_flight_id,
            hotel_id=chosen_hotel_id,
            departure_date="2027-09-01",
            nights=3,
            travelers=2,
            payment_token="SYNTHETIC-TEST-CARD",
        )

        parsed = BookingRequestOutput(**booking)
        assert parsed.status == "success"
        assert parsed.booking_status == "CONFIRMED"
        assert parsed.destination_city == "Paris"
        assert parsed.confirmation_code.startswith("WW-CONF-")
        assert json.loads(json.dumps(booking)) == booking


class TestGuidedErrorRecovery:
    """Verify tools catch invalid inputs and domain errors, returning recovery hints."""

    @pytest.mark.parametrize("bad_iata", ["jfk", "NY", "JFKX", "123", ""])
    def test_flight_search_malformed_iata_returns_validation_error(
        self, bad_iata: str
    ) -> None:
        result = search_synthetic_flights(
            origin=bad_iata,
            destination="NRT",
            departure_date="2027-05-15",
            max_budget_usd=1000.0,
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "VALIDATION_ERROR"
        assert "JFK" in err.recovery_hint
        assert "NRT" in err.recovery_hint

    def test_flight_search_unsupported_iata_lists_supported_hubs(self) -> None:
        result = search_synthetic_flights(
            origin="LAX",
            destination="NRT",
            departure_date="2027-05-15",
            max_budget_usd=1000.0,
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "UNSUPPORTED_AIRPORT"
        for code in ("JFK", "NRT", "LHR", "CDG"):
            assert code in err.recovery_hint

    def test_flight_search_same_origin_and_destination_rejected(self) -> None:
        result = search_synthetic_flights(
            origin="JFK",
            destination="JFK",
            departure_date="2027-05-15",
            max_budget_usd=900.0,
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "VALIDATION_ERROR"
        assert "distinct" in err.recovery_hint.lower()

    def test_flight_search_invalid_calendar_date_rejected(self) -> None:
        result = search_synthetic_flights(
            origin="JFK",
            destination="LHR",
            departure_date="2027-02-30",
            max_budget_usd=900.0,
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "VALIDATION_ERROR"
        assert "YYYY-MM-DD" in err.recovery_hint

    @pytest.mark.parametrize("bad_budget", [-250.0, 0.0])
    def test_flight_search_negative_or_zero_budget_recovery(
        self, bad_budget: float
    ) -> None:
        result = search_synthetic_flights(
            origin="JFK",
            destination="NRT",
            departure_date="2027-05-15",
            max_budget_usd=bad_budget,
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "VALIDATION_ERROR"
        assert "max_budget_usd" in err.recovery_hint

    def test_flight_search_budget_too_low_suggests_minimum_fare(self) -> None:
        result = search_synthetic_flights(
            origin="JFK",
            destination="NRT",
            departure_date="2027-05-15",
            max_budget_usd=200.0,
            cabin_class="economy",
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "NO_RESULTS_WITHIN_BUDGET"
        assert "720.00" in err.recovery_hint

    def test_hotel_search_unsupported_city_lists_supported_cities(self) -> None:
        result = search_synthetic_hotels(
            city="Atlantis",
            nights=4,
            max_nightly_rate_usd=300.0,
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "UNSUPPORTED_CITY"
        for supported in ("New York", "Tokyo", "London", "Paris"):
            assert supported in err.recovery_hint

    @pytest.mark.parametrize(
        ("nights", "rate"),
        [
            (0, 200.0),
            (31, 200.0),
            (5, -80.0),
            (5, 0.0),
        ],
    )
    def test_hotel_search_invalid_nights_or_negative_rate(
        self, nights: int, rate: float
    ) -> None:
        result = search_synthetic_hotels(
            city="Tokyo",
            nights=nights,
            max_nightly_rate_usd=rate,
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "VALIDATION_ERROR"
        assert len(err.recovery_hint) > 10

    def test_hotel_search_rate_too_low_suggests_minimum_rate(self) -> None:
        result = search_synthetic_hotels(
            city="Paris",
            nights=3,
            max_nightly_rate_usd=50.0,
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "NO_RESULTS_WITHIN_BUDGET"
        assert "155.00" in err.recovery_hint

    def test_budget_estimate_negative_inputs_guided_error(self) -> None:
        result = calculate_trip_budget_estimate(
            flight_cost_usd=-100.0,
            nightly_hotel_rate_usd=-50.0,
            nights=5,
            target_budget_usd=-1000.0,
        )

        err = ToolErrorResponse(**result)
        assert err.status == "error"
        assert err.error_code == "VALIDATION_ERROR"
        assert "flight_cost_usd" in err.recovery_hint
        assert "nightly_hotel_rate_usd" in err.recovery_hint

    def test_booking_itinerary_mismatch_and_invalid_payment_token(self) -> None:
        # Flight WW-101 lands in Tokyo (NRT), while HTL-PAR1 is in Paris.
        mismatch = submit_synthetic_booking_request(
            traveler_name="Casey Morgan",
            flight_id="WW-101",
            hotel_id="HTL-PAR1",
            departure_date="2027-05-15",
            nights=4,
        )
        mismatch_err = ToolErrorResponse(**mismatch)
        assert mismatch_err.error_code == "ITINERARY_MISMATCH"
        assert "HTL-TYO1" in mismatch_err.recovery_hint

        # Real-looking card string must be rejected by SyntheticPaymentToken Literal.
        bad_token = submit_synthetic_booking_request(
            traveler_name="Casey Morgan",
            flight_id="WW-101",
            hotel_id="HTL-TYO1",
            departure_date="2027-05-15",
            nights=4,
            payment_token="4111-1111-1111-1111",
        )
        token_err = ToolErrorResponse(**bad_token)
        assert token_err.error_code == "VALIDATION_ERROR"
        assert "SYNTHETIC-TEST-CARD" in token_err.recovery_hint

    def test_booking_unknown_catalog_ids_return_not_found(self) -> None:
        unknown_flight = submit_synthetic_booking_request(
            traveler_name="Casey Morgan",
            flight_id="WW-999",
            hotel_id="HTL-TYO1",
            departure_date="2027-05-15",
            nights=4,
        )
        assert ToolErrorResponse(**unknown_flight).error_code == "BOOKING_ITEM_NOT_FOUND"

        unknown_hotel = submit_synthetic_booking_request(
            traveler_name="Casey Morgan",
            flight_id="WW-101",
            hotel_id="HTL-ZZZ9",
            departure_date="2027-05-15",
            nights=4,
        )
        assert ToolErrorResponse(**unknown_hotel).error_code == "BOOKING_ITEM_NOT_FOUND"


class TestAdkFunctionToolCompatibility:
    """Ensure all four tools wrap cleanly into Google ADK FunctionTool declarations."""

    @pytest.mark.parametrize(
        "tool_fn",
        [
            search_synthetic_flights,
            search_synthetic_hotels,
            calculate_trip_budget_estimate,
            submit_synthetic_booking_request,
        ],
    )
    def test_adk_function_tool_declaration_generation(self, tool_fn: object) -> None:
        adk_tool = FunctionTool(tool_fn)  # type: ignore[arg-type]
        declaration = adk_tool._get_declaration()
        assert declaration is not None
        assert declaration.name == tool_fn.__name__  # type: ignore[attr-defined]
        assert declaration.description
        assert "Args:" in declaration.description
        assert "Returns:" in declaration.description
