"""Unit tests for the pure domain layer. No LLM, no network — runs in milliseconds.

These cover the three places where the mock API's behaviour will silently do the
wrong thing if we get it wrong: phone format, the bookable grid, and idempotency.
"""

from __future__ import annotations

import pytest

from domain import (
    OPEN_DATES,
    SLOT_TIMES,
    PartyTooLargeError,
    ValidationError,
    idempotency_key,
    normalize_confirmation_code,
    normalize_phone,
    reference_now,
    resolve_relative_date,
    speakable_date,
    speakable_time,
    validate_party_size,
    validate_slot,
)


# ------------------------------------------------------------------ phone

@pytest.mark.parametrize("raw,expected", [
    ("310-555-0199", "+13105550199"),
    ("(310) 555-0147", "+13105550147"),
    ("3105550166", "+13105550166"),
    ("1-424-555-0188", "+14245550188"),
    ("+13105550147", "+13105550147"),
    ("  213 555 0114  ", "+12135550114"),
])
def test_phone_normalises_to_e164(raw, expected):
    assert normalize_phone(raw) == expected


def test_phone_matches_the_seeded_row_format():
    """The seed reservation is stored as +13105550147.

    The API's own normaliser strips to digits and '+' without adding a country
    code, so a caller-supplied '310-555-0147' would be stored as '3105550147'
    and never match. This is the single assertion that keeps lookup-by-phone
    working at all.
    """
    assert normalize_phone("310-555-0147") == "+13105550147"


@pytest.mark.parametrize("bad", ["", "   ", "12345", "abc"])
def test_phone_rejects_unusable_input(bad):
    with pytest.raises(ValidationError):
        normalize_phone(bad)


# ------------------------------------------------- confirmation codes

@pytest.mark.parametrize("raw", [
    "LUMA-4821", "luma 4821", "LUMA4821",
    "Luma four eight two one",
    "luma forty eight twenty one",
    "Luma four thousand eight hundred and twenty one",
    "four eight two one",
    "my code is LUMA dash 4 8 2 1",
])
def test_confirmation_code_variants_normalise(raw):
    """Speech-to-text renders a spoken four-digit code several different ways."""
    assert normalize_confirmation_code(raw) == "LUMA-4821"


@pytest.mark.parametrize("raw", [
    "LUMA-0007", "luma zero zero zero seven", "luma oh oh oh seven",
])
def test_confirmation_code_preserves_leading_zeros(raw):
    assert normalize_confirmation_code(raw) == "LUMA-0007"


@pytest.mark.parametrize("raw", ["", "nonsense", "luma"])
def test_confirmation_code_returns_none_when_unrecoverable(raw):
    """None means 'ask them to repeat it', not 'no such booking'."""
    assert normalize_confirmation_code(raw) is None


# ------------------------------------------------------------------- grid

def test_grid_matches_seed_data():
    assert OPEN_DATES == ["2026-08-14", "2026-08-15", "2026-08-16"]
    assert SLOT_TIMES == ["17:30", "18:00", "18:30", "19:00", "19:30", "20:00"]


@pytest.mark.parametrize("date,time", [
    ("2026-08-14", "17:00"),   # inside advertised hours, absent from the API grid
    ("2026-08-14", "21:00"),
    ("2026-08-17", "18:00"),   # a Monday
    ("2026-09-01", "18:00"),   # outside the seeded window
])
def test_out_of_grid_is_rejected_locally(date, time):
    """Caught before the API call, so the model never has to interpret a 422."""
    with pytest.raises(ValidationError):
        validate_slot(date, time)


@pytest.mark.parametrize("date,time", [(d, t) for d in OPEN_DATES for t in SLOT_TIMES])
def test_every_seeded_slot_validates(date, time):
    validate_slot(date, time)


def test_party_above_max_raises_handoff_signal():
    validate_party_size(8)
    with pytest.raises(PartyTooLargeError):
        validate_party_size(9)


# ------------------------------------------------------------ dates & speech

def test_reference_date_resolves_into_the_seeded_weekend():
    """Real 'today' is nowhere near the seed data, so the reference date is pinned."""
    assert reference_now().strftime("%A") == "Thursday"
    assert resolve_relative_date("tomorrow") == "2026-08-14"
    assert resolve_relative_date("Friday") == "2026-08-14"
    assert resolve_relative_date("Saturday") == "2026-08-15"
    assert resolve_relative_date("Sunday") == "2026-08-16"


def test_speakable_forms():
    assert speakable_time("19:30") == "7:30 PM"
    assert speakable_time("17:30") == "5:30 PM"
    assert speakable_date("2026-08-14") == "Friday, August 14"


# ------------------------------------------------------------- idempotency

def test_idempotency_key_is_stable_across_cosmetic_differences():
    a = idempotency_key("Jordan Lee", "+13105550199", "2026-08-14", "18:00", 4)
    b = idempotency_key(" jordan lee ", "+13105550199", "2026-08-14", "18:00", 4)
    assert a == b


def test_idempotency_key_changes_when_the_booking_changes():
    """A corrected booking must not collide with the original.

    The API returns the cached reservation for a repeated key without
    re-validating, so a content-independent key would silently hand back the
    stale booking after a correction.
    """
    base = idempotency_key("Casey Brown", "+12135550114", "2026-08-15", "18:30", 2)
    changed = idempotency_key("Casey Brown", "+12135550114", "2026-08-15", "18:30", 4)
    assert base != changed
