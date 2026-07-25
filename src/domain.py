"""Pure domain logic: no I/O, no network, no LLM. Everything here is unit-testable.

Three of the mock API's sharper edges are handled at this layer rather than in the
prompt, because a prompt cannot be relied on to be correct every time:

1. The bookable grid is far narrower than the advertised hours (see SLOT_TIMES).
2. Phone numbers must be E.164 or lookup-by-phone silently returns nothing.
3. Relative dates ("Friday") must resolve against a pinned reference date, because
   the seed data only covers one weekend in August 2026.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import date as _date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

_SEED_PATH = Path(__file__).resolve().parent.parent / "mock_api" / "seed_data.json"
_SEED = json.loads(_SEED_PATH.read_text())

RESTAURANT = _SEED["restaurant"]
TZ = ZoneInfo(RESTAURANT["timezone"])
MAX_PARTY = RESTAURANT["max_standard_party_size"]

# The bookable calendar is derived from the package's fixed seed data rather than
# hardcoded. Note this is NARROWER than the README's advertised "17:00-22:00":
# the API's capacity map only contains 17:30-20:00 on three dates, and anything
# else returns 422 INVALID_SLOT. Validating locally means the model never has to
# interpret a 422 it could have avoided.
OPEN_DATES: list[str] = sorted(_SEED["availability"].keys())
SLOT_TIMES: list[str] = sorted({t for day in _SEED["availability"].values() for t in day})


class ValidationError(ValueError):
    """Caller-fixable input problem. Surfaced to the LLM as a corrective message."""


# --------------------------------------------------------------------------- time

def reference_now() -> datetime:
    """The agent's 'now'.

    Pinned via LUMA_NOW so that relative dates resolve into the seeded weekend and
    so evals are reproducible. Falls back to wall-clock, which will not match the
    seed data — the fallback exists for clarity in logs, not for correctness.
    """
    raw = os.getenv("LUMA_NOW")
    if raw:
        return datetime.fromisoformat(raw).astimezone(TZ)
    return datetime.now(TZ)


def speakable_time(hhmm: str) -> str:
    """'19:30' -> '7:30 PM'. Used so the agent reads back API values verbatim."""
    h, m = (int(x) for x in hhmm.split(":"))
    suffix = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:{m:02d} {suffix}"


def speakable_date(iso: str) -> str:
    """'2026-08-14' -> 'Friday, August 14'."""
    d = _date.fromisoformat(iso)
    return f"{d.strftime('%A')}, {d.strftime('%B')} {d.day}"


def describe_open_dates() -> str:
    return "; ".join(f"{speakable_date(d)}" for d in OPEN_DATES)


def describe_slot_times() -> str:
    return ", ".join(speakable_time(t) for t in SLOT_TIMES)


# ---------------------------------------------------------------------- normalise

_DIGITS = re.compile(r"\D")


def normalize_phone(raw: str) -> str:
    """Normalise to E.164 (+1XXXXXXXXXX).

    This is load-bearing. The mock API's own normaliser strips to digits and '+'
    but never adds a country code, so the seeded row '+13105550147' will NOT match
    a caller-supplied '310-555-0147' (which it stores as '3105550147'). Forcing
    E.164 on every read and write is what makes lookup-by-phone work at all, and
    keeps everything we write consistent with what the seed data already contains.
    """
    if not raw or not raw.strip():
        raise ValidationError("I didn't catch a phone number. Could you say it again?")

    digits = _DIGITS.sub("", raw)

    if len(digits) == 10:
        return f"+1{digits}"
    if len(digits) == 11 and digits.startswith("1"):
        return f"+{digits}"
    if raw.strip().startswith("+") and 11 <= len(digits) <= 15:
        return f"+{digits}"

    raise ValidationError(
        f"That phone number has {len(digits)} digits and I need 10. "
        "Could you repeat it, area code first?"
    )


def spoken_phone(e164: str) -> str:
    """'+13105550147' -> '310 555 0147', for a natural read-back."""
    d = e164.lstrip("+")
    if len(d) == 11 and d.startswith("1"):
        d = d[1:]
    if len(d) == 10:
        return f"{d[0:3]} {d[3:6]} {d[6:]}"
    return " ".join(d)


# ---------------------------------------------------------------------- validation

@dataclass(frozen=True)
class SlotRequest:
    date: str
    time: str
    party_size: int


def validate_party_size(party_size: int) -> None:
    if party_size < 1:
        raise ValidationError("How many people should I put the table down for?")
    if party_size > MAX_PARTY:
        # Not a ValidationError the caller can fix by rephrasing — this is a
        # handoff trigger. The API would reject it as a Pydantic 422 anyway;
        # catching it here saves a pointless round trip.
        raise PartyTooLargeError(party_size)


class PartyTooLargeError(Exception):
    def __init__(self, party_size: int) -> None:
        self.party_size = party_size
        super().__init__(f"party of {party_size} exceeds max {MAX_PARTY}")


def validate_slot(date_iso: str, time_hhmm: str) -> None:
    """Reject anything outside the bookable grid before it reaches the API."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_iso or ""):
        raise ValidationError(
            f"I need a specific date. We have tables on {describe_open_dates()}."
        )
    if not re.fullmatch(r"\d{2}:\d{2}", time_hhmm or ""):
        raise ValidationError(
            f"I need a specific time. We seat from {describe_slot_times()}."
        )

    if date_iso not in OPEN_DATES:
        d = _date.fromisoformat(date_iso)
        if d.weekday() == 0:
            raise ValidationError("We're closed on Mondays. Could another day work?")
        raise ValidationError(
            f"I don't have that date open for booking. We have {describe_open_dates()}."
        )

    if time_hhmm not in SLOT_TIMES:
        raise ValidationError(
            f"We don't seat at {speakable_time(time_hhmm)}. "
            f"Our seatings are {describe_slot_times()}."
        )


# --------------------------------------------------------------------- idempotency

def idempotency_key(name: str, phone_e164: str, date_iso: str, time_hhmm: str,
                    party_size: int) -> str:
    """Content-derived idempotency key.

    Deliberately a hash of the reservation's *content*, not a per-attempt UUID.
    The mock API caches by key alone and checks the cache BEFORE validating, so:

      - A genuine duplicate tool call (same details) collapses onto one write.
      - A corrected booking (different details) produces a different key and is
        correctly treated as a new reservation, rather than silently returning
        the stale one.

    Because the same details always produce the same key, retrying a create whose
    response we never saw is safe.
    """
    material = "|".join([
        name.strip().casefold(),
        phone_e164,
        date_iso,
        time_hhmm,
        str(party_size),
    ])
    return hashlib.sha256(material.encode()).hexdigest()[:32]


_UNITS = {
    "zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4, "for": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "ate": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
         "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def _words_to_digits(tokens: list[str]) -> str:
    """Turn a run of spoken number words into a digit string.

    Callers read a four-digit code in several ways and speech-to-text renders
    each differently:

        "four eight two one"                    -> 4 8 2 1
        "forty eight twenty one"                -> 48 21
        "four thousand eight hundred twenty one" -> 4821 (one value)

    Handled here rather than left to the model, because a misread confirmation
    code sends the caller down a "no booking found" path that is hard to recover
    from mid-call.
    """
    out: list[str] = []
    total = 0                  # value accumulated by "thousand"/"hundred"
    current: int | None = None  # None distinguishes "nothing yet" from a spoken zero
    compound = False

    def flush() -> None:
        nonlocal total, current, compound
        if compound:
            out.append(str(total + (current or 0)))
        elif current is not None:
            out.append(str(current))
        total = 0
        current = None
        compound = False

    for tok in tokens:
        if tok in ("and", "hyphen", "dash"):
            continue

        if tok.isdigit():
            flush()
            out.append(tok)
        elif tok in ("zero", "oh", "o"):
            # Never part of a compound; "zero zero seven" is three digits.
            flush()
            out.append("0")
        elif tok == "thousand":
            total += (current or 1) * 1000
            current = None
            compound = True
        elif tok == "hundred":
            total += (current or 1) * 100
            current = None
            compound = True
        elif tok in _TENS:
            if current is not None and not compound:
                out.append(str(current))
                current = None
            current = (current or 0) + _TENS[tok]
        elif tok in _UNITS:
            val = _UNITS[tok]
            if current is not None and current % 10 == 0 and 20 <= current < 100:
                current += val          # "twenty one" -> 21
            elif compound:
                current = (current or 0) + val
            else:
                if current is not None:
                    out.append(str(current))
                current = val
        else:
            flush()
    flush()
    return "".join(out)


def normalize_confirmation_code(raw: str) -> str | None:
    """Normalise a spoken or typed confirmation code to 'LUMA-XXXX'.

    Returns None when no four-digit code can be recovered, so the caller can be
    asked to repeat it rather than being told no booking exists.
    """
    if not raw:
        return None

    text = raw.strip().casefold().replace("-", " ").replace("_", " ")
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    # Split letter/digit boundaries so "luma4821" and the smart-format artefact
    # "luma4800and21" tokenise the same way a spoken code does.
    text = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", text)
    tokens = text.split()

    # Drop the spoken prefix in whatever form it arrived.
    while tokens and not (tokens[0].isdigit() or tokens[0] in _UNITS or tokens[0] in _TENS):
        tokens.pop(0)

    digits = _words_to_digits(tokens)
    if len(digits) == 4:
        return f"LUMA-{digits}"
    # A compound read can overshoot ("4800" + "21"); keep the leading four.
    if len(digits) > 4:
        return f"LUMA-{digits[:4]}"
    return None


def resolve_relative_date(text: str) -> str | None:
    """Best-effort resolution of 'today'/'tomorrow'/weekday names against LUMA_NOW.

    The model is given the reference date in its prompt and normally emits ISO
    dates directly; this is a safety net for when it passes a word through.
    """
    if not text:
        return None
    t = text.strip().casefold()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
        return t

    now = reference_now()
    if t == "today":
        return now.date().isoformat()
    if t == "tomorrow":
        return (now.date() + timedelta(days=1)).isoformat()

    weekdays = ["monday", "tuesday", "wednesday", "thursday",
                "friday", "saturday", "sunday"]
    for i, name in enumerate(weekdays):
        if name in t:
            ahead = (i - now.weekday()) % 7
            ahead = ahead or 7  # "Friday" said on a Friday means next Friday
            return (now.date() + timedelta(days=ahead)).isoformat()
    return None
