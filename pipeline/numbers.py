"""One rounding rule for every percent the app shows, sends, or checks.

Halves round up (17 of 40 = 42.5% -> 43%), the same as Math.round in the browser.
Python's round() would give 42 (it rounds halves to even), so it is never used for a percent.
"""


def percent(part: int, whole: int) -> int:
    """Whole-number percent of part in whole, halves up. 0 when whole is 0."""
    if not whole:
        return 0
    return (200 * int(part) + int(whole)) // (2 * int(whole))
