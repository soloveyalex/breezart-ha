"""Freeze hazard levels and confirmation timing as pure logic (no Home Assistant needed)."""
from __future__ import annotations

from typing import Any

import pytest

from custom_components.breezart.const import (
    FREEZE_CONFIRM_SECONDS,
    MODE_AUTO_COOL,
    MODE_AUTO_HEAT,
    MODE_COOL,
    MODE_HEAT,
    MODE_VENT,
)
from custom_components.breezart.coordinator import FreezeHazardDetector

T0 = 1000.0
POLL = 3.0  # seconds between coordinator polls
ALMOST = FREEZE_CONFIRM_SECONDS - POLL  # the last poll before the confirmation time is reached


def readings(**overrides: Any) -> dict[str, Any]:
    """Return the readings of a unit heating to 5 °C, with overrides applied."""
    base: dict[str, Any] = {
        "hw_freeze_flag": False,
        "power": True,
        "mode": MODE_HEAT,
        "temp_target": 5.0,
        "control_temp": 5.0,
        "supply_temp": 5.0,
        "outdoor_temp": -10.0,
        "water_temp": 50.0,
    }
    return {**base, **overrides}


def poll(detector: FreezeHazardDetector, now: float, **overrides: Any) -> bool:
    """Feed one poll to the detector and return the reported hazard."""
    return detector.update(now, **readings(**overrides))


def run(detector: FreezeHazardDetector, start: float, seconds: float, **overrides: Any) -> list[bool]:
    """Poll every POLL seconds for the given duration starting at start; return what was reported."""
    return [poll(detector, start + i * POLL, **overrides) for i in range(int(seconds // POLL))]


def after_confirmation(**overrides: Any) -> bool:
    """Return what a fresh detector reports once the condition has held for FREEZE_CONFIRM_SECONDS."""
    detector = FreezeHazardDetector()
    poll(detector, T0, **overrides)
    return poll(detector, T0 + FREEZE_CONFIRM_SECONDS, **overrides)


def raised() -> FreezeHazardDetector:
    """Return a detector whose hazard was raised by a supply of 3.9 °C at a 5 °C setpoint."""
    detector = FreezeHazardDetector()
    poll(detector, T0, supply_temp=3.9)
    assert poll(detector, T0 + FREEZE_CONFIRM_SECONDS, supply_temp=3.9) is True
    return detector


def test_minimum_setpoint_regulation_never_raises() -> None:
    """Supply alternating 4.9 / 5.0 at a 5 °C setpoint stays Normal all day."""
    detector = FreezeHazardDetector()

    for sample in range(24 * 120):  # one sensor sample every 30 s for a day
        assert poll(detector, T0 + sample * 30, supply_temp=4.9 if sample % 2 else 5.0) is False


def test_hazard_raises_only_after_confirmation() -> None:
    """A supply of 3.9 °C raises the hazard on the 60th second, not before."""
    detector = FreezeHazardDetector()

    assert not any(run(detector, T0, ALMOST, supply_temp=3.9))
    assert poll(detector, T0 + FREEZE_CONFIRM_SECONDS, supply_temp=3.9) is True


def test_short_dip_is_ignored() -> None:
    """One 30-second sample below the level never raises the hazard."""
    detector = FreezeHazardDetector()

    assert not any(run(detector, T0, 30, supply_temp=3.9))
    assert not any(run(detector, T0 + 30, 180, supply_temp=5.0))


def test_raise_timer_restarts_when_supply_recovers() -> None:
    """Recovery between two dips restarts the confirmation, so neither adds up to 60 seconds."""
    detector = FreezeHazardDetector()

    assert not any(run(detector, T0, 40, supply_temp=3.9))
    assert not any(run(detector, T0 + 40, 20, supply_temp=5.0))
    assert not any(run(detector, T0 + 60, ALMOST, supply_temp=3.9))
    assert poll(detector, T0 + 120, supply_temp=3.9) is True


def test_hazard_clears_only_after_confirmation() -> None:
    """Back at 5.0 °C the hazard stays until the 60th second of healthy readings."""
    detector = raised()
    start = T0 + FREEZE_CONFIRM_SECONDS

    assert poll(detector, start, supply_temp=5.0) is True
    assert all(run(detector, start + POLL, ALMOST, supply_temp=5.0))
    assert poll(detector, start + FREEZE_CONFIRM_SECONDS, supply_temp=5.0) is False


def test_clear_timer_restarts_on_new_dip() -> None:
    """A dip during the clearing wait restarts it, so the hazard stays."""
    detector = raised()
    start = T0 + FREEZE_CONFIRM_SECONDS

    assert all(run(detector, start, 30, supply_temp=5.0))
    assert all(run(detector, start + 30, 30, supply_temp=3.9))
    assert all(run(detector, start + 60, ALMOST, supply_temp=5.0))
    assert poll(detector, start + 120, supply_temp=5.0) is False


def test_raised_hazard_clears_at_minimum_setpoint() -> None:
    """A hazard raised at a 5 °C setpoint clears even if the supply only gets back to 4.9 °C."""
    detector = raised()
    start = T0 + FREEZE_CONFIRM_SECONDS

    assert all(run(detector, start, ALMOST, supply_temp=4.9))
    assert poll(detector, start + FREEZE_CONFIRM_SECONDS, supply_temp=4.9) is False


def test_hardware_alarm_is_immediate() -> None:
    """The controller's own freeze alarm needs no confirmation and clears by the usual rule."""
    detector = FreezeHazardDetector()

    assert poll(detector, T0, hw_freeze_flag=True) is True
    assert poll(detector, T0 + POLL) is True
    assert poll(detector, T0 + FREEZE_CONFIRM_SECONDS + POLL) is False


@pytest.mark.parametrize(
    ("target", "supply", "expected"),
    [
        (5.0, 4.5, False),  # level = 5.0 - FREEZE_SETPOINT_TOLERANCE
        (5.0, 4.4, True),
        (5.5, 5.0, False),  # the fixed level takes over from 5.5 °C
        (5.6, 4.9, True),
        (20.0, 4.9, True),  # higher setpoints keep their sensitivity
        (20.0, 5.0, False),
    ],
)
def test_supply_level_follows_the_setpoint(target: float, supply: float, expected: bool) -> None:
    """The supply level is min(5.0 °C, setpoint - FREEZE_SETPOINT_TOLERANCE) while the unit runs."""
    assert after_confirmation(temp_target=target, supply_temp=supply) is expected


def test_control_point_uses_the_setpoint_level() -> None:
    """The control point is checked against the same setpoint-aware level as the supply air."""
    assert after_confirmation(control_temp=4.9) is False
    assert after_confirmation(control_temp=4.4) is True


def test_switched_off_unit_keeps_the_fixed_level() -> None:
    """No setpoint margin while the unit is off: 4.9 °C supply is still a hazard."""
    assert after_confirmation(power=False, supply_temp=4.9) is True


def test_cold_heat_carrier_is_a_hazard() -> None:
    """Heat carrier below 5.0 °C counts regardless of the setpoint."""
    assert after_confirmation(water_temp=4.9) is True
    assert after_confirmation(water_temp=5.0, temp_target=5.0, supply_temp=4.9) is False


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (MODE_VENT, True),
        (MODE_COOL, True),
        (MODE_AUTO_COOL, True),
        (MODE_HEAT, False),
        (MODE_AUTO_HEAT, False),
    ],
)
def test_outdoor_frost_counts_only_without_heating(mode: int, expected: bool) -> None:
    """Sub-zero outdoor air is a hazard only while the unit runs without heating."""
    warm = {"mode": mode, "outdoor_temp": -0.5, "supply_temp": 10.0, "control_temp": 10.0}

    assert after_confirmation(**warm) is expected


def test_missing_readings_are_not_a_hazard() -> None:
    """A disconnected sensor (None) must not read as freezing."""
    assert (
        after_confirmation(supply_temp=None, control_temp=None, water_temp=None, outdoor_temp=None) is False
    )
