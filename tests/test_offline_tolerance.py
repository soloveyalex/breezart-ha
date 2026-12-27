"""Tolerance window: short connection drops keep the entities available and send no notification."""
from __future__ import annotations

import logging
from unittest.mock import AsyncMock

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed

from custom_components.breezart.const import (
    DATA_COORDINATOR,
    DOMAIN,
    KEY_SPEED,
    NOTIFY_EVENT_OFFLINE,
    NOTIFY_EVENT_ONLINE,
    OFFLINE_TOLERANCE_SECONDS,
    TRANSLATION_KEY_CLIMATE,
)
from custom_components.breezart.coordinator import BreezartDataCoordinator

from .conftest import FakeClient, entity_id_for

LOGGER = "custom_components.breezart"
STEP = 8  # seconds between failed polls: the 3 s interval that follows a 5 s timeout
STEPS_INSIDE = OFFLINE_TOLERANCE_SECONDS // STEP  # further failed polls that fit inside the window


def break_client(fake_client: FakeClient, exc: Exception) -> None:
    """Make every poll fail at get_state(); the reconnect and property reads before it still succeed."""
    fake_client.get_state = AsyncMock(side_effect=exc)


def repair_client(fake_client: FakeClient) -> None:
    """Make polls succeed again, following fake_client.state."""
    fake_client.get_state = AsyncMock(side_effect=lambda: dict(fake_client.state))


def watch_notifications(coordinator: BreezartDataCoordinator) -> AsyncMock:
    """Capture notifications instead of sending them."""
    coordinator._async_send_notification = AsyncMock()
    return coordinator._async_send_notification


def events_sent(spy: AsyncMock) -> list[str]:
    """Return the event keys passed to the notification spy."""
    return [call.args[0] for call in spy.await_args_list]


def outage_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Return the log records that announce the start of an outage."""
    return [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and "Breezart is not responding" in record.getMessage()
    ]


async def poll(hass: HomeAssistant, coordinator: BreezartDataCoordinator, freezer) -> None:
    """Advance time by one failed-poll interval and run one refresh."""
    freezer.tick(STEP)
    await coordinator.async_refresh()
    await hass.async_block_till_done()


async def fail_polls(
    hass: HomeAssistant, coordinator: BreezartDataCoordinator, freezer, count: int
) -> None:
    """Run `count` failed polls, each STEP seconds after the previous one."""
    for _ in range(count):
        await poll(hass, coordinator, freezer)


async def test_failed_poll_holds_last_state(
    hass: HomeAssistant, setup_integration, fake_client, caplog
) -> None:
    """One failed poll keeps the entity available on the old data, warns once and notifies nobody."""
    entry = setup_integration
    coordinator = hass.data[DOMAIN][entry.entry_id][DATA_COORDINATOR]
    spy = watch_notifications(coordinator)
    climate = entity_id_for(hass, "climate", TRANSLATION_KEY_CLIMATE)
    snapshot = coordinator.data

    break_client(fake_client, ConnectionError("boom"))
    caplog.set_level(logging.WARNING, logger=LOGGER)
    await coordinator.async_refresh()

    assert coordinator.data is snapshot
    assert coordinator.last_update_success
    assert hass.states.get(climate).state != "unavailable"
    assert events_sent(spy) == []
    assert len(outage_warnings(caplog)) == 1


async def test_failures_inside_window_stay_silent(
    hass: HomeAssistant, freezer, setup_integration, fake_client, caplog
) -> None:
    """Every failed poll inside the window keeps the entity available and warns only once."""
    entry = setup_integration
    coordinator = hass.data[DOMAIN][entry.entry_id][DATA_COORDINATOR]
    spy = watch_notifications(coordinator)
    climate = entity_id_for(hass, "climate", TRANSLATION_KEY_CLIMATE)
    snapshot = coordinator.data

    break_client(fake_client, ConnectionError("boom"))
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    await fail_polls(hass, coordinator, freezer, STEPS_INSIDE + 1)

    assert coordinator.data is snapshot
    assert coordinator.last_update_success
    assert hass.states.get(climate).state != "unavailable"
    assert events_sent(spy) == []
    assert len(outage_warnings(caplog)) == 1
    swallowed = [r for r in caplog.records if "into the tolerance window" in r.getMessage()]
    assert swallowed == [r for r in swallowed if r.levelno == logging.DEBUG]
    assert len(swallowed) == STEPS_INSIDE + 1


async def test_recovery_inside_window_is_silent(
    hass: HomeAssistant, freezer, setup_integration, fake_client, caplog
) -> None:
    """A successful poll inside the window refreshes the data and sends no notification."""
    entry = setup_integration
    coordinator = hass.data[DOMAIN][entry.entry_id][DATA_COORDINATOR]
    spy = watch_notifications(coordinator)
    climate = entity_id_for(hass, "climate", TRANSLATION_KEY_CLIMATE)

    break_client(fake_client, ConnectionError("boom"))
    await fail_polls(hass, coordinator, freezer, 4)
    snapshot = coordinator.data

    fake_client.state[KEY_SPEED] = 5
    repair_client(fake_client)
    caplog.set_level(logging.INFO, logger=LOGGER)
    await poll(hass, coordinator, freezer)

    assert coordinator.last_update_success
    assert hass.states.get(climate).state != "unavailable"
    assert coordinator.data is not snapshot
    assert coordinator.data[KEY_SPEED] == 5
    assert events_sent(spy) == []
    assert "Breezart responded again after" in caplog.text


async def test_outage_past_window_goes_offline_once(
    hass: HomeAssistant, freezer, setup_integration, fake_client, caplog
) -> None:
    """The first failed poll past the window takes the entity offline and notifies once."""
    entry = setup_integration
    coordinator = hass.data[DOMAIN][entry.entry_id][DATA_COORDINATOR]
    spy = watch_notifications(coordinator)
    climate = entity_id_for(hass, "climate", TRANSLATION_KEY_CLIMATE)

    break_client(fake_client, ConnectionError("boom"))
    caplog.set_level(logging.WARNING, logger=LOGGER)
    for _ in range(STEPS_INSIDE + 1):
        await poll(hass, coordinator, freezer)
        assert coordinator.last_update_success, "still inside the window"
    assert events_sent(spy) == []

    await poll(hass, coordinator, freezer)

    assert not coordinator.last_update_success
    assert hass.states.get(climate).state == "unavailable"
    assert str(coordinator.last_exception) == "Connection error: boom"
    assert events_sent(spy) == [NOTIFY_EVENT_OFFLINE]
    assert len(outage_warnings(caplog)) == 1


async def test_failures_while_offline_do_not_repeat_notification(
    hass: HomeAssistant, freezer, setup_integration, fake_client
) -> None:
    """Further failed polls keep the entity unavailable without another notification."""
    entry = setup_integration
    coordinator = hass.data[DOMAIN][entry.entry_id][DATA_COORDINATOR]
    spy = watch_notifications(coordinator)
    climate = entity_id_for(hass, "climate", TRANSLATION_KEY_CLIMATE)

    break_client(fake_client, ConnectionError("boom"))
    await fail_polls(hass, coordinator, freezer, STEPS_INSIDE + 2)
    assert not coordinator.last_update_success

    await fail_polls(hass, coordinator, freezer, 3)

    assert not coordinator.last_update_success
    assert hass.states.get(climate).state == "unavailable"
    assert events_sent(spy) == [NOTIFY_EVENT_OFFLINE]


async def test_recovery_after_outage_notifies_once(
    hass: HomeAssistant, freezer, setup_integration, fake_client
) -> None:
    """A successful poll after a confirmed outage brings the entity back with one notification."""
    entry = setup_integration
    coordinator = hass.data[DOMAIN][entry.entry_id][DATA_COORDINATOR]
    spy = watch_notifications(coordinator)
    climate = entity_id_for(hass, "climate", TRANSLATION_KEY_CLIMATE)

    break_client(fake_client, ConnectionError("boom"))
    await fail_polls(hass, coordinator, freezer, STEPS_INSIDE + 2)

    repair_client(fake_client)
    await poll(hass, coordinator, freezer)

    assert coordinator.last_update_success
    assert hass.states.get(climate).state != "unavailable"
    assert events_sent(spy) == [NOTIFY_EVENT_OFFLINE, NOTIFY_EVENT_ONLINE]


async def test_success_resets_the_window(
    hass: HomeAssistant, freezer, setup_integration, fake_client
) -> None:
    """A successful poll restarts the tolerance window, so two short outages in a row stay silent."""
    entry = setup_integration
    coordinator = hass.data[DOMAIN][entry.entry_id][DATA_COORDINATOR]
    spy = watch_notifications(coordinator)
    climate = entity_id_for(hass, "climate", TRANSLATION_KEY_CLIMATE)

    break_client(fake_client, ConnectionError("boom"))
    await fail_polls(hass, coordinator, freezer, STEPS_INSIDE)
    repair_client(fake_client)
    await poll(hass, coordinator, freezer)

    break_client(fake_client, ConnectionError("boom again"))
    await fail_polls(hass, coordinator, freezer, STEPS_INSIDE + 1)

    assert coordinator.last_update_success
    assert hass.states.get(climate).state != "unavailable"
    assert events_sent(spy) == []


@pytest.mark.parametrize(
    ("exc", "state"),
    [
        (ConnectionError("boom"), ConfigEntryState.SETUP_RETRY),
        (PermissionError("VEPas_bad_pass"), ConfigEntryState.SETUP_ERROR),
    ],
    ids=["unreachable", "wrong-password"],
)
async def test_failed_first_poll_fails_setup(
    hass: HomeAssistant, config_entry, mock_create_client, fake_client, caplog, exc, state
) -> None:
    """With nothing to hold on to, a failed first poll fails the setup instead of riding it out."""
    break_client(fake_client, exc)
    caplog.set_level(logging.DEBUG, logger=LOGGER)

    assert not await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    assert config_entry.state is state
    assert outage_warnings(caplog) == []


async def test_wrong_password_inside_window_is_immediate(
    hass: HomeAssistant, freezer, setup_integration, fake_client
) -> None:
    """A wrong password is reported at once even while an outage is being ridden out."""
    entry = setup_integration
    coordinator = hass.data[DOMAIN][entry.entry_id][DATA_COORDINATOR]
    spy = watch_notifications(coordinator)

    break_client(fake_client, ConnectionError("boom"))
    await fail_polls(hass, coordinator, freezer, STEPS_INSIDE)
    assert coordinator.last_update_success

    break_client(fake_client, PermissionError("VEPas_bad_pass"))
    with pytest.raises(ConfigEntryAuthFailed):
        await coordinator._async_update_data()
    assert events_sent(spy) == []


async def test_protocol_error_rides_the_window(
    hass: HomeAssistant, freezer, setup_integration, fake_client
) -> None:
    """A protocol error walks the same transitions as a connection error."""
    entry = setup_integration
    coordinator = hass.data[DOMAIN][entry.entry_id][DATA_COORDINATOR]
    spy = watch_notifications(coordinator)
    climate = entity_id_for(hass, "climate", TRANSLATION_KEY_CLIMATE)

    break_client(fake_client, ValueError("Unexpected state response"))
    await fail_polls(hass, coordinator, freezer, STEPS_INSIDE + 1)
    assert coordinator.last_update_success
    assert hass.states.get(climate).state != "unavailable"

    await poll(hass, coordinator, freezer)
    assert not coordinator.last_update_success
    assert hass.states.get(climate).state == "unavailable"
    assert str(coordinator.last_exception) == "Error communicating with Breezart: Unexpected state response"

    await poll(hass, coordinator, freezer)
    assert not coordinator.last_update_success

    repair_client(fake_client)
    await poll(hass, coordinator, freezer)
    assert coordinator.last_update_success
    assert hass.states.get(climate).state != "unavailable"
    assert events_sent(spy) == [NOTIFY_EVENT_OFFLINE, NOTIFY_EVENT_ONLINE]
