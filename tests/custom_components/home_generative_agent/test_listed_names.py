# ruff: noqa: S101, RUF001, RUF002
"""
A device's whole list of names sent as one name still means that device.

Field test 2026-12-30: Home Assistant shows the model each device's names as
one comma-separated line, and the model sent the line as the name ("Living
Room Celling Sofa, Верхний, У диванна, Потолочный"). It matched nothing, and
the turn ran out of tool rounds without switching the ceiling off.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from homeassistant.components.homeassistant.exposed_entities import (
    async_expose_entity,
)
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component

from custom_components.home_generative_agent.agent.graph import _prepare_tool_args
from custom_components.home_generative_agent.agent.helpers import (
    resolve_listed_names,
)
from custom_components.home_generative_agent.const import (
    RECOMMENDED_CRITICAL_ACTIONS,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

# entity id -> (name, area, further names, exposed to Assist)
_DEVICES = {
    "switch.sofa": ("Ceiling Sofa", "Living", ["Верхний", "У дивана"], True),
    "switch.window": ("Ceiling Window", "Living", ["Верхний", "У окна"], True),
    "switch.hidden": ("Ceiling Hidden", "Living", ["Тайный"], False),
    "switch.pump": ("Pump, Garden", "Living", ["Насос"], True),
    "lock.shed": ("Shed Lock", "Living", ["Сарай"], True),
}


@pytest.fixture
async def home(hass: HomeAssistant) -> HomeAssistant:
    """Set up two ceiling switches sharing a name, and a few others."""
    assert await async_setup_component(hass, "homeassistant", {})
    areas = ar.async_get(hass)
    entities = er.async_get(hass)
    for entity_id, (name, area, aliases, exposed) in _DEVICES.items():
        domain, object_id = entity_id.split(".")
        entry = entities.async_get_or_create(
            domain, "test", object_id, suggested_object_id=object_id
        )
        entities.async_update_entity(
            entry.entity_id,
            area_id=areas.async_get_or_create(area).id,
            aliases=[er.COMPUTED_NAME, *aliases],
            name=name,
        )
        hass.states.async_set(entry.entity_id, "on", {"friendly_name": name})
        async_expose_entity(
            hass, "conversation", entry.entity_id, should_expose=exposed
        )
    return hass


@pytest.mark.parametrize(
    ("tool_args", "entity_id"),
    [
        ({"name": "Ceiling Sofa, Верхний, У дивана"}, "switch.sofa"),
        # Without the device's first name, the other names still pick one.
        ({"name": "Верхний, У окна"}, "switch.window"),
        (
            {"name": "Ceiling Sofa, Верхний", "area": "Living", "domain": ["switch"]},
            "switch.sofa",
        ),
        ({"name": "Shed Lock, Сарай", "domain": "lock"}, "lock.shed"),
    ],
)
def test_a_list_of_one_devices_names_is_that_device(
    home: HomeAssistant, tool_args: dict[str, Any], entity_id: str
) -> None:
    """The call names the one device every listed name belongs to."""
    out = resolve_listed_names(tool_args, home)
    assert out == {**tool_args, "name": entity_id}


@pytest.mark.parametrize(
    "tool_args",
    [
        {"name": "Ceiling Sofa"},
        # A name both ceiling switches carry, alone or twice.
        {"name": "Верхний, Верхний"},
        # Names of two different devices, and one of none.
        {"name": "Ceiling Sofa, У окна"},
        {"name": "Ceiling Sofa, Chandelier"},
        {"name": "Ceiling Hidden, Тайный"},
        {"name": "Ceiling Sofa, Верхний", "domain": ["light"]},
        {"name": "Ceiling Sofa, Верхний", "area": "Kitchen"},
        # A comma in the device's own name.
        {"name": "Pump, Garden"},
        {"name": "Ceiling Sofa, Верхний", "entity_id": "switch.sofa"},
        {"name": ", "},
    ],
)
def test_anything_else_is_left_as_given(
    home: HomeAssistant, tool_args: dict[str, Any]
) -> None:
    """Home Assistant gets what the model sent, and refuses it if it must."""
    assert resolve_listed_names(dict(tool_args), home) == tool_args


def _ctx(hass: HomeAssistant) -> Any:
    return cast(
        "Any",
        SimpleNamespace(
            hass=hass,
            config={"configurable": {"thread_id": "t1"}},
            critical_actions=RECOMMENDED_CRITICAL_ACTIONS,
            pin_enabled=True,
            pin_hash="hash",
            pin_salt="salt",
            pending_actions={},
        ),
    )


def test_the_tool_call_is_sent_to_the_device(home: HomeAssistant) -> None:
    """The name the tool is run with is the device, not the list."""
    redirect, out = _prepare_tool_args(
        "intent__HassTurnOff",
        {"name": "Ceiling Window, Верхний, У окна", "area": "Living"},
        _ctx(home),
        {"id": "c1"},
    )
    assert redirect is None
    assert out["name"] == "switch.window"


@pytest.mark.parametrize("domain", [{"domain": ["lock"]}, {}])
def test_a_lock_named_by_a_list_still_needs_the_pin(
    home: HomeAssistant, domain: dict[str, Any]
) -> None:
    """Unlocking is held for the PIN, however the lock was named."""
    ctx = _ctx(home)
    redirect, _ = _prepare_tool_args(
        "intent__HassTurnOff",
        {"name": "Shed Lock, Сарай", **domain},
        ctx,
        {"id": "c1"},
    )
    assert redirect is not None
    # Held for the lock itself: a declared lock is held whatever it names.
    (held,) = ctx.pending_actions.values()
    assert held["tool_args"]["name"] == "lock.shed"


@pytest.mark.parametrize(
    "tool_name", ["intent__HassStartTimer", "intent__HassCancelTimer"]
)
def test_a_timers_name_is_not_read_as_a_device(
    home: HomeAssistant, tool_name: str
) -> None:
    """A timer keeps the name the user gave it."""
    _, out = _prepare_tool_args(
        tool_name, {"name": "Ceiling Sofa, Верхний"}, _ctx(home), {"id": "c1"}
    )
    assert out["name"] == "Ceiling Sofa, Верхний"
