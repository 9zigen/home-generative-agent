# ruff: noqa: S101
"""The Music Assistant tools: which speaker they act on, and when they are offered."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components.homeassistant.exposed_entities import (
    async_expose_entity,
)
from homeassistant.core import Context, SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import floor_registry as fr
from homeassistant.setup import async_setup_component
from langchain_core.runnables import RunnableLambda
from pytest_homeassistant.common import MockConfigEntry

from custom_components.home_generative_agent.agent.graph import (
    _music_tools_wanted,
    _retrieve_tools,
    _run_langchain_tool,
)
from custom_components.home_generative_agent.agent.music import (
    MUSIC_TOOLS,
    music_available,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

LIVING = "media_player.living_room"
KITCHEN_HUB = "media_player.kitchen_hub"
KITCHEN_POD = "media_player.kitchen_pod"


class _Home:
    """Three Music Assistant speakers, a satellite in the living room."""

    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.satellite = ""
        self.fail: str | HomeAssistantError | None = None
        self.next_item: dict[str, Any] | None = None

    async def setup(self) -> None:
        hass = self.hass
        await async_setup_component(hass, "homeassistant", {})
        areas = ar.async_get(hass)
        living = areas.async_create("Living Room").id
        kitchen = areas.async_create("Kitchen").id
        for entity_id, name, area in (
            (LIVING, "Living speaker", living),
            (KITCHEN_HUB, "Nest Hub", kitchen),
            (KITCHEN_POD, "HomePod", kitchen),
        ):
            self.add(entity_id, name, area)

        entry = MockConfigEntry(domain="test")
        entry.add_to_hass(hass)
        device = dr.async_get(hass).async_get_or_create(
            config_entry_id=entry.entry_id, identifiers={("test", "satellite")}
        )
        dr.async_get(hass).async_update_device(device.id, area_id=living)
        self.satellite = device.id

        async def handle(call: ServiceCall) -> dict[str, Any] | None:
            if isinstance(self.fail, HomeAssistantError):
                raise self.fail
            if self.fail:
                raise HomeAssistantError(self.fail)
            self.calls.append((call.service, dict(call.data)))
            if call.service != "get_queue":
                return None
            return {
                call.data["entity_id"]: {
                    "current_item": {
                        "name": "x",
                        "media_item": {
                            "name": "So What",
                            "artists": [{"name": "Miles Davis"}],
                        },
                    },
                    "next_item": self.next_item,
                }
            }

        for service in ("play_media", "transfer_queue"):
            hass.services.async_register("music_assistant", service, handle)
        hass.services.async_register(
            "music_assistant",
            "get_queue",
            handle,
            supports_response=SupportsResponse.ONLY,
        )

    def add(
        self,
        entity_id: str,
        name: str,
        area: str | None,
        *,
        device_class: str = "speaker",
    ) -> None:
        domain, object_id = entity_id.split(".")
        registry = er.async_get(self.hass)
        registry.async_get_or_create(
            domain,
            "music_assistant",
            object_id,
            suggested_object_id=object_id,
            original_name=name,
            original_device_class=device_class,
        )
        registry.async_update_entity(entity_id, area_id=area)
        async_expose_entity(self.hass, "conversation", entity_id, True)  # noqa: FBT003
        self.set(entity_id, "idle", name)

    def set(
        self,
        entity_id: str,
        state: str,
        name: str | None = None,
        *,
        queue: str | None = None,
    ) -> None:
        old = self.hass.states.get(entity_id)
        attributes = {"friendly_name": name or (old.name if old else entity_id)}
        if queue:
            attributes["active_queue"] = queue.split(".")[-1]
        self.hass.states.async_set(entity_id, state, attributes)

    def group(self, *members: str, expose: bool = True) -> str:
        """Add a group player that the members play as."""
        group = "media_player.downstairs"
        self.add(group, "Downstairs", None)
        async_expose_entity(self.hass, "conversation", group, expose)
        for entity_id in (group, *members):
            self.set(entity_id, "playing", queue=group)
        return group

    async def run(self, tool: str, *, device: str | None = "", **args: Any) -> Any:
        llm_context = SimpleNamespace(
            device_id=self.satellite if device == "" else device, context=Context()
        )
        config: Any = {
            "configurable": {
                "hass": self.hass,
                "ha_llm_api": SimpleNamespace(
                    apis={"assist": SimpleNamespace(llm_context=llm_context)}
                ),
            }
        }

        async def node(_: None) -> Any:
            return await _run_langchain_tool(
                tool,
                {"name": tool, "args": args, "id": "1", "type": "tool_call"},
                MUSIC_TOOLS,
                MagicMock(),
                config,
            )

        # As in the graph, where the run's config reaches the tool from its node.
        return await RunnableLambda(node).ainvoke(None, config=config)


@pytest.fixture
async def home(hass: HomeAssistant) -> _Home:
    house = _Home(hass)
    await house.setup()
    return house


async def test_plays_in_the_satellites_room(home: _Home) -> None:
    result = await home.run("play_music", query="Queen", media_type="artist")

    assert result.status == "success", result.content
    assert home.calls == [
        (
            "play_media",
            {
                "entity_id": LIVING,
                "media_id": "Queen",
                "media_type": "artist",
                "enqueue": "replace",
                "radio_mode": False,
            },
        )
    ]


async def test_a_named_speaker_wins_and_the_song_is_queued(home: _Home) -> None:
    result = await home.run(
        "play_music", query="So What", player="Nest Hub", when="last", similar=True
    )

    assert result.status == "success", result.content
    data = home.calls[0][1]
    assert data["entity_id"] == KITCHEN_HUB
    assert data["enqueue"] == "add"
    assert data["radio_mode"] is True


async def test_an_alias_names_a_speaker(home: _Home) -> None:
    er.async_get(home.hass).async_update_entity(KITCHEN_POD, aliases=["колонка"])

    await home.run("play_music", query="jazz", player="колонка")

    assert home.calls[0][1]["entity_id"] == KITCHEN_POD


async def test_a_room_with_two_idle_speakers_is_asked_about(home: _Home) -> None:
    result = await home.run("play_music", query="jazz", area="Kitchen")

    assert result.status == "error"
    assert "Nest Hub" in result.content
    assert "HomePod" in result.content
    assert home.calls == []


async def test_the_playing_speaker_of_a_room_is_picked(home: _Home) -> None:
    home.set(KITCHEN_POD, "playing")

    await home.run("play_music", query="jazz", player="Kitchen")

    assert home.calls[0][1]["entity_id"] == KITCHEN_POD


async def test_an_unexposed_speaker_is_never_used(home: _Home) -> None:
    async_expose_entity(home.hass, "conversation", KITCHEN_HUB, False)  # noqa: FBT003

    result = await home.run("play_music", query="jazz", player="Nest Hub")

    assert result.status == "error"
    assert home.calls == []


async def test_an_unreachable_speaker_is_not_used(home: _Home) -> None:
    home.set(LIVING, "unavailable")

    result = await home.run("play_music", query="jazz")

    assert result.status == "error"
    assert "Not reachable" in result.content
    assert home.calls == []


async def test_music_assistants_refusal_is_a_failure(home: _Home) -> None:
    home.fail = "Could not resolve ['zzz'] to playable media item"

    result = await home.run("play_music", query="zzz")

    assert result.status == "error"
    assert "Could not resolve" in result.content


async def test_queue_is_read_from_the_speaker_that_plays(home: _Home) -> None:
    home.set(KITCHEN_HUB, "playing")

    result = await home.run("get_music_queue")

    assert result.status == "success", result.content
    assert json.loads(result.content) == {
        "speaker": "Nest Hub",
        "state": "playing",
        "current": "So What by Miles Davis",
        "next": None,
    }


async def test_music_moves_to_the_satellites_room(home: _Home) -> None:
    home.set(KITCHEN_HUB, "playing")

    result = await home.run("transfer_music")

    assert result.status == "success", result.content
    assert home.calls == [
        (
            "transfer_queue",
            {"entity_id": LIVING, "source_player": KITCHEN_HUB, "auto_play": True},
        )
    ]


async def test_nothing_to_move(home: _Home) -> None:
    result = await home.run("transfer_music", to_player="HomePod")

    assert result.status == "error"
    assert home.calls == []


async def test_offered_only_with_an_exposed_player(hass: HomeAssistant) -> None:
    home = _Home(hass)
    await home.setup()
    assert music_available(hass)

    for entity_id in (LIVING, KITCHEN_HUB, KITCHEN_POD):
        async_expose_entity(hass, "conversation", entity_id, False)  # noqa: FBT003

    assert not music_available(hass)


@pytest.mark.parametrize(
    ("query", "wanted"),
    [
        ("Включи Queen", ("play_music",)),
        ("поставь что-нибудь спокойное", ("play_music",)),
        ("Play some Miles Davis", ("play_music",)),
        ("Включи джаз", ("play_music", "get_music_queue", "transfer_music")),
        ("Что сейчас играет?", ("play_music", "get_music_queue", "transfer_music")),
        (
            "Перенеси музыку на кухню",
            ("play_music", "get_music_queue", "transfer_music"),
        ),
        ("Lock the garage door", ()),
        ("Какая температура на кухне?", ()),
        ("Проверь радиатор", ()),
        ("Где сейчас трекер Платона?", ()),
        ("Что дальше в очереди?", ("play_music", "get_music_queue", "transfer_music")),
        (
            "Добавь в очередь Queen",
            ("play_music", "get_music_queue", "transfer_music"),
        ),
        ("Add Numb to the queue", ("play_music", "get_music_queue", "transfer_music")),
        ("Можешь включить Queen?", ("play_music",)),
        ("Хочу послушать Queen", ("play_music",)),
        ("Включи Светлану Лободу", ("play_music",)),
        ("Play Northern Lights", ("play_music",)),
        ("Включи свет", ()),
        ("включите лампу", ()),
        ("поставь таймер на пять минут", ()),
        ("put on the kitchen light", ()),
        ("Выключи свет и включи Queen", ("play_music",)),
        ("включи свет, а потом поставь Queen", ("play_music",)),  # noqa: RUF001
        ("включи Queen и свет", ("play_music",)),
        ("включи в спальне у окна свет", ()),  # noqa: RUF001
        ("Поставь на паузу", ()),
        ("Поставь громкость на 50", ()),
        ("Включи звук", ()),
        ("Включи звук на телевизоре", ()),
        ("Включи Queen на полную громкость", ("play_music",)),
        ("Поставь Numb на всю громкость", ("play_music",)),
        ("Включи мне звук дождя", ("play_music",)),
        ("Включи звук дождя", ("play_music",)),
        ("Включи отопление", ()),
        ("Включи сигнализацию", ()),
        ("turn on the fan and play Queen", ("play_music",)),
        ("Включи свет на кухне", ()),
        ("turn on the light and put on the fan", ()),
    ],
)
def test_words_that_call_for_music(query: str, wanted: tuple[str, ...]) -> None:
    assert _music_tools_wanted(query) == wanted


@pytest.mark.parametrize(
    ("live", "excluded", "bound"),
    [(True, [], True), (False, [], False), (True, ["play_music"], False)],
)
async def test_bound_on_a_music_request_only_where_allowed(
    live: bool,  # noqa: FBT001
    excluded: list[str],
    bound: bool,  # noqa: FBT001
) -> None:
    """Ranking finds nothing for Russian words, so the words bind the tool."""
    item = MagicMock()
    item.value = {
        "name": "play_music",
        "api_id": "hga_local",
        "description": "Play music",
        "parameters": "{}",
        "is_actuation": True,
    }
    # Ranking finds another tool only, so the keyword fallback stays out of it.
    other = MagicMock()
    other.value = {**item.value, "name": "other", "api_id": "assist"}
    other.score = 0.5
    store = MagicMock()
    store.asearch = AsyncMock(return_value=[other])

    async def aget(_namespace: Any, key: str = "", **_kwargs: Any) -> Any:
        return item if key == "hga_local::play_music" else None

    store.aget = AsyncMock(side_effect=aget)
    config: Any = {
        "configurable": {
            "options": {
                "llm_hass_api": ["assist"],
                "tool_exclusions": {"hga_local": excluded},
            },
            "tool_index_ready": True,
            "langchain_tools": MUSIC_TOOLS if live else {},
            "ha_llm_api": MagicMock(
                apis={
                    "assist": SimpleNamespace(
                        tools=[
                            SimpleNamespace(
                                name="other",
                                description="x",
                                parameters={"type": "object", "properties": {}},
                            )
                        ],
                        custom_serializer=None,
                    )
                }
            ),
        }
    }
    state: Any = {
        "messages": [MagicMock(content="Включи Queen")],
        "summary": "",
        "chat_model_usage_metadata": {},
        "messages_to_remove": [],
        "selected_tools": [],
        "tool_routing_map": {},
    }

    result = await _retrieve_tools(state, config, store=store)

    assert ("play_music" in result["tool_routing_map"]) is bound


async def test_a_room_without_a_speaker_is_asked_about(home: _Home) -> None:
    home.set(KITCHEN_HUB, "playing")

    result = await home.run("play_music", query="Queen", device=None)

    assert result.status == "error"
    assert "Ask the user which one" in result.content
    assert home.calls == []


async def test_a_song_is_added_where_music_plays(home: _Home) -> None:
    home.set(KITCHEN_HUB, "playing")

    await home.run("play_music", query="Numb", when="last", device=None)

    assert home.calls[0][1]["entity_id"] == KITCHEN_HUB


async def test_the_only_speaker_needs_no_room(home: _Home) -> None:
    for entity_id in (KITCHEN_HUB, KITCHEN_POD):
        async_expose_entity(home.hass, "conversation", entity_id, False)  # noqa: FBT003

    await home.run("play_music", query="Queen", device=None)

    assert home.calls[0][1]["entity_id"] == LIVING


async def test_moving_here_without_a_room_asks_where(home: _Home) -> None:
    home.set(KITCHEN_HUB, "playing")

    result = await home.run("transfer_music", device=None)

    assert result.status == "error"
    assert "Ask the user which one" in result.content


async def test_moving_to_the_speaker_that_already_plays(home: _Home) -> None:
    home.set(LIVING, "playing")

    result = await home.run("transfer_music")

    assert "already on" in result.content
    assert home.calls == []


async def test_nothing_plays_and_no_room_to_ask_about(home: _Home) -> None:
    result = await home.run("get_music_queue", device=None)

    assert result.status == "success"
    assert result.content == "Nothing is playing."


async def test_a_whole_list_of_names_is_one_speaker(home: _Home) -> None:
    er.async_get(home.hass).async_update_entity(
        KITCHEN_POD, aliases=[er.COMPUTED_NAME, "колонка"]
    )

    result = await home.run("play_music", query="jazz", player="HomePod, колонка")

    assert result.status == "success", result.content
    assert home.calls[0][1]["entity_id"] == KITCHEN_POD


async def test_a_list_naming_two_speakers_is_refused(home: _Home) -> None:
    result = await home.run("play_music", query="jazz", player="HomePod, Nest Hub")

    assert result.status == "error"
    assert home.calls == []


@pytest.mark.parametrize(
    ("key", "status", "said"),
    [
        ("no_active_queue", "success", "Nothing from Music Assistant"),
        ("offset_needs_limit", "error", "Could not read the queue"),
    ],
)
async def test_only_an_empty_queue_reads_as_silence(
    home: _Home, key: str, status: str, said: str
) -> None:
    home.fail = HomeAssistantError(
        translation_domain="music_assistant", translation_key=key
    )

    result = await home.run("get_music_queue")

    assert result.status == status
    assert said in result.content


async def test_a_display_is_not_a_speaker(home: _Home) -> None:
    living = er.async_get(home.hass).async_get(LIVING)
    assert living is not None
    home.add("media_player.display", "Display", living.area_id, device_class="tv")

    result = await home.run("play_music", query="Queen")

    assert result.status == "success", result.content
    assert home.calls[0][1]["entity_id"] == LIVING
    named = await home.run("play_music", query="Queen", player="Display")
    assert named.status == "error"


async def test_queueing_joins_the_music_that_is_on(home: _Home) -> None:
    home.set(KITCHEN_HUB, "playing")

    await home.run("play_music", query="Numb", when="next")

    assert home.calls[0][1]["entity_id"] == KITCHEN_HUB


async def test_a_stopped_track_is_not_what_plays(home: _Home) -> None:
    result = await home.run("get_music_queue")

    assert json.loads(result.content) == {
        "speaker": "Living speaker",
        "state": "idle",
        "current": None,
        "last_played": "So What by Miles Davis",
    }


async def test_a_song_joins_this_rooms_paused_queue(home: _Home) -> None:
    home.set(LIVING, "paused", queue=LIVING)
    home.set(KITCHEN_HUB, "playing", queue=KITCHEN_HUB)

    await home.run("play_music", query="Numb", when="last")

    assert home.calls[0][1]["entity_id"] == LIVING


async def test_a_paused_queue_says_what_comes_next(home: _Home) -> None:
    home.set(LIVING, "paused", queue=LIVING)
    home.next_item = {"name": "Freddie Freeloader"}

    result = await home.run("get_music_queue")

    assert json.loads(result.content) == {
        "speaker": "Living speaker",
        "state": "paused",
        "current": "So What by Miles Davis",
        "next": "Freddie Freeloader",
    }


async def test_a_paused_queue_is_followed_from_a_room_without_a_speaker(
    home: _Home,
) -> None:
    home.set(KITCHEN_HUB, "paused", queue=KITCHEN_HUB)

    result = await home.run("get_music_queue", device=None)

    assert json.loads(result.content)["speaker"] == "Nest Hub"


async def test_paused_music_is_moved(home: _Home) -> None:
    home.set(KITCHEN_HUB, "paused", queue=KITCHEN_HUB)

    result = await home.run("transfer_music")

    assert result.status == "success", result.content
    assert home.calls[0][1]["source_player"] == KITCHEN_HUB


async def test_a_pause_that_is_not_music_assistants_is_not_moved(home: _Home) -> None:
    home.set(KITCHEN_HUB, "paused")

    result = await home.run("transfer_music")

    assert result.status == "error"
    assert home.calls == []


@pytest.mark.parametrize("exposed", [True, False])
async def test_a_groups_music_moves_from_the_group(
    home: _Home,
    exposed: bool,  # noqa: FBT001
) -> None:
    group = home.group(KITCHEN_HUB, KITCHEN_POD, expose=exposed)

    result = await home.run("transfer_music")

    assert result.status == "success", result.content
    assert home.calls[0][1]["source_player"] == group
    assert ("Downstairs" in result.content) is exposed


async def test_a_grouped_speaker_named_as_the_source_moves_the_group(
    home: _Home,
) -> None:
    group = home.group(KITCHEN_HUB, KITCHEN_POD)

    await home.run("transfer_music", from_player="HomePod")

    assert home.calls[0][1]["source_player"] == group


async def test_a_group_counts_as_one_speaker(home: _Home) -> None:
    home.group(KITCHEN_HUB, KITCHEN_POD, expose=False)

    result = await home.run("get_music_queue", area="Kitchen")

    assert result.status == "success", result.content


async def test_moving_a_groups_music_to_the_group_is_refused(home: _Home) -> None:
    home.group(KITCHEN_HUB, KITCHEN_POD)

    result = await home.run("transfer_music", to_player="Downstairs")

    assert "already on" in result.content
    assert home.calls == []


async def test_a_speaker_given_as_a_room_is_found(home: _Home) -> None:
    home.add("media_player.downstairs", "Downstairs", None)

    result = await home.run("play_music", query="jazz", area="Downstairs")

    assert result.status == "success", result.content
    assert home.calls[0][1]["entity_id"] == "media_player.downstairs"


async def test_a_room_that_is_no_speakers_name_is_refused(home: _Home) -> None:
    result = await home.run("play_music", query="jazz", area="Attic")

    assert result.status == "error"
    assert "No speaker matches 'Attic'" in result.content
    assert home.calls == []


GROUP = "media_player.downstairs"


def _add_group(home: _Home, alias: str = "Нижний этаж") -> None:
    home.add(GROUP, "Downstairs", None)
    er.async_get(home.hass).async_update_entity(
        GROUP, aliases=[er.COMPUTED_NAME, alias]
    )


def _add_floor(home: _Home, name: str, *area_names: str) -> None:
    areas = ar.async_get(home.hass)
    floor = fr.async_get(home.hass).async_create(name)
    for area_name in area_names:
        area = areas.async_get_area_by_name(area_name) or areas.async_create(area_name)
        areas.async_update(area.id, floor_id=floor.floor_id)


@pytest.mark.parametrize("argument", ["player", "area", "floor"])
async def test_a_group_name_cut_short_is_found(home: _Home, argument: str) -> None:
    _add_group(home)

    result = await home.run("play_music", query="jazz", **{argument: "Нижний"})

    assert result.status == "success", result.content
    assert home.calls[0][1]["entity_id"] == GROUP


@pytest.mark.parametrize("name", ["Нижн", "этаж"])
async def test_only_whole_leading_words_count(home: _Home, name: str) -> None:
    _add_group(home)

    result = await home.run("play_music", query="jazz", player=name)

    assert result.status == "error"
    assert home.calls == []


async def test_a_short_name_that_fits_two_speakers_is_refused(home: _Home) -> None:
    _add_group(home)
    home.add("media_player.hall", "Hall", None)
    er.async_get(home.hass).async_update_entity(
        "media_player.hall", aliases=["Нижний холл"]
    )

    result = await home.run("play_music", query="jazz", player="Нижний")

    assert result.status == "error"
    assert home.calls == []


async def test_a_floor_picks_its_speaker_over_this_rooms(home: _Home) -> None:
    home.add("media_player.loft", "Loft speaker", None)
    areas = ar.async_get(home.hass)
    er.async_get(home.hass).async_update_entity(
        "media_player.loft", area_id=areas.async_create("Attic").id
    )
    _add_floor(home, "Upstairs", "Attic")

    result = await home.run("play_music", query="jazz", floor="Upstairs")

    assert result.status == "success", result.content
    assert home.calls[0][1]["entity_id"] == "media_player.loft"


@pytest.mark.parametrize("floor", ["Downstairs", "Нижний этаж"])
async def test_a_groups_name_comes_before_a_floors(home: _Home, floor: str) -> None:
    _add_group(home)
    _add_floor(home, floor, "Living Room", "Kitchen")

    result = await home.run("play_music", query="jazz", floor=floor)

    assert result.status == "success", result.content
    assert home.calls[0][1]["entity_id"] == GROUP


async def test_the_queue_of_a_floor_is_read(home: _Home) -> None:
    _add_group(home)

    result = await home.run("get_music_queue", floor="Нижний этаж")

    assert result.status == "success", result.content
    assert home.calls == [("get_queue", {"entity_id": GROUP})]


async def test_music_moves_to_a_floor(home: _Home) -> None:
    _add_group(home)
    home.set(KITCHEN_POD, "playing", queue=KITCHEN_POD)

    result = await home.run("transfer_music", to_floor="Нижний этаж")

    assert result.status == "success", result.content
    assert home.calls[0][1]["entity_id"] == GROUP


def _group_of(home: _Home, *members: str) -> None:
    """Add a group that is idle itself, holding these speakers."""
    _add_group(home)
    home.hass.states.async_set(
        GROUP,
        "idle",
        {
            "friendly_name": "Downstairs",
            "active_queue": "downstairs",
            "group_members": list(members),
        },
    )


@pytest.mark.parametrize("state", ["playing", "paused"])
async def test_an_idle_group_reports_its_speakers(home: _Home, state: str) -> None:
    _group_of(home, KITCHEN_POD, LIVING)
    home.set(LIVING, state, queue=LIVING)

    result = await home.run("get_music_queue", floor="Нижний этаж")

    assert home.calls == [("get_queue", {"entity_id": LIVING})]
    answer = json.loads(result.content)
    assert answer["speaker"] == "Living speaker"
    assert answer["state"] == state


async def test_a_groups_speakers_with_different_music_are_all_told(
    home: _Home,
) -> None:
    _group_of(home, KITCHEN_POD, LIVING)
    home.set(LIVING, "playing", queue=LIVING)
    home.set(KITCHEN_POD, "playing", queue=KITCHEN_POD)

    result = await home.run("get_music_queue", player="Downstairs")

    speakers = json.loads(result.content)["speakers"]
    assert [a["speaker"] for a in speakers] == ["HomePod", "Living speaker"]


async def test_a_speaker_hidden_from_assist_is_not_told(home: _Home) -> None:
    _group_of(home, KITCHEN_POD, LIVING)
    home.set(LIVING, "playing", queue=LIVING)
    async_expose_entity(home.hass, "conversation", LIVING, False)  # noqa: FBT003

    await home.run("get_music_queue", player="Downstairs")

    assert home.calls == [("get_queue", {"entity_id": GROUP})]


async def test_music_moves_from_a_group_one_speaker_plays_for(home: _Home) -> None:
    _group_of(home, KITCHEN_POD, LIVING)
    home.set(KITCHEN_POD, "playing", queue=KITCHEN_POD)

    result = await home.run(
        "transfer_music", from_player="Downstairs", to_player="Living speaker"
    )

    assert result.status == "success", result.content
    assert home.calls[0][1]["source_player"] == KITCHEN_POD


async def test_moving_from_a_group_with_two_queues_asks_which(home: _Home) -> None:
    _group_of(home, KITCHEN_POD, LIVING)
    home.set(LIVING, "playing", queue=LIVING)
    home.set(KITCHEN_POD, "playing", queue=KITCHEN_POD)

    result = await home.run(
        "transfer_music", from_player="Downstairs", to_player="Nest Hub"
    )

    assert result.status == "error"
    assert "Several speakers have music" in result.content
    assert home.calls == []


@pytest.mark.parametrize(
    "query",
    [
        "Something like Queen",
        "songs similar to Queen",
        "similar to Queen",
        "что-нибудь похожее на Queen",
        "похожее на Queen",
    ],
)
async def test_only_the_name_is_searched_for_similar_music(
    home: _Home, query: str
) -> None:
    await home.run("play_music", query=query, similar=True)

    assert home.calls[0][1]["media_id"] == "Queen"
    assert home.calls[0][1]["radio_mode"] is True


@pytest.mark.parametrize(
    ("query", "similar"),
    [("Something Like That", False), ("Like a Prayer", True)],
)
async def test_a_title_that_looks_like_the_words_is_kept(
    home: _Home,
    query: str,
    similar: bool,  # noqa: FBT001
) -> None:
    await home.run("play_music", query=query, similar=similar)

    assert home.calls[0][1]["media_id"] == query


async def test_a_group_playing_its_own_music_is_read_itself(home: _Home) -> None:
    _group_of(home, KITCHEN_POD, LIVING)
    home.set(GROUP, "playing", queue=GROUP)
    home.hass.states.async_set(
        GROUP,
        "playing",
        {
            "friendly_name": "Downstairs",
            "active_queue": "downstairs",
            "group_members": [KITCHEN_POD, LIVING],
        },
    )
    for member in (KITCHEN_POD, LIVING):
        home.set(member, "playing", queue=GROUP)

    await home.run("get_music_queue", player="Downstairs")

    assert home.calls == [("get_queue", {"entity_id": GROUP})]


async def test_a_playing_speaker_comes_before_a_paused_one(home: _Home) -> None:
    _group_of(home, KITCHEN_POD, LIVING)
    home.set(KITCHEN_POD, "paused", queue=KITCHEN_POD)
    home.set(LIVING, "playing", queue=LIVING)

    await home.run("get_music_queue", player="Downstairs")

    assert home.calls == [("get_queue", {"entity_id": LIVING})]


async def test_speakers_sharing_a_queue_are_told_once(home: _Home) -> None:
    _group_of(home, KITCHEN_POD, LIVING)
    home.set(KITCHEN_POD, "playing", queue=KITCHEN_HUB)
    home.set(LIVING, "playing", queue=KITCHEN_HUB)

    result = await home.run("get_music_queue", player="Downstairs")

    assert len(home.calls) == 1
    assert "speakers" not in json.loads(result.content)


async def test_an_unreadable_queue_in_a_group_is_an_error(home: _Home) -> None:
    _group_of(home, KITCHEN_POD, LIVING)
    home.set(LIVING, "playing", queue=LIVING)
    home.fail = "offline"

    result = await home.run("get_music_queue", player="Downstairs")

    assert result.status == "error"
    assert "Could not read the queue" in result.content


async def test_a_named_room_comes_before_a_floor(home: _Home) -> None:
    _add_group(home)

    await home.run("play_music", query="jazz", area="Living Room", floor="Нижний этаж")

    assert home.calls[0][1]["entity_id"] == LIVING


async def test_a_floor_with_several_quiet_speakers_is_asked_about(
    home: _Home,
) -> None:
    _add_floor(home, "Ground", "Living Room", "Kitchen")

    result = await home.run("play_music", query="jazz", floor="Ground")

    assert result.status == "error"
    assert "Several speakers fit" in result.content
    assert home.calls == []
