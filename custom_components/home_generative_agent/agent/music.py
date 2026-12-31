"""
Music Assistant tools: play, ask what is playing, move the music.

Pause, skip and volume stay with Home Assistant's own media intents. These
tools add what the intents cannot do: queue a song, play similar music,
shuffle, say what is on and move it to another speaker.

The model may only use Music Assistant speakers exposed to Assist, and the
tools are offered only when there is at least one.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Annotated, Any, Literal

from homeassistant.components.homeassistant.exposed_entities import (
    async_should_expose,
)
from homeassistant.components.media_player import MediaPlayerDeviceClass
from homeassistant.const import STATE_PLAYING, STATE_UNAVAILABLE
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import (
    device_registry as dr,
)
from homeassistant.helpers import (
    entity_registry as er,
)
from homeassistant.helpers import (
    intent,
)
from langchain_core.runnables import RunnableConfig  # noqa: TC002
from langchain_core.tools import BaseTool, InjectedToolArg, tool

from .helpers import sanitize_tool_text
from .tool_failure import ToolFailure

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

LOGGER = logging.getLogger(__name__)

_MA = "music_assistant"
_PLAYER_DOMAIN = "media_player"
_ASSISTANT = "conversation"
_ENQUEUE = {"now": "replace", "next": "next", "last": "add"}


# The speakers


def _players(hass: HomeAssistant) -> list[str]:
    """
    Return the Music Assistant speakers exposed to Assist.

    Speakers only: Music Assistant also has display players, which its actions
    refuse.
    """
    return sorted(
        entry.entity_id
        for entry in er.async_get(hass).entities.values()
        if entry.platform == _MA
        and entry.domain == _PLAYER_DOMAIN
        and entry.original_device_class == MediaPlayerDeviceClass.SPEAKER
        and not entry.disabled_by
        and async_should_expose(hass, _ASSISTANT, entry.entity_id)
    )


def music_available(hass: HomeAssistant) -> bool:
    """Return True when the music tools have a speaker to act on."""
    return hass.services.has_service(_MA, "play_media") and bool(_players(hass))


def _name(hass: HomeAssistant, entity_id: str) -> str:
    state = hass.states.get(entity_id)
    return sanitize_tool_text(state.name if state else entity_id)


def _names(hass: HomeAssistant, entity_ids: list[str]) -> str:
    return ", ".join(_name(hass, entity_id) for entity_id in entity_ids)


def _state(hass: HomeAssistant, entity_id: str) -> str:
    state = hass.states.get(entity_id)
    return state.state if state else STATE_UNAVAILABLE


def _playing(hass: HomeAssistant, entity_ids: list[str]) -> list[str]:
    return [e for e in entity_ids if _state(hass, e) == STATE_PLAYING]


# Which speaker a request means


def _match(hass: HomeAssistant, *, name: str | None, area: str | None) -> list[str]:
    """Return the speakers Home Assistant matches by name, alias or area."""
    result = intent.async_match_targets(
        hass,
        intent.MatchTargetsConstraints(
            name=name,
            area_name=area,
            domains={_PLAYER_DOMAIN},
            assistant=_ASSISTANT,
            allow_duplicate_names=True,
        ),
    )
    if not result.is_match:
        return []
    ours = set(_players(hass))
    return [state.entity_id for state in result.states if state.entity_id in ours]


def _match_name(hass: HomeAssistant, name: str, area: str | None) -> list[str]:
    """
    Match a speaker's name, or the whole list of its names.

    Home Assistant lists a speaker's names with commas, and the model may send
    them all: then every one of them must mean the same speaker.
    """
    if (found := _match(hass, name=name, area=area)) or "," not in name:
        return found
    parts = [part.strip() for part in name.split(",") if part.strip()]
    matches = [set(_match(hass, name=part, area=area)) for part in parts]
    return sorted(set.intersection(*matches)) if matches else []


def _named_players(
    hass: HomeAssistant, player: str | None, area: str | None
) -> list[str]:
    """Return the speakers the user named, by speaker, room or both."""
    if not player:
        return _match(hass, name=None, area=area)
    return (
        (_match_name(hass, player, area) if area else [])
        or _match_name(hass, player, None)
        # A room is often given as the speaker ("on the kitchen").
        or _match(hass, name=None, area=player)
    )


def _llm_context(config: RunnableConfig) -> Any:
    """Return the request's LLM context: who asked, and from which device."""
    api = config.get("configurable", {}).get("ha_llm_api")
    apis = getattr(api, "apis", None) or {}
    for candidate in [*apis.values(), api]:
        if (context := getattr(candidate, "llm_context", None)) is not None:
            return context
    return None


def _players_in_the_room(hass: HomeAssistant, config: RunnableConfig) -> list[str]:
    """Return the speakers in the room of the device that asked."""
    device_id = getattr(_llm_context(config), "device_id", None)
    device = dr.async_get(hass).async_get(device_id) if device_id else None
    if not device or not device.area_id:
        return []
    return _match(hass, name=None, area=device.area_id)


def _one_of(hass: HomeAssistant, found: list[str]) -> str | ToolFailure:
    """Narrow several fitting speakers to one: reachable, then playing."""
    reachable = [e for e in found if _state(hass, e) != STATE_UNAVAILABLE]
    if not reachable:
        return ToolFailure(f"Not reachable now: {_names(hass, found)}.")
    if len(reachable) == 1:
        return reachable[0]
    if len(playing := _playing(hass, reachable)) == 1:
        return playing[0]
    return ToolFailure(
        f"Several speakers fit: {_names(hass, reachable)}. Ask the user which one."
    )


def _pick_player(
    hass: HomeAssistant,
    config: RunnableConfig,
    player: str | None,
    area: str | None,
    *,
    follow_music: bool = False,
) -> str | ToolFailure:
    """
    Return the speaker a request means, or why it cannot be told.

    A named speaker or room wins. Without one, ``follow_music`` takes the one
    speaker that is playing: for requests about the music that is on, which
    replace nothing. Otherwise it is the asking device's room, or the only
    speaker there is. A room with no speaker is asked about, because taking
    one that plays would replace another room's music.
    """
    everyone = _players(hass)
    if not everyone:
        return ToolFailure("No Music Assistant speaker is exposed to Assist.")
    if player or area:
        if found := _named_players(hass, player, area):
            return _one_of(hass, found)
        return ToolFailure(
            f"No speaker matches '{sanitize_tool_text(player or area or '')}'. "
            f"Speakers: {_names(hass, everyone)}."
        )
    if follow_music and len(playing := _playing(hass, everyone)) == 1:
        return playing[0]
    only = everyone if len(everyone) == 1 else []
    if found := _players_in_the_room(hass, config) or only:
        return _one_of(hass, found)
    return ToolFailure(
        f"No speaker in this room. Speakers: {_names(hass, everyone)}. "
        "Ask the user which one."
    )


def _source_player(
    hass: HomeAssistant,
    config: RunnableConfig,
    from_player: str | None,
    target: str,
) -> str | ToolFailure:
    """Return the speaker to move the music from; ``target`` if already there."""
    if from_player:
        return _pick_player(hass, config, from_player, None)
    playing = _playing(hass, [e for e in _players(hass) if e != target])
    if len(playing) == 1:
        return playing[0]
    if playing:
        return ToolFailure(
            f"Several speakers are playing: {_names(hass, playing)}. "
            "Ask the user which one to move."
        )
    if _playing(hass, [target]):
        return target
    return ToolFailure("No other speaker is playing.")


# The tools


def _hass(config: RunnableConfig) -> HomeAssistant:
    return config.get("configurable", {})["hass"]


async def _call(
    config: RunnableConfig,
    action: str,
    data: dict[str, Any],
    *,
    response: bool = False,
) -> Any:
    """Run a Music Assistant action as the user who asked."""
    return await _hass(config).services.async_call(
        _MA,
        action,
        data,
        blocking=True,
        context=getattr(_llm_context(config), "context", None),
        return_response=response,
    )


@tool(parse_docstring=True)
async def play_music(  # noqa: D417, PLR0913
    query: str,
    media_type: Literal[
        "track", "album", "artist", "playlist", "radio", "podcast", "audiobook"
    ]
    | None = None,
    artist: str | None = None,
    player: str | None = None,
    area: str | None = None,
    when: Literal["now", "next", "last"] = "now",
    shuffle: bool = False,  # noqa: FBT001, FBT002
    similar: bool = False,  # noqa: FBT001, FBT002
    *,
    # Hide these arguments from the model.
    config: Annotated[RunnableConfig, InjectedToolArg()],
) -> str:
    """
    Play or queue music, radio, podcasts or audiobooks on a speaker.

    Use this, not HassMediaSearchAndPlay. Write names in their original
    spelling (Queen, not квин).

    Args:
        query: What to play: a song, album, artist, playlist, station or genre.
        media_type: The kind of thing query names, when the user said.
        artist: The artist of the song or album named in query.
        player: Speaker name, only when the user named one.
        area: Room name, only when the user named one.
        when: "now" replaces what plays, "next" queues it next, "last" at the end.
        shuffle: Play in random order.
        similar: Keep going with similar music.

    """
    hass = _hass(config)
    # Queueing joins the music that is on, wherever it is.
    target = _pick_player(hass, config, player, area, follow_music=when != "now")
    if isinstance(target, ToolFailure):
        return target
    optional = {"media_type": media_type, "artist": artist, "shuffle": shuffle}
    data = {
        "entity_id": target,
        "media_id": query,
        "enqueue": _ENQUEUE[when],
        "radio_mode": similar,
        **{key: value for key, value in optional.items() if value},
    }
    try:
        await _call(config, "play_media", data)
    except HomeAssistantError as err:
        LOGGER.warning("Music Assistant could not play %r: %s", query, err)
        return ToolFailure(f"Not played: {sanitize_tool_text(str(err))}")
    done = "Playing" if when == "now" else "Queued"
    return f"{done} '{query}' on {_name(hass, target)}."


def _item_label(item: dict[str, Any] | None) -> str | None:
    """Return "title by artists" for a queue item."""
    if not item:
        return None
    media = item.get("media_item") or {}
    title = item.get("stream_title") or media.get("name") or item.get("name")
    by = ", ".join(a["name"] for a in media.get("artists") or [] if a.get("name"))
    return sanitize_tool_text(f"{title} by {by}" if by else str(title))


@tool(parse_docstring=True)
async def get_music_queue(  # noqa: D417
    player: str | None = None,
    area: str | None = None,
    *,
    config: Annotated[RunnableConfig, InjectedToolArg()],
) -> str:
    """
    Say what is playing on a speaker and what comes next.

    Args:
        player: Speaker name, only when the user named one.
        area: Room name, only when the user named one.

    """
    hass = _hass(config)
    target = _pick_player(hass, config, player, area, follow_music=True)
    if isinstance(target, ToolFailure):
        if not (player or area) and not _playing(hass, _players(hass)):
            return "Nothing is playing."
        return target
    nothing = f"Nothing from Music Assistant is playing on {_name(hass, target)}."
    try:
        response = await _call(
            config, "get_queue", {"entity_id": target}, response=True
        )
    except HomeAssistantError as err:
        if err.translation_key == "no_active_queue":
            return nothing
        LOGGER.warning("Could not read the queue of %s: %s", target, err)
        return ToolFailure(f"Could not read the queue: {sanitize_tool_text(str(err))}")
    queue = (response or {}).get(target) or {}
    if not (current := _item_label(queue.get("current_item"))):
        return nothing
    state = _state(hass, target)
    answer: dict[str, Any] = {"speaker": _name(hass, target), "state": state}
    if state == STATE_PLAYING:
        answer["now_playing"] = current
        answer["next"] = _item_label(queue.get("next_item"))
    else:
        # A stopped queue keeps its last track: it is not what plays now.
        answer["now_playing"] = None
        answer["last_played"] = current
    return json.dumps(answer, ensure_ascii=False)


@tool(parse_docstring=True)
async def transfer_music(  # noqa: D417
    to_player: str | None = None,
    to_area: str | None = None,
    from_player: str | None = None,
    *,
    config: Annotated[RunnableConfig, InjectedToolArg()],
) -> str:
    """
    Move the music that is playing to another speaker or room.

    Args:
        to_player: Speaker to move to, when the user named one.
        to_area: Room to move to, when the user named one. Neither means here.
        from_player: Speaker to move from, only when the user named one.

    """
    hass = _hass(config)
    target = _pick_player(hass, config, to_player, to_area)
    if isinstance(target, ToolFailure):
        return target
    source = _source_player(hass, config, from_player, target)
    if isinstance(source, ToolFailure):
        return source
    if source == target:
        return ToolFailure(f"The music is already on {_name(hass, target)}.")
    try:
        await _call(
            config,
            "transfer_queue",
            {"entity_id": target, "source_player": source, "auto_play": True},
        )
    except HomeAssistantError as err:
        LOGGER.warning("Music Assistant could not move the queue: %s", err)
        return ToolFailure(f"Not moved: {sanitize_tool_text(str(err))}")
    return f"Moved from {_name(hass, source)} to {_name(hass, target)}."


MUSIC_TOOLS: dict[str, BaseTool] = {
    "play_music": play_music,
    "get_music_queue": get_music_queue,
    "transfer_music": transfer_music,
}
