"""
Music Assistant tools: play, ask what is playing, move the music.

Pause, skip and volume stay with Home Assistant's own media intents. These
tools add what the intents cannot do: queue a song, play similar music,
shuffle, say what is on and move it to another speaker.

The model may only use Music Assistant players exposed to Assist, and the
tools are offered only when there is at least one.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Annotated, Any, Literal

from homeassistant.components.homeassistant.exposed_entities import (
    async_should_expose,
)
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
    from homeassistant.core import Context, HomeAssistant

LOGGER = logging.getLogger(__name__)

_MA = "music_assistant"
_PLAYER_DOMAIN = "media_player"
_ASSISTANT = "conversation"
_ENQUEUE = {"now": "replace", "next": "next", "last": "add"}


def _players(hass: HomeAssistant) -> list[str]:
    """Return the Music Assistant players exposed to Assist."""
    return sorted(
        entry.entity_id
        for entry in er.async_get(hass).entities.values()
        if entry.platform == _MA
        and entry.domain == _PLAYER_DOMAIN
        and not entry.disabled_by
        and async_should_expose(hass, _ASSISTANT, entry.entity_id)
    )


def music_available(hass: HomeAssistant) -> bool:
    """Return True when the music tools have a player to act on."""
    return hass.services.has_service(_MA, "play_media") and bool(_players(hass))


def _name(hass: HomeAssistant, entity_id: str) -> str:
    state = hass.states.get(entity_id)
    return sanitize_tool_text(state.name if state else entity_id)


def _names(hass: HomeAssistant, entity_ids: list[str]) -> str:
    return ", ".join(_name(hass, entity_id) for entity_id in entity_ids)


def _in_state(hass: HomeAssistant, entity_ids: list[str], wanted: str) -> list[str]:
    return [
        entity_id
        for entity_id in entity_ids
        if (state := hass.states.get(entity_id)) and state.state == wanted
    ]


def _hass(config: RunnableConfig) -> HomeAssistant:
    return config.get("configurable", {})["hass"]


def _llm_context(config: RunnableConfig) -> Any:
    """Return the request's LLM context: who asked, and from which device."""
    api = config.get("configurable", {}).get("ha_llm_api")
    apis = getattr(api, "apis", None) or {}
    for candidate in [*apis.values(), api]:
        if (context := getattr(candidate, "llm_context", None)) is not None:
            return context
    return None


def _room_of(hass: HomeAssistant, device_id: str | None) -> str | None:
    device = dr.async_get(hass).async_get(device_id) if device_id else None
    return device.area_id if device else None


def _matching(
    hass: HomeAssistant, *, name: str | None = None, area: str | None = None
) -> list[str]:
    """Return the players Home Assistant matches by name, alias or area."""
    found = _match(hass, name=name, area=area)
    # Home Assistant lists a speaker's names with commas, and the model may send
    # the whole list: then every name in it must mean the same speaker.
    if not found and name and "," in name:
        names = [part.strip() for part in name.split(",") if part.strip()]
        matches = [set(_match(hass, name=part, area=area)) for part in names]
        found = sorted(set.intersection(*matches)) if matches else []
    return found


def _match(hass: HomeAssistant, *, name: str | None, area: str | None) -> list[str]:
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


def _pick_player(  # noqa: PLR0911, PLR0913
    hass: HomeAssistant,
    config: RunnableConfig,
    player: str | None,
    area: str | None,
    *,
    follow_music: bool = False,
    adds: bool = False,
) -> str | ToolFailure:
    """
    Return the player a request means, or why it cannot be told.

    A named speaker or room wins. Without one it is the asking satellite's
    room, or the only speaker there is. With no speaker in the room it is
    asked about: taking the one that plays would replace another room's music.
    Only a request that ``adds`` to what plays goes there. With
    ``follow_music`` the speaker that is playing comes before the room.
    """
    everyone = _players(hass)
    if not everyone:
        return ToolFailure("No Music Assistant speaker is exposed to Assist.")
    if player:
        # A room is often given as the speaker ("on the kitchen").
        found = (
            (_matching(hass, name=player, area=area) if area else [])
            or _matching(hass, name=player)
            or _matching(hass, area=player)
        )
    elif area:
        found = _matching(hass, area=area)
    else:
        playing = _in_state(hass, everyone, STATE_PLAYING)
        if follow_music and len(playing) == 1:
            return playing[0]
        context = _llm_context(config)
        room = _room_of(hass, getattr(context, "device_id", None))
        found = _matching(hass, area=room) if room else []
        if not found:
            if len(everyone) > 1:
                if adds and len(playing) == 1:
                    return playing[0]
                return ToolFailure(
                    f"No speaker in this room. Speakers: {_names(hass, everyone)}. "
                    "Ask the user which one."
                )
            found = everyone
    if not found:
        return ToolFailure(
            f"No speaker matches '{sanitize_tool_text(player or area or '')}'. "
            f"Speakers: {_names(hass, everyone)}."
        )
    reachable = [
        entity_id
        for entity_id in found
        if (state := hass.states.get(entity_id)) and state.state != STATE_UNAVAILABLE
    ]
    if not reachable:
        return ToolFailure(f"Not reachable now: {_names(hass, found)}.")
    if len(reachable) == 1:
        return reachable[0]
    playing = _in_state(hass, reachable, STATE_PLAYING)
    if len(playing) == 1:
        return playing[0]
    return ToolFailure(
        f"Several speakers fit: {_names(hass, reachable)}. Ask the user which one."
    )


async def _call(
    hass: HomeAssistant,
    config: RunnableConfig,
    action: str,
    data: dict[str, Any],
    *,
    response: bool = False,
) -> Any:
    """Run a Music Assistant action as the user who asked."""
    context: Context | None = getattr(_llm_context(config), "context", None)
    return await hass.services.async_call(
        _MA,
        action,
        data,
        blocking=True,
        context=context,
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
    target = _pick_player(hass, config, player, area, adds=when != "now")
    if isinstance(target, ToolFailure):
        return target
    data: dict[str, Any] = {
        "entity_id": target,
        "media_id": query,
        "enqueue": _ENQUEUE[when],
        "radio_mode": similar,
    }
    if media_type:
        data["media_type"] = media_type
    if artist:
        data["artist"] = artist
    if shuffle:
        data["shuffle"] = True
    try:
        await _call(hass, config, "play_media", data)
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
        if not (player or area) and not _in_state(hass, _players(hass), STATE_PLAYING):
            return "Nothing is playing."
        return target
    state = hass.states.get(target)
    nothing = f"Nothing from Music Assistant is playing on {_name(hass, target)}."
    try:
        response = await _call(
            hass, config, "get_queue", {"entity_id": target}, response=True
        )
    except HomeAssistantError as err:
        if err.translation_key == "no_active_queue":
            return nothing
        LOGGER.warning("Could not read the queue of %s: %s", target, err)
        return ToolFailure(f"Could not read the queue: {sanitize_tool_text(str(err))}")
    queue = (response or {}).get(target) or {}
    if not (current := _item_label(queue.get("current_item"))):
        return nothing
    return json.dumps(
        {
            "speaker": _name(hass, target),
            "state": state.state if state else None,
            "current": current,
            "next": _item_label(queue.get("next_item")),
        },
        ensure_ascii=False,
    )


@tool(parse_docstring=True)
async def transfer_music(  # noqa: D417, PLR0911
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
    if from_player:
        source = _pick_player(hass, config, from_player, None)
        if isinstance(source, ToolFailure):
            return source
    else:
        others = [e for e in _players(hass) if e != target]
        playing = _in_state(hass, others, STATE_PLAYING)
        if not playing and _in_state(hass, [target], STATE_PLAYING):
            return ToolFailure(f"The music is already on {_name(hass, target)}.")
        if len(playing) != 1:
            return ToolFailure(
                f"Several speakers are playing: {_names(hass, playing)}. "
                "Ask the user which one to move."
                if playing
                else "No other speaker is playing."
            )
        source = playing[0]
    if source == target:
        return ToolFailure(f"The music is already on {_name(hass, target)}.")
    try:
        await _call(
            hass,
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
