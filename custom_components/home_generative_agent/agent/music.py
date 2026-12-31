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
import re
from typing import TYPE_CHECKING, Annotated, Any, Literal

from homeassistant.components.homeassistant.exposed_entities import (
    async_should_expose,
)
from homeassistant.components.media_player import MediaPlayerDeviceClass
from homeassistant.const import STATE_PAUSED, STATE_PLAYING, STATE_UNAVAILABLE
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
# Words the model may leave in front of a name when it also asks for similar music.
_LIKE_PREFIX = re.compile(
    r"^\s*(?:(?:something|music|songs)\s+(?:like|similar\s+to)|similar\s+to|"
    r"(?:(?:что-нибудь|что-то|музык[ау])\s+)?похож(?:ее|ую|ие)\s+на)\s+",  # noqa: RUF001
    re.IGNORECASE,
)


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


# The queues. Speakers playing as a group share one.


def _queue(hass: HomeAssistant, entity_id: str) -> str | None:
    """Return the id of the Music Assistant queue the speaker is on."""
    state = hass.states.get(entity_id)
    return state.attributes.get("active_queue") if state else None


def _paused(hass: HomeAssistant, entity_ids: list[str]) -> list[str]:
    """Return the speakers with paused music: a pause with no queue is not ours."""
    return [
        e for e in entity_ids if _state(hass, e) == STATE_PAUSED and _queue(hass, e)
    ]


def _queue_owner(hass: HomeAssistant, entity_id: str) -> str | None:
    """Return the player whose queue the speaker is on: itself, or its group."""
    if not (queue := _queue(hass, entity_id)):
        return None
    return er.async_get(hass).async_get_entity_id(_PLAYER_DOMAIN, _MA, queue)


def _one_per_queue(hass: HomeAssistant, entity_ids: list[str]) -> list[str]:
    """Keep one speaker for each queue, its owner when it is among them."""
    kept: dict[str, str] = {}
    for entity_id in entity_ids:
        queue = _queue(hass, entity_id) or entity_id
        if queue not in kept or _queue_owner(hass, entity_id) == entity_id:
            kept[queue] = entity_id
    return list(kept.values())


def _audible(hass: HomeAssistant, entity_id: str) -> list[str]:
    """
    Return the speakers whose music a question about this one means.

    A group's own queue is empty while its speakers play on their own, so then
    it is them. Paused counts: music is often paused while someone speaks.
    """
    state = hass.states.get(entity_id)
    grouped = (state.attributes.get("group_members") if state else None) or []
    ours = set(_players(hass))
    members = [e for e in grouped if e in ours and e != entity_id]
    for having_music in (_playing, _paused):
        for speakers in ([entity_id], members):
            if found := having_music(hass, speakers):
                return _one_per_queue(hass, found)
    return [entity_id]


# Which speaker a request means


def _match(
    hass: HomeAssistant,
    *,
    name: str | None = None,
    area: str | None = None,
    floor: str | None = None,
) -> list[str]:
    """Return the speakers Home Assistant matches by name, alias, area or floor."""
    result = intent.async_match_targets(
        hass,
        intent.MatchTargetsConstraints(
            name=name,
            area_name=area,
            floor_name=floor,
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


def _match_start(hass: HomeAssistant, name: str) -> list[str]:
    """
    Match a name cut short, such as "Downstairs" for "Downstairs speakers".

    Whole words only, and only when one speaker has a name beginning so.
    """
    if not (words := name.casefold().split()):
        return []
    registry = er.async_get(hass)
    found = []
    for entity_id in _players(hass):
        state = hass.states.get(entity_id)
        entry = registry.async_get(entity_id)
        names = [state.name if state else None, *(entry.aliases if entry else ())]
        if any(
            isinstance(full, str) and full.casefold().split()[: len(words)] == words
            for full in names
        ):
            found.append(entity_id)
    return found if len(found) == 1 else []


def _named_players(
    hass: HomeAssistant, player: str | None, area: str | None
) -> list[str]:
    """Return the speakers the user named, by speaker, room or floor."""
    if not player:
        if not area:
            return []
        # A speaker or a group is often given as a room ("downstairs"). Its name
        # comes before a floor's: a group for a floor may be called after it.
        return (
            _match(hass, area=area)
            or _match_name(hass, area, None)
            or _match(hass, floor=area)
            or _match_start(hass, area)
        )
    return (
        (_match_name(hass, player, area) if area else [])
        or _match_name(hass, player, None)
        # A room or floor is often given as the speaker ("on the kitchen").
        or _match(hass, area=player)
        or _match(hass, floor=player)
        or _match_start(hass, player)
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
    return _match(hass, area=device.area_id)


def _one_of(hass: HomeAssistant, found: list[str]) -> str | ToolFailure:
    """Narrow several fitting speakers to one: reachable, then the one playing."""
    reachable = [e for e in found if _state(hass, e) != STATE_UNAVAILABLE]
    if not reachable:
        return ToolFailure(f"Not reachable now: {_names(hass, found)}.")
    if len(reachable) == 1:
        return reachable[0]
    if len(on := _one_per_queue(hass, _playing(hass, reachable))) == 1:
        return on[0]
    return ToolFailure(
        f"Several speakers fit: {_names(hass, reachable)}. Ask the user which one."
    )


def _pick_named(
    hass: HomeAssistant, player: str | None, area: str | None
) -> str | ToolFailure:
    """Return the speaker the user named, or why there is none."""
    if found := _named_players(hass, player, area):
        return _one_of(hass, found)
    return ToolFailure(
        f"No speaker matches '{sanitize_tool_text(player or area or '')}'. "
        f"Speakers: {_names(hass, _players(hass))}."
    )


def _queue_to_join(
    hass: HomeAssistant, here: list[str], everyone: list[str]
) -> str | ToolFailure | None:
    """
    Return the speaker whose queue a song added without a name belongs in.

    This room's paused music is still the room's, so it comes before what plays
    elsewhere. None when neither tells.
    """
    if not _playing(hass, here) and (held := _paused(hass, here)):
        return _one_of(hass, held)
    on = _one_per_queue(hass, _playing(hass, everyone))
    return on[0] if len(on) == 1 else None


def _pick_player(  # noqa: PLR0913
    hass: HomeAssistant,
    config: RunnableConfig,
    player: str | None,
    area: str | None,
    *,
    follow_music: bool = False,
    adds: bool = False,
) -> str | ToolFailure:
    """
    Return the speaker a request means, or why it cannot be told.

    A named speaker or room wins. Without one it is the asking device's room,
    or the only speaker there is. Requests that replace nothing go where the
    music is: ``adds`` (queueing) by ``_queue_to_join``, ``follow_music``
    (asking about it) to the one queue that plays, or to the one paused when
    the room has no speaker. A room with no speaker is otherwise asked about,
    because taking one that plays would replace another room's music.
    """
    everyone = _players(hass)
    if not everyone:
        return ToolFailure("No Music Assistant speaker is exposed to Assist.")
    if player or area:
        return _pick_named(hass, player, area)
    here = _players_in_the_room(hass, config)
    if adds and (joined := _queue_to_join(hass, here, everyone)) is not None:
        return joined
    if follow_music and len(on := _one_per_queue(hass, _playing(hass, everyone))) == 1:
        return on[0]
    only = everyone if len(everyone) == 1 else []
    held = _one_per_queue(hass, _paused(hass, everyone)) if follow_music else []
    if found := here or only or (held if len(held) == 1 else []):
        return _one_of(hass, found)
    return ToolFailure(
        f"No speaker in this room. Speakers: {_names(hass, everyone)}. "
        "Ask the user which one."
    )


def _named_source(
    hass: HomeAssistant, config: RunnableConfig, from_player: str
) -> str | ToolFailure:
    """Return the speaker with the music of the one the user named."""
    named = _pick_player(hass, config, from_player, None)
    if isinstance(named, ToolFailure):
        return named
    found = _audible(hass, named)
    if len(found) == 1:
        return found[0]
    return ToolFailure(
        f"Several speakers have music: {_names(hass, found)}. "
        "Ask the user which one to move."
    )


def _source_player(
    hass: HomeAssistant,
    config: RunnableConfig,
    from_player: str | None,
    target: str,
) -> str | ToolFailure:
    """Return the speaker to move the music from; ``target`` if already there."""
    if from_player:
        return _named_source(hass, config, from_player)
    everyone = _players(hass)
    on = _playing(hass, everyone) or _paused(hass, everyone)
    # The target last, so that a group it is in is offered by another speaker.
    sources = _one_per_queue(hass, sorted(on, key=lambda e: e == target))
    others = [e for e in sources if e != target]
    if len(others) == 1:
        return others[0]
    if others:
        return ToolFailure(
            f"Several speakers have music: {_names(hass, others)}. "
            "Ask the user which one to move."
        )
    if sources:
        return target
    return ToolFailure("No other speaker is playing or paused.")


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
    floor: str | None = None,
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
        query: What to play: a song, album, artist, playlist, station, genre or
            mood. Only the name, without words such as "something like".
        media_type: The kind of thing query is. Always give it for a genre or a
            mood ("playlist") and for a band or singer on their own ("artist"):
            without it, one song with a matching title may play.
        artist: The artist of the song or album named in query.
        player: Speaker or speaker group name, only when the user named one.
        area: Room name, only when the user named one.
        floor: Floor name, only when the user named a floor.
        when: "now" replaces what plays, "next" queues it next, "last" at the end.
        shuffle: Play in random order.
        similar: True for music like query, or to keep going with similar music.

    """
    hass = _hass(config)
    area = area or floor
    target = _pick_player(hass, config, player, area, adds=when != "now")
    if isinstance(target, ToolFailure):
        return target
    if similar:
        query = _LIKE_PREFIX.sub("", query) or query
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


async def _read_queue(config: RunnableConfig, speaker: str) -> dict[str, Any] | None:
    """Return what the speaker's queue holds, or None when there is nothing."""
    hass = _hass(config)
    try:
        response = await _call(
            config, "get_queue", {"entity_id": speaker}, response=True
        )
    except HomeAssistantError as err:
        if err.translation_key == "no_active_queue":
            return None
        raise
    queue = (response or {}).get(speaker) or {}
    if not (current := _item_label(queue.get("current_item"))):
        return None
    state = _state(hass, speaker)
    answer: dict[str, Any] = {"speaker": _name(hass, speaker), "state": state}
    if state in (STATE_PLAYING, STATE_PAUSED):
        answer["current"] = current
        answer["next"] = _item_label(queue.get("next_item"))
    else:
        # A stopped queue keeps its last track: it is not what plays now.
        answer["current"] = None
        answer["last_played"] = current
    return answer


@tool(parse_docstring=True)
async def get_music_queue(  # noqa: D417
    player: str | None = None,
    area: str | None = None,
    floor: str | None = None,
    *,
    config: Annotated[RunnableConfig, InjectedToolArg()],
) -> str:
    """
    Say what is playing on a speaker and what comes next.

    Args:
        player: Speaker or speaker group name, only when the user named one.
        area: Room name, only when the user named one.
        floor: Floor name, only when the user named a floor.

    """
    hass = _hass(config)
    area = area or floor
    target = _pick_player(hass, config, player, area, follow_music=True)
    if isinstance(target, ToolFailure):
        if not (player or area) and not _playing(hass, _players(hass)):
            return "Nothing is playing."
        return target
    try:
        answers = [
            answer
            for speaker in _audible(hass, target)
            if (answer := await _read_queue(config, speaker))
        ]
    except HomeAssistantError as err:
        LOGGER.warning("Could not read the queue of %s: %s", target, err)
        return ToolFailure(f"Could not read the queue: {sanitize_tool_text(str(err))}")
    if not answers:
        return f"Nothing from Music Assistant is playing on {_name(hass, target)}."
    result = answers[0] if len(answers) == 1 else {"speakers": answers}
    return json.dumps(result, ensure_ascii=False)


@tool(parse_docstring=True)
async def transfer_music(  # noqa: D417
    to_player: str | None = None,
    to_area: str | None = None,
    from_player: str | None = None,
    to_floor: str | None = None,
    *,
    config: Annotated[RunnableConfig, InjectedToolArg()],
) -> str:
    """
    Move the music that is playing or paused to another speaker or room.

    Args:
        to_player: Speaker or group to move to, when the user named one.
        to_area: Room to move to, when the user named one.
        from_player: Speaker to move from, only when the user named one.
        to_floor: Floor to move to, when the user named a floor. With no speaker,
            room or floor to move to, it moves here.

    """
    hass = _hass(config)
    target = _pick_player(hass, config, to_player, to_area or to_floor)
    if isinstance(target, ToolFailure):
        return target
    source = _source_player(hass, config, from_player, target)
    if isinstance(source, ToolFailure):
        return source
    # Music Assistant moves the queue of the player it is given, and a grouped
    # speaker's own is empty: give it the group.
    owner = _queue_owner(hass, source) or source
    if target in (source, owner):
        return ToolFailure(f"The music is already on {_name(hass, target)}.")
    try:
        await _call(
            config,
            "transfer_queue",
            {"entity_id": target, "source_player": owner, "auto_play": True},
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
