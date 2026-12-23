"""Buttons the agent writes into a rich message (Bot API 10.3) as ``<tg-button>`` tags in its Markdown.

Telegram parses the tags itself, so sending only needs the rich path. A tap on a ``callback_data`` button is
the tapper saying that text: it starts an ordinary turn in the card's chat and topic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from gateway.platforms.event import MessageType
from plugins.platforms.telegram.callback_answer import answer_callback
from plugins.platforms.telegram.rich_code_regions import map_outside_code, strip_code

# Marks agent-written callback data, so it can never equal the data of our own control prompts.
_TAP_PREFIX = "say:"
_BUTTON_RE = re.compile(r"<tg-button\b([^>]*)>(.*?)</tg-button>", re.IGNORECASE | re.DOTALL)
_ROW_TAG_RE = re.compile(r"</?tg-button-row\b[^>]*>", re.IGNORECASE)
_URL_RE = re.compile(r'\burl="([^"]+)"', re.IGNORECASE)
_DATA_RE = re.compile(r"""(<tg-button\b(?:"[^"]*"|'[^']*'|[^<>"'])*?(?<=[\s"'])data\s*=\s*["']?)""", re.IGNORECASE)


def has_buttons(content: str) -> bool:
    return "</tg-button>" in content and "</tg-button>" in strip_code(content)


def mark_taps(content: str) -> str:
    if "<tg-button" not in content:
        return content
    return map_outside_code(content, lambda prose: _DATA_RE.sub(rf"\1{_TAP_PREFIX}", prose), html=False)


def buttons_to_labels(content: str) -> str:
    """*content* for a path that cannot show buttons: ``[Label]``, or a Markdown link for a URL button."""
    def label(m: re.Match[str]) -> str:
        url = _URL_RE.search(m[1])
        return f"[{m[2]}]({url[1]})" if url else f"[{m[2]}]"

    if "<tg-button" not in content:
        return content
    return map_outside_code(content, lambda prose: _BUTTON_RE.sub(label, _ROW_TAG_RE.sub("", prose)))


def is_agent_tap(query: Any) -> bool:
    """True when the agent wrote the tapped button. A rich card counts even without the mark: our own prompts
    are plain messages, so odd markup that slipped past ``mark_taps`` still cannot reach their handlers."""
    extra = getattr(query.message, "api_kwargs", None)  # PTB 22.8 has no rich_message field; a mappingproxy
    return (query.data or "").startswith(_TAP_PREFIX) or isinstance(extra, Mapping) and "rich_message" in extra


async def handle_agent_tap(adapter: Any, update: Any, query: Any) -> None:
    """Run an authorized tap as the tapper's message. The text is the agent's own, so it stays literal: a
    button cannot smuggle in a slash command or answer a control prompt."""
    from telegram import Message  # ty: ignore[missing-module-member]  # PTB 22.8 exports it at runtime.

    card, text = query.message, (query.data or "").removeprefix(_TAP_PREFIX)
    if not getattr(card, "is_accessible", False):  # deleted or too old: Telegram no longer says which topic it was in
        await answer_callback(query, f"This message is no longer available. Send it as text: {text}", show_alert=True)
        return
    tap = Message(
        card.message_id, datetime.now(UTC), card.chat, from_user=query.from_user, text=text,
        message_thread_id=card.message_thread_id, is_topic_message=card.is_topic_message, reply_to_message=card)
    event = adapter._build_message_event(tap, MessageType.TEXT, update_id=update.update_id)
    event.allow_gateway_control = False
    event.edit_revision = f"u{update.update_id}"  # every tap on a card is new input under the card's message id
    await adapter.handle_message(adapter._apply_telegram_group_observe_attribution(event))
    await answer_callback(query, text)
