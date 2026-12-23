"""Buttons the agent writes into a rich message: what is sent, and what a tap does."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("telegram")
from telegram import CallbackQuery, Chat, Message, Update, User
from telegram.error import TimedOut

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import _build_adapter

OWNER = User(42, "Alice", False)
TOPIC = 777
BUTTONS = (
    "Deploy finished.\n\n<tg-button-row>\n"
    '<tg-button type="callback_data" data="Show logs">Logs</tg-button>\n'
    '<tg-button type="url" url="https://example.com/run">Open</tg-button>\n</tg-button-row>')


def _adapter(monkeypatch, *, rich_messages):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", str(OWNER.id))
    adapter = _build_adapter(PlatformConfig(enabled=True, token="123:ABC", extra={"rich_messages": rich_messages}))
    adapter._bot = AsyncMock(username="hermes_bot")
    adapter._bot.do_api_request.return_value = {"message_id": 5}
    adapter._bot.send_message.return_value = AsyncMock(message_id=5)
    adapter.handle_message = AsyncMock()
    return adapter


@pytest.fixture
def adapter(monkeypatch):
    return _adapter(monkeypatch, rich_messages=True)


async def _tap(adapter, data, *, user=OWNER, rich=True, card=None, update_id=9):
    card = card or Message(
        5, datetime(2026, 12, 23, tzinfo=UTC), Chat(OWNER.id, "private"), from_user=User(1, "Hermes", True),
        message_thread_id=TOPIC, is_topic_message=True,
        api_kwargs={"rich_message": {"blocks": [{"type": "paragraph", "text": "Deploy finished."}]}} if rich else None)
    query = CallbackQuery("q", user, "chat", message=card, data=data)
    query.set_bot(adapter._bot)
    await adapter._handle_callback_query(Update(update_id, callback_query=query), None)


@pytest.mark.asyncio
async def test_a_reply_with_buttons_reaches_telegram_with_its_tags(adapter):
    await adapter.send(str(OWNER.id), BUTTONS)
    (call,) = adapter._bot.do_api_request.await_args_list
    assert call.args[0] == "sendRichMessage"
    assert '<tg-button type="callback_data" data="say:Show logs">Logs</tg-button>' in call.kwargs["api_kwargs"]["rich_message"]["markdown"]


@pytest.mark.asyncio
async def test_without_rich_messages_buttons_become_readable_labels(monkeypatch):
    adapter = _adapter(monkeypatch, rich_messages=False)
    await adapter.send(str(OWNER.id), BUTTONS)
    text = adapter._bot.send_message.await_args.kwargs["text"]
    assert "Logs" in text and "(https://example.com/run)" in text
    assert "tg-button" not in text


def test_a_button_shown_as_code_stays_verbatim(adapter):
    example = '```\n<tg-button type="disabled">Example</tg-button>\n```'
    assert not adapter._needs_rich_rendering(example)
    assert "<tg-button" in adapter.format_message(example)


@pytest.mark.asyncio
async def test_a_tap_becomes_the_users_message_in_the_same_topic(adapter):
    await _tap(adapter, "say:Show logs")
    event = adapter.handle_message.await_args.args[0]
    assert (event.text, event.source.user_id, event.source.thread_id) == ("Show logs", "42", str(TOPIC))
    assert event.reply_to_text == "Deploy finished."


@pytest.mark.asyncio
async def test_a_tap_never_runs_a_slash_command(adapter):
    await _tap(adapter, "say:/yolo")
    assert not adapter.handle_message.await_args.args[0].is_command()


@pytest.mark.asyncio
async def test_an_agent_button_cannot_answer_an_approval_card(adapter):
    adapter._approval_state[7] = "session"
    await _tap(adapter, "ea:always:7")
    assert adapter._approval_state == {7: "session"}


@pytest.mark.parametrize("tag", [
    '<tg-button type="callback_data" data="ea:always:7">',
    "<tg-button type=callback_data data=ea:always:7>",
    """<tg-button text="a > b" DATA = 'ea:always:7'>""",
    '<code><tg-button x-data="1" data="ea:always:7">',
])
def test_agent_data_is_always_marked_when_sent(adapter, tag):
    markdown = adapter._rich_message_payload(tag + "OK</tg-button>")["markdown"]
    assert "say:ea:always:7" in markdown


def test_other_button_attributes_are_sent_unchanged(adapter):
    link = '<tg-button type="url" url="https://example.com/?data=1">Open</tg-button>'
    assert link in adapter._rich_message_payload(link)["markdown"]


@pytest.mark.asyncio
async def test_repeated_taps_on_one_card_are_separate_messages(adapter):
    for update_id in (9, 10):
        await _tap(adapter, "say:Show logs", update_id=update_id)
    first, second = (call.args[0] for call in adapter.handle_message.await_args_list)
    assert first.edit_revision != second.edit_revision


@pytest.mark.asyncio
async def test_a_tap_on_an_unavailable_card_asks_for_text(adapter):
    unavailable = Message(5, datetime.fromtimestamp(0, UTC), Chat(OWNER.id, "private"))  # what PTB parses it into
    await _tap(adapter, "say:Show logs", card=unavailable)
    adapter.handle_message.assert_not_awaited()
    assert "Show logs" in adapter._bot.answer_callback_query.await_args.kwargs["text"]


@pytest.mark.asyncio
async def test_a_lost_toast_does_not_lose_the_tap(adapter):
    adapter._bot.answer_callback_query.side_effect = TimedOut()
    with pytest.raises(TimedOut):
        await _tap(adapter, "say:Show logs")
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_stranger_cannot_tap(adapter):
    await _tap(adapter, "say:Show logs", user=User(99, "Mallory", False))
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_tap_on_our_own_prompt_is_not_taken_for_a_message(adapter):
    await _tap(adapter, "Show logs", rich=False)
    adapter.handle_message.assert_not_awaited()
