import json

import httpx

from fake_server import FakeLLM
from salve.pipeline import Pipeline
from salve.telegram import Bot, split
from test_salve import settings


class FakeTelegram:
    """The Bot API as an httpx transport: records calls, hands out message ids, serves queued updates once."""

    def __init__(self, updates=()):
        self.calls: list[tuple[str, dict]] = []
        self.updates = list(updates)
        self.next_id = 100
        self.messages: dict[int, str] = {}  # what the chat shows now

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[1]
        params = json.loads(request.content)
        self.calls.append((method, params))
        if method == "getUpdates":
            result, self.updates = [u for u in self.updates if u["update_id"] >= params["offset"]], []
        elif method == "sendMessage":
            self.next_id += 1
            self.messages[self.next_id] = params["text"]
            result = {"message_id": self.next_id}
        elif method == "editMessageText":
            self.messages[params["message_id"]] = params["text"]
            result = True
        else:
            result = True
        return httpx.Response(200, json={"ok": True, "result": result})

    def texts(self) -> list[str]:
        return [p["text"] for m, p in self.calls if m in ("sendMessage", "editMessageText")]


def message(text, user=7, chat=-100, topic=None):
    msg = {"message_id": 1, "chat": {"id": chat}, "from": {"id": user}, "text": text}
    if topic:
        msg |= {"message_thread_id": topic, "is_topic_message": True}
    return msg


def bot(llm, tg, users=frozenset({7})):
    return Bot("T", Pipeline(settings(llm.url)), set(users), client=httpx.Client(transport=httpx.MockTransport(tg)),
               api="http://tg", edit_sec=0)


def test_answer_streams_into_the_topic_and_clear_forgets():
    def reply(messages, body):
        return f"seen {[m['content'] for m in messages if m['role'] == 'user']}"

    tg = FakeTelegram()
    with FakeLLM(reply) as m:
        b = bot(m, tg)
        b.handle(message("cough", topic=5))
        b.handle(message("fever", topic=5))
        b.handle(message("other topic", topic=6))
        b.handle(message("/clear", topic=5))
        b.handle(message("rash", topic=5))
    edits = [p for meth, p in tg.calls if meth == "editMessageText"]
    assert [e["text"] for e in edits][-1] == "seen ['rash']"
    assert "seen ['cough', 'fever']" in tg.texts() and "seen ['other topic']" in tg.texts()
    assert "Context cleared. Ask a new question." in tg.texts()
    sends = [p for meth, p in tg.calls if meth == "sendMessage"]
    assert all(p["chat_id"] == -100 for p in sends) and {p["message_thread_id"] for p in sends} == {5, 6}
    assert edits[-1]["message_id"] == tg.next_id and tg.messages[tg.next_id] == "seen ['rash']"
    assert set(b.pipe.conversations) == {"tg/-100/5", "tg/-100/6"}


def test_refuses_users_not_allowed():
    tg = FakeTelegram()
    with FakeLLM(lambda ms, b: "never") as m:
        bot(m, tg).handle(message("hello", user=8))
    assert m.requests == []
    assert tg.texts() == ["Not allowed. Your Telegram user id is 8; the owner can add it to SALVE_TG_USERS."]


def test_long_answer_continues_in_new_messages_and_poll_advances_offset():
    long = "\n".join(f"line {i} " + "x" * 90 for i in range(90))
    tg = FakeTelegram([{"update_id": 41, "message": message("q")}, {"update_id": 42, "edited_message": {}}])
    with FakeLLM(lambda ms, b: long) as m:
        b = bot(m, tg)
        b.poll_once()
        b.poll_once()
    assert b.offset == 43
    assert [p["offset"] for meth, p in tg.calls if meth == "getUpdates"] == [0, 43]
    pieces = split(long)
    assert len(pieces) == 3 and all(len(p) <= 4000 for p in pieces) and "\n".join(pieces) == long
    assert list(tg.messages.values()) == pieces


def test_model_error_is_shown():
    tg = FakeTelegram()
    with FakeLLM(lambda ms, b: "x") as m:
        b = bot(m, tg)
        b.pipe.s.model_url = "http://127.0.0.1:9/v1"
        b.handle(message("q"))
    assert tg.texts()[-1].startswith("Error: ")
