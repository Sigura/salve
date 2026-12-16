import json
import re
import time

import httpx
from fastapi.testclient import TestClient

from fake_server import FakeLLM
from salve.library import Library
from salve.pipeline import POLISH_PROMPT, Pipeline
from salve.server import create_app
from salve.telegram import RICH_CHARS, Bot, rich_text, separating_question, split
from test_salve import settings


class FakeTelegram:
    """The Bot API as an httpx transport: records calls, hands out message ids, serves queued updates once."""

    def __init__(self, updates=()):
        self.calls: list[tuple[str, dict]] = []
        self.updates = list(updates)
        self.next_id = 100
        self.messages: dict[int, str] = {}  # what the chat shows now (a rich message's Markdown)
        self.files: dict[str, bytes] = {}  # file_id -> content, served by getFile and the file URL

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/file/botT/"):
            return httpx.Response(200, content=self.files[request.url.path.rsplit("/", 1)[1]])
        method = request.url.path.rsplit("/", 1)[1]
        params = json.loads(request.content)
        self.calls.append((method, params))
        if method == "getUpdates":
            result, self.updates = [u for u in self.updates if u["update_id"] >= params["offset"]], []
        elif method in ("sendMessage", "sendRichMessage"):
            self.next_id += 1
            self.messages[self.next_id] = shown(params)
            result = {"message_id": self.next_id}
        elif method == "createForumTopic":
            self.next_id += 1
            result = {"message_thread_id": self.next_id, "name": params["name"]}
        elif method == "getFile":
            result = {"file_id": params["file_id"], "file_path": f"documents/{params['file_id']}"}
        elif method == "getMe":
            result = {"id": 1, "is_bot": True, "username": "salve_bot"}
        elif method == "getChat":
            result = {"id": params["chat_id"], "first_name": "Ann", "username": "ann"}
        elif method == "editMessageText":
            self.messages[params["message_id"]] = shown(params)
            result = True
        else:
            result = True
        return httpx.Response(200, json={"ok": True, "result": result})

    def texts(self) -> list[str]:
        return [shown(p) for m, p in self.calls if m in ("sendMessage", "sendRichMessage", "editMessageText")]


def shown(params):
    return params["rich_message"]["markdown"] if "rich_message" in params else params["text"]


def message(text, user=7, chat=-100, topic=None, name=None):
    """A message as Telegram sends it; in a topic it replies to the topic's creation unless `name` is False."""
    msg = {"message_id": 1, "chat": {"id": chat}, "from": {"id": user}, "text": text}
    if topic:
        msg |= {"message_thread_id": topic, "is_topic_message": True}
        if name is not False:
            msg["reply_to_message"] = {"forum_topic_created": {"name": name or f"Topic {topic}"}}
    return msg


def bot(llm, tg, root, users=frozenset({7}), admin=None, default_role="standard"):
    return Bot("T", Pipeline(settings(llm.url)), set(users), Library(root), admin,
               client=httpx.Client(transport=httpx.MockTransport(tg)), api="http://tg", edit_sec=0,
               default_role=default_role)


def seen(messages, body):
    if "Name this conversation" in messages[-1]["content"]:
        return "A title"
    return f"seen {[m['content'] for m in messages if m['role'] == 'user']}"


def test_answer_streams_into_the_topic_and_clear_starts_a_new_chat(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("cough", topic=5))
        b.handle(message("fever", topic=5))
        b.handle(message("other topic", topic=6))
        b.handle(message("/clear", topic=5))
        b.handle(message("rash", topic=5))
    edits = [p for meth, p in tg.calls if meth == "editMessageText"]
    assert [shown(e) for e in edits][-1] == "seen ['rash']"
    assert "seen ['cough', 'fever']" in tg.texts() and "seen ['other topic']" in tg.texts()
    assert any(t.startswith("New chat in project Topic 5. Ask a new question.\n\n") for t in tg.texts())
    sends = [p for meth, p in tg.calls if meth in ("sendMessage", "sendRichMessage")]
    assert all(p["chat_id"] == -100 for p in sends) and {p["message_thread_id"] for p in sends} == {5, 6}
    assert edits[-1]["message_id"] == tg.next_id and tg.messages[tg.next_id] == "seen ['rash']"
    chats = b.lib.chats("topic-5")
    assert len(chats) == 2 and [c["turns"] for c in chats] == [1, 2] and chats[0]["title"] == "A title"
    assert len(b.lib.chats("topic-6")) == 1


def test_refuses_users_not_allowed_in_the_log_only(tmp_path, caplog):
    tg = FakeTelegram()
    with FakeLLM(lambda ms, b: "never") as m:
        bot(m, tg, tmp_path).handle(message("hello", user=8))
    assert m.requests == []
    assert tg.calls == []
    assert "refused user 8" in caplog.text


def test_long_answer_continues_in_new_messages_and_poll_advances_offset(tmp_path):
    long = "\n".join(f"line {i} " + "x" * 90 for i in range(200))
    tg = FakeTelegram([{"update_id": 41, "message": message("q")}, {"update_id": 42, "edited_message": {}}])
    with FakeLLM(lambda ms, b: long) as m:
        b = bot(m, tg, tmp_path)
        b.poll_once()
        b.poll_once()
    assert b.offset == 43
    assert [p["offset"] for meth, p in tg.calls if meth == "getUpdates"] == [0, 43]
    pieces = split(long, RICH_CHARS)
    assert len(pieces) == 2 and all(len(p) <= RICH_CHARS for p in pieces) and "\n".join(pieces) == long
    assert list(tg.messages.values()) == pieces


def test_model_error_is_shown(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(lambda ms, b: "x") as m:
        b = bot(m, tg, tmp_path)
        b.pipe.s.model_url = "http://127.0.0.1:9/v1"
        b.handle(message("q"))
    assert tg.texts()[-1].startswith("Error: ")


def test_topics_are_projects_saved_across_restarts(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.lib.add_doc(b.lib.create_project("Mom")["slug"], "meds.md", "Takes warfarin 5 mg.")
        b.handle({"message_id": 1, "chat": {"id": -100}, "from": {"id": 7}, "message_thread_id": 9,
                  "is_topic_message": True, "forum_topic_created": {"name": "mom"}})
        b.handle(message("can she take ibuprofen?", topic=9, name=False))
        b.handle(message("general question"))
        assert "Takes warfarin 5 mg." in m.requests[0]["messages"][0]["content"]
        b2 = bot(m, tg, tmp_path)
        b2.handle(message("and paracetamol?", topic=9, name=False))
        b2.handle(message("/resume", topic=9, name=False))
    assert tg.texts()[0] == "This topic is project Mom. Ask a question; /help for more."
    assert "seen ['can she take ibuprofen?', 'and paracetamol?']" in tg.texts()
    assert [c["turns"] for c in b2.lib.chats("mom")] == [2] and [c["turns"] for c in b2.lib.chats("general")] == [1]
    assert tg.texts()[-1].startswith("Recent chats:\n1. A title (")


def test_context_shows_what_the_next_question_is_sent_with(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.lib.add_doc(b.lib.create_project("Mom")["slug"], "meds.md", "Takes warfarin 5 mg.")
        b.handle({"message_id": 1, "chat": {"id": -100}, "from": {"id": 7}, "message_thread_id": 9,
                  "is_topic_message": True, "forum_topic_created": {"name": "mom"}})
        b.handle(message("/context", topic=9, name=False))
        b.handle(message("can she take ibuprofen?", topic=9, name=False))
        b.handle(message("and paracetamol?", topic=9, name=False))
        b.handle(message("/context", topic=9, name=False))
        shown_id = tg.next_id
        b.handle(message("one more", topic=9, name=False))
        b.on_button({"id": "q", "from": {"id": 7}, "data": "ctx",
                     "message": {"message_id": shown_id, "chat": {"id": -100}, "message_thread_id": 9, "is_topic_message": True}})
    first, last = [p["rich_message"]["markdown"] for meth, p in tg.calls
                   if meth == "sendRichMessage" and p["rich_message"]["markdown"].startswith("## Context: ")]
    assert first.startswith("## Context: ≈ 598 of 13,884 tokens (4%)\n\nPlenty of room: the whole chat and the documents go in.\n")
    assert "Project **Mom**, chat **(none)**, stance **standard**. Model window 16,384 tokens, up to 2,500" in first
    assert "| chat history: no chat yet | 0 | 0 |" in first
    assert "| documents: 1, whole | 20 | 6 |\n" in last
    assert "| chat history: 4 of 4 messages | " in last and "chat **A title**, stance **standard**" in last
    refresh = [p for meth, p in tg.calls if meth == "editMessageText" and p["message_id"] == shown_id]
    assert "| chat history: 6 of 6 messages | " in refresh[-1]["rich_message"]["markdown"]
    assert [k["text"] for k in refresh[-1]["reply_markup"]["inline_keyboard"][0]] == ["🔄 Refresh", "🗑 Remove"]
    replies = [p.get("reply_parameters") for meth, p in tg.calls if meth in ("sendMessage", "sendRichMessage")][-5:]
    assert replies == [{"message_id": 1, "allow_sending_without_reply": True}] * 5


def test_project_opens_a_topic_and_resume_picks_a_chat(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("/project Dad"))
        thread = tg.next_id - 2  # the topic, then its first message and the stance picker
        assert ("createForumTopic", {"chat_id": -100, "name": "Dad"}) in tg.calls
        b.handle(message("first", topic=thread, name=False))
        b.handle(message("/new", topic=thread, name=False))
        b.handle(message("second", topic=thread, name=False))
        b.handle(message("/resume 2", topic=thread, name=False))
        b.handle(message("again", topic=thread, name=False))
        b.handle(message("hello", topic=77, name=False))
    assert "seen ['first', 'again']" in tg.texts()
    assert tg.texts()[-1] == "This topic is not on a project yet: send /project NAME here."
    assert [p["slug"] for p in b.lib.projects()] == ["dad", "general"]


def test_start_is_reported_to_the_admin_users_topic(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(lambda ms, b: "never") as m:
        b = bot(m, tg, tmp_path, admin=7)
        stranger = message("/start", user=8, chat=8) | {"from": {"id": 8, "first_name": "Ann", "username": "ann"}}
        b.handle(stranger)
        b.handle(message("/start"))
        b2 = bot(m, tg, tmp_path, admin=7)
        b2.handle(stranger)
    assert [p["name"] for meth, p in tg.calls if meth == "createForumTopic"] == ["Users"]
    reports = [p for meth, p in tg.calls if meth == "sendMessage" and p["chat_id"] == 7 and "/start from" in p["text"]]
    assert [p["message_thread_id"] for p in reports] == [101, 101]  # Ann's second /start waits for the first
    assert reports[0]["text"] == "/start from Ann (@ann), user id 8: not allowed."
    assert reports[0]["reply_markup"]["inline_keyboard"][0][0]["callback_data"] == "ua-8"
    assert reports[1]["text"] == "/start from someone, user id 7: allowed."
    assert reports[1]["reply_markup"] == {"inline_keyboard": [[{"text": "🗑 Remove", "callback_data": "del"}]]}
    assert not any("Not allowed" in t for t in tg.texts())
    to_ann = [p["text"] for meth, p in tg.calls if meth == "sendMessage" and p["chat_id"] == 8]
    assert to_ann == ["Your request went to the owner of this bot. You will get a message here when you are let in.",
                      "Your request is still waiting for the owner."]


def test_admin_allows_or_denies_a_start_with_the_buttons_and_allowed_stays_after_restart(tmp_path):
    tg = FakeTelegram()

    def press(b, data, user, chat=7):
        report = {"message_id": 5, "chat": {"id": chat}, "text": "/start from Ann, user id 8: not allowed."}
        b.on_button({"id": "q", "from": {"id": user}, "data": data, "message": report})

    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path, users={7, 9}, admin=7)
        press(b, "ua-8", user=8, chat=8)  # the stranger cannot let themselves in
        press(b, "ua-8", user=9, chat=9)  # nor another user outside the admin's chat
        b.handle(message("hi", user=8, chat=8))
        assert tg.texts() == []
        press(b, "ud-6", user=7)
        press(b, "ua-8", user=7)
        edits = [p for meth, p in tg.calls if meth == "editMessageText"]
        assert [e["text"].splitlines()[-1] for e in edits] == ["❌ Denied.", "✅ Allowed."]
        assert [p["chat_id"] for meth, p in tg.calls if meth == "sendMessage"] == [8]
        b2 = bot(m, tg, tmp_path, users={7}, admin=7)
        b2.handle(message("hi", user=8, chat=8))
        b2.handle(message("hi", user=6, chat=6))
    assert tg.texts()[-1] == "seen ['hi']"
    assert not any(p.get("chat_id") == 6 for meth, p in tg.calls if meth != "getUpdates")


def test_users_lists_the_approved_and_remove_takes_them_out_across_restarts(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path, users={7}, admin=7)
        b.on_button({"id": "q", "from": {"id": 7}, "data": "ua-8",
                     "message": {"message_id": 5, "chat": {"id": 7}, "text": "/start from Ann"}})
        b.handle(message("/users", user=8, chat=8))
        assert tg.texts()[-1] == "/users works only in the admin's chat."
        b.handle(message("/users", chat=7))
        listed = [p for meth, p in tg.calls if meth == "sendMessage"][-1]
        assert listed["text"] == f"Ann (@ann), user id 8, added {time.strftime('%Y-%m-%d')}"
        assert listed["reply_markup"]["inline_keyboard"][0][0]["callback_data"] == "ur-8"
        row = {"message_id": 6, "chat": {"id": 7}, "text": listed["text"]}
        b.on_button({"id": "q", "from": {"id": 8}, "data": "ur-8", "message": row | {"chat": {"id": 8}}})
        assert 8 in b.users
        b.on_button({"id": "q", "from": {"id": 7}, "data": "ur-8", "message": row})
        assert tg.texts()[-1] == f"{listed['text']}\n🚫 Removed."
        n = len(tg.calls)
        b.handle(message("hi", user=8, chat=8))
        assert len(tg.calls) == n
        b2 = bot(m, tg, tmp_path, users={7}, admin=7)
        b2.handle(message("hi", user=8, chat=8))
        assert len(tg.calls) == n
        b2.handle(message("/users", chat=7))
    assert tg.texts()[-1] == "No users let in with ✅ Allow. Users in SALVE_TG_USERS: 7"


def test_users_let_in_by_button_see_only_their_projects_in_a_private_chat(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path, users={7}, admin=7)
        b.lib.add_doc(b.lib.create_project("Mom")["slug"], "meds.md", "Takes warfarin 5 mg.")
        b.handle(message("owner's question"))
        b.on_button({"id": "q", "from": {"id": 7}, "data": "ua-8",
                     "message": {"message_id": 5, "chat": {"id": 7}, "text": "/start from Ann"}})
        b.handle(message("hi from the group", user=8, chat=-100))
        assert tg.texts()[-1] == "Use salve in a private chat with the bot."
        b.handle(message("/project Mom", user=8, chat=8, topic=3))
        b.handle(message("her meds?", user=8, chat=8, topic=3, name=False))
        b.handle(message("/resume", user=8, chat=8))
        assert not tg.texts()[-1].startswith("Recent chats")  # the owner's general chat stays hidden
        b.handle(message("/help", user=8, chat=8))
        assert "/users" not in tg.texts()[-1]
        b.handle(message("/help", chat=7))
        assert "/users lists" in tg.texts()[-1]
    assert all("warfarin" not in r["messages"][0]["content"] for r in m.requests)
    assert [p["name"] for p in b.lib.projects()] == ["General", "General 8", "Mom", "Mom"]
    assert [c["turns"] for c in b.lib.chats("mom")] == [] and [c["turns"] for c in b.lib.chats("mom-2")] == [1]


def test_russian_is_translated_with_copy_run_close(tmp_path):
    def reply(messages, body):
        if messages[-1]["content"].startswith("Translate this message into English"):
            return "Headache, taking ibuprofen 400 mg"
        return seen(messages, body)

    tg = FakeTelegram()
    with FakeLLM(reply) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("Болит голова, принимаю ибупрофен 400 мг"))
        preview = [p for meth, p in tg.calls if meth == "sendMessage"][-1]
        mid = tg.next_id
        b.on_button({"id": "c1", "from": {"id": 8}, "data": "tr-run", "message": {"chat": {"id": -100}, "message_id": mid}})
        b.on_button({"id": "c2", "from": {"id": 7}, "data": "tr-run", "message": {"chat": {"id": -100}, "message_id": mid}})
        b.on_button({"id": "c3", "from": {"id": 7}, "data": "tr-run", "message": {"chat": {"id": -100}, "message_id": mid}})
        b.handle(message("Ещё вопрос"))
        b.on_button({"id": "c4", "from": {"id": 7}, "data": "tr-close",
                     "message": {"chat": {"id": -100}, "message_id": tg.next_id}})
        b.handle(message("plain English"))
    assert preview["text"] == "English:\n<code>Headache, taking ibuprofen 400 mg</code>"
    assert [btn["text"] for btn in preview["reply_markup"]["inline_keyboard"][0]] == ["📋 Copy", "▶️ Run", "✖️ Close"]
    assert preview["reply_markup"]["inline_keyboard"][0][0]["copy_text"] == {"text": "Headache, taking ibuprofen 400 mg"}
    toasts = [p.get("text") for meth, p in tg.calls if meth == "answerCallbackQuery"]
    assert toasts == [None, "", "This preview has expired (salve restarted).", ""]
    assert "seen ['Headache, taking ibuprofen 400 mg']" in tg.texts()
    assert sum(meth == "deleteMessage" for meth, _ in tg.calls) == 1
    assert "seen ['Headache, taking ibuprofen 400 mg', 'plain English']" in tg.texts()


def test_model_loading_is_shown_then_the_answer_comes_in_a_new_message(tmp_path, monkeypatch):
    monkeypatch.setattr("salve.pipeline.LOAD_POLL_SEC", 0)
    tg = FakeTelegram()
    with FakeLLM(lambda ms, b: "the answer", wake=2) as m:
        bot(m, tg, tmp_path).handle(message("q"))
    first = min(tg.messages)
    assert tg.messages[first].startswith("Model loaded in ")
    assert any(t.startswith("Loading the model… ") for t in tg.texts())
    assert tg.messages[tg.next_id] == "the answer" and tg.next_id != first


def test_answer_is_sent_as_a_rich_message_with_its_markdown_tables_included(tmp_path):
    md = "Take **500 mg**.\n\n| Test | When |\n| :--- | :--- |\n| Hct | 3 months |"
    tg = FakeTelegram()
    with FakeLLM(lambda ms, b: md) as m:
        bot(m, tg, tmp_path).handle(message("dose?"))
    sent = [p for meth, p in tg.calls if meth == "sendRichMessage"]
    last = [p for meth, p in tg.calls if meth == "editMessageText"][-1]
    assert len(sent) == 1 and last["rich_message"] == {"markdown": md} and "text" not in last
    assert not [meth for meth, _ in tg.calls if meth == "sendMessage"]


def test_rich_message_blocks_read_back_as_text():
    rich = {"blocks": [{"type": "heading", "text": "Probe heading", "size": 2},
                       {"type": "paragraph", "text": ["Some ", {"type": "bold", "text": "bold"}, " and ",
                                                      {"type": "code", "text": "code"}, "."]},
                       {"type": "table", "cells": [[{"text": "Parameter", "is_header": True}, {"text": "Why", "is_header": True}],
                                                   [{"text": "Hct"}, {"text": "a<b & c"}]]},
                       {"type": "list", "items": [{"label": "•", "blocks": [{"type": "paragraph", "text": "one"}]},
                                                  {"label": "•", "blocks": [{"type": "paragraph", "text": "two"}]}]},
                       {"type": "details", "summary": "Sources", "blocks": [{"type": "paragraph", "text": [
                           "[1] A trial. ", {"type": "url", "text": "https://e.org/1", "url": "https://e.org/1"}]}]}]}
    assert rich_text(rich) == ("## Probe heading\n\nSome bold and code.\n\n| Parameter | Why |\n|---|---|\n| Hct | a<b & c |"
                               "\n\n- one\n- two\n\nSources:\n\n[1] A trial. https://e.org/1")


def test_start_and_clear_show_the_usage_examples(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("/start", topic=5))
        b.handle(message("/clear", topic=5))
    start, clear = [p["text"] for meth, p in tg.calls if meth == "sendMessage" and "Examples:" in p["text"]]
    assert "/consilium 72-year-old with atrial fibrillation" in start and "/project Mom - cardiology" in start
    assert clear.startswith("New chat in project Topic 5. Ask a new question.\n\nExamples:\n\n1. A case")
    assert "then: Potassium came back 5.6 mmol/L." in clear and len(start) < 4096
    assert "5. The same facts under another stance\n/role evidence, then:\n46-year-old woman" in start
    assert "then 🔀 Other view → practice" in clear


class FakeResearch:
    def __init__(self, asked, writer):
        self.asked, self.writer = asked, writer

    def run(self, question):
        self.asked.append(question)
        yield {"loading": {"seconds": 5, "expected": 30}}
        yield {"plan": [{"query": "metformin ckd"}, {"query": "metformin egfr"}]}
        yield {"hits": [{"id": "a"}, {"id": "b"}]}
        yield {"note": {"source": "a"}}
        yield {"skipped": {"source": "b"}}
        yield {"gate": {"turn": 0, "failures": [], "unchecked": []}}
        yield {"answer": {"text": "Reduce the dose [1].\n\nSources:\n[1] A trial", "seconds": 42.0,
                          "writer": self.writer}}


def test_research_runs_are_logged_as_counts_only_and_failures_shows_them_to_the_admin(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path, users={7}, admin=7)
        b.research = lambda: FakeResearch([], None)
        b.handle(message("/research Is metformin safe in CKD 3?", topic=5))
        b.handle(message("/failures", user=7, chat=8))
        assert tg.texts()[-1] == "/failures works only in the admin's chat."
        b.handle(message("/failures", chat=7))
    log = (b.lib.root / "failures").glob("*.jsonl")
    lines = [line for f in log for line in f.read_text().splitlines()]
    assert len(lines) == 1 and "metformin" not in lines[0] and "Reduce" not in lines[0]
    rec = json.loads(lines[0])
    assert (rec["via"], rec["queries"], rec["hits"], rec["read"], rec["skipped"], rec["outcome"]) == (
        "telegram", 2, 2, 1, 1, "nothing relevant")
    table = tg.texts()[-1]
    assert "| nothing relevant | 1 (100%) | 1 (100%) |" in table and "| **runs** | 1 | 1 |" in table


def test_research_shows_progress_then_the_answer_with_its_writer(tmp_path):
    tg = FakeTelegram()
    asked: list[str] = []
    writers = iter(["deepseek", None])
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("/research Is metformin safe in CKD 3?", topic=5))
        b.research = lambda: FakeResearch(asked, next(writers))
        b.handle(message("/research Is metformin safe in CKD 3?", topic=5))
        b.handle(message("/research", topic=5))
        b.handle(message("/research again", topic=5))
    texts = tg.texts()
    assert "Research is off in this salve." in texts
    assert asked == ["Is metformin safe in CKD 3?", "again"]
    assert "Loading the model… 5 s of about 30 s\n▓▓░░░░░░░░" in texts and "Writing the answer…" in texts
    assert "Checking the answer against the sources (round 1 of at most 3)…" in texts
    assert "Searching with 2 queries and following citations…" in texts and "Done in 42 s." in texts
    assert "Read 1 of 2 sources…\n▓▓▓▓▓░░░░░" in texts
    lead = "**From the literature.**\n\nReduce the dose"
    answers = [t for t in texts if t.startswith(lead)]
    sent = [p for meth, p in tg.calls if meth == "sendRichMessage" and shown(p).startswith(lead)]
    assert all(p["reply_markup"]["inline_keyboard"][0][0]["callback_data"] == "tl-ru" for p in sent)
    assert len(answers) == 2 and answers[0].endswith("(Written by deepseek.)")
    assert answers[1].endswith("(Written by the doctor.)")
    assert "Usage: /research <question>" in texts
    assert b.lib.chats("topic-5") == []


def test_answers_carry_a_translate_button_that_replies_with_the_translation(tmp_path):
    def reply(messages, body):
        if messages[-1]["content"].startswith("Translate this message into Russian"):
            return "**Головная боль**\n\n| Причина | Что делать |\n|---|---|\n| Мигрень | Покой |"
        return seen(messages, body)

    tg = FakeTelegram()
    with FakeLLM(reply) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("headache", topic=5))
        marks = [p for meth, p in tg.calls if meth == "editMessageReplyMarkup"]
        mid = marks[-1]["message_id"]
        b.on_button({"id": "c1", "from": {"id": 7}, "data": "tl-ru",
                     "message": {"chat": {"id": -100}, "message_id": mid, "message_thread_id": 5,
                                 "is_topic_message": True, "rich_message": {"blocks": [{"type": "paragraph", "text": tg.messages[mid]}]}}})
    assert [btn["text"] for btn in marks[-1]["reply_markup"]["inline_keyboard"][0]] == ["🇷🇺 Русский", "🔀 Other view", "🗑 Remove"]
    assert "Translate this message into Russian" in m.requests[-1]["messages"][-1]["content"]
    assert "seen ['headache']" in m.requests[-1]["messages"][-1]["content"]
    out = [(meth, p) for meth, p in tg.calls if meth in ("sendMessage", "sendRichMessage")][-1]
    assert out[0] == "sendRichMessage"
    assert out[1]["rich_message"] == {"markdown": "**Головная боль**\n\n| Причина | Что делать |\n|---|---|\n| Мигрень | Покой |"}
    assert out[1]["message_thread_id"] == 5 and out[1]["reply_parameters"] == {"message_id": mid}
    toasts = [p.get("text") for meth, p in tg.calls if meth == "answerCallbackQuery"]
    assert toasts == ["Translating into Russian…"]


def test_every_bot_message_can_be_removed_and_remove_on_a_reply_deletes_it(tmp_path):
    def reply(messages, body):
        if messages[-1]["content"].startswith("Translate this message into Russian"):
            return "Головная боль"
        return seen(messages, body)

    tg = FakeTelegram()
    with FakeLLM(reply) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("/help", topic=5))
        b.handle(message("headache", topic=5))
        mid = [p for meth, p in tg.calls if meth == "editMessageReplyMarkup"][-1]["message_id"]
        b.on_button({"id": "c1", "from": {"id": 7}, "data": "tl-ru",
                     "message": {"chat": {"id": -100}, "message_id": mid, "message_thread_id": 5,
                                 "is_topic_message": True, "text": tg.messages[mid]}})
        out = [p for meth, p in tg.calls if meth == "sendRichMessage"][-1]
        assert out["rich_message"] == {"markdown": "Головная боль"}
        assert out["reply_markup"] == {"inline_keyboard": [[{"text": "🗑 Remove", "callback_data": "del"}]]}
        b.on_button({"id": "c2", "from": {"id": 7}, "data": "del",
                     "message": {"chat": {"id": -100}, "message_id": tg.next_id, "message_thread_id": 5,
                                 "is_topic_message": True, "rich_message": out["rich_message"]}})
    help_msg = [p for meth, p in tg.calls if meth == "sendMessage"][0]
    assert help_msg["text"].startswith("salve: a local medical assistant")
    assert help_msg["reply_markup"] == {"inline_keyboard": [[{"text": "🗑 Remove", "callback_data": "del"}]]}
    assert ("deleteMessage", {"chat_id": -100, "message_id": tg.next_id}) in tg.calls
    assert len(b.lib.chat("topic-5", b.lib.chats("topic-5")[0]["id"])["messages"]) == 2


def test_cut_answer_gets_a_continue_button_that_asks_with_its_end(tmp_path):
    def reply(messages, body):
        if "Name this conversation" in messages[-1]["content"]:
            return "A title"
        if messages[-1]["content"].startswith("Your previous answer was cut"):
            return "the rest."
        return "Take ibuprofen and", "length"

    tg = FakeTelegram()
    with FakeLLM(reply) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("headache", topic=5))
        marks = [p for meth, p in tg.calls if meth == "editMessageReplyMarkup"]
        mid = marks[-1]["message_id"]
        assert tg.messages[mid] == "Take ibuprofen and\n\n[cut at the answer length limit]"
        keys = marks[-1]["reply_markup"]
        assert [btn["text"] for btn in keys["inline_keyboard"][0]] == ["🇷🇺 Русский", "▶️ Continue", "🔀 Other view", "🗑 Remove"]
        b.on_button({"id": "c1", "from": {"id": 7}, "data": "go-on",
                     "message": {"chat": {"id": -100}, "message_id": mid, "message_thread_id": 5,
                                 "is_topic_message": True, "rich_message": {"blocks": [{"type": "paragraph", "text": tg.messages[mid]}]}, "reply_markup": keys}})
    asked = [r for r in m.requests if r["messages"][-1]["content"].startswith("Your previous answer was cut")]
    assert len(asked) == 1 and "ended with:\n\nTake ibuprofen and\n\nContinue" in asked[0]["messages"][-1]["content"]
    marks = [p for meth, p in tg.calls if meth == "editMessageReplyMarkup"]
    assert any(p["message_id"] == mid and [btn["text"] for btn in p["reply_markup"]["inline_keyboard"][0]]
               == ["🇷🇺 Русский", "🔀 Other view", "🗑 Remove"] for p in marks)
    assert [btn["text"] for btn in marks[-1]["reply_markup"]["inline_keyboard"][0]] == ["🇷🇺 Русский", "🔀 Other view", "🗑 Remove"]
    assert tg.messages[marks[-1]["message_id"]] == "the rest."
    assert [p.get("text") for meth, p in tg.calls if meth == "answerCallbackQuery"] == ["Continuing…"]


def test_remove_deletes_the_answer_and_takes_its_exchange_out_of_the_saved_chat_and_the_context(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("cough", topic=5))
        mid = [p for meth, p in tg.calls if meth == "editMessageReplyMarkup"][-1]["message_id"]
        b.handle(message("fever", topic=5))
        keys = [p for meth, p in tg.calls if meth == "editMessageReplyMarkup"][-2]["reply_markup"]
        rm = keys["inline_keyboard"][0][-1]
        b.on_button({"id": "c1", "from": {"id": 7}, "data": rm["callback_data"],
                     "message": {"chat": {"id": -100}, "message_id": mid, "message_thread_id": 5,
                                 "is_topic_message": True, "text": tg.messages[mid], "reply_markup": keys}})
        b.handle(message("rash", topic=5))
    assert ("deleteMessage", {"chat_id": -100, "message_id": mid}) in tg.calls
    assert tg.messages[tg.next_id] == "seen ['fever', 'rash']"
    chat = b.lib.chat("topic-5", b.lib.chats("topic-5")[0]["id"])
    assert [x["content"] for x in chat["messages"] if x["role"] == "user"] == ["fever", "rash"]
    assert [p.get("text") for meth, p in tg.calls if meth == "answerCallbackQuery"] == [
        "Removed from the chat and its context."]


def test_polish_rewrites_the_question_then_research_or_ask_runs_the_rewrite(tmp_path):
    polished = "Which factors lower mood, and which raise it? Rank them by the strength of the evidence."

    def reply(messages, body):
        if messages[-1]["content"].startswith(POLISH_PROMPT):
            return polished
        return seen(messages, body)

    tg = FakeTelegram()
    asked: list[str] = []
    with FakeLLM(reply) as m:
        b = bot(m, tg, tmp_path)
        b.research = lambda: FakeResearch(asked, None)
        b.handle(message("/polish the most effective way to decrease mood", topic=5))
        first = [p for meth, p in tg.calls if meth == "sendMessage"][-1]
        b.on_button({"id": "c1", "from": {"id": 7}, "data": "pl-research",
                     "message": {"chat": {"id": -100}, "message_id": tg.next_id}})
        b.handle(message("/po the most effective way to decrease mood", topic=5))
        b.on_button({"id": "c2", "from": {"id": 7}, "data": "tr-run",
                     "message": {"chat": {"id": -100}, "message_id": tg.next_id}})
        b.handle(message("/polish", topic=5))
    assert m.requests[0]["messages"][-1]["content"].endswith("\n\nthe most effective way to decrease mood")
    assert sum(r["messages"][-1]["content"].startswith(POLISH_PROMPT) for r in m.requests) == 2
    assert first["text"] == f"Polished:\n<code>{polished}</code>"
    assert [btn["text"] for btn in first["reply_markup"]["inline_keyboard"][0]] == [
        "📋 Copy", "🔬 Research", "▶️ Ask", "✖️ Close"]
    assert asked == [polished]
    assert f"seen [{polished!r}]" in tg.texts()
    assert "Usage: /polish <question>" in tg.texts()


def test_setup_sets_the_command_menu_in_english_russian_and_with_users_for_the_admin(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path, admin=-100)
        b.setup()
    sets = [p for meth, p in tg.calls if meth == "setMyCommands"]
    assert b.username == "salve_bot"
    assert [(p.get("language_code"), "scope" in p) for p in sets] == [(None, False), (None, True), ("ru", False), ("ru", True)]
    assert [c["command"] for c in sets[0]["commands"]] == ["project", "new", "resume", "consilium", "research", "polish", "role", "context", "help"]
    assert sets[1]["scope"] == {"type": "chat", "chat_id": -100} and [c["command"] for c in sets[1]["commands"][-2:]] == ["users", "failures"]
    assert sets[2]["commands"][-1]["description"] == "Как пользоваться salve"


def test_private_chat_streams_a_draft_then_sends_the_answer_with_seen_and_done_reactions(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(lambda ms, b: "A long enough answer to stream in pieces.") as m:
        bot(m, tg, tmp_path).handle(message("cough", chat=7) | {"message_id": 55})
    methods = [meth for meth, _ in tg.calls]
    drafts = [p for meth, p in tg.calls if meth == "sendRichMessageDraft"]
    reactions = [(p["message_id"], p["reaction"][0]["emoji"]) for meth, p in tg.calls if meth == "setMessageReaction"]
    assert drafts and all(p["chat_id"] == 7 and p["draft_id"] == drafts[0]["draft_id"] for p in drafts)
    assert "Thinking…" not in tg.texts() and "editMessageText" not in methods
    assert list(tg.messages.values()) == ["A long enough answer to stream in pieces."]
    assert reactions == [(55, "👀"), (55, "👌")]
    assert "sendChatAction" in methods


def test_a_reply_or_a_quote_goes_in_front_of_the_question(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("/new", topic=5))
        b.handle(message("why?", topic=5) | {"reply_to_message": {"text": "Take 500 mg twice a day."}})
        b.handle(message("and this?", topic=5) | {"reply_to_message": {"text": "Take 500 mg twice a day."},
                                                   "quote": {"text": "twice a day", "position": 12}})
    asked = [shown(p) for meth, p in tg.calls if meth == "editMessageText" or meth == "sendMessage"][-1]
    assert asked == ("seen ['About this earlier text:\\n\"\"\"\\nTake 500 mg twice a day.\\n\"\"\"\\n\\nwhy?', "
                     "'About this earlier text:\\n\"\"\"\\ntwice a day\\n\"\"\"\\n\\nand this?']")


def test_research_answer_is_a_rich_message_with_its_sources_collapsed(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.research = lambda: FakeResearch([], "deepseek")
        b.handle(message("/research Is metformin safe in CKD 3?", topic=5))
    sent = [p for meth, p in tg.calls if meth == "sendRichMessage"]
    assert [shown(p) for p in sent] == [
        "**From memory, not yet checked against the literature.**\n\nseen ['Is metformin safe in CKD 3?']",
        "**From the literature.**\n\nReduce the dose [1].\n\n<details>\n<summary>Sources</summary>\n\n[1] A trial"
        "\n\n</details>\n\n(Written by deepseek.)"]
    assert [b["text"] for b in sent[1]["reply_markup"]["inline_keyboard"][0]] == ["🇷🇺 Русский", "🗑 Remove"]
    assert b.lib.chats("topic-5") == [] and not b.pipe.conversations


def test_research_without_the_first_answer_and_a_dose_that_differs_leads_the_research_message(tmp_path):
    class DoseResearch(FakeResearch):
        def run(self, question):
            yield {"answer": {"text": "Ibuprofen 800 mg every 8 hours [1].\n\nSources:\n[1] A trial", "seconds": 1.0,
                              "writer": None}}
    tg = FakeTelegram()
    with FakeLLM(lambda messages, body: "Take ibuprofen 400 mg every 8 hours.") as m:
        b = bot(m, tg, tmp_path)
        b.research = lambda: DoseResearch([], None)
        b.handle(message("/research ibuprofen for back pain?", topic=5))
        b.pipe.s.research_first = False
        b.handle(message("/research ibuprofen for back pain?", topic=5))
    sent = [shown(p) for meth, p in tg.calls if meth == "sendRichMessage"]
    assert len(sent) == 3 and sent[0].endswith("Take ibuprofen 400 mg every 8 hours.")
    assert sent[1].startswith("**From the literature.** Differs from the first answer on: ibuprofen per dose: 400 mg "
                              "there, 800 mg here.\n\nIbuprofen 800 mg")
    assert sent[2].startswith("**From the literature.**\n\nIbuprofen 800 mg")


def test_thumbs_on_an_answer_is_saved_as_its_rating_and_taking_it_back_removes_it(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("cough", topic=5))
        mid = tg.next_id
        rate = {"chat": {"id": -100}, "message_id": mid, "user": {"id": 7}, "date": 0, "old_reaction": []}
        b.on_reaction(rate | {"user": {"id": 8}, "new_reaction": [{"type": "emoji", "emoji": "👎"}]})
        b.on_reaction(rate | {"new_reaction": [{"type": "emoji", "emoji": "👍"}]})
        c = b.lib.chat("topic-5", b.lib.chats("topic-5")[0]["id"])
        assert c["messages"][1]["rating"] == "👍"
        b.on_reaction(rate | {"new_reaction": []})
        c = b.lib.chat("topic-5", c["id"])
    assert "rating" not in c["messages"][1]


def test_a_text_file_sent_in_a_topic_is_added_to_the_project_documents(tmp_path):
    tg = FakeTelegram()
    tg.files = {"f1": "Creatinine 1.4 mg/dL".encode(), "f2": b"%PDF"}
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.handle(message("", topic=5) | {"document": {"file_id": "f1", "file_name": "labs.md"}})
        b.handle(message("", topic=5) | {"document": {"file_id": "f2", "file_name": "scan.pdf"}})
    assert [d["name"] for d in b.lib.docs("topic-5")] == ["labs.md"]
    assert b.lib.doc_path("topic-5", "labs.md").read_text() == "Creatinine 1.4 mg/dL"
    assert tg.texts() == ["Added labs.md (0.0 KB) to the documents of project Topic 5: it goes into the context of its chats.",
                          "Only .md and .txt files are read, as on the page."]


def test_start_with_a_project_opens_its_topic_once_then_posts_in_it(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.lib.create_project("Mom - cardiology")
        b.handle(message("/start mom-cardiology", chat=7))
        thread = tg.next_id - 2
        b.handle(message("/start mom-cardiology", chat=7))
        b.handle(message("/start nope", chat=7))
    assert [p["name"] for meth, p in tg.calls if meth == "createForumTopic"] == ["Mom - cardiology"]
    posts = [p for meth, p in tg.calls if meth == "sendMessage"]
    assert [p.get("message_thread_id") for p in posts[:3]] == [thread, thread, thread]
    assert posts[1]["text"].startswith("Consultation stance for this topic: standard")
    assert posts[2]["text"] == "This topic is project Mom - cardiology. Ask a question here."
    assert posts[3]["text"] == "No project nope here. /help for more."


def test_page_gets_the_bot_name_for_its_telegram_link():
    assert TestClient(create_app(telegram=lambda: "salve_bot")).get("/api/telegram").json() == {"bot": "salve_bot"}
    assert TestClient(create_app()).get("/api/telegram").json() == {"bot": None}


def stance_seen(messages, body):
    found = re.search(r"## Consultation stance\n(\w+)", messages[0]["content"])
    return f"{found[1].lower() if found else 'none'} {seen(messages, body)}"


def topic_button(data, mid, keys=None, topic=5):
    msg = {"chat": {"id": -100}, "message_id": mid, "message_thread_id": topic, "is_topic_message": True}
    return {"id": "c1", "from": {"id": 7}, "data": data, "message": msg | ({"reply_markup": keys} if keys else {})}


def test_practice_is_the_default_stance_named_under_the_answer_and_saved_with_the_turn(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(stance_seen) as m:
        b = bot(m, tg, tmp_path, default_role="practice")
        b.handle(message("cough", topic=5))
    assert tg.messages[tg.next_id] == "practice seen ['cough']\n\n_Stance: practice._"
    chat = b.lib.chat("topic-5", b.lib.chats("topic-5")[0]["id"])
    assert chat["messages"][1]["stance"] == "practice"


def test_role_command_is_per_topic_survives_a_restart_and_lists_the_roles_for_an_unknown_name(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(stance_seen) as m:
        b = bot(m, tg, tmp_path, default_role="practice")
        b.handle(message("/role evidence", topic=5))
        b.handle(message("/role Standard", topic=7))
        b.handle(message("/role nope", topic=5))
        assert tg.texts()[-1] == "Unknown role nope. Roles: conservative, evidence, practice, standard."
        b = bot(m, tg, tmp_path, default_role="practice")
        for topic in (5, 6, 7):
            b.handle(message(f"q{topic}", topic=topic))
    answers = [t for t in tg.messages.values() if " seen " in t]
    assert answers == ["evidence seen ['q5']\n\n_Stance: evidence._", "practice seen ['q6']\n\n_Stance: practice._",
                       "none seen ['q7']"]


def test_new_chat_offers_the_stances_and_a_button_sets_one_mid_chat(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(stance_seen) as m:
        b = bot(m, tg, tmp_path, default_role="practice")
        b.handle(message("cough", topic=5))
        b.handle(message("/clear", topic=5))
        picker = [p for meth, p in tg.calls if meth == "sendMessage"][-1]
        assert picker["text"].startswith("Consultation stance for this topic: practice (the default).")
        keys = picker["reply_markup"]["inline_keyboard"][0]
        assert [k["text"] for k in keys] == ["conservative", "evidence", "✓ practice", "standard"]
        b.handle(message("fever", topic=5))
        b.on_button(topic_button(keys[0]["callback_data"], tg.next_id - 1))
        b.handle(message("rash", topic=5))
    edit = [p for meth, p in tg.calls if meth == "editMessageText" and "Consultation stance" in p.get("text", "")][-1]
    assert [k["text"] for k in edit["reply_markup"]["inline_keyboard"][0]][0] == "✓ conservative"
    assert tg.messages[tg.next_id] == "conservative seen ['fever', 'rash']\n\n_Stance: conservative._"


def test_other_view_answers_as_a_reply_without_changing_the_stance_or_the_saved_chat(tmp_path):
    tg = FakeTelegram()
    with FakeLLM(stance_seen) as m:
        b = bot(m, tg, tmp_path, default_role="practice")
        b.handle(message("cough", topic=5))
        b.handle(message("fever", topic=5))
        mark = [p for meth, p in tg.calls if meth == "editMessageReplyMarkup"][-1]
        mid, keys = mark["message_id"], mark["reply_markup"]
        view = next(k for k in keys["inline_keyboard"][0] if k["text"] == "🔀 Other view")
        b.on_button(topic_button(view["callback_data"], mid, keys))
        keys = [p for meth, p in tg.calls if meth == "editMessageReplyMarkup"][-1]["reply_markup"]
        assert [k["text"] for k in keys["inline_keyboard"][-1]] == ["conservative", "evidence", "standard"]
        b.on_button(topic_button(keys["inline_keyboard"][-1][1]["callback_data"], mid, keys))
        reply = [p for meth, p in tg.calls if meth == "sendRichMessage"][-1]
        b.handle(message("rash", topic=5))
    assert reply["reply_parameters"] == {"message_id": mid, "allow_sending_without_reply": True}
    assert [t for t in tg.messages.values() if t.startswith("evidence")] == [
        "evidence seen ['cough', 'fever']\n\n_Stance: evidence._"]
    assert [p for meth, p in tg.calls if meth == "editMessageReplyMarkup" and p["message_id"] == mid][-1][
        "reply_markup"]["inline_keyboard"] == [keys["inline_keyboard"][0]]
    assert tg.messages[tg.next_id] == "practice seen ['cough', 'fever', 'rash']\n\n_Stance: practice._"
    chat = b.lib.chat("topic-5", b.lib.chats("topic-5")[0]["id"])
    assert [x["content"] for x in chat["messages"] if x["role"] == "user"] == ["cough", "fever", "rash"]
    assert "role" not in b.topics["-100/5"] and not [c for c in b.pipe.conversations if c.startswith("view/")]


def test_separating_question_only_when_asked_for_and_not_in_the_answer():
    ddx = {"needs": "Is the pain worse when you breathe in?", "emergency": []}
    assert separating_question(ddx, "It may be a strain.") == ddx["needs"]
    assert separating_question(ddx, "Does the pain get worse when you breathe in deeply?") == ""
    assert separating_question({**ddx, "emergency": [{"model": "doctor", "why": "x"}]}, "Call 911.") == ""
    assert separating_question({**ddx, "needs": "Troponin level"}, "It may be a strain.") == ""
    assert separating_question(None, "It may be a strain.") == ""


def test_the_separating_question_button_puts_it_into_the_chat_as_the_doctors(tmp_path):
    tg = FakeTelegram()
    needs = "Is the pain worse when you breathe in?"
    with FakeLLM(seen) as m:
        b = bot(m, tg, tmp_path)
        b.pipe.s.ddx = True
        b.pipe.ladder = lambda conv, text, panel=False: iter([{"ddx": {"needs": needs, "emergency": [], "unsure": False,
                                                                        "candidates": []}}])
        b.handle(message("chest pain", topic=5))
        marks = [p for meth, p in tg.calls if meth == "editMessageReplyMarkup"]
        mid, keys = marks[-1]["message_id"], marks[-1]["reply_markup"]
        ask = keys["inline_keyboard"][1][0]
        assert ask["text"] == "❓ " + needs
        b.on_button({"id": "c1", "from": {"id": 7}, "data": ask["callback_data"],
                     "message": {"chat": {"id": -100}, "message_id": mid, "message_thread_id": 5,
                                 "is_topic_message": True, "text": tg.messages[mid], "reply_markup": keys}})
        assert tg.messages[tg.next_id] == needs
        assert len([p for meth, p in tg.calls if meth == "editMessageReplyMarkup"][-1]["reply_markup"]["inline_keyboard"]) == 1
        b.handle(message("yes, a lot", topic=5))
    last = m.requests[-1]["messages"]
    assert [x["content"] for x in last if x["role"] == "user"][-1] == "yes, a lot"
    assert [x["content"] for x in last if x["role"] == "assistant"][-1].endswith("\n\n" + needs)
