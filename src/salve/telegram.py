"""The Telegram bot: long-polls the Bot API and answers allowed users through the pipeline.

A forum topic is a project of the library, as on the chat page: the topic's name picks the project (made when there is
none), its documents go into the context and its chats are saved there (<data>/telegram.json keeps which project and
chat each topic is on). Messages outside topics (General, or a chat without Threaded Mode) go to the "general" project.
The answer streams as a draft in a private chat, elsewhere into one message by throttled edits, and continues
in new messages past Telegram's limit.
Logs carry ids and sizes only.
"""
import html
import json
import logging
import re
import secrets
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import httpx

from salve.library import DEFAULT_PROJECT, DOC_SUFFIXES, Library, NotFound, slugify, write_json
from salve.dose import FIRST_LABEL, literature_lead
from salve.examples import telegram_text
from salve.pipeline import CHARS_PER_TOKEN, Pipeline, trim
from salve.research import GATE_TURNS, OUTCOMES, OWN_KNOWLEDGE, Research, failure_log, logged

log = logging.getLogger("salve")
API = "https://api.telegram.org"
MSG_CHARS = 4000  # Telegram caps a message at 4096
RICH_CHARS = 16000  # a rich message holds 32768 UTF-8 characters: room for 2-byte (Cyrillic) letters
RESUME_LIST = 10
COPY_MAX = 256  # Telegram's limit for a copy_text button
TYPING_SEC = 4  # Telegram shows "typing…" for about 5 s
ABOUT_CHARS = 1500
SEEN, DONE = "👀", "👌"  # bots may react only with Telegram's fixed list, which has no ✅
FEEDBACK = ("👍", "👎")
COMMANDS = [  # (command, English, Russian): the menu shown when typing "/"
    ("project", "Open a topic for a project, or show this topic's project", "Открыть тему проекта или показать проект темы"),
    ("new", "Start a new chat in this project", "Новый чат в этом проекте"),
    ("resume", "Recent chats; /resume N continues one", "Недавние чаты; /resume N продолжает чат"),
    ("consilium", "Answer with second opinions of the panel", "Ответ с мнениями консилиума моделей"),
    ("research", "Answer from the medical literature, with sources", "Ответ по медицинской литературе, с источниками"),
    ("polish", "The doctor rewrites your question first", "Доктор сначала переформулирует вопрос"),
    ("role", "Consultation stance: evidence, practice, conservative", "Позиция врача: доказательная, практическая, консервативная"),
    ("context", "How much of the model's context this chat uses", "Сколько контекста модели занимает этот чат"),
    ("help", "How to use salve", "Как пользоваться salve"),
]
ADMIN_COMMANDS = [("users", "Users let in with Allow; remove them", "Допущенные пользователи; удалить"),
                  ("failures", "How research answers ended, last 7 and 30 days", "Чем закончились ответы по литературе за 7 и 30 дней")]
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
LETTER_RE = re.compile(r"[^\W\d_]")
LANGS = {"ru": ("🇷🇺 Русский", "Russian")}  # code -> (button, language named to the model)
TRANSLATE_KEYS = {"inline_keyboard": [[{"text": b, "callback_data": f"tl-{c}"} for c, (b, _) in LANGS.items()]]}
CONTINUE_BUTTON = {"text": "▶️ Continue", "callback_data": "go-on"}
DELETE_KEYS = {"inline_keyboard": [[{"text": "🗑 Remove", "callback_data": "del"}]]}
CONTEXT_KEYS = {"inline_keyboard": [[{"text": "🔄 Refresh", "callback_data": "ctx"}, {"text": "🗑 Remove", "callback_data": "del"}]]}
NO_KEYS = {"inline_keyboard": []}
RESEARCH_KEYS = {"inline_keyboard": [TRANSLATE_KEYS["inline_keyboard"][0] + DELETE_KEYS["inline_keyboard"][0]]}
DEFAULT_ROLE = "practice"
STANDARD = "standard"  # no stance: salve/prompt.md alone
CUT_NOTE = "\n\n[cut at the answer length limit]"
CONTINUE_TAIL = 1500
HELP = """salve: a local medical assistant. Ask a question in plain text; follow-ups keep the context of the chat.

Topics are projects (turn on Threaded Mode for this bot in @BotFather to get topics):
• Each topic is a project of the chat page, found or made by the topic's name. Its documents (added on the page) \
go into the context, and its chats are saved there: they survive restarts, show on the page and are searchable.
• Messages outside topics (General) go to the "general" project.
• Keep one topic per patient or subject, e.g. "Mom - cardiology", so contexts do not mix.

Russian is translated first: the bot shows the English text with 📋 Copy, ▶️ Run (ask the doctor with it) and \
✖️ Close. The doctor works in English. Under each answer, 🇷🇺 Русский: the doctor translates that message.

Reply to a message, or quote part of it, to ask about exactly that part. React 👍 or 👎 to an answer to rate it \
(saved with the chat). Send a .md or .txt file in a topic to add it to that project's documents.

Commands:
/project NAME: in General, open a new topic for project NAME (made if missing); in a topic, move the topic to it
/project: which project and chat this topic is on
/new or /clear: start a new chat in this topic's project (the old one stays saved)
/resume: the project's recent chats; /resume N continues chat N of that list
/context: how much of the model's context this topic's chat, documents and stance take
/consilium <question>: answer with second opinions from the panel of models
/research <question>: an answer from the medical literature (Europe PMC, openFDA) with its sources; takes minutes, not saved in the chat
/polish (or /po) <question>: the doctor rewrites the question for a clearer answer (its direction, the outcome, a ranked list \
for many factors); then 📋 Copy, 🔬 Research, ▶️ Ask or ✖️ Close
/role: this topic's consultation stance, with buttons to change it; /role NAME sets it (evidence, practice, conservative \
or standard; practice by default). The same facts, a different decision rule: what counts as an indication, the evidence \
bar, the risk posture. 🔀 Other view under an answer answers that question again under another stance, as a reply, \
without changing the topic's stance or the saved chat.
/help or /start: this text"""
HELP += "\n\n" + telegram_text()
ADMIN_HELP = "\n\nIn this chat: /users lists the users let in with ✅ Allow, each with a button to remove them."


def russian(text: str) -> bool:
    """Mostly Cyrillic letters: Russian for now, the language the bot translates."""
    letters = LETTER_RE.findall(text)
    return bool(letters) and sum(bool(CYRILLIC_RE.match(c)) for c in letters) > len(letters) / 2


def bar(done: float, total: float) -> str:
    filled = min(10, round(10 * done / total))
    return "▓" * filled + "░" * (10 - filled)


def loading_text(ev: dict) -> str:
    """"Loading the model… 12 s", with a bar against the last load's duration when there was one."""
    s, expected = ev["seconds"], ev.get("expected")
    if not expected:
        return f"Loading the model… {s} s"
    return f"Loading the model… {s} s of about {expected} s\n{bar(s, expected)}"


class TelegramError(RuntimeError):
    pass


def answer_keys(chat_id: str, cut: bool, ask: str = "") -> dict:
    remove = {"text": "🗑 Remove", "callback_data": f"rm-{chat_id}"}
    other = {"text": "🔀 Other view", "callback_data": f"vw-{chat_id}"}
    rows = [TRANSLATE_KEYS["inline_keyboard"][0] + ([CONTINUE_BUTTON] if cut else []) + [other, remove]]
    if ask:
        rows.append([{"text": "❓ " + ask, "callback_data": f"nq-{chat_id}"}])
    return {"inline_keyboard": rows}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3}


def separating_question(ddx: dict | None, answer: str) -> str:
    """The structured pass's question that best separates the candidates, for a button under the answer: only a
    question, not when an emergency was raised, and not when a question of the answer shares most of its words."""
    needs = ((ddx or {}).get("needs") or "").strip()
    if not needs.endswith("?") or (ddx or {}).get("emergency"):
        return ""
    want = words(needs)
    for q in re.findall(r"[^.?!\n]*\?", answer):
        if want and len(want & words(q)) >= len(want) / 2:
            return ""
    return needs


def stance_footer(role: str | None) -> str:
    return f"\n\n_Stance: {role}._" if role else ""


def rich_text(rich: dict | list | str | None) -> str:
    """A rich message as Telegram hands it back (blocks, no text), as Markdown-like text: headings, paragraphs, lists
    and tables; inline formatting is dropped."""
    if rich is None:
        return ""
    if isinstance(rich, str):
        return rich
    if isinstance(rich, list):
        return "".join(rich_text(x) for x in rich)
    if "blocks" in rich and "type" not in rich:
        return "\n\n".join(filter(None, (rich_text(b) for b in rich["blocks"])))
    kind = rich.get("type")
    if kind == "heading":
        return "#" * rich.get("size", 1) + " " + rich_text(rich.get("text"))
    if kind == "list":
        return "\n".join("- " + "\n".join(rich_text(b) for b in item.get("blocks", [])) for item in rich["items"])
    if kind == "details":
        return f"{rich_text(rich.get('summary'))}:\n\n" + "\n\n".join(rich_text(b) for b in rich.get("blocks", []))
    if kind == "table":
        rows = ["| " + " | ".join(rich_text(c.get("text")) for c in row) + " |" for row in rich["cells"]]
        if rich["cells"] and any(c.get("is_header") for c in rich["cells"][0]):
            rows.insert(1, "|" + "---|" * len(rich["cells"][0]))
        return "\n".join(rows)
    if "blocks" in rich:
        return "\n\n".join(filter(None, (rich_text(b) for b in rich["blocks"])))
    return rich_text(rich.get("text"))


def message_text(msg: dict) -> str:
    return msg.get("text") or rich_text(msg.get("rich_message"))


def about_text(msg: dict) -> str:
    """The quoted part, or the whole message replied to, put in front of the question ("" for none). In a topic every
    message replies to the topic's creation: that is no reply."""
    reply = msg.get("reply_to_message") or {}
    quoted = ((msg.get("quote") or {}).get("text") or ("" if reply.get("forum_topic_created") else
                                                         message_text(reply) or reply.get("caption") or "")).strip()
    if not quoted:
        return ""
    if len(quoted) > ABOUT_CHARS:
        quoted = quoted[:ABOUT_CHARS] + "…"
    return f'About this earlier text:\n"""\n{quoted}\n"""\n\n'


def failures_markdown(root: Path, now: float | None = None) -> str:
    """The research answers' outcomes from the counter log (`research.logged`), last 7 and 30 days: counts only."""
    now = time.time() if now is None else now
    recs = []
    for f in sorted((root / "failures").glob("*.jsonl")):
        recs += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    def age(r: dict) -> float:
        return (now - time.mktime(time.strptime(r["time"], "%Y-%m-%dT%H:%M"))) / 86400
    spans = {d: [r for r in recs if age(r) <= d] for d in (7, 30)}
    if not spans[30]:
        return "**Research outcomes**\n\nNo research answers in the last 30 days."
    def cell(rs: list[dict], outcome: str) -> str:
        n = sum(r["outcome"] == outcome for r in rs)
        return f"{n} ({n / len(rs):.0%})" if rs else "0"
    rows = [f"| {o} | {cell(spans[7], o)} | {cell(spans[30], o)} |" for o in OUTCOMES]
    def total(rs: list[dict], key: str) -> int:
        return sum(r.get(key) or 0 for r in rs)
    rows += [f"| **runs** | {len(spans[7])} | {len(spans[30])} |",
             f"| failed searches / queries | {total(spans[7], 'search_failed')} / {total(spans[7], 'queries')} | "
             f"{total(spans[30], 'search_failed')} / {total(spans[30], 'queries')} |",
             f"| relevant / read sources | {total(spans[7], 'relevant')} / {total(spans[7], 'read')} | "
             f"{total(spans[30], 'relevant')} / {total(spans[30], 'read')} |"]
    errors = sorted({r["error"] for r in spans[30] if r.get("error")})
    return ("**Research outcomes** (counts only: no question or answer is kept)\n\n"
            "| outcome | 7 days | 30 days |\n|---|---|---|\n" + "\n".join(rows)
            + (f"\n\nErrors in 30 days: {', '.join(errors)}" if errors else ""))


def research_markdown(text: str, writer: str) -> list[str]:
    """A research answer as rich messages' Markdown: the sources in a collapsed details block, then who wrote it."""
    body, _, listing = text.partition("\n\nSources:\n")
    tail = ""
    if listing.endswith("\n\n" + OWN_KNOWLEDGE):
        listing, tail = listing.removesuffix("\n\n" + OWN_KNOWLEDGE), OWN_KNOWLEDGE + "\n\n"
    elif not listing and body.endswith("\n\n" + OWN_KNOWLEDGE):
        body, tail = body.removesuffix("\n\n" + OWN_KNOWLEDGE), OWN_KNOWLEDGE + "\n\n"
    sources = "\n\n".join(line for line in listing.split("\n") if line.strip())
    md = body + (f"\n\n<details>\n<summary>Sources</summary>\n\n{sources}\n\n</details>" if sources else "")
    return split(md + f"\n\n{tail}(Written by {writer}.)", RICH_CHARS)


def replying(mid: int | None) -> dict:
    """Send as a reply to message `mid` when there is one; still sent if that message is gone."""
    return {"reply_parameters": {"message_id": mid, "allow_sending_without_reply": True}} if mid else {}


def split(text: str, size: int = MSG_CHARS) -> list[str]:
    """Pieces of at most `size` characters, cut at a line break where there is one in the second half."""
    out = []
    while len(text) > size:
        cut = text.rfind("\n", size // 2, size)
        cut = cut if cut > 0 else size
        out.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return out + [text]


class Bot:
    def __init__(self, token: str, pipe: Pipeline, users: set[int], library: Library, admin: int | None = None,
                 client: httpx.Client | None = None, api: str = API, edit_sec: float = 3,
                 poll_sec: int = 15, research: Callable[[], Research] | None = None,
                 default_role: str = DEFAULT_ROLE):  # groups allow ~20 messages a minute
        self.base = f"{api}/bot{token}"
        self.files = f"{api}/file/bot{token}"
        self.username: str | None = None  # from getMe when run() starts: the page links to the bot with it
        self.pipe = pipe
        self.users = users
        self.env_users = set(users)  # from SALVE_TG_USERS: /users cannot remove them
        self.lib = library
        self.admin = admin
        self.previews: dict[tuple[int, int], dict] = {}  # (chat, message) -> the translation waiting for Run
        self.client = client or httpx.Client(timeout=httpx.Timeout(poll_sec + 10, connect=10))
        self.edit_sec = edit_sec
        # Since 2026-12-20 the host's network resets a connection idle ~20 s: a 50 s long poll failed every time.
        self.poll_sec = poll_sec
        self.offset = 0
        self.research = research  # makes one Research per request
        self.default_role = default_role  # a topic's stance until /role sets one
        self.state_file = library.root / "telegram.json"
        self.topics: dict[str, dict] = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.users |= set((self.topics.get("users") or {}).get("approved", []))

    def call(self, method: str, **params):
        """A sent or edited message without buttons of its own gets 🗑 Remove."""
        if method in ("sendMessage", "editMessageText") and "reply_markup" not in params:
            params["reply_markup"] = DELETE_KEYS
        d = self.client.post(f"{self.base}/{method}", json=params).json()
        wait = (d.get("parameters") or {}).get("retry_after")
        if d.get("error_code") == 429 and wait:
            time.sleep(min(wait, 60))
            d = self.client.post(f"{self.base}/{method}", json=params).json()
        if not d.get("ok"):
            raise TelegramError(f"{method}: {d.get('error_code')} {d.get('description', '')[:200]}")
        return d["result"]

    def run(self) -> None:
        log.info("telegram: polling, %d allowed user(s)", len(self.users))
        try:
            self.setup()
        except (httpx.HTTPError, TelegramError) as e:
            log.warning("telegram: could not set the command menu: %s: %s", type(e).__name__, str(e)[:200])
        while True:
            try:
                self.poll_once()
            except (httpx.HTTPError, TelegramError, ValueError) as e:
                log.warning("telegram poll failed: %s: %s", type(e).__name__, str(e)[:200])
                time.sleep(5)

    def setup(self) -> None:
        """The bot's name, and the command menu Telegram shows when typing "/" (Russian for Russian clients; with
        /users in the admin's chat)."""
        self.username = self.call("getMe").get("username")
        for lang, i in (("", 1), ("ru", 2)):
            lc = {"language_code": lang} if lang else {}
            self.call("setMyCommands", commands=[{"command": c[0], "description": c[i]} for c in COMMANDS], **lc)
            if self.admin is not None:
                self.call("setMyCommands", commands=[{"command": c[0], "description": c[i]}
                                                     for c in COMMANDS + ADMIN_COMMANDS],
                          scope={"type": "chat", "chat_id": self.admin}, **lc)

    def poll_once(self) -> None:
        for update in self.call("getUpdates", offset=self.offset, timeout=self.poll_sec,
                                allowed_updates=["message", "callback_query", "message_reaction"]):
            self.offset = update["update_id"] + 1
            if "message" in update:
                self.handle(update["message"])
            elif "callback_query" in update:
                self.on_button(update["callback_query"])
            elif "message_reaction" in update:
                self.on_reaction(update["message_reaction"])

    @contextmanager
    def typing(self, where: dict):
        """Keeps "typing…" on while the block runs."""
        stop = threading.Event()

        def beat() -> None:
            while True:
                try:
                    self.call("sendChatAction", **where, action="typing")
                except (httpx.HTTPError, TelegramError) as e:
                    log.warning("telegram: typing failed: %s", str(e)[:100])
                if stop.wait(TYPING_SEC):
                    return
        t = threading.Thread(target=beat, daemon=True)
        t.start()
        try:
            yield
        finally:
            stop.set()
            t.join()

    def react(self, chat: int, mid: int | None, emoji: str) -> None:
        if mid is None:
            return
        try:
            self.call("setMessageReaction", chat_id=chat, message_id=mid, reaction=[{"type": "emoji", "emoji": emoji}])
        except TelegramError as e:
            log.warning("telegram: reaction failed: %s", str(e)[:100])

    def report_start(self, sender: dict, allowed: bool, where: dict) -> None:
        """Tell the admin, in a "Users" topic of the admin's chat (made on first use), who sent /start; someone not
        allowed is reported once until the admin decides, and told so."""
        if self.admin is None:
            return
        if not allowed:
            if sender.get("id") in (self.topics.get("users") or {}).get("pending", []):
                self.call("sendMessage", **where, text="Your request is still waiting for the owner.")
                return
        who = " ".join(filter(None, [sender.get("first_name"), sender.get("last_name")])) or "someone"
        if sender.get("username"):
            who += f" (@{sender['username']})"
        uid = sender.get("id")
        text = f"/start from {who}, user id {uid}: " + ("allowed." if allowed else "not allowed.")
        buttons = {} if allowed else {"reply_markup": {"inline_keyboard": [[
            {"text": "✅ Allow", "callback_data": f"ua-{uid}"}, {"text": "❌ Deny", "callback_data": f"ud-{uid}"}]]}}
        thread = (self.topics.get("admin") or {}).get("thread")
        if thread is None:
            try:
                thread = self.call("createForumTopic", chat_id=self.admin, name="Users")["message_thread_id"]
                self.topics["admin"] = {"thread": thread}
                write_json(self.state_file, self.topics)
            except TelegramError as e:
                log.warning("telegram: no Users topic for the admin (%s); posting in the chat", str(e)[:100])
        try:
            self.call("sendMessage", chat_id=self.admin, **({"message_thread_id": thread} if thread else {}), text=text,
                      **buttons)
        except TelegramError:
            if not thread:
                raise
            self.topics.pop("admin", None)  # the topic was deleted: post in the chat, make a new one next time
            write_json(self.state_file, self.topics)
            self.call("sendMessage", chat_id=self.admin, text=text, **buttons)
        if not allowed:
            self.topics.setdefault("users", {}).setdefault("pending", []).append(uid)
            write_json(self.state_file, self.topics)
            self.call("sendMessage", **where, text="Your request went to the owner of this bot. "
                                                   "You will get a message here when you are let in.")

    def in_admin_chat(self, sender: dict, msg: dict) -> bool:
        """Who may let users in or out: an allowed user, in the admin's chat."""
        ok = sender.get("id") in self.users and (msg.get("chat") or {}).get("id") == self.admin
        if not ok:
            log.warning("telegram: refused user management by %s", sender.get("id"))
        return ok

    def users_command(self, where: dict) -> None:
        """The approved users, one message each with a Remove button."""
        ids = (self.topics.get("users") or {}).get("approved", [])
        if not ids:
            self.call("sendMessage", **where, text="No users let in with ✅ Allow. Users in SALVE_TG_USERS: "
                                                   + ", ".join(str(u) for u in sorted(self.env_users)))
            return
        for uid in ids:
            try:
                c = self.call("getChat", chat_id=uid)
                who = " ".join(filter(None, [c.get("first_name"), c.get("last_name")])) or "someone"
                who += f" (@{c['username']})" if c.get("username") else ""
            except TelegramError:
                who = "someone"
            added = (self.topics["users"].get("added") or {}).get(str(uid))
            self.call("sendMessage", **where, text=f"{who}, user id {uid}" + (f", added {added}" if added else ""),
                      reply_markup={"inline_keyboard": [[{"text": "🚫 Remove", "callback_data": f"ur-{uid}"}]]})

    def decide_user(self, cq: dict, msg: dict, action: str, uid: int) -> None:
        """Allow (a), Deny (d) or Remove (r) by button: only an allowed user pressing it in the admin's chat decides."""
        if not self.in_admin_chat(cq.get("from") or {}, msg):
            self.call("answerCallbackQuery", callback_query_id=cq["id"])
            return
        allow = action == "a"
        users = self.topics.setdefault("users", {})
        approved = [u for u in users.get("approved", []) if u != uid] + ([uid] if allow else [])
        added = users.setdefault("added", {})
        if allow and uid not in users.get("approved", []):
            added[str(uid)] = time.strftime("%Y-%m-%d")
        elif not allow:
            added.pop(str(uid), None)
        users["pending"] = [u for u in users.get("pending", []) if u != uid]
        users["approved"] = approved
        write_json(self.state_file, self.topics)
        if allow:
            self.users.add(uid)
        elif uid not in self.env_users:
            self.users.discard(uid)
        label = {"a": "✅ Allowed", "d": "❌ Denied", "r": "🚫 Removed"}[action]
        note = " They stay allowed by SALVE_TG_USERS in .env." if not allow and uid in self.env_users else ""
        self.call("answerCallbackQuery", callback_query_id=cq["id"], text=label[2:] + ".")
        self.call("editMessageText", chat_id=msg["chat"]["id"], message_id=msg["message_id"],
                  text=f"{msg.get('text', '')}\n{label}.{note}")
        if allow:
            try:
                self.call("sendMessage", chat_id=uid, text=f"You can use salve now.\n\n{HELP}")
            except TelegramError as e:
                log.warning("telegram: allowed user %s, but could not tell them: %s", uid, str(e)[:100])

    def may_use(self, user: int, slug: str) -> bool:
        """Users let in with ✅ Allow see only the projects they made; those in SALVE_TG_USERS see all."""
        return user in self.env_users or (self.topics.get("users") or {}).get("owners", {}).get(slug) == user

    def project_named(self, name: str, user: int) -> str:
        """The project with this name (or its slug) that the user may use, made when there is none."""
        for p in self.lib.projects():
            if (p["name"].lower() == name.strip().lower() or p["slug"] == slugify(name)) and self.may_use(user, p["slug"]):
                return p["slug"]
        slug = self.lib.create_project(name)["slug"]
        if user not in self.env_users:
            self.topics.setdefault("users", {}).setdefault("owners", {})[slug] = user
            write_json(self.state_file, self.topics)
        return slug

    def link(self, key: str, slug: str) -> None:
        role = (self.topics.get(key) or {}).get("role")
        self.topics[key] = {"project": slug, "chat": None, **({"role": role} if role else {})}
        write_json(self.state_file, self.topics)

    def project_of(self, key: str, topic: int | None, msg: dict) -> str | None:
        """The topic's project: as linked before, else by the topic's name (None when the message does not carry it)."""
        user = (msg.get("from") or {}).get("id")
        t = self.topics.get(key)
        if t and self.may_use(user, t["project"]):
            try:
                self.lib.pdir(t["project"])
                return t["project"]
            except NotFound:
                pass  # deleted on the page: link again by name
        if topic is None:
            slug = DEFAULT_PROJECT if user in self.env_users else self.project_named(f"General {user}", user)
        else:
            created = msg.get("forum_topic_created") or (msg.get("reply_to_message") or {}).get("forum_topic_created")
            if not created:
                return None
            slug = self.project_named(created["name"], user)
        self.link(key, slug)
        return slug

    def handle(self, msg: dict) -> None:
        chat = msg["chat"]["id"]
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        where = {"chat_id": chat, **({"message_thread_id": topic} if topic else {})}
        sender = msg.get("from") or {}
        user = sender.get("id")
        start, _, payload = (msg.get("text") or "").strip().partition(" ")
        if start.split("@")[0].lower() == "/start" and (user not in self.users or not payload.strip()):
            self.report_start(sender, user in self.users, where)
        if user not in self.users:
            log.warning("telegram: refused user %s in chat %s (not in SALVE_TG_USERS)", user, chat)
            return
        if user not in self.env_users and chat != user:
            self.call("sendMessage", **where, text="Use salve in a private chat with the bot.")
            return
        key = f"{chat}/{topic or 0}"
        if "forum_topic_created" in msg:
            slug = self.project_of(key, topic, msg)
            self.call("sendMessage", **where, text=f"This topic is project {self.lib.project(slug)['name']}. "
                                                   "Ask a question; /help for more.")
            self.role_picker(where, key)
            return
        if "forum_topic_edited" in msg:
            return  # a renamed topic stays on its project
        if "document" in msg:
            self.add_document(where, key, topic, msg)
            return
        text = (msg.get("text") or "").strip()
        if not text:
            self.call("sendMessage", **where, text="Only text messages and .md or .txt files for now.")
            return
        command, _, rest = text.partition(" ")
        command = command.split("@")[0].lower() if command.startswith("/") else ""
        rest = rest.strip()
        to = {**where, **replying(msg.get("message_id"))}
        if command == "/start" and rest:
            self.start_link(where, key, topic, msg, rest)
            return
        if command in ("/start", "/help"):
            admin = sender.get("id") in self.users and chat == self.admin
            self.call("sendMessage", **to, text=HELP + (ADMIN_HELP if admin else ""))
            if command == "/start":
                self.role_picker(to, key)
            return
        if command == "/project":
            self.project_command(to, key, topic, msg, rest)
            return
        if command == "/users":
            if self.in_admin_chat(sender, msg):
                self.users_command(where)
            else:
                self.call("sendMessage", **where, text="/users works only in the admin's chat.")
            return
        if command == "/failures":
            if self.in_admin_chat(sender, msg):
                self.call("sendRichMessage", **where, rich_message={"markdown": failures_markdown(self.lib.root)},
                          reply_markup=DELETE_KEYS)
            else:
                self.call("sendMessage", **where, text="/failures works only in the admin's chat.")
            return
        if command and command not in ("/new", "/clear", "/resume", "/consilium", "/research", "/polish", "/po", "/role",
                                       "/context"):
            self.call("sendMessage", **to, text=f"Unknown command {command}.\n\n{HELP}")
            return
        slug = self.project_of(key, topic, msg)
        asks = rest if command in ("/consilium", "/research", "/polish", "/po") else "" if command else text
        if slug is not None and asks:
            self.react(chat, msg.get("message_id"), SEEN)
        mid = msg.get("message_id") if asks else None
        about = about_text(msg)
        if slug is None:
            self.call("sendMessage", **to, text="This topic is not on a project yet: send /project NAME here.")
        elif command in ("/new", "/clear"):
            self.topics[key]["chat"] = None
            write_json(self.state_file, self.topics)
            self.call("sendMessage", **to, text=f"New chat in project {self.lib.project(slug)['name']}. "
                                                "Ask a new question.\n\n" + telegram_text())
            self.role_picker(to, key)
        elif command == "/role":
            self.role_command(to, key, rest)
        elif command == "/resume":
            self.resume(to, key, slug, rest)
        elif command == "/context":
            self.context_command(to, key, slug)
        elif command == "/consilium":
            if rest:
                self.answer(where, key, slug, rest, "panel", mid, about)
            else:
                self.call("sendMessage", **to, text="Usage: /consilium <question>")
        elif command == "/research":
            if self.research is None:
                self.call("sendMessage", **to, text="Research is off in this salve.")
            elif rest:
                self.research_answer(where, rest, mid)
            else:
                self.call("sendMessage", **to, text="Usage: /research <question>")
        elif command in ("/polish", "/po"):
            if rest:
                self.offer_polish(where, key, slug, rest, mid)
            else:
                self.call("sendMessage", **to, text="Usage: /polish <question>")
        elif russian(text):
            self.offer_translation(where, key, slug, text, about, mid)
        else:
            self.answer(where, key, slug, text, None, mid, about)

    def offer_translation(self, where: dict, key: str, slug: str, text: str, about: str = "",
                          mid: int | None = None) -> None:
        """The English translation with Copy, Run (ask the doctor with it) and Close buttons."""
        try:
            with self.typing(where):
                english = self.pipe.translate(text)
        except (httpx.HTTPError, KeyError, IndexError) as e:
            self.call("sendMessage", **where, text=f"Translation failed: {type(e).__name__}: {str(e)[:200]}")
            return
        if not english or len(html.escape(english)) > MSG_CHARS - 40:
            self.answer(where, key, slug, english or text, None, mid, about)  # too long to preview: ask with it
            return
        self.preview(where, key, slug, "English", english, [{"text": "▶️ Run", "callback_data": "tr-run"}], about, mid)

    def offer_polish(self, where: dict, key: str, slug: str, text: str, mid: int | None = None) -> None:
        """The question rewritten by the doctor, with Copy, Research, Ask and Close buttons."""
        try:
            with self.typing(where):
                polished = self.pipe.polish(text)
        except (httpx.HTTPError, KeyError, IndexError) as e:
            self.call("sendMessage", **where, text=f"Polishing failed: {type(e).__name__}: {str(e)[:200]}")
            return
        if not polished:
            self.call("sendMessage", **where, text="The doctor gave no rewrite; ask the question as it is.")
            return
        research = [{"text": "🔬 Research", "callback_data": "pl-research"}] if self.research else []
        self.preview(where, key, slug, "Polished", polished[:MSG_CHARS - 100],
                     research + [{"text": "▶️ Ask", "callback_data": "tr-run"}], "", mid)

    def preview(self, where: dict, key: str, slug: str, title: str, text: str, actions: list[dict], about: str = "",
                mid: int | None = None) -> None:
        row = ([{"text": "📋 Copy", "copy_text": {"text": text}}] if len(text) <= COPY_MAX else [])
        row += actions + [{"text": "✖️ Close", "callback_data": "tr-close"}]
        sent = self.call("sendMessage", **where, **replying(mid), text=f"{title}:\n<code>{html.escape(text)}</code>",
                         parse_mode="HTML", reply_markup={"inline_keyboard": [row]})
        self.previews[(where["chat_id"], sent["message_id"])] = {"where": where, "key": key, "slug": slug, "text": text,
                                                                 "about": about, "mid": mid}

    def on_button(self, cq: dict) -> None:
        action = cq.get("data") or ""
        msg = cq.get("message") or {}
        decision = re.fullmatch(r"u([adr])-(\d+)", action)
        if decision and msg:
            self.decide_user(cq, msg, decision[1], int(decision[2]))
            return
        if (cq.get("from") or {}).get("id") not in self.users:
            log.warning("telegram: refused button of user %s (not in SALVE_TG_USERS)", (cq.get("from") or {}).get("id"))
            self.call("answerCallbackQuery", callback_query_id=cq["id"])
            return
        if not msg:
            self.call("answerCallbackQuery", callback_query_id=cq["id"], text="This preview is too old.")
            return
        if action.startswith("tl-") and action[3:] in LANGS:
            self.translate_answer(cq, msg, LANGS[action[3:]][1])
            return
        if action == "go-on":
            self.continue_answer(cq, msg)
            return
        if action.startswith("nq-"):
            self.ask_separating(cq, msg, action[3:])
            return
        if action.startswith("rm-"):
            self.remove_answer(cq, msg, action[3:])
            return
        if action == "del":
            self.delete_message(cq, msg)
            return
        if action == "ctx":
            self.context_refresh(cq, msg)
            return
        if action.startswith("ro-"):
            self.role_button(cq, msg, action[3:])
            return
        if action.startswith("vw-"):
            self.view_choices(cq, msg, action[3:])
            return
        if action.startswith("ov-"):
            role, _, cid = action[3:].partition("-")
            self.other_view(cq, msg, role, cid)
            return
        chat, mid = msg["chat"]["id"], msg["message_id"]
        p = self.previews.pop((chat, mid), None)  # popped: a second tap does nothing
        self.call("answerCallbackQuery", callback_query_id=cq["id"],
                  text="" if p or action == "tr-close" else "This preview has expired (salve restarted).")
        if action == "tr-close":
            self.call("deleteMessage", chat_id=chat, message_id=mid)
            return
        self.call("editMessageReplyMarkup", chat_id=chat, message_id=mid, reply_markup=DELETE_KEYS)
        if p and action == "tr-run":
            self.answer(p["where"], p["key"], p["slug"], p["text"], None, p["mid"], p["about"])
        elif p and action == "pl-research":
            self.research_answer(p["where"], p["text"], p["mid"])

    def translate_answer(self, cq: dict, msg: dict, language: str) -> None:
        """The message the button is on, translated by the doctor, as a rich message replying to it: the doctor gets
        the message as Markdown (`message_text`) and its Markdown translation is rendered like an answer."""
        self.call("answerCallbackQuery", callback_query_id=cq["id"], text=f"Translating into {language}…")
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        where = {"chat_id": msg["chat"]["id"], **({"message_thread_id": topic} if topic else {})}
        try:
            with self.typing(where):
                text = self.pipe.translate(message_text(msg), language)
        except (httpx.HTTPError, KeyError, IndexError) as e:
            self.call("sendMessage", **where, text=f"Translation failed: {type(e).__name__}: {str(e)[:200]}")
            return
        for piece in split(text or "(empty translation)", RICH_CHARS):
            self.call("sendRichMessage", **where, rich_message={"markdown": piece}, reply_markup=DELETE_KEYS,
                      reply_parameters={"message_id": msg["message_id"]})
        log.info("telegram: translated into %s in=%d out=%d", language, len(message_text(msg)), len(text))

    def continue_answer(self, cq: dict, msg: dict) -> None:
        """Ask the doctor to go on with the cut answer the button is on. A cut answer is not kept in the history, so
        its end goes into the question."""
        chat = msg["chat"]["id"]
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        where = {"chat_id": chat, **({"message_thread_id": topic} if topic else {})}
        key = f"{chat}/{topic or 0}"
        self.call("answerCallbackQuery", callback_query_id=cq["id"], text="Continuing…")
        keys = [[b for b in row if b != CONTINUE_BUTTON] for row in (msg.get("reply_markup") or {}).get("inline_keyboard", [])]
        self.call("editMessageReplyMarkup", chat_id=chat, message_id=msg["message_id"],
                  reply_markup={"inline_keyboard": keys})
        slug = self.project_of(key, topic, {"from": cq.get("from") or {}})
        if slug is None:
            self.call("sendMessage", **where, text="This topic is not on a project yet: send /project NAME here.")
            return
        tail = message_text(msg).removesuffix(CUT_NOTE.strip()).rstrip()[-CONTINUE_TAIL:]
        self.answer(where, key, slug, "Your previous answer was cut at the length limit. It ended with:\n\n"
                    f"{tail}\n\nContinue it from exactly there, without repeating what is already written.", None)

    def ask_separating(self, cq: dict, msg: dict, cid: str) -> None:
        """Put the answer's separating question into the chat as the doctor's: sent as a message and added to the saved
        answer, so the person's reply continues the same chat. Only on the chat's latest answer."""
        turn = self.answered_turn(msg, cid, cq)
        if turn is None or turn[3] != len(turn[2]["messages"]) - 1:
            self.call("answerCallbackQuery", callback_query_id=cq["id"], text="Only the latest answer can ask it.")
            return
        key, slug, c, i = turn
        question = separating_question(c["messages"][i].get("ddx"), c["messages"][i]["content"])
        self.call("answerCallbackQuery", callback_query_id=cq["id"])
        keys = (msg.get("reply_markup") or {}).get("inline_keyboard", [])
        self.call("editMessageReplyMarkup", chat_id=msg["chat"]["id"], message_id=msg["message_id"],
                  reply_markup={"inline_keyboard": [r for r in keys if not r[0]["callback_data"].startswith("nq-")]})
        if not question:
            return
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        where = {"chat_id": msg["chat"]["id"], **({"message_thread_id": topic} if topic else {})}
        mid = self.call("sendMessage", **where, text=question, reply_markup=NO_KEYS)["message_id"]
        self.lib.amend_answer(slug, cid, i, "\n\n" + question, mid)
        self.pipe.forget(f"{slug}/{cid}")

    def remove_answer(self, cq: dict, msg: dict, cid: str) -> None:
        """Remove the answer the button is on, with its question, from the saved chat and the model's context, and
        delete its messages here."""
        chat = msg["chat"]["id"]
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        slug = self.project_of(f"{chat}/{topic or 0}", topic, {"from": cq.get("from") or {}})
        c = self.lib.chat(slug, cid) if slug and self.chat_exists(slug, cid) else {"messages": []}
        found = [i for i, m in enumerate(c["messages"]) if msg["message_id"] in m.get("telegram", [])]
        if not found:
            self.delete_message(cq, msg)
            return
        mids = c["messages"][found[0]]["telegram"]
        self.lib.remove_turn(slug, cid, found[0])
        self.pipe.forget(f"{slug}/{cid}")
        kept = []
        for mid in mids:
            try:
                self.call("deleteMessage", chat_id=chat, message_id=mid)
            except TelegramError as e:
                log.warning("telegram: could not delete message %s: %s", mid, str(e)[:200])
                kept.append(mid)
        self.call("answerCallbackQuery", callback_query_id=cq["id"],
                  text="Removed from the chat and its context." + (" Telegram kept the message: delete it by hand."
                                                                   if kept else ""))
        log.info("telegram: removed an answer from %s/%s", slug, cid)

    def delete_message(self, cq: dict, msg: dict) -> None:
        """Delete the message the button is on; nothing saved refers to it."""
        try:
            self.call("deleteMessage", chat_id=msg["chat"]["id"], message_id=msg["message_id"])
            note = ""
        except TelegramError as e:
            log.warning("telegram: could not delete message %s: %s", msg["message_id"], str(e)[:200])
            note = "Telegram kept the message: delete it by hand."
        self.call("answerCallbackQuery", callback_query_id=cq["id"], text=note)

    def role_of(self, key: str) -> str | None:
        """The topic's stance; None for standard (salve/prompt.md alone)."""
        role = (self.topics.get(key) or {}).get("role", self.default_role)
        return None if role == STANDARD else role

    def role_keys(self, current: str | None, data: str = "ro-{}", skip: str | None = "") -> list[dict]:
        names = list(self.pipe.roles()) + [STANDARD]
        return [{"text": ("✓ " if n == (current or STANDARD) else "") + n, "callback_data": data.format(n)}
                for n in names if n != skip]

    def role_text(self, key: str) -> str:
        role = self.role_of(key)
        roles = self.pipe.roles()
        lines = [f"{n}: {t.splitlines()[0]}" for n, t in roles.items()]
        lines.append(f"{STANDARD}: no stance, the doctor's prompt alone.")
        return (f"Consultation stance for this topic: {role or STANDARD}"
                + (" (the default)" if (role or STANDARD) == self.default_role else "") + ".\n\n" + "\n".join(lines)
                + "\n\nTap to change it, or send /role NAME. The chat stays; the next answer uses the new stance.")

    def role_picker(self, where: dict, key: str) -> None:
        """The stance at a dialog's start, with a button per stance."""
        self.call("sendMessage", **where, text=self.role_text(key),
                  reply_markup={"inline_keyboard": [self.role_keys(self.role_of(key))]})

    def set_role(self, key: str, name: str) -> None:
        self.topics[key]["role"] = name
        write_json(self.state_file, self.topics)

    def role_command(self, where: dict, key: str, name: str) -> None:
        if not name:
            self.role_picker(where, key)
            return
        name = name.lower()
        if name != STANDARD and name not in self.pipe.roles():
            self.call("sendMessage", **where, text=f"Unknown role {name}. Roles: "
                                                   + ", ".join(list(self.pipe.roles()) + [STANDARD]) + ".")
            return
        self.set_role(key, name)
        self.call("sendMessage", **where, text=f"Stance for this topic: {name}. The next answer uses it.")

    def role_button(self, cq: dict, msg: dict, name: str) -> None:
        chat = msg["chat"]["id"]
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        key = f"{chat}/{topic or 0}"
        if name != STANDARD and name not in self.pipe.roles():
            self.call("answerCallbackQuery", callback_query_id=cq["id"], text=f"No role {name} any more.")
            return
        if self.project_of(key, topic, {"from": cq.get("from") or {}}) is None:
            self.call("answerCallbackQuery", callback_query_id=cq["id"],
                      text="This topic is not on a project yet: send /project NAME here.")
            return
        self.set_role(key, name)
        self.call("answerCallbackQuery", callback_query_id=cq["id"], text=f"Stance: {name}.")
        self.call("editMessageText", chat_id=chat, message_id=msg["message_id"], text=self.role_text(key),
                  reply_markup={"inline_keyboard": [self.role_keys(self.role_of(key))]})

    def answered_turn(self, msg: dict, cid: str, cq: dict) -> tuple[str, str, dict, int] | None:
        """(key, slug, chat, index of the answer) for the answer message the button is on, None when it is gone."""
        chat = msg["chat"]["id"]
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        key = f"{chat}/{topic or 0}"
        slug = self.project_of(key, topic, {"from": cq.get("from") or {}})
        c = self.lib.chat(slug, cid) if slug and self.chat_exists(slug, cid) else {"messages": []}
        found = [i for i, m in enumerate(c["messages"]) if msg["message_id"] in m.get("telegram", [])]
        return (key, slug, c, found[0]) if found else None

    def view_choices(self, cq: dict, msg: dict, cid: str) -> None:
        """Under the answer, a row of the other stances to answer its question with."""
        turn = self.answered_turn(msg, cid, cq)
        if turn is None:
            self.call("answerCallbackQuery", callback_query_id=cq["id"], text="This answer is no longer in the chat.")
            return
        _, _, c, i = turn
        used = c["messages"][i].get("stance")
        keys = [row for row in (msg.get("reply_markup") or {}).get("inline_keyboard", [])
                if not any(b.get("callback_data", "").startswith("ov-") for b in row)]
        keys.append(self.role_keys(None, f"ov-{{}}-{cid}", used or STANDARD))
        for b in keys[-1]:
            b["text"] = b["text"].removeprefix("✓ ")
        self.call("answerCallbackQuery", callback_query_id=cq["id"], text="Answer it under which stance?")
        self.call("editMessageReplyMarkup", chat_id=msg["chat"]["id"], message_id=msg["message_id"],
                  reply_markup={"inline_keyboard": keys})

    def other_view(self, cq: dict, msg: dict, role: str, cid: str) -> None:
        """The answer's question answered again under `role`, as a reply to it; the topic's stance and its saved chat
        stay as they were."""
        keys = [row for row in (msg.get("reply_markup") or {}).get("inline_keyboard", [])
                if not any(b.get("callback_data", "").startswith("ov-") for b in row)]
        self.call("editMessageReplyMarkup", chat_id=msg["chat"]["id"], message_id=msg["message_id"],
                  reply_markup={"inline_keyboard": keys})
        turn = self.answered_turn(msg, cid, cq)
        if turn is None or not turn[3] or turn[2]["messages"][turn[3] - 1]["role"] != "user":
            self.call("answerCallbackQuery", callback_query_id=cq["id"], text="This answer is no longer in the chat.")
            return
        if role != STANDARD and role not in self.pipe.roles():
            self.call("answerCallbackQuery", callback_query_id=cq["id"], text=f"No role {role} any more.")
            return
        key, slug, c, i = turn
        self.call("answerCallbackQuery", callback_query_id=cq["id"], text=f"Answering under {role}…")
        question = c["messages"][i - 1]
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        where = {"chat_id": msg["chat"]["id"], **({"message_thread_id": topic} if topic else {})}
        history = [m for m in c["messages"][:i - 1] if "truncated" not in m.get("issues", [])]
        self.answer(where, key, slug, question["content"], "panel" if question.get("panel") else None,
                    view={"role": None if role == STANDARD else role, "history": history, "reply": msg["message_id"]})

    def removable(self, chat: int, mids: list[int]) -> None:
        for mid in mids:
            self.call("editMessageReplyMarkup", chat_id=chat, message_id=mid, reply_markup=DELETE_KEYS)

    def project_command(self, where: dict, key: str, topic: int | None, msg: dict, name: str) -> None:
        if not name:
            slug = self.project_of(key, topic, msg)
            if slug is None:
                self.call("sendMessage", **where, text="This topic is not on a project yet: send /project NAME here.")
                return
            cid = self.topics[key]["chat"]
            title = (self.lib.chat(slug, cid)["title"] or cid) if cid and self.chat_exists(slug, cid) else "a new one"
            self.call("sendMessage", **where, text=f"Project {self.lib.project(slug)['name']}, chat: {title}.")
            return
        slug = self.project_named(name, (msg.get("from") or {}).get("id"))
        pname = self.lib.project(slug)["name"]
        if topic is None:
            try:
                new = self.call("createForumTopic", chat_id=where["chat_id"], name=pname[:128])
            except TelegramError as e:
                self.call("sendMessage", **where, text=f"Could not open a topic ({str(e)[:200]}). "
                                                       "Turn on Threaded Mode for this bot in @BotFather.")
                return
            thread = new["message_thread_id"]
            self.link(f"{where['chat_id']}/{thread}", slug)
            self.call("sendMessage", chat_id=where["chat_id"], message_thread_id=thread,
                      text=f"This topic is project {pname}. Ask a question; /help for more.")
            self.role_picker({"chat_id": where["chat_id"], "message_thread_id": thread}, f"{where['chat_id']}/{thread}")
        else:
            self.link(key, slug)
            self.call("sendMessage", **where, text=f"This topic is now project {pname}, with a new chat.")
            self.role_picker(where, key)

    def context_command(self, where: dict, key: str, slug: str) -> None:
        self.call("sendRichMessage", **where, rich_message={"markdown": self.context_markdown(key, slug)},
                  reply_markup=CONTEXT_KEYS)

    def context_refresh(self, cq: dict, msg: dict) -> None:
        chat = msg["chat"]["id"]
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        key = f"{chat}/{topic or 0}"
        slug = self.project_of(key, topic, {"from": cq.get("from") or {}})
        if slug is None:
            self.call("answerCallbackQuery", callback_query_id=cq["id"],
                      text="This topic is not on a project yet: send /project NAME here.")
            return
        self.call("answerCallbackQuery", callback_query_id=cq["id"], text="Refreshed.")
        try:
            self.call("editMessageText", chat_id=chat, message_id=msg["message_id"],
                      rich_message={"markdown": self.context_markdown(key, slug)}, reply_markup=CONTEXT_KEYS)
        except TelegramError as e:
            if "not modified" not in str(e):
                raise

    def context_markdown(self, key: str, slug: str) -> str:
        """What the next question is sent with, measured as `_answer` builds it, in characters and estimated tokens."""
        s = self.pipe.s
        role = self.role_of(key)
        stance = self.pipe.stance(role) if role else ""
        cid = self.topics[key]["chat"]
        c = self.lib.chat(slug, cid) if cid and self.chat_exists(slug, cid) else None
        saved = [m for m in (c or {}).get("messages", []) if "truncated" not in m.get("issues", [])]
        doc_budget = s.history_chars // 3
        docs = [len(self.lib.doc_path(p, n).read_text(errors="replace")) for p, n in self.lib.context_docs(slug)]
        doc_chars = min(sum(docs), doc_budget)
        kept = trim(saved, s.history_chars - doc_chars - len(stance)) if saved else []
        hist_chars = sum(len(m["content"]) for m in kept)
        system = len(self.pipe.system) + len(stance)
        room = s.ctx_tokens - s.max_tokens
        used = round((system + doc_chars + hist_chars) / CHARS_PER_TOKEN)

        def row(part: str, chars: int) -> str:
            return f"| {part} | {chars:,} | {round(chars / CHARS_PER_TOKEN):,} |"
        chunked = sum(docs) > doc_budget
        left = len(saved) - len(kept)
        pct = 100 * used / room
        situation = []
        if left:
            situation.append(f"The oldest {left} messages of this chat no longer fit: the doctor does not see them. "
                             "/new starts a fresh chat.")
        if chunked:
            situation.append(f"The documents ({sum(docs):,} characters) are over their {doc_budget:,}-character "
                             "budget: only the parts closest to the question go in.")
        if not situation:
            situation.append("Close to full: the oldest messages will soon drop out." if pct >= 75 else
                             "Plenty of room: the whole chat and the documents go in.")
        doc_part = ("documents: none" if not docs else f"documents: {len(docs)}, parts (at most)" if chunked
                    else f"documents: {len(docs)}, whole")
        hist_part = "chat history: no chat yet" if c is None else f"chat history: {len(kept)} of {len(saved)} messages"
        chat = (c or {}).get("title") or (c or {}).get("id") or "(none)"
        return "\n".join([
            f"## Context: ≈ {used:,} of {room:,} tokens ({pct:.0f}%)",
            "",
            " ".join(situation),
            "",
            f"Project **{self.lib.project(slug)['name']}**, chat **{chat}**, stance **{role or STANDARD}**. "
            f"Model window {s.ctx_tokens:,} tokens, up to {s.max_tokens:,} of them for the answer.",
            "",
            "| sent with the next question | characters | ≈ tokens |",
            "|---|---|---|",
            row("system prompt and stance", system),
            row(doc_part, doc_chars),
            row(hist_part, hist_chars),
            f"| **total** | {system + doc_chars + hist_chars:,} | **{used:,}** |",
            "",
            f"Tokens are estimated at {CHARS_PER_TOKEN} characters each. Not counted: the question itself and the "
            "differential brief."])

    def chat_exists(self, slug: str, cid: str) -> bool:
        try:
            self.lib.chat_path(slug, cid)
            return True
        except NotFound:
            return False

    def resume(self, where: dict, key: str, slug: str, arg: str) -> None:
        chats = self.lib.chats(slug)[:RESUME_LIST]
        if not chats:
            self.call("sendMessage", **where, text="No saved chats in this project yet.")
            return
        if not arg:
            lines = [f"{i}. {c['title'] or c['id']} ({time.strftime('%Y-%m-%d %H:%M', time.localtime(c['updated']))}, "
                     f"{c['turns']} turns)" for i, c in enumerate(chats, 1)]
            self.call("sendMessage", **where, text="Recent chats:\n" + "\n".join(lines) + "\n\n/resume N continues one.")
            return
        if not arg.isdigit() or not 1 <= int(arg) <= len(chats):
            self.call("sendMessage", **where, text=f"Usage: /resume N, with N from 1 to {len(chats)} (/resume lists them).")
            return
        c = chats[int(arg) - 1]
        self.topics[key]["chat"] = c["id"]
        write_json(self.state_file, self.topics)
        self.call("sendMessage", **where, text=f"Continuing {c['title'] or c['id']} ({c['turns']} turns).")

    def answer(self, where: dict, key: str, slug: str, text: str, mode: str | None, mid: int | None = None,
               about: str = "", view: dict | None = None) -> None:
        """`about` (the quoted text) goes in front of the question. Streams the answer as rich messages (Telegram
        renders its Markdown, tables included): in a private chat as a draft (sendRichMessageDraft), elsewhere by edits
        of its messages; past the length limit it goes on in new messages. Under the topic's stance, or for 🔀 Other
        view under `view` {"role", "history", "reply"}: then a reply to that message, kept out of the saved chat."""
        with self.typing(where):
            self._answer(where, key, slug, text, mode, mid, about, view)

    def _answer(self, where: dict, key: str, slug: str, text: str, mode: str | None, question: int | None,
                about: str, view: dict | None = None) -> None:
        asked = about + text
        if view:
            role, c = view["role"], {"id": None, "title": "view"}
            conv = f"view/{secrets.token_hex(6)}"
            self.pipe.restore(conv, view["history"])
        else:
            role = self.role_of(key)
            cid = self.topics[key]["chat"]
            c = self.lib.chat(slug, cid) if cid and self.chat_exists(slug, cid) else self.lib.new_chat(slug)
            if c["id"] != cid:
                self.topics[key]["chat"] = c["id"]
                write_json(self.state_file, self.topics)
            conv = f"{slug}/{c['id']}"
            self.pipe.restore(conv, [m for m in c["messages"] if "truncated" not in m.get("issues", [])])
        shown: list[tuple[int, str]] = []
        private = where["chat_id"] > 0
        draft = secrets.randbelow(2**31 - 1) + 1

        def send(method: str, piece: str, **params) -> dict:
            """No buttons while it streams: they are set when it ends."""
            if method == "editMessageText":
                params["reply_markup"] = NO_KEYS
            return self.call(method, **params, rich_message={"markdown": piece})

        def show(full: str, final: bool = True) -> None:
            """`final` False in a private chat: the last piece is a draft, not a message yet."""
            pieces = split(full, RICH_CHARS)
            drafting = private and not final
            for i, piece in enumerate(pieces[:-1] if drafting else pieces):
                if i < len(shown):
                    if shown[i][1] != piece:
                        send("editMessageText", piece, chat_id=where["chat_id"], message_id=shown[i][0])
                        shown[i] = (shown[i][0], piece)
                else:
                    reply = {} if shown else replying(view["reply"] if view else question)
                    shown.append((send("sendRichMessage", piece, **where, **reply)["message_id"], piece))
            if drafting:
                send("sendRichMessageDraft", pieces[-1], **where, draft_id=draft)

        parts: list[str] = []
        last = time.monotonic()
        load_t0: float | None = None

        def loaded() -> None:
            """The answer after a model load goes in new messages, so the chat pings when it is ready."""
            nonlocal load_t0
            if load_t0 is not None:
                show(f"Model loaded in {time.monotonic() - load_t0:.0f} s.")
                self.removable(where["chat_id"], [m for m, _ in shown])
                shown.clear()
                load_t0 = None
        try:
            context, sources = self.lib.context(slug, asked, self.pipe.s.history_chars // 3)
            for ev in self.pipe.stream(conv, asked, mode, context, role):
                if "loading" in ev:
                    if load_t0 is None:
                        load_t0 = time.monotonic() - ev["loading"]["seconds"]
                        last = 0.0
                    if time.monotonic() - last >= self.edit_sec:
                        show(loading_text(ev["loading"]), final=False)
                        last = time.monotonic()
                    continue
                if "delta" in ev or "done" in ev:
                    loaded()
                if "delta" in ev:
                    parts.append(ev["delta"])
                    if time.monotonic() - last >= self.edit_sec and "".join(parts).strip():
                        show("".join(parts).strip(), final=False)
                        last = time.monotonic()
                elif "done" in ev:
                    d = ev["done"]
                    final = d["answer"] or "(the model gave an empty answer)"
                    cut = "truncated" in d["issues"]
                    if cut:
                        final += CUT_NOTE
                    final += stance_footer(role)
                    if view:
                        show(final)
                        self.removable(where["chat_id"], [m for m, _ in shown])
                        self.pipe.forget(conv)
                        log.info("telegram: other view %s out=%d s=%s", role or STANDARD, len(d["answer"]), d["seconds"])
                        continue
                    try:
                        show(final)
                    finally:
                        self.lib.append_turn(slug, c["id"], asked, bool(mode), d, sources,
                                             telegram=[m for m, _ in shown], stance=role or STANDARD)
                    ask = separating_question(d["ddx"], d["answer"])
                    for i, (mid, _) in enumerate(shown):
                        last_piece = i == len(shown) - 1
                        self.call("editMessageReplyMarkup", chat_id=where["chat_id"], message_id=mid,
                                  reply_markup=answer_keys(c["id"], cut and last_piece, ask if last_piece else ""))
                    self.react(where["chat_id"], question, DONE)
                    log.info("telegram: answered conv=%s out=%d s=%s", conv, len(d["answer"]), d["seconds"])
                    if not c["title"] and d["answer"]:
                        self.name_chat(slug, c["id"], text, d["answer"])
        except (httpx.HTTPError, RuntimeError, ValueError) as e:  # ValueError: the topic's role file is gone
            if view:
                self.pipe.forget(conv)
            log.warning("telegram answer failed: %s", type(e).__name__)
            show(("".join(parts).strip() + "\n\n" if parts else "") + f"Error: {str(e)[:300]}")
            self.removable(where["chat_id"], [m for m, _ in shown])

    def research_answer(self, where: dict, text: str, mid: int | None = None) -> None:
        """Progress in one message edited per stage, then the answer with its sources (collapsed) and who wrote it."""
        with self.typing(where):
            self._research_answer(where, text, mid)

    def _research_answer(self, where: dict, text: str, mid: int | None) -> None:
        first = self.pipe.first_answer(text)
        if first:
            for piece in split(f"**{FIRST_LABEL}**\n\n{first}", RICH_CHARS):
                self.call("sendRichMessage", **where, **replying(mid), rich_message={"markdown": piece},
                          reply_markup=DELETE_KEYS)
        status = self.call("sendMessage", **where, **replying(mid), text="Planning the search…",
                           reply_markup=NO_KEYS)["message_id"]
        last, read, total = time.monotonic(), 0, 0

        def progress(line: str, force: bool = False, done: bool = False) -> None:
            """Removable only when done: an edit of a deleted message would fail the research."""
            nonlocal last
            if force or time.monotonic() - last >= self.edit_sec:
                self.call("editMessageText", chat_id=where["chat_id"], message_id=status, text=line,
                          reply_markup=DELETE_KEYS if done else NO_KEYS)
                last = time.monotonic()
        try:
            for ev in logged(self.research().run(text), failure_log(self.lib.root), "telegram"):
                if "loading" in ev:
                    progress(loading_text(ev["loading"]))
                elif "split" in ev:
                    progress(f"A broad question: split into {len(ev['split'])} sub-questions:\n"
                             + "\n".join(f"• {q}" for q in ev["split"]), True)
                elif "plan" in ev:
                    progress(f"Searching with {len(ev['plan'])} queries and following citations…", True)
                elif "hits" in ev:
                    total = len(ev["hits"])
                    progress(f"Reading {total} sources…", True)
                elif "note" in ev or "skipped" in ev:
                    read += 1
                    progress(f"Read {read} of {total} sources…\n{bar(read, total)}" if read < total
                             else "Writing the answer…", read == total)
                elif "gate" in ev:
                    progress(f"Checking the answer against the sources (round {ev['gate']['turn'] + 1} of at most "
                             f"{GATE_TURNS + 1})…", True)
                elif "answer" in ev:
                    a = ev["answer"]
                    progress(f"Done in {a['seconds']:.0f} s.", True, True)
                    for piece in research_markdown(literature_lead(first, a["text"]) + "\n\n" + a["text"],
                                                   a["writer"] or "the doctor"):
                        self.call("sendRichMessage", **where, rich_message={"markdown": piece}, reply_markup=RESEARCH_KEYS)
                    self.react(where["chat_id"], mid, DONE)
                    log.info("telegram: research answered out=%d s=%s writer=%s", len(a["text"]), a["seconds"],
                             a["writer"] or "doctor")
        except (httpx.HTTPError, RuntimeError) as e:
            log.warning("telegram research failed: %s", type(e).__name__)
            progress(f"Research failed: {str(e)[:300]}", True, True)

    def on_reaction(self, r: dict) -> None:
        """👍 or 👎 on an answer is saved on that answer in its chat; taking it back removes it."""
        user = (r.get("user") or {}).get("id")
        if user not in self.users:
            return
        chat, mid = r["chat"]["id"], r["message_id"]
        rating = next((x["emoji"] for x in r.get("new_reaction", []) if x.get("emoji") in FEEDBACK), None)
        slugs = {t["project"] for k, t in self.topics.items() if k.startswith(f"{chat}/") and self.may_use(user, t["project"])}
        for slug in slugs:
            for summary in self.lib.chats(slug):
                c = self.lib.chat(slug, summary["id"])
                for i, m in enumerate(c["messages"]):
                    if mid in m.get("telegram", []):
                        self.lib.rate_answer(slug, c["id"], i, rating)
                        log.info("telegram: answer rated %s in %s/%s", rating, slug, c["id"])
                        return

    def add_document(self, where: dict, key: str, topic: int | None, msg: dict) -> None:
        """A .md or .txt file sent here goes into the topic's project documents, as when added on the page."""
        slug = self.project_of(key, topic, msg)
        if slug is None:
            self.call("sendMessage", **where, text="This topic is not on a project yet: send /project NAME here.")
            return
        doc = msg["document"]
        name = doc.get("file_name") or ""
        if Path(name).suffix.lower() not in DOC_SUFFIXES:
            self.call("sendMessage", **where, text=f"Only {' and '.join(DOC_SUFFIXES)} files are read, as on the page.")
            return
        r = self.client.get(f"{self.files}/{self.call('getFile', file_id=doc['file_id'])['file_path']}")
        r.raise_for_status()
        try:
            d = self.lib.add_doc(slug, name, r.content.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            self.call("sendMessage", **where, text=f"Could not add {name}: {str(e)[:200]}")
            return
        self.react(where["chat_id"], msg.get("message_id"), DONE)
        self.call("sendMessage", **where, text=f"Added {d['name']} ({d['size'] / 1024:.1f} KB) to the documents of project "
                                               f"{self.lib.project(slug)['name']}: it goes into the context of its chats.")
        log.info("telegram: document added to %s, %d bytes", slug, d["size"])

    def start_link(self, where: dict, key: str, topic: int | None, msg: dict, slug: str) -> None:
        """/start SLUG, from the page's link t.me/<bot>?start=SLUG: opens a topic for that project."""
        user = (msg.get("from") or {}).get("id")
        p = next((p for p in self.lib.projects() if p["slug"] == slug and self.may_use(user, slug)), None)
        if p is None:
            self.call("sendMessage", **where, text=f"No project {slug} here. /help for more.")
            return
        thread = next((int(k.split("/")[1]) for k, t in self.topics.items()
                       if k.startswith(f"{where['chat_id']}/") and k != f"{where['chat_id']}/0"
                       and t["project"] == slug), None)
        if topic is None and thread is not None:
            try:
                self.call("sendMessage", chat_id=where["chat_id"], message_thread_id=thread,
                          text=f"This topic is project {p['name']}. Ask a question here.")
                return
            except TelegramError as e:  # the topic was deleted: open a new one
                log.warning("telegram: topic %s of %s is gone: %s", thread, slug, str(e)[:100])
        self.project_command(where, key, topic, msg, p["name"])

    def name_chat(self, slug: str, cid: str, question: str, answer: str) -> None:
        try:
            title = self.pipe.title(question, answer)
        except (httpx.HTTPError, KeyError, IndexError) as e:
            log.warning("telegram: naming the chat failed: %s", type(e).__name__)
            return
        if title:
            self.lib.update_chat(slug, cid, title=title)
