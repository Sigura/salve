"""The Telegram bot: long-polls the Bot API and answers allowed users through the pipeline, in memory only.

One conversation per chat and forum topic (tg/<chat>/<topic>), so topics can later map to projects or patients.
The answer streams into one message by throttled edits and continues in new messages past Telegram's limit.
Commands: /new and /clear (forget the conversation), /consilium <question> (with the panel), /start and /help.
Logs carry ids and sizes only.
"""
import logging
import time

import httpx

from salve.pipeline import Pipeline

log = logging.getLogger("salve")
API = "https://api.telegram.org"
MSG_CHARS = 4000  # Telegram caps a message at 4096
HELP = ("Ask a medical question in plain text; follow-ups keep the context of this chat (or forum topic).\n"
        "/new or /clear: start over with an empty context\n"
        "/consilium <question>: answer with second opinions from the panel of models\n"
        "/help: this text")


class TelegramError(RuntimeError):
    pass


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
    def __init__(self, token: str, pipe: Pipeline, users: set[int], client: httpx.Client | None = None,
                 api: str = API, edit_sec: float = 3, poll_sec: int = 50):  # groups allow ~20 messages a minute
        self.base = f"{api}/bot{token}"
        self.pipe = pipe
        self.users = users
        self.client = client or httpx.Client(timeout=httpx.Timeout(poll_sec + 10, connect=10))
        self.edit_sec = edit_sec
        self.poll_sec = poll_sec
        self.offset = 0

    def call(self, method: str, **params):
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
        while True:
            try:
                self.poll_once()
            except (httpx.HTTPError, TelegramError, ValueError) as e:
                log.warning("telegram poll failed: %s: %s", type(e).__name__, str(e)[:200])
                time.sleep(5)

    def poll_once(self) -> None:
        for update in self.call("getUpdates", offset=self.offset, timeout=self.poll_sec, allowed_updates=["message"]):
            self.offset = update["update_id"] + 1
            if "message" in update:
                self.handle(update["message"])

    def handle(self, msg: dict) -> None:
        chat = msg["chat"]["id"]
        topic = msg.get("message_thread_id") if msg.get("is_topic_message") else None
        where = {"chat_id": chat, **({"message_thread_id": topic} if topic else {})}
        user = (msg.get("from") or {}).get("id")
        if user not in self.users:
            log.warning("telegram: refused user %s in chat %s", user, chat)
            self.call("sendMessage", **where, text=f"Not allowed. Your Telegram user id is {user}; "
                                                   "the owner can add it to SALVE_TG_USERS.")
            return
        text = (msg.get("text") or "").strip()
        conv = f"tg/{chat}/{topic or 0}"
        if not text:
            self.call("sendMessage", **where, text="Only text messages for now.")
            return
        command, _, rest = text.partition(" ")
        command = command.split("@")[0].lower() if command.startswith("/") else ""
        if command in ("/start", "/help"):
            self.call("sendMessage", **where, text=HELP)
        elif command in ("/new", "/clear"):
            self.pipe.forget(conv)
            self.call("sendMessage", **where, text="Context cleared. Ask a new question.")
        elif command == "/consilium":
            if rest.strip():
                self.answer(where, conv, rest.strip(), "panel")
            else:
                self.call("sendMessage", **where, text="Usage: /consilium <question>")
        elif command:
            self.call("sendMessage", **where, text=f"Unknown command {command}.\n\n{HELP}")
        else:
            self.answer(where, conv, text, None)

    def answer(self, where: dict, conv: str, text: str, mode: str | None) -> None:
        self.call("sendChatAction", **where, action="typing")
        shown: list[tuple[int, str]] = [(self.call("sendMessage", **where, text="Thinking…")["message_id"], "Thinking…")]

        def show(full: str) -> None:
            for i, piece in enumerate(split(full)):
                if i < len(shown):
                    if shown[i][1] != piece:
                        self.call("editMessageText", chat_id=where["chat_id"], message_id=shown[i][0], text=piece)
                        shown[i] = (shown[i][0], piece)
                else:
                    shown.append((self.call("sendMessage", **where, text=piece)["message_id"], piece))

        parts: list[str] = []
        last = time.monotonic()
        try:
            for ev in self.pipe.stream(conv, text, mode):
                if "delta" in ev:
                    parts.append(ev["delta"])
                    if time.monotonic() - last >= self.edit_sec and "".join(parts).strip():
                        show("".join(parts).strip())
                        last = time.monotonic()
                elif "done" in ev:
                    d = ev["done"]
                    final = d["answer"] or "(the model gave an empty answer)"
                    if "truncated" in d["issues"]:
                        final += "\n\n[cut at the answer length limit]"
                    show(final)
                    log.info("telegram: answered conv=%s out=%d s=%s", conv, len(d["answer"]), d["seconds"])
        except (httpx.HTTPError, RuntimeError) as e:
            log.warning("telegram answer failed: %s", type(e).__name__)
            show(("".join(parts).strip() + "\n\n" if parts else "") + f"Error: {str(e)[:300]}")
