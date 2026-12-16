"""salve-server: POST /consult, POST /consilium (with the panel), POST /research (from the literature),
GET /health, GET / (the chat page), /api/* (the page's saved projects, chats, documents and search). Needs only
the model server's URL and key file.

Env: SALVE_HOST (127.0.0.1), SALVE_PORT (8766), SALVE_SOCKET (optional Unix socket served as well),
SALVE_TOKEN_FILE (required when SALVE_HOST is not loopback: every request needs `Authorization: Bearer <token>`
or `?token=`), plus the pipeline's SALVE_MODEL_URL, SALVE_MODEL_KEY_FILE, SALVE_CTX, SALVE_MAX_TOKENS,
SALVE_TTL_SEC, SALVE_SAMPLING, SALVE_LOAD_TIMEOUT_SEC (600: how long to wait for a loading model),
SALVE_WAIT_RESTART (1: a request the model server drops or refuses waits for it to come back, up to that long,
and goes once more; for scripts/serve.sh with SERVE_DEV=auto),
SALVE_ROLES_DIR (salve/roles: the consultation stances a request's "role" names; none = salve/prompt.md alone),
and the ladder's SALVE_DDX (0 = off), SALVE_CALIBRATION, SALVE_MERGE_URL,
SALVE_PANEL (JSON list of {"name", "url", "model"?, "key_file"?}), SALVE_PANEL_TIMEOUT_SEC,
SALVE_CONSILIUM (1: with SALVE_PANEL set, /consult asks the loaded panel too, as /consilium does;
0 = only on /consilium); /research's SALVE_RESEARCH_WRITER (JSON {"name", "url", "model"?, "key_file"?, "timeout"?}, or a list of them in
order of preference: the first one loaded writes the answer, the doctor when none is) and SALVE_RESEARCH_FIRST (0: no
ordinary answer before it); the page's library:
SALVE_DATA_DIR (~/.local/share/salve), SALVE_EMBED_URL (llama-server --embedding, e.g. http://127.0.0.1:8089/v1;
without it search and picking document parts are off); the Telegram bot: TG_BOT_TOKEN (or in the repo's .env;
without it the bot is off), SALVE_TG_USERS (comma-separated Telegram user ids allowed to chat; also read from .env),
SALVE_TG_ADMIN (the chat told about every /start, in its "Users" topic; default the first of SALVE_TG_USERS).
"""
import hmac
import json
import logging
import os
import secrets
import sys
import threading
from pathlib import Path
from typing import Callable

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from salve.examples import EXAMPLES
from salve.library import Embedder, Library, NotFound
from salve.consilium import Member
from salve.dose import FIRST_LABEL, literature_lead
from salve.pipeline import Pipeline, Settings
from salve.research import Research, failure_log, logged
from salve.telegram import Bot

log = logging.getLogger("salve")
PAGE = Path(__file__).resolve().parent / "page.html"
LOOPBACK = ("127.0.0.1", "::1", "localhost")
DOTENV = Path(__file__).resolve().parents[2] / ".env"


def env(name: str, default: str = "") -> str:
    """The environment's value, else the repo's .env (KEY=value lines), else the default."""
    if name in os.environ:
        return os.environ[name]
    if DOTENV.exists():
        for line in DOTENV.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.strip() == name:
                return value.strip().strip("\"'")
    return default


def research_maker(pipe: Pipeline) -> Callable[[], Research]:
    """One Research per request: the writer fallback and the draft are per-answer state."""
    writer = json.loads(pipe.s.research_writer) if pipe.s.research_writer.strip() else None
    members = [Member(**w) for w in (writer if isinstance(writer, list) else [writer])] if writer else None
    return lambda: Research(pipe.client, pipe.s.model_url, max_tokens=pipe.s.max_tokens, wait_loaded=pipe.wait_loaded,
                            hop=True, split=True, writer=members, fallback=True)


def create_app(pipeline: Pipeline | None = None, token: str | None = None, library: Library | None = None,
               research: Research | None = None, telegram: Callable[[], str | None] | None = None) -> FastAPI:
    """`telegram` gives the bot's username once it is known (None without a bot)."""
    app = FastAPI(title="salve", docs_url=None, redoc_url=None)
    pipe = pipeline or Pipeline()
    lib = library
    given = research  # the /research endpoint below rebinds the name
    make = research_maker(pipe)

    def new_research() -> Research:
        return given or make()
    page = PAGE.read_text().replace("/*EXAMPLES*/[]", json.dumps(EXAMPLES).replace("<", "\\u003c"))

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if token:
            given = request.headers.get("authorization", "")
            given = given[7:] if given.lower().startswith("bearer ") else request.query_params.get("token", "")
            if not hmac.compare_digest(given, token):
                return JSONResponse({"error": "token required"}, status_code=401)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return page

    @app.get("/health")
    def health():
        try:
            return {"status": "ok", "model": pipe.model_name(), "conversations": len(pipe.conversations)}
        except Exception as e:  # the model server is down or sleeping hard
            return JSONResponse({"status": "model unreachable", "error": str(e)[:200]}, status_code=503)

    def answer(body: dict, mode: str | None):
        text = (body.get("text") or "").strip()
        conv = str(body.get("conversation") or "")
        if not text or not conv:
            raise HTTPException(400, "conversation and text are required")
        role = body.get("role") or None
        if role is not None and role not in pipe.roles():
            raise HTTPException(400, f"unknown role {role!r}; roles: {', '.join(pipe.roles())}")
        if body.get("stream"):
            def events():
                try:
                    for ev in pipe.stream(conv, text, mode, role=role):
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except Exception as e:
                    log.warning("consult failed: %s", type(e).__name__)
                    yield f"data: {json.dumps({'error': str(e)[:200]})}\n\n"
            return StreamingResponse(events(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        try:
            return pipe.consult(conv, text, mode, role)
        except Exception as e:
            log.warning("consult failed: %s", type(e).__name__)
            raise HTTPException(502, str(e)[:200])

    @app.post("/consult")
    async def consult(request: Request):
        return answer(await request.json(), None)

    @app.post("/consilium")
    async def consilium(request: Request):
        """The ladder with the panel of loaded local models (second opinions)."""
        return answer(await request.json(), "panel")

    @app.post("/research")
    async def research(request: Request):
        """An answer from the literature, as server-sent events: {"first"} (the ordinary answer, unless
        SALVE_RESEARCH_FIRST=0), {"plan"}, {"hits"}, {"note"} per source, {"answer"} with its "lead" line."""
        text = ((await request.json()).get("text") or "").strip()
        if not text:
            raise HTTPException(400, "text is required")

        def events():
            try:
                first = pipe.first_answer(text)
                if first:
                    yield f"data: {json.dumps({'first': {'text': first, 'label': FIRST_LABEL}}, ensure_ascii=False)}\n\n"
                run = new_research().run(text)
                for ev in (logged(run, failure_log(lib.root), "web") if lib is not None else run):
                    if "answer" in ev:
                        ev = {"answer": {**ev["answer"], "lead": literature_lead(first, ev["answer"]["text"])}}
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except Exception as e:
                log.warning("research failed: %s", type(e).__name__)
                yield f"data: {json.dumps({'error': str(e)[:200]})}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/forget")
    async def forget(request: Request):
        body = await request.json()
        return {"forgotten": pipe.forget(str(body.get("conversation") or ""))}

    def need_lib() -> Library:
        if lib is None:
            raise HTTPException(404, "no library: the server was started without SALVE_DATA_DIR")
        return lib

    @app.exception_handler(NotFound)
    async def not_found(request: Request, e: NotFound):
        return JSONResponse({"detail": e.args[0]}, status_code=404)

    @app.exception_handler(ValueError)
    async def bad_value(request: Request, e: ValueError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    @app.exception_handler(RuntimeError)
    async def unavailable(request: Request, e: RuntimeError):
        return JSONResponse({"detail": str(e)}, status_code=503)

    @app.get("/api/telegram")
    def telegram_bot():
        return {"bot": telegram() if telegram else None}

    @app.get("/api/projects")
    def projects():
        return need_lib().projects()

    @app.post("/api/projects")
    async def create_project(request: Request):
        return need_lib().create_project(str((await request.json()).get("name") or ""))

    @app.patch("/api/projects/{slug}")
    async def update_project(slug: str, request: Request):
        body = await request.json()
        return need_lib().update_project(slug, body.get("name"), body.get("links"))

    @app.post("/api/projects/{slug}/docs")
    async def add_doc(slug: str, request: Request):
        body = await request.json()
        return need_lib().add_doc(slug, str(body.get("name") or ""), str(body.get("text") or ""))

    @app.get("/api/projects/{slug}/docs/{name}")
    def get_doc(slug: str, name: str):
        return {"name": name, "text": need_lib().doc_path(slug, name).read_text(errors="replace")}

    @app.delete("/api/projects/{slug}/docs/{name}")
    def delete_doc(slug: str, name: str):
        need_lib().delete_doc(slug, name)
        return {"deleted": name}

    @app.get("/api/chats")
    def chats(project: str | None = None):
        return need_lib().chats(project)

    @app.get("/api/chats/{slug}/{chat_id}")
    def chat(slug: str, chat_id: str):
        return need_lib().chat(slug, chat_id)

    @app.patch("/api/chats/{slug}/{chat_id}")
    async def update_chat(slug: str, chat_id: str, request: Request):
        body = await request.json()
        return need_lib().update_chat(slug, chat_id, body.get("title"), body.get("favorite"))

    @app.delete("/api/chats/{slug}/{chat_id}")
    def delete_chat(slug: str, chat_id: str):
        need_lib().delete_chat(slug, chat_id)
        pipe.forget(f"{slug}/{chat_id}")
        return {"deleted": chat_id}

    @app.get("/api/search")
    def search(q: str, project: str | None = None):
        return need_lib().search(q, project or None)

    @app.post("/api/chat")
    async def project_chat(request: Request):
        """One turn of a saved chat, as server-sent events: {"chat"} (meta, first), {"sources"}, the pipeline's
        events, then {"title"} when the chat was just named."""
        library = need_lib()
        body = await request.json()
        text = (body.get("text") or "").strip()
        slug = str(body.get("project") or "")
        if not text:
            raise HTTPException(400, "text is required")
        c = library.chat(slug, body["chat"]) if body.get("chat") else library.new_chat(slug)
        conv = f"{slug}/{c['id']}"
        pipe.restore(conv, [m for m in c["messages"] if "truncated" not in m.get("issues", [])])
        mode = "panel" if body.get("panel") else None

        def events():
            def sse(ev):
                return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            yield sse({"chat": {k: v for k, v in c.items() if k != "messages"}})
            try:
                context, sources = library.context(slug, text, pipe.s.history_chars // 3)
                if sources:
                    yield sse({"sources": sources})
                for ev in pipe.stream(conv, text, mode, context):
                    if "done" in ev:
                        library.append_turn(slug, c["id"], text, bool(mode), ev["done"], sources)
                    yield sse(ev)
                    if "done" in ev and not c["title"] and ev["done"]["answer"]:
                        try:
                            title = pipe.title(text, ev["done"]["answer"])
                        except (httpx.HTTPError, KeyError, IndexError) as e:
                            yield sse({"trace": {"step": "title", "error": f"{type(e).__name__}: {str(e)[:200]}"}})
                        else:
                            if title:
                                library.update_chat(slug, c["id"], title=title)
                                yield sse({"title": title})
            except Exception as e:
                log.warning("chat failed: %s", type(e).__name__)
                yield sse({"error": str(e)[:200]})
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its request lines carry the bot token in the URL
    host = os.environ.get("SALVE_HOST", "127.0.0.1")
    port = int(os.environ.get("SALVE_PORT", "8766"))
    sock = os.environ.get("SALVE_SOCKET")
    token_file = os.environ.get("SALVE_TOKEN_FILE")
    token = None
    if host not in LOOPBACK or sock:
        if not token_file:
            print(f"salve-server: bound to {host or 'socket'}: this is health data on a shared machine; "
                  "set SALVE_TOKEN_FILE (a file with a random token) to require it on every request", file=sys.stderr)
            return 2
        p = Path(os.path.expanduser(token_file))
        if not p.exists():
            p.write_text(secrets.token_hex(24))
            p.chmod(0o600)
        token = p.read_text().strip()
        print(f"salve-server: a token from {token_file} is required on every request, the page included")
    settings = Settings()
    data_dir = Path(os.path.expanduser(os.environ.get("SALVE_DATA_DIR", "~/.local/share/salve")))
    embed_url = os.environ.get("SALVE_EMBED_URL")
    library = Library(data_dir, Embedder(embed_url) if embed_url else None)
    pipeline = Pipeline(settings)
    tg_token = env("TG_BOT_TOKEN")
    bot = None
    if tg_token:
        ids = [int(u) for u in env("SALVE_TG_USERS").replace(" ", "").split(",") if u]
        admin = int(env("SALVE_TG_ADMIN")) if env("SALVE_TG_ADMIN") else (ids[0] if ids else None)
        bot = Bot(tg_token, pipeline, set(ids), library, admin, research=research_maker(pipeline))
        threading.Thread(target=bot.run, daemon=True).start()
    app = create_app(pipeline, token, library, telegram=(lambda: bot.username) if bot else None)
    if bot:
        print(f"salve-server: telegram bot on, {len(ids)} allowed user(s) (SALVE_TG_USERS), /start reported to "
              f"{admin if admin is not None else 'nobody (no SALVE_TG_ADMIN)'}")
    print(f"salve-server: model {settings.model_url}, history TTL {settings.ttl_sec} s; /consult in memory only, "
          f"the chat page and the bot save to {data_dir}; embeddings {embed_url or 'off (no SALVE_EMBED_URL)'}")
    if sock:
        Path(sock).unlink(missing_ok=True)
        threading.Thread(target=uvicorn.Server(uvicorn.Config(app, uds=sock, log_level="warning")).run, daemon=True).start()
        print(f"salve-server: also on unix socket {sock}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
