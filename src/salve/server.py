"""salve-server: POST /consult, POST /consilium (with the panel), GET /health, GET / (the chat page). Needs only the model server's URL and key file.

Env: SALVE_HOST (127.0.0.1), SALVE_PORT (8766), SALVE_SOCKET (optional Unix socket served as well),
SALVE_TOKEN_FILE (required when SALVE_HOST is not loopback: every request needs `Authorization: Bearer <token>`
or `?token=`), plus the pipeline's SALVE_MODEL_URL, SALVE_MODEL_KEY_FILE, SALVE_CTX, SALVE_MAX_TOKENS,
SALVE_TTL_SEC, SALVE_SAMPLING, and the ladder's SALVE_DDX (0 = off), SALVE_CALIBRATION, SALVE_MERGE_URL,
SALVE_PANEL (JSON list of {"name", "url", "model"?, "key_file"?}), SALVE_PANEL_TIMEOUT_SEC.
"""
import hmac
import json
import logging
import os
import secrets
import sys
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from salve.pipeline import Pipeline, Settings

log = logging.getLogger("salve")
PAGE = Path(__file__).resolve().parent / "page.html"
LOOPBACK = ("127.0.0.1", "::1", "localhost")


def create_app(pipeline: Pipeline | None = None, token: str | None = None) -> FastAPI:
    app = FastAPI(title="salve", docs_url=None, redoc_url=None)
    pipe = pipeline or Pipeline()
    page = PAGE.read_text()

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
        if body.get("stream"):
            def events():
                try:
                    for ev in pipe.stream(conv, text, mode):
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except Exception as e:
                    log.warning("consult failed: %s", type(e).__name__)
                    yield f"data: {json.dumps({'error': str(e)[:200]})}\n\n"
            return StreamingResponse(events(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        try:
            return pipe.consult(conv, text, mode)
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

    @app.post("/forget")
    async def forget(request: Request):
        body = await request.json()
        return {"forgotten": pipe.forget(str(body.get("conversation") or ""))}

    return app


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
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
    app = create_app(Pipeline(settings), token)
    print(f"salve-server: model {settings.model_url}, history TTL {settings.ttl_sec} s, in memory only")
    if sock:
        Path(sock).unlink(missing_ok=True)
        threading.Thread(target=uvicorn.Server(uvicorn.Config(app, uds=sock, log_level="warning")).run, daemon=True).start()
        print(f"salve-server: also on unix socket {sock}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
