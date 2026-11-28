"""medic-server: POST /consult, GET /health, GET / (the chat page). Needs only the model server's URL and key file.

Env: MEDIC_HOST (127.0.0.1), MEDIC_PORT (8766), MEDIC_SOCKET (optional Unix socket served as well),
MEDIC_TOKEN_FILE (required when MEDIC_HOST is not loopback: every request needs `Authorization: Bearer <token>`
or `?token=`), plus the pipeline's MEDIC_MODEL_URL, MEDIC_MODEL_KEY_FILE, MEDIC_CTX, MEDIC_MAX_TOKENS,
MEDIC_TTL_SEC, MEDIC_SAMPLING.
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

from medic.pipeline import Pipeline, Settings

log = logging.getLogger("medic")
PAGE = Path(__file__).resolve().parent / "page.html"
LOOPBACK = ("127.0.0.1", "::1", "localhost")


def create_app(pipeline: Pipeline | None = None, token: str | None = None) -> FastAPI:
    app = FastAPI(title="medic", docs_url=None, redoc_url=None)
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

    @app.post("/consult")
    async def consult(request: Request):
        body = await request.json()
        text = (body.get("text") or "").strip()
        conv = str(body.get("conversation") or "")
        if not text or not conv:
            raise HTTPException(400, "conversation and text are required")
        if body.get("stream"):
            def events():
                try:
                    for ev in pipe.stream(conv, text):
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except Exception as e:
                    log.warning("consult failed: %s", type(e).__name__)
                    yield f"data: {json.dumps({'error': str(e)[:200]})}\n\n"
            return StreamingResponse(events(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        try:
            return pipe.consult(conv, text)
        except Exception as e:
            log.warning("consult failed: %s", type(e).__name__)
            raise HTTPException(502, str(e)[:200])

    @app.post("/forget")
    async def forget(request: Request):
        body = await request.json()
        return {"forgotten": pipe.forget(str(body.get("conversation") or ""))}

    return app


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    host = os.environ.get("MEDIC_HOST", "127.0.0.1")
    port = int(os.environ.get("MEDIC_PORT", "8766"))
    sock = os.environ.get("MEDIC_SOCKET")
    token_file = os.environ.get("MEDIC_TOKEN_FILE")
    token = None
    if host not in LOOPBACK or sock:
        if not token_file:
            print(f"medic-server: bound to {host or 'socket'}: this is health data on a shared machine; "
                  "set MEDIC_TOKEN_FILE (a file with a random token) to require it on every request", file=sys.stderr)
            return 2
        p = Path(os.path.expanduser(token_file))
        if not p.exists():
            p.write_text(secrets.token_hex(24))
            p.chmod(0o600)
        token = p.read_text().strip()
        print(f"medic-server: a token from {token_file} is required on every request, the page included")
    settings = Settings()
    app = create_app(Pipeline(settings), token)
    print(f"medic-server: model {settings.model_url}, history TTL {settings.ttl_sec} s, in memory only")
    if sock:
        Path(sock).unlink(missing_ok=True)
        threading.Thread(target=uvicorn.Server(uvicorn.Config(app, uds=sock, log_level="warning")).run, daemon=True).start()
        print(f"medic-server: also on unix socket {sock}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
