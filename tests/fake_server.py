"""A fake OpenAI-compatible chat server for tests: answers from a callable, with llama-server style timings."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeLLM:
    def __init__(self, reply, model="fake-model", stream_chunks=None, status=None, delay=0.0, loading=0, wake=0, health=True, drop=0, props=None):
        self.reply = reply  # (messages, body) -> str
        self.model = model
        self.status = status  # router-style model status ("loaded", "sleeping"); None = a plain server
        self.delay = delay
        self.loading = loading  # the next `loading` /health calls answer 503 "Loading model", and every POST meanwhile
        self.health = health  # False: no /health route, as on servers other than llama-server
        self.wake = wake  # asleep: /health is ok, the first POST answers 503 and starts a load of `wake` health calls
        self.drop = drop  # the next `drop` POSTs close the connection unanswered, as llama-server aborting a failed wake
        self.props = props  # the /props reply of a llama-server; None = no /props route
        self.requests: list[dict] = []
        handler = self._handler()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()

    def _handler(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.endswith("/models"):
                    entry = {"id": fake.model}
                    if fake.status:
                        entry["status"] = {"value": fake.status}
                    self._json({"data": [entry]})
                elif self.path.endswith("/props") and fake.props:
                    self._json(fake.props)
                elif self.path.endswith("/health") and fake.health:
                    if fake.loading:
                        fake.loading -= 1
                        self._loading()
                    else:
                        self._json({"status": "ok"})
                else:
                    self.send_error(404)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n))
                if fake.drop:
                    fake.drop -= 1
                    self.close_connection = True
                    return
                if fake.wake:
                    fake.loading, fake.wake = fake.wake, 0
                if fake.loading:
                    self._loading()
                    return
                fake.requests.append(body)
                if fake.delay:
                    time.sleep(fake.delay)
                text = fake.reply(body["messages"], body)
                finish, logprobs = "stop", None
                if isinstance(text, tuple):
                    text, finish = text
                elif isinstance(text, dict):  # {"content", "logprobs"?, "finish"?}
                    text, finish, logprobs = text["content"], text.get("finish", "stop"), text.get("logprobs")
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for i in range(0, len(text), 7):
                        chunk = {"model": fake.model, "choices": [{"delta": {"content": text[i:i + 7]}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    last = {"model": fake.model, "choices": [{"delta": {}, "finish_reason": finish}],
                            "timings": {"predicted_n": len(text.split()), "predicted_per_second": 30.0}}
                    self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())
                    return
                choice = {"message": {"role": "assistant", "content": text}, "finish_reason": finish}
                if logprobs is not None:
                    choice["logprobs"] = logprobs
                self._json({"choices": [choice],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                            "timings": {"prompt_n": 100, "predicted_n": 50, "prompt_ms": 120.0,
                                        "prompt_per_second": 800.0, "predicted_per_second": 30.0}})

            def _loading(self):
                data = json.dumps({"error": {"message": "Loading model", "type": "unavailable_error", "code": 503}}).encode()
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _json(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return H
