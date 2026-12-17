"""Local deterministic event order. Wall-clock intervals depend on the OS."""

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Stream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        case = body["messages"][0]["content"]
        if case == "error":
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def emit(data):
            raw = data if isinstance(data, str) else json.dumps(data)
            self.wfile.write(f"data: {raw}\n\n".encode())
            self.wfile.flush()

        if case == "malformed":
            emit("{")
            return
        for field, text in [
            ("role", "assistant"),
            ("reasoning_content", "x"),
            ("content", "" if case == "hidden" else "ok"),
        ]:
            time.sleep(0.008)
            emit({"choices": [{"delta": {field: text}}]})
        if case == "broken":
            return
        time.sleep(0.008)
        emit({"choices": [], "usage": {"completion_tokens": 1 if case == "hidden" else 2}})
        emit("[DONE]")


class LocalServer(ThreadingHTTPServer):
    request_queue_size = 64


@contextmanager
def serve():
    with LocalServer(("127.0.0.1", 0), Stream) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        finally:
            server.shutdown()
            thread.join()
