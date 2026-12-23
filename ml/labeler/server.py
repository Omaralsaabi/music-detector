"""The labeller's local server: serves the page, the clips and their audio, and saves labels.

    cd ml && uv run python -m labeler.server            # then open http://localhost:8765

Options: --data DIR (default ml/data/labeling), --model DIR (default .models/music-detector),
--port N. It listens on localhost only. Labels are saved on every change, to
<data>/clips/<id>/labels.json.
"""
import argparse
import json
import mimetypes
import os
import re
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import clips

STATIC = Path(__file__).resolve().parent / "static"
CLIP_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


class Jobs:
    """Clips being added in the background, one batch at a time, with a log the page polls."""

    def __init__(self, data: Path, model: Path):
        self.data, self.model = data, model
        self.lock = threading.Lock()
        self.lines: list[str] = []
        self.running = False

    def log(self, line: str):
        with self.lock:
            self.lines.append(f"{time.strftime('%H:%M:%S')} {line}")
            self.lines = self.lines[-200:]

    def start(self, request: dict) -> bool:
        with self.lock:
            if self.running:
                return False
            self.running = True
        thread = threading.Thread(target=self._run, args=(request,), daemon=True)
        thread.start()
        return True

    def _run(self, request: dict):
        try:
            sources = [line for line in request.get("sources", "").splitlines() if line.strip()]
            self.log(f"adding {len(sources)} source(s)")
            added = clips.add_sources(sources, self.data, float(request.get("minutes", 5)),
                                      int(request.get("excerpts", 2)), request.get("language", ""),
                                      request.get("genre", ""), self.model, self.log)
            self.log(f"done: {len(added)} new clip(s)")
        except Exception as error:
            self.log(f"failed: {error}")
        finally:
            with self.lock:
                self.running = False

    def status(self) -> dict:
        with self.lock:
            return {"running": self.running, "lines": list(self.lines)}


def make_handler(data: Path, jobs: Jobs):
    clips_dir = data / "clips"

    class Handler(BaseHTTPRequestHandler):
        server_version = "MusiclessLabeller/1"

        def log_message(self, format, *args):  # quiet: the page shows what matters
            pass

        # MARK: Routing

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if path.startswith("/static/"):
                target = (STATIC / path[len("/static/"):]).resolve()
                if STATIC in target.parents and target.is_file():
                    return self._file(target)
                return self._error(HTTPStatus.NOT_FOUND)
            if path == "/api/clips":
                return self._json(self._list())
            if path == "/api/jobs":
                return self._json(jobs.status())
            match = re.match(r"^/api/clips/([^/]+)(/spec|/audio)?$", path)
            if match and CLIP_ID.match(match.group(1)):
                folder = clips_dir / match.group(1)
                if not (folder / "meta.json").exists():
                    return self._error(HTTPStatus.NOT_FOUND)
                if match.group(2) == "/spec":
                    return self._file(folder / "spec.u8", "application/octet-stream")
                if match.group(2) == "/audio":
                    return self._file(folder / "audio.m4a", "audio/mp4")
                return self._json({
                    "meta": json.loads((folder / "meta.json").read_text()),
                    "pred": json.loads((folder / "pred.json").read_text()) if (folder / "pred.json").exists() else None,
                    "labels": self._labels(folder),
                })
            return self._error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length") or 0)
            if length > 5_000_000:
                return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._error(HTTPStatus.BAD_REQUEST)
            if path == "/api/jobs":
                started = jobs.start(body)
                return self._json({"started": started}, HTTPStatus.ACCEPTED if started else HTTPStatus.CONFLICT)
            match = re.match(r"^/api/clips/([^/]+)/labels$", path)
            if match and CLIP_ID.match(match.group(1)) and (clips_dir / match.group(1) / "meta.json").exists():
                labels = self._clean(body)
                labels["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                self._write(clips_dir / match.group(1) / "labels.json", labels)
                return self._json({"saved": labels["updated"]})
            return self._error(HTTPStatus.NOT_FOUND)

        # MARK: Data

        def _list(self):
            items = []
            for folder in sorted(clips_dir.glob("*/meta.json")):
                meta = json.loads(folder.read_text())
                labels = self._labels(folder.parent)
                items.append({"id": meta["id"], "title": meta["source"].get("title", ""),
                              "duration": meta["source"].get("duration", 0), "start": meta["source"].get("start", 0),
                              "language": labels.get("language") or meta.get("language", ""),
                              "genre": labels.get("genre") or meta.get("genre", ""),
                              "status": labels.get("status", "new"), "regions": len(labels.get("regions", [])),
                              "coverage": labels.get("coverage", 0), "added": meta.get("added", "")})
            items.sort(key=lambda item: (item["added"], item["id"]))
            return {"clips": items, "genres": clips.GENRES}

        def _labels(self, folder: Path) -> dict:
            path = folder / "labels.json"
            return json.loads(path.read_text()) if path.exists() else {"regions": [], "status": "new"}

        @staticmethod
        def _clean(body: dict) -> dict:
            regions = []
            for region in body.get("regions", []):
                start, end = float(region.get("start", 0)), float(region.get("end", 0))
                kind = region.get("label")
                if end > start and kind in ("music", "singing", "unsure"):
                    regions.append({"start": round(start, 3), "end": round(end, 3), "label": kind})
            regions.sort(key=lambda r: r["start"])
            status = body.get("status") if body.get("status") in ("new", "in-progress", "done", "skipped") else "in-progress"
            return {"regions": regions, "status": status, "notes": str(body.get("notes", ""))[:4000],
                    "language": str(body.get("language", ""))[:16], "genre": str(body.get("genre", ""))[:32],
                    "annotator": str(body.get("annotator", ""))[:64],
                    "coverage": max(0.0, min(1.0, float(body.get("coverage", 0)))),
                    "listened": [int(bool(x)) for x in body.get("listened", [])][:20000]}

        @staticmethod
        def _write(path: Path, value: dict):
            # Atomic: a crash mid-write never leaves half a file.
            descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".labels-")
            with os.fdopen(descriptor, "w") as file:
                json.dump(value, file, ensure_ascii=False, indent=1)
            os.replace(temporary, path)

        # MARK: Responses

        def _json(self, value, status=HTTPStatus.OK):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status):
            self._json({"error": status.phrase}, status)

        def _file(self, path: Path, content_type: str | None = None):
            """A file, with byte ranges: audio elements seek with Range requests."""
            if not path.is_file():
                return self._error(HTTPStatus.NOT_FOUND)
            size = path.stat().st_size
            content_type = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            start, end = 0, size - 1
            ranged = self.headers.get("Range")
            if ranged:
                match = re.match(r"bytes=(\d*)-(\d*)", ranged)
                if not match or (not match.group(1) and not match.group(2)):
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                if match.group(1):
                    start = int(match.group(1))
                    end = int(match.group(2)) if match.group(2) else size - 1
                else:
                    start = max(0, size - int(match.group(2)))
                end = min(end, size - 1)
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(HTTPStatus.PARTIAL_CONTENT if ranged else HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "no-cache")
            if ranged:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as file:
                file.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = file.read(min(remaining, 1 << 16))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    remaining -= len(chunk)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(clips.DEFAULT_DATA))
    parser.add_argument("--model", default=str(clips.DEFAULT_MODEL))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    data = Path(args.data)
    (data / "clips").mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(data, Jobs(data, Path(args.model))))
    print(f"Musicless labeller: http://localhost:{args.port}  (data: {data})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
