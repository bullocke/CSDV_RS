"""csdv_core.recovery.serve: a local web server that answers byte ranges.

The release tables (DuckDB over HTTP) and the patch outlines of the page
(FlatGeobuf, read by map window) are read in parts, with ``Range`` requests.
Python's own ``http.server`` ignores them, so this module adds them. It is
for looking at a release and its page on the laptop before they go to a web
server. It is not a production server.

Inputs: a folder and a port. Outputs: the folder over HTTP on localhost.
"""

from __future__ import annotations

import logging
import os
import re
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["RangeHandler", "make_server", "serve"]

_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


class RangeHandler(SimpleHTTPRequestHandler):
    """Static files with single byte ranges and open cross-origin reads."""

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Access-Control-Expose-Headers", "Content-Range, Content-Length"
        )
        super().end_headers()

    def send_head(self) -> Any:
        header = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        match = _RANGE.match(header.strip()) if header else None
        if match is None or not path.is_file():
            self._range = None
            return super().send_head()
        size = path.stat().st_size
        first, last = match.groups()
        if first == "":
            start, end = max(size - int(last), 0), size - 1
        else:
            start, end = int(first), min(int(last), size - 1) if last else size - 1
        if start >= size or start > end:
            self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            return None
        handle = path.open("rb")
        handle.seek(start)
        self._range = (start, end)
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Last-Modified", self.date_time_string(os.path.getmtime(path)))
        self.end_headers()
        return handle

    def copyfile(self, source: Any, outputfile: Any) -> None:
        span = getattr(self, "_range", None)
        if span is None:
            super().copyfile(source, outputfile)
            return
        left = span[1] - span[0] + 1
        while left > 0:
            chunk = source.read(min(left, 1 << 16))
            if not chunk:
                break
            outputfile.write(chunk)
            left -= len(chunk)

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("%s %s", self.address_string(), format % args)


def make_server(folder: Path | str, port: int = 0) -> ThreadingHTTPServer:
    """A server for ``folder`` on localhost. Port 0 takes a free port."""
    handler = partial(RangeHandler, directory=str(Path(folder).resolve()))
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def serve(folder: Path | str, port: int = 8765) -> None:
    """Serve ``folder`` on localhost until interrupted."""
    server = make_server(folder, port)
    logger.info("Serving %s at http://127.0.0.1:%d/", folder, server.server_address[1])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopped")
    finally:
        server.server_close()
