"""Call a running ReID-Gate API using the Python standard library."""

import argparse
import json
import mimetypes
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    commands = parser.add_subparsers(dest="command", required=True)
    decide = commands.add_parser("decide")
    decide.add_argument("payload", help="JSON request body")
    reid = commands.add_parser("reid")
    reid.add_argument("image", type=Path)
    simulation = commands.add_parser("simulate")
    simulation.add_argument("scenario")
    commands.add_parser("status")
    commands.add_parser("events")
    args = parser.parse_args()

    endpoint = args.command
    data, headers, method = None, {}, "GET"
    if endpoint == "decide":
        data = args.payload.encode()
        headers = {"Content-Type": "application/json"}
        method = "POST"
    elif endpoint == "reid":
        boundary = uuid4().hex
        media = mimetypes.guess_type(args.image.name)[0] or "application/octet-stream"
        data = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
                f'filename="upload"\r\nContent-Type: {media}\r\n\r\n').encode()
        data += args.image.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        method = "POST"
    elif endpoint == "simulate":
        endpoint += "/" + quote(args.scenario, safe="")
        method = "POST"
    request = Request(f"{args.url.rstrip('/')}/{endpoint}", data=data, headers=headers, method=method)
    started = perf_counter()
    try:
        with urlopen(request, timeout=15) as response:
            body = json.load(response)
    except HTTPError as exc:
        parser.exit(1, f"HTTP {exc.code}: {exc.read().decode(errors='replace')}\n")
    except URLError as exc:
        parser.exit(1, f"Could not reach ReID-Gate: {exc.reason}\n")
    print(json.dumps(body, indent=2))
    print(f"Round trip: {(perf_counter() - started) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
