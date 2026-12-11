"""Call /recognize or /decide on a running Face Door API."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("recognize").add_argument("image", type=Path)
    decide = commands.add_parser("decide")
    decide.add_argument("distance", type=float)
    decide.add_argument("--image", type=Path)
    args = parser.parse_args()
    data = {"distance": args.distance} if args.command == "decide" else None
    url = f"{args.url.rstrip('/')}/{args.command}"
    started = perf_counter()
    try:
        if args.image:
            with args.image.open("rb") as source:
                response = requests.post(url, files={"image": source}, data=data, timeout=15)
        else:
            response = requests.post(url, data=data, timeout=15)
        print(json.dumps(response.json(), indent=2))
        response.raise_for_status()
    except (OSError, ValueError, requests.RequestException) as error:
        parser.exit(1, f"Request failed: {error}\n")
    print(f"Round trip: {(perf_counter() - started) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
