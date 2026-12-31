"""Probe the listener configured on the Linux image's KVCue entrypoint."""

import argparse
import http.client
from pathlib import Path


def serve_port(cmdline):
    args = cmdline.decode().split("\0")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--port", type=int, default=8787)
    options, _ = parser.parse_known_args(args[args.index("serve") + 1 :])
    return options.port


def main():
    port = serve_port(Path("/proc/1/cmdline").read_bytes())
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        client.request("GET", "/healthz")
        response = client.getresponse()
        return int(response.status != 200 or response.read(3) != b"ok")
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
