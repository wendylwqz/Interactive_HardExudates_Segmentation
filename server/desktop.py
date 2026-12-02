"""App-owned loopback worker. Standard input stays open for the life of the Mac app."""

import argparse
import asyncio
import os
from pathlib import Path
import sys

import uvicorn

from .app import create_app
from .archive import DEFAULT_ARCHIVE


async def run(args):
    token = os.environ["EX_SERVER_TOKEN"]
    if not token:
        raise ValueError("The desktop worker requires a per-launch token.")

    def load_engine():
        from inference.session import InferenceEngine
        return InferenceEngine(args.vgg, args.ritm, device="cpu")

    class DesktopServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started:
                port = self.servers[0].sockets[0].getsockname()[1]
                temp = args.ready_file.with_suffix(".tmp")
                temp.write_text(str(port))
                temp.replace(args.ready_file)

    app = create_app(load_engine, database=args.database, token=token)
    server = DesktopServer(uvicorn.Config(app, host="127.0.0.1", port=0, access_log=False,
                                          limit_concurrency=32))
    loop = asyncio.get_running_loop()
    fd = sys.stdin.fileno()

    def parent_closed():
        if not os.read(fd, 1):
            loop.remove_reader(fd)
            server.should_exit = True

    loop.add_reader(fd, parent_closed)
    try:
        await server.serve()
    finally:
        loop.remove_reader(fd)
        args.ready_file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vgg", type=Path, required=True)
    parser.add_argument("--ritm", type=Path, required=True)
    parser.add_argument("--database", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--ready-file", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
