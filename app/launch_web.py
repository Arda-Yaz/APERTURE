"""Start the local web workspace and open the browser after binding."""

import argparse
from pathlib import Path
import webbrowser


ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        parser.error("Frontend build missing. Follow docs/INSTALLATION.md.")

    try:
        import uvicorn
    except ModuleNotFoundError:
        parser.error("Install the Python dependencies from requirements.txt.")

    class WorkspaceServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started and not args.no_browser:
                webbrowser.open(f"http://{HOST}:{args.port}/")

    server = WorkspaceServer(uvicorn.Config("web_api:app", host=HOST, port=args.port))
    server.run()
    return 0 if server.started else 1


if __name__ == "__main__":
    raise SystemExit(main())
