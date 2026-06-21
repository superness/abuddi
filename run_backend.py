"""Frozen-friendly entrypoint for the abuddi backend.

`python -m uvicorn server:app` does not work from a PyInstaller exe, so this
imports the app object and runs uvicorn programmatically.
"""
import argparse
import os


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the abuddi backend")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import uvicorn
    from server import app
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
