import argparse
import sys

from . import __version__, window


def main() -> int:
    options = argparse.ArgumentParser(prog="stocker", description="Long-term investing companion")
    options.add_argument("--version", action="version", version=__version__)
    options.add_argument("--self-check", action="store_true", help="start without a window and report")
    options.add_argument("--show", choices=("window", "edge", "browser"), help="how to open the page")
    chosen = options.parse_args()
    return window.self_check() if chosen.self_check else window.run(chosen.show)


if __name__ == "__main__":
    sys.exit(main())
