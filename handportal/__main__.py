import argparse
import sys
import traceback

from handportal import __version__


def show_error(text):
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "Hand Portal", 0x10)
    else:
        print(text, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(prog="handportal", description="Hand tracked webcam effects")
    parser.add_argument("--video", help="use a video file instead of the webcam")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args()
    try:
        from handportal.app import App

        App(video=args.video).run()
    except Exception:
        show_error(traceback.format_exc(limit=4))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
