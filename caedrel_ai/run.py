"""Console-free entry point; diagnostics are local to this application."""
from pathlib import Path
import logging
import os
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "CaedrelAI"
    folder.mkdir(parents=True, exist_ok=True)
    # pythonw has no standard streams; shared libraries still print diagnostics.
    with (folder / "app.log").open("a", encoding="utf-8", buffering=1) as stream:
        original_stdout, original_stderr = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = stream
        logging.basicConfig(stream=stream, level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        try:
            from caedrel_ai.application import main as launch
            return launch()
        except Exception:
            logging.exception("Application startup failed")
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f"Startup failed. See {folder / 'app.log'}", "Caedrel AI", 16)
            return 1
        finally:
            logging.shutdown()
            sys.stdout, sys.stderr = original_stdout, original_stderr


if __name__ == "__main__":
    raise SystemExit(main())
