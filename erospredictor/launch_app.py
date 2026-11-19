"""Console-free app bootstrap; updater and GUI share one process lifetime."""
import ctypes
import os
from pathlib import Path
import sys
import traceback


def main():
    app_dir = Path(__file__).resolve().parent
    os.chdir(app_dir)
    sys.path.insert(0, str(app_dir))
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    from services.client_settings import settings_path
    log_dir = settings_path().parent
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "app.log").open("w", encoding="utf-8", buffering=1) as log:
        sys.stdout = sys.stderr = log
        try:
            if "--no-update" not in sys.argv:
                from services.updater import update_files
                update_files()
            from erospredictor import run_predictor
            run_predictor()
        except Exception:
            traceback.print_exc()
            ctypes.windll.user32.MessageBoxW(None, "Startup failed. Details: " + str(log_dir / "app.log"), "Erospredictor", 16)
            return 1
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
