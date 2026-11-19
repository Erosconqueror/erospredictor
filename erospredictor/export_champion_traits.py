"""Refresh experimental observations without fitting or changing winrate models."""

import argparse
from pathlib import Path
import configs
from model.data_manager import DataManager
from services.champion_traits import export_observations, DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", nargs="+", help="Explicit patch window; otherwise latest five patches with observations")
    args = parser.parse_args()
    db = DataManager(True)
    try:
        patches = args.patches if args.patches is not None else (db.get_trait_patches()[-5:] or configs.ALLOWED_PATCHES)
        report = {}
        export_observations(db, patches, DATA / "champion_trait_observations.json", report=report)
        print("Experimental champion observations exported; model files unchanged.")
        print(f"Patches: {', '.join(report['patches'])}; aggregate rows: {report['rows']}; new 23/34-minute samples: {report['phase_samples']}")
        if not report['phase_samples']:
            print("No new 23/34-minute WR measurements. Export cannot reconstruct these from old 20/30-minute bins. Restart collectors with current code, then export again.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
