"""Read-only boundary to the existing artifacts; no database or updater process."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "erospredictor"
TIERS = ("MIXED", "DIAMOND", "MASTER", "GRANDMASTER", "CHALLENGER", "EMERALD", "PLATINUM", "GOLD", "SILVER", "BRONZE", "IRON")


def load_catalog():
    from .history import Catalog
    return Catalog.load(SHARED / "data")


def load_roles():
    path = SHARED / "data/champion_roles.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("version") == 1 and isinstance(value.get("tiers"), dict):
            return value
    except (OSError, ValueError, TypeError):
        pass
    return {}


class SharedModels:
    def __init__(self, catalog, tier="MIXED"):
        # Only this standalone process uses the shared module namespace/cwd.
        import os
        os.chdir(SHARED)
        if str(SHARED) not in sys.path:
            sys.path.insert(0, str(SHARED))
        import torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        from model.data_manager import DataManager
        from model.statistical import StatisticalModel
        from model.core_model import CoreModel
        self.catalog, self.tier = catalog, tier
        stats = StatisticalModel(DataManager(dev_mode=False))
        if not stats.load_cache():
            raise ValueError("Train/export the shared statistical cache first")
        self.core = CoreModel(stats)
        meta = stats.db.load_meta_champs()
        if meta:
            self.core.load_meta_data(meta)
        self.select(tier)

    def select(self, tier):
        if tier not in TIERS:
            raise ValueError("Unknown model tier")
        self.core.load_models(tier)
        errors = dict(self.core.load_errors)
        if errors:
            raise ValueError("Shared model files are incomplete: " + "; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.tier = tier

    def strengths(self):
        interactions = self.core.stat_model.interactions
        result = {}
        if interactions is not None:
            for champion, index in self.catalog.indices.items():
                for role in range(5):
                    row = interactions.baseline(self.tier, index, role)
                    if row:
                        result[champion, role] = row["winrate"], row["matches"]
        return result

    def evaluate(self, blue, red):
        if len(blue) != 5 or len(red) != 5 or any(c not in self.catalog for c in blue + red):
            raise ValueError("Ten known role-ordered champions are required")
        b = [self.catalog.indices[c] for c in blue]
        r = [self.catalog.indices[c] for c in red]
        value = self.core.predict_match(self.tier, b, r)["blue_win_prob"]
        if self.core.load_errors:
            raise ValueError("Shared model inference failed: " + str(self.core.load_errors))
        return value
