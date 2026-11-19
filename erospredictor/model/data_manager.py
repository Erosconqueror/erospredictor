import json
import psycopg2
import os
import configs as cfg
from pathlib import Path

class DataManager:
    """Handles PostgreSQL database operations and static JSON parsing."""

    def __init__(self, dev_mode: bool = False ):
        if dev_mode:
            self.conn = psycopg2.connect(
                dbname=getattr(cfg, 'DB_NAME', 'erospredictor'),
                user=getattr(cfg, 'DB_USER', 'postgres'),
                password=getattr(cfg, 'DB_PASS', 'Eros'),
                host=getattr(cfg, 'DB_HOST', 'localhost'),
                port=getattr(cfg, 'DB_PORT', '5432')
            )
            self._init_tables()
        else:
            self.conn = None
            self.cur = None

    def _init_tables(self):
        """Creates the necessary schema if it does not exist."""
        with self.conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(1843271001)")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS matches (
                    match_id VARCHAR(50) PRIMARY KEY,
                    region VARCHAR(20),
                    tier VARCHAR(20),
                    patch VARCHAR(20),
                    blue_win BOOLEAN,
                    blue_team INTEGER[],
                    red_team INTEGER[],
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            from services.trait_store import SCHEMA
            cur.execute(SCHEMA)
        self.conn.commit()

    def save_match(self, match_id: str, region: str, data: dict) -> bool:
        """Inserts a single match record into the database."""
        if not data:
            return False
            
        with self.conn, self.conn.cursor() as cur:
            cur.execute("""
                INSERT INTO matches (match_id, region, tier, patch, blue_win, blue_team, red_team)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (match_id) DO NOTHING;
            """, (
                match_id, 
                region, 
                data.get("tier", "UNKNOWN"),
                data.get("patch", "UNKNOWN"), 
                data.get("blue_win"),
                data.get("blue_team"),
                data.get("red_team")
            ))
            inserted = cur.rowcount > 0
            if inserted:
                from services.trait_store import save_observations
                save_observations(cur, data, region)
        return inserted

    def get_trait_aggregates(self, patches, tiers=None, region=None):
        from services.trait_store import read_observations
        return read_observations(self.conn, patches, tiers, region)

    def get_trait_patches(self):
        import re
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT DISTINCT patch FROM champion_trait_aggregates WHERE version = 1")
            patches = [row[0] for row in cursor.fetchall() if re.fullmatch(r"\d+\.\d+", row[0])]
        return sorted(patches, key=lambda patch: tuple(map(int, patch.split('.'))))

    def get_match(self, match_id: str) -> dict:
        """Retrieves a single match record by ID."""
        with self.conn.cursor() as cur:
            cur.execute("""
                SELECT region, patch, tier, blue_win, blue_team, red_team 
                FROM matches WHERE match_id = %s;
            """, (match_id,))
            row = cur.fetchone()
            
            if row:
                return {
                    "region": row[0], "patch": row[1], "tier": row[2],
                    "blue_win": row[3], "blue_team": row[4], "red_team": row[5]
                }
        return None
    
    def get_all_match_ids(self) -> list:
        """Returns a list of all stored match IDs."""
        with self.conn.cursor() as cur:
            cur.execute("SELECT match_id FROM matches;")
            return [row[0] for row in cur.fetchall()]

    def get_all_matches(self, patches=None, tiers=None, region=None) -> list:
        """Returns a list of dictionaries containing all stored matches."""
        with self.conn.cursor() as cur:
            query = """
                SELECT match_id, region, patch, tier, blue_win, blue_team, red_team 
                FROM matches
            """
            conditions, params = [], []
            if patches is not None:
                conditions.append("patch = ANY(%s)")
                params.append(list(patches))
            if tiers is not None:
                conditions.append("tier = ANY(%s)")
                params.append(list(tiers))
            if region is not None:
                conditions.append("region = %s")
                params.append(region)
            if conditions:
                query += " WHERE " + " AND ".join(conditions)
            cur.execute(query, tuple(params))
            
            return [{
                "match_id": r[0], "region": r[1], "patch": r[2], "tier": r[3],
                "blue_win": r[4], "blue_team": r[5], "red_team": r[6]
            } for r in cur.fetchall()]

    def get_champindex_by_id(self, champ_id: int) -> int:
        """Maps a Riot champion ID to an internal neural network index."""
        mapping = self.get_champion_mapping()
        val = mapping.get(str(champ_id))
        return int(val) if val is not None else None
        
    def get_champion_names(self) -> dict:
        """Loads the mapping between internal indices and champion names."""
        names = self.load_json(cfg.CHAMPION_NAMES_PATH)
        return {int(k): v for k, v in names.items()} if names else {}
        
    def load_json(self, path: str) -> dict:
        """General json loader"""
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_json(self, data: dict, path: str):
        """General json saver"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def get_champion_mapping(self) -> dict:
        """Loads the mapping between Riot champion IDs and internal indices."""
        mapping = self.load_json(cfg.CHAMPION_DATA_PATH)
        return mapping if mapping else {}

    def load_meta_champs(self, path: str = "data/meta_champs.json") -> dict:
        """Loads the meta champion data from a JSON file."""
        return self.load_json(path)

    def save_meta_champs(self, meta_data: dict, path: str = "data/meta_champs.json"):
        """"Saves the meta champion data to a JSON file."""
        self.save_json(meta_data, path)

    def load_stats_cache(self, path: str = "data/stats_cache.json") -> dict:
        """"Loads the stats cache data from a JSON file."""
        return self.load_json(path)

    def save_stats_cache(self, stats_data: dict, path: str = "data/stats_cache.json"):
        """Saves the stats cache data to a JSON file."""
        self.save_json(stats_data, path)

    def close(self):
        """Closes the active database connection."""
        if self.conn:
            self.conn.close()
