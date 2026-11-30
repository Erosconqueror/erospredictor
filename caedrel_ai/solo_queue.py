"""Resumable public pro-account collection, using the default Riot key only."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import threading
from contextlib import contextmanager
from contextlib import redirect_stdout, redirect_stderr

import requests

from .domain import atomic_json
from .history import History, Record
from .shared import SHARED, load_catalog

ROUTES = {"kr": "asia", "jp1": "asia", "euw1": "europe", "eun1": "europe", "tr1": "europe", "ru": "europe",
          "na1": "americas", "br1": "americas", "la1": "americas", "la2": "americas", "oc1": "sea",
          "vn2": "sea", "sg2": "sea", "tw2": "sea"}
ROLES = {"TOP": 0, "JUNGLE": 1, "MIDDLE": 2, "BOTTOM": 3, "UTILITY": 4}


class Cancelled(Exception):
    pass


class Tee:
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]
    def write(self, value):
        for stream in self.streams:
            stream.write(value)
        return len(value)
    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextmanager
def collector_lock(storage):
    Path(storage).mkdir(parents=True, exist_ok=True)
    with (Path(storage) / "solo_collector.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0"); stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError("A solo queue collector is already running for this storage")
            try:
                yield
            finally:
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def extract(raw, puuid, player, catalog):
    info = raw.get("info", {})
    if (info.get("queueId") != 420 or not isinstance(info.get("gameDuration"), (int, float))
            or info["gameDuration"] < 300 or not isinstance(info.get("gameStartTimestamp"), (int, float))):
        return None
    p = next((p for p in info.get("participants", []) if p.get("puuid") == puuid), None)
    if not p or p.get("teamPosition") not in ROLES or type(p.get("win")) is not bool or p.get("teamId") not in (100, 200):
        return None
    try:
        champion = catalog.resolve(p.get("championId"))
    except ValueError:
        return None
    return Record(raw["metadata"]["matchId"], datetime.fromtimestamp(info["gameStartTimestamp"] / 1000, timezone.utc).isoformat(),
                  "Solo queue", ".".join(info.get("gameVersion", "").split(".")[:2]), "Solo queue",
                  "blue" if p["teamId"] == 100 else "red", ROLES[p["teamPosition"]], player["player_id"],
                  player["player_name"], champion, p["win"])


class Collector:
    def __init__(self, storage, *, target=30, scan_limit=300, player_limit=None):
        self.storage = Path(storage)
        self.storage.mkdir(parents=True, exist_ok=True)
        self.target, self.scan_limit = target, scan_limit
        self.catalog = load_catalog()
        self.bundle = json.loads((self.storage / "current_rosters.json").read_text(encoding="utf-8"))
        players = self.bundle["players"]
        if player_limit:
            players = players[:player_limit]
        self.players = players
        self.stop, self.lock = threading.Event(), threading.RLock()
        self.local = threading.local()
        self.pending_steps = 0
        self.history = History.load(self.storage / "solo_history.json.gz", self.catalog)
        self.db = sqlite3.connect(self.storage / "solo_cache.sqlite", check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS details (match_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        self.db.commit()
        scope = json.dumps([target, scan_limit, [(p['player_id'], p['role'], p['accounts']) for p in players]], sort_keys=True)
        self.scope = hashlib.sha256(scope.encode()).hexdigest()
        path = self.storage / "solo_checkpoint.json"
        self.state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if self.state.get("scope") != self.scope or self.state.get("complete"):
            self.state = dict(scope=self.scope, accounts={}, complete=False, api_profile="default",
                              cutoff_epoch=int(datetime.now(timezone.utc).timestamp()))

    def client(self):
        if not hasattr(self.local, "client"):
            if str(SHARED) not in sys.path:
                sys.path.insert(0, str(SHARED))
            from services.api_keys import get_api_key
            from model.riot import Riot
            key = get_api_key("default")
            if not key:
                raise ValueError("The default Riot key is not configured")
            client = Riot(api_key=key, strict_errors=True, max_rate_retries=5, retry_transient=True)
            def sleep(seconds):
                if self.stop.wait(seconds):
                    raise Cancelled()
            client.rate_limiter.sleeper = sleep
            self.local.client = client
        return self.local.client

    def save(self, force=True):
        with self.lock:
            self.pending_steps += 1
            if not force and self.pending_steps < 10:
                return
            self.history.save(self.storage / "solo_history.json.gz")
            atomic_json(self.storage / "solo_checkpoint.json", self.state)
            self.pending_steps = 0

    def details(self, client, route, mid):
        with self.lock:
            found = self.db.execute("SELECT payload FROM details WHERE match_id=?", (mid,)).fetchone()
        if found:
            return json.loads(found[0])
        raw = client._call(lambda: client.api.match.by_id(route, mid), route)
        # Store only fields needed for player/role evidence, not full Riot payloads.
        info = raw.get("info", {})
        raw = {"metadata": raw.get("metadata", {}),
            "info": {**{k: info.get(k) for k in ("queueId", "gameDuration", "gameStartTimestamp", "gameVersion")},
                     "participants": [{k: p.get(k) for k in ("puuid", "teamPosition", "championId", "win", "teamId")}
                                      for p in info.get("participants", [])]}}
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO details VALUES (?,?)", (mid, json.dumps(raw)))
            self.db.commit()
        return raw

    def resolve(self, player, account):
        if self.stop.is_set():
            raise Cancelled()
        region = account.get("region")
        if region not in ROUTES or str(account.get("riot_id", "")).count("#") != 1:
            return None
        ident = region + ":" + account["riot_id"]
        client = self.client()
        client.cont = "asia" if ROUTES[region] == "sea" else ROUTES[region]
        name, tag = account["riot_id"].split("#")
        resolved = client.get_account(name, tag)
        with self.lock:
            self.state.setdefault("resolution", {})[player["player_id"] + ":" + ident] = "resolved" if resolved else "not_found"
        return (ident, player, region, resolved["puuid"]) if resolved else None

    def account(self, entry):
        if self.stop.is_set():
            raise Cancelled()
        ident, player, region, puuid = entry
        key = player["player_id"] + ":" + ident
        with self.lock:
            state = self.state["accounts"].setdefault(key, dict(offset=0, scanned=0, matched=0, done=False))
            if state["done"]:
                return
        client = self.client()
        client.region, client.cont = region, ROUTES[region]
        print(f"[{region}] {player['player_name']} / role {player['role']}: collecting ({state['matched']}/{self.target}).", flush=True)
        while not self.stop.is_set() and state["scanned"] < self.scan_limit and state["matched"] < self.target:
            ids = client.get_match_ids(puuid, limit=min(100, self.scan_limit - state["scanned"]), start=state["offset"],
                                       end_time=self.state.get("cutoff_epoch"))
            if not ids:
                state["done"] = True
                break
            for mid in ids:
                if self.stop.is_set():
                    raise Cancelled()
                try:
                    record = extract(self.details(client, client.cont, mid), puuid, player, self.catalog)
                except requests.HTTPError as exc:
                    if exc.response.status_code != 404:
                        raise
                    record = None
                with self.lock:
                    if record:
                        self.history.records[record.key] = record
                        if record.role == player["role"]:
                            state["matched"] += 1
                    state["offset"] += 1
                    state["scanned"] += 1
                self.save(force=False)
                if state["matched"] >= self.target or state["scanned"] >= self.scan_limit:
                    break
            if len(ids) < 100:
                state["done"] = True
                break
        if self.stop.is_set():
            raise Cancelled()
        state["done"] = True
        print(f"[{region}] {player['player_name']}: {state['matched']} role games / {state['scanned']} inspected.", flush=True)
        self.save()

    def run(self):
        entries, errors = [], []
        try:
            # Resolve all public claims before attribution, so shared/ambiguous
            # accounts cannot silently be assigned to two different professionals.
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(self.resolve, p, a) for p in self.players for a in p.get("accounts", [])]
                try:
                    for future in as_completed(futures):
                        result = future.result()
                        if result:
                            entries.append(result)
                except BaseException:
                    self.stop.set()
                    raise
            owners = {}
            for _, player, _, puuid in entries:
                owners.setdefault(puuid, set()).add(player["player_id"])
            collisions = {puuid for puuid, players in owners.items() if len(players) > 1}
            contested = set().union(*(owners[p] for p in collisions)) if collisions else set()
            if contested:
                self.history.records = {k: r for k, r in self.history.records.items() if r.player not in contested}
                self.state["accounts"] = {k: v for k, v in self.state["accounts"].items()
                                          if not any(k.startswith(player + ":") for player in contested)}
            entries = list({(p["player_id"], region, puuid): (ident, p, region, puuid)
                            for ident, p, region, puuid in entries if puuid not in collisions}.values())
            print(f"Resolved {len(entries)} accounts; excluded {len(collisions)} ambiguous shared accounts.", flush=True)
            self.state["ambiguous_accounts"] = len(collisions)
            self.state["players_without_public_accounts"] = [p["player_id"] for p in self.players if not p.get("accounts")]
            self.save()
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(self.account, entry) for entry in entries]
                try:
                    for future in as_completed(futures):
                        try:
                            future.result()
                        except Exception as exc:
                            self.stop.set()
                            errors.append(exc)
                except BaseException:
                    self.stop.set()
                    raise
            if errors:
                raise errors[0]
            self.state["complete"] = True
            return len(self.history.records)
        except BaseException:
            self.stop.set()
            raise
        finally:
            self.save()
            self.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=30)
    parser.add_argument("--scan-limit", type=int, default=300)
    parser.add_argument("--player-limit", type=int, help="Optional bounded verification run; omitted collects every listed pro")
    parser.add_argument("--storage", type=Path, default=Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "CaedrelAI")
    args = parser.parse_args()
    if not 1 <= args.target <= 200 or not args.target <= args.scan_limit <= 5000:
        parser.error("Target must be 1–200 and scan-limit between target and 5000")
    if args.player_limit is not None and args.player_limit < 1:
        parser.error("Player limit must be positive")
    try:
        with collector_lock(args.storage):
            with (args.storage / "solo_collector.log").open("a", encoding="utf-8", buffering=1) as log:
                with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                    print(f"Starting default-key collection: target {args.target}, scan limit {args.scan_limit}.", flush=True)
                    count = Collector(args.storage, target=args.target, scan_limit=args.scan_limit, player_limit=args.player_limit).run()
        print(f"Saved {count} solo queue participant records.", flush=True)
    except (KeyboardInterrupt, Cancelled):
        print("Stopped; checkpoint and history kept.", flush=True)
        return 130
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        print(f"Collection stopped ({status or type(exc).__name__}); checkpoint kept. Check default key / network / collector lock.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
