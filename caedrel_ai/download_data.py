"""Public Leaguepedia -> existing Caedrel AI import format; no Riot key needed.

Download only major domestic leagues and MSI/Worlds/First Stand. Current roster
rows are fetched separately: a latest played roster is not a current contract.
Account names remain source claims until a user checks them; no guessed tags.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
import argparse
import csv
import html
import json
import math
from pathlib import Path
import re
import shutil
import time
from email.utils import parsedate_to_datetime

import requests

from .domain import atomic_json
from .history import ROLE_ALIASES, History, Record, parse_row, timestamp
from .shared import load_catalog

API = "https://lol.fandom.com/api.php"
SOURCE = "https://lol.fandom.com/wiki/Help:Leaguepedia_API"
LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"
LEAGUES = (
    "LoL Champions Korea", "Tencent LoL Pro League", "LoL EMEA Championship",
    "League of Legends Championship Series", "League of Legends Championship Pacific",
    "Circuit Brazilian League of Legends", "League of Legends Championship of The Americas",
    "League of Legends Championship of The Americas North",
    "League of Legends Championship of The Americas South",
    "Mid-Season Invitational", "World Championship", "First Stand",
)
FIELDS = ("game_id", "date", "event", "patch", "team", "side", "role", "player_id", "player_name", "champion", "win")
MATCH_FIELDS = ("SP.GameId=game_id,SP.DateTime_UTC=date,SP.OverviewPage=event,SG.Patch=patch,"
                "SP.Team=team,SP.Side=side,SP.Role=role,SP.Link=player_page,SP.Name=player_name,"
                "SP.Champion=champion,SP.PlayerWin=win,T.League=league")
GROUP_FIELDS = ("SP.GameId=game_id,SP.DateTime_UTC=date,SP.OverviewPage=event,SG.Patch=patch,"
                "SP.Team=team,SP.Side=side,T.League=league,"
                "GROUP_CONCAT(CONCAT(SP.Role,'~',SP.Link,'~',SP.Name,'~',SP.Champion,'~',SP.PlayerWin))=participants")


def quoted(value):
    return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def retry_delay(response, attempt):
    fallback = 60 * (attempt + 1) if response.status_code == 429 else 2 ** (attempt + 1)
    value = response.headers.get("Retry-After", "")
    try:
        delay = float(value)
    except (ValueError, TypeError):
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            delay = fallback
    return max(fallback, delay) if math.isfinite(delay) else fallback


class CargoClient:
    def __init__(self, session=None, *, sleeper=time.sleep, logger=print):
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "CaedrelAI/0.1 (local public esports research)"})
        self.sleep, self.log = sleeper, logger

    def query(self, **parameters):
        action = parameters.pop("_action", "cargoquery")
        if action not in ("cargoquery", "query"):
            raise ValueError("Unsupported read action")
        for attempt in range(5):
            self.sleep(10.1 if action == "cargoquery" else 1.05)
            try:
                response = self.session.get(API, params=dict(action=action, format="json", **parameters), timeout=(10, 30))
                if response.status_code == 429 or response.status_code >= 500:
                    delay = retry_delay(response, attempt)
                    self.log(f"Leaguepedia HTTP {response.status_code}; retry in {delay:.0f}s.", flush=True)
                    while delay > 0:
                        pause = min(delay, 15)
                        self.sleep(pause)
                        delay -= pause
                    continue
                response.raise_for_status()
                document = response.json()
                if isinstance(document, dict) and document.get("error", {}).get("code") in ("ratelimited", "maxlag"):
                    delay = max(60 * (attempt + 1), retry_delay(response, attempt))
                    self.log(f"Leaguepedia rate limit; waiting {delay:.0f}s before retrying this page.", flush=True)
                    while delay > 0:
                        pause = min(delay, 15)
                        self.sleep(pause)
                        delay -= pause
                    continue
                if action == "query" and isinstance(document, dict) and "query" in document:
                    return document["query"]
                if not isinstance(document, dict) or not isinstance(document.get("cargoquery"), list):
                    raise ValueError("Leaguepedia query failed: " + str(document.get("error", document) if isinstance(document, dict) else document)[:500])
                return [entry["title"] for entry in document["cargoquery"]]
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 4:
                    raise
                self.log("Leaguepedia connection interrupted; retrying this page.", flush=True)
                self.sleep(2 ** (attempt + 1))
        raise RuntimeError("Leaguepedia is still busy; previous output files were kept")

    def resolve_pages(self, titles):
        aliases = {}
        titles = sorted(set(titles))
        for start in range(0, len(titles), 50):
            chunk = titles[start:start + 50]
            doc = self.query(_action="query", titles="|".join(chunk), redirects=1, formatversion=2)
            edges = {row["from"]: row["to"] for key in ("normalized", "redirects") for row in doc.get(key, [])}
            existing = {row["title"] for row in doc.get("pages", []) if not row.get("missing", False)}
            for title in chunk:
                canonical, seen = title, set()
                while canonical in edges and canonical not in seen:
                    seen.add(canonical)
                    canonical = edges[canonical]
                if canonical in existing and canonical != title:
                    aliases["leaguepedia:" + title] = "leaguepedia:" + canonical
            self.log(f"Verified canonical player pages: {min(start + 50, len(titles))}/{len(titles)}.", flush=True)
        return aliases


def normalize_record(row, catalog):
    row = {key: html.unescape(value) if isinstance(value, str) else value for key, value in row.items()}
    side = {"1": "blue", "2": "red", "blue": "blue", "red": "red"}.get(str(row.get("side", "")).lower())
    result = str(row.get("win", "")).casefold()
    if side is None or result not in ("yes", "no", "1", "0") or not row.get("player_page"):
        raise ValueError("Missing side, result or canonical player page")
    value = dict(row, game_id="leaguepedia:" + row["game_id"], side=side,
                 player_id="leaguepedia:" + row["player_page"], win=result in ("yes", "1"))
    value["date"] = timestamp(value["date"]).isoformat()
    return parse_row(value, catalog)


def complete_games(records):
    games = defaultdict(dict)
    for record in records:
        games[record.game_id][record.side, record.role] = record
    valid, rejected = [], []
    expected = {(side, role) for side in ("blue", "red") for role in range(5)}
    for game_id, rows in games.items():
        values = list(rows.values())
        valid_sides = all(len({r.team for r in values if r.side == side}) == 1
                          and len({r.win for r in values if r.side == side}) == 1 for side in ("blue", "red"))
        if (set(rows) != expected or len({r.champion for r in values}) != 10
                or len({r.player for r in values}) != 10 or len({r.team for r in values}) != 2
                or len({r.win for r in values}) != 2 or not valid_sides):
            rejected.append(game_id)
        else:
            valid.extend(sorted(values, key=lambda r: (r.side, r.role)))
    return sorted(valid, key=lambda r: (r.date, r.game_id, r.side, r.role)), rejected


def participant_rows(client, group):
    """Five players in each grouped team row. Unusual/truncated fields fall back
    to an ordinary query for that one side, preserving original source strings.
    """
    if "participants" not in group:
        return [group]
    split = [value.split("~") for value in str(group["participants"]).split(",")]
    if len(split) == 5 and all(len(values) == 5 for values in split):
        rows = [dict(group, role=role, player_page=page, player_name=name, champion=champion, win=win)
                for role, page, name, champion, win in split]
        if {row["role"].casefold() for row in rows} == {"top", "jungle", "mid", "bot", "support"}:
            return rows
    return client.query(tables="ScoreboardPlayers=SP,Tournaments=T,ScoreboardGames=SG",
        join_on="SP.OverviewPage=T.OverviewPage,SP.GameId=SG.GameId", fields=MATCH_FIELDS,
        where=f"SP.GameId={quoted(group['game_id'])} AND SP.Side={quoted(group['side'])}",
        order_by="SP.Role_Number", limit=20)


def fetch_matches(client, years, catalog, cutoff, logger=print, checkpoint=None):
    state = {}
    if checkpoint and Path(checkpoint).exists():
        state = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    records = {r.key: r for r in (Record(**value) for value in state.get("records", []))}
    invalid, league_counts = state.get("invalid", []), Counter(state.get("league_counts", {}))
    grouped = state.get("mode") == "team-groups"
    finished = set(state.get("finished", [])) if grouped else set()
    wanted = ",".join(quoted(name) for name in LEAGUES)
    for year in sorted(set(years)):
        if year in finished:
            continue
        where = (f"T.TournamentLevel='Primary' AND T.League IN ({wanted}) "
                 f"AND SP.DateTime_UTC >= '{year}-01-01 00:00:00' "
                 f"AND SP.DateTime_UTC < '{year + 1}-01-01 00:00:00' "
                 f"AND SP.DateTime_UTC <= {quoted(timestamp(cutoff).strftime('%Y-%m-%d %H:%M:%S'))}")
        offset = state.get("offset", 0) if grouped and state.get("year") == year else 0
        while True:
            rows = client.query(tables="ScoreboardPlayers=SP,Tournaments=T,ScoreboardGames=SG",
                join_on="SP.OverviewPage=T.OverviewPage,SP.GameId=SG.GameId", fields=GROUP_FIELDS,
                where=where, group_by="SP.GameId,SP.Side", order_by="SP.DateTime_UTC,SP.GameId,SP.Side", limit=500, offset=offset)
            for row in (row for group in rows for row in participant_rows(client, group)):
                try:
                    record = normalize_record(row, catalog)
                    if record.key not in records:
                        records[record.key] = record
                        league_counts[row.get("league", "Unknown")] += 1
                except (ValueError, TypeError, KeyError) as exc:
                    invalid.append({"game": row.get("game_id"), "reason": str(exc)})
            offset += len(rows)
            logger(f"{year}: {offset:,} team rows downloaded; {len(records):,} valid participants so far.", flush=True)
            if len(rows) < 500:
                finished.add(year)
            if checkpoint:
                atomic_json(checkpoint, dict(version=1, mode="team-groups", years=sorted(set(years)), cutoff=cutoff, year=year, offset=offset,
                    finished=sorted(finished), records=[asdict(r) for r in records.values()], invalid=invalid,
                    league_counts=dict(league_counts)))
            if len(rows) < 500:
                break
    valid, incomplete = complete_games(records.values())
    # One invalid participant must not leave a nine-player game in the import.
    bad_ids = {"leaguepedia:" + str(row["game"]) for row in invalid}
    valid = [r for r in valid if r.game_id not in bad_ids]
    return valid, {"invalid_rows": invalid, "incomplete_games": sorted(set(incomplete) | bad_ids),
                   "source_participants_by_league": dict(league_counts)}


def account_candidates(text):
    """Only explicit Region: GameName#Tag claims; never invent a missing tag."""
    aliases = {"KR": "kr", "EUW": "euw1", "EUNE": "eun1", "EUN": "eun1", "NA": "na1",
               "BR": "br1", "JP": "jp1", "VN": "vn2", "OCE": "oc1", "TR": "tr1", "RU": "ru"}
    region, result = None, []
    for part in re.split(r"<br\s*/?>|\n", html.unescape(str(text))):
        plain = re.sub(r"<[^>]+>", "", part).replace("'''", "").strip()
        marker = re.match(r"^([A-Z]{2,4})\s*:\s*(.*)$", plain)
        if marker:
            region, plain = aliases.get(marker[1]), marker[2].strip()
        if region and plain.count("#") == 1 and not any(c in plain for c in ("[", "]", "{", "}", ",")):
            name, tag = (part.strip() for part in plain.split("#", 1))
            if name and tag and not any(c.isspace() or c in "()<>" for c in tag):
                item = {"region": region, "riot_id": name + "#" + tag, "verified": False}
                if item not in result:
                    result.append(item)
    return result


def fetch_rosters(client, teams):
    players = {}
    teams = sorted(set(teams))
    for start in range(0, len(teams), 15):
        wanted = ",".join(quoted(team) for team in teams[start:start + 15])
        offset = 0
        while True:
            rows = client.query(tables="Players=P", fields="P.ID=player_name,P._pageName=player_page,P.Team=team,"
                "P.Role=role,P.IsSubstitute=substitute,P.IsPersonality=personality,P.IsRetired=retired,"
                "P.IsTrainee=trainee,P.SoloqueueIds=soloqueue_ids",
                where=f"P.Team IN ({wanted}) AND P.Role IN ('Top','Jungle','Mid','Bot','Support')",
                order_by="P.Team,P.Role,P._pageName", limit=500, offset=offset)
            for row in rows:
                row = {key: html.unescape(value) if isinstance(value, str) else value for key, value in row.items()}
                role = ROLE_ALIASES.get(row.get("role", "").casefold())
                if role is None or not row.get("player_page") or row.get("personality") == "1" or row.get("retired") == "1":
                    continue
                player = dict(player_id="leaguepedia:" + row["player_page"], player_name=row["player_name"],
                    team=row["team"], role=role, substitute=row.get("substitute") == "1",
                    trainee=row.get("trainee") == "1",
                    accounts=account_candidates(row.get("soloqueue_ids", "")),
                    source="https://lol.fandom.com/wiki/" + row["player_page"].replace(" ", "_"))
                players[player["player_id"]] = player
            offset += len(rows)
            if len(rows) < 500:
                break
    return sorted(players.values(), key=lambda r: (r["team"], r["role"], r["player_name"]))


def annotate_rosters(players, records):
    counts, latest = Counter(), {}
    for record in records:
        key = record.player, record.role
        counts[key] += 1
        latest[key] = max(latest.get(key, ""), record.date)
    for player in players:
        key = player["player_id"], player["role"]
        player.update(role_seen_in_primary_history=counts[key] > 0, primary_role_games=counts[key],
                      last_primary_role_game=latest.get(key))
    return players


def canonicalize_players(client, records, players):
    prefix = "leaguepedia:"
    titles = {r.player[len(prefix):] for r in records if r.player.startswith(prefix)}
    titles |= {p["player_id"][len(prefix):] for p in players if p["player_id"].startswith(prefix)}
    aliases = client.resolve_pages(titles)
    if not isinstance(aliases, dict):
        raise ValueError("Invalid canonical player mapping")
    records = [replace(r, player=aliases.get(r.player, r.player)) for r in records]
    for player in players:
        player["player_id"] = aliases.get(player["player_id"], player["player_id"])
    return records, players, aliases


def download(output, years, *, client=None, catalog=None, logger=print):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    client, catalog = client or CargoClient(logger=logger), catalog or load_catalog()
    cutoff = datetime.now(timezone.utc).isoformat()
    checkpoint = output / "download_checkpoint.json"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("years") != sorted(set(years)):
            raise ValueError("An unfinished download uses different years; finish it or rename download_checkpoint.json")
        cutoff = state["cutoff"]
        logger("Resuming saved pro-data download.", flush=True)
    records, audit = fetch_matches(client, years, catalog, cutoff, logger, checkpoint)
    if not records:
        raise ValueError("No complete matches downloaded; previous files were kept")
    newest = max(timestamp(r.date).year for r in records)
    current_teams = {r.team for r in records if timestamp(r.date).year == newest}
    logger(f"Fetching current roster entries for {len(current_teams)} teams…", flush=True)
    rosters = fetch_rosters(client, current_teams)
    records, rosters, aliases = canonicalize_players(client, records, rosters)
    records, canonical_errors = complete_games(records)
    audit["incomplete_games"] = sorted(set(audit["incomplete_games"]) | set(canonical_errors))
    annotate_rosters(rosters, records)
    label = "_".join(map(str, sorted(set(years))))
    path = output / f"tier1_{label}_history.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for record in records:
            row = asdict(record)
            row["player_id"] = row.pop("player")
            row["champion"] = catalog.names[record.champion]
            writer.writerow(row)
    temporary.replace(path)
    source = {"source": SOURCE, "attribution": "Leaguepedia contributors", "license": LICENSE,
              "fetched_at": datetime.now(timezone.utc).isoformat(), "history_through": cutoff}
    atomic_json(output / "current_rosters.json", dict(source, version=1, players=rosters, player_aliases=aliases,
                note="Current wiki roster; distinct from latest played roster. Solo queue account claims may be stale."))
    summary = dict(source, version=1, years=sorted(set(years)), history_file=path.name,
        games=len({r.game_id for r in records}), participants=len(records), teams=len({r.team for r in records}),
        players=len({r.player for r in records}), first_game=min(r.date for r in records), last_game=max(r.date for r in records),
        current_roster_players=len(rosters), player_aliases=aliases,
        public_account_candidates=sum(len(r["accounts"]) for r in rosters), **audit)
    atomic_json(output / "manifest.json", summary)
    if checkpoint.exists():
        checkpoint.unlink()
    logger(f"Saved {summary['games']:,} games / {summary['participants']:,} participants: {path}", flush=True)
    logger(f"Current roster: {len(rosters)} players; {summary['public_account_candidates']} unverified public account claims.", flush=True)
    return path, summary


def install_history(output, storage, catalog=None):
    """Merge data into this app only. Drafts, settings and manual rosters stay put."""
    output, storage = Path(output), Path(storage)
    catalog = catalog or load_catalog()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    name = manifest["history_file"]
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("Invalid history filename in manifest")
    bundle = json.loads((output / "current_rosters.json").read_text(encoding="utf-8"))
    if bundle.get("version") != 1 or not isinstance(bundle.get("players"), list):
        raise ValueError("Invalid roster bundle; local cache was kept")
    aliases = bundle.get("player_aliases", {})
    history = History.load(storage / "history.json.gz", catalog)
    history.records = {r.key: replace(r, player=aliases.get(r.player, r.player)) for r in history.records.values()}
    report = history.import_file(output / name, catalog)
    if report.errors:
        raise ValueError(f"Downloaded history has {report.errors} invalid rows; local cache was kept")
    storage.mkdir(parents=True, exist_ok=True)
    if (storage / "history.json.gz").exists():
        shutil.copy2(storage / "history.json.gz", storage / "history.before_pro_refresh.json.gz")
    history.save(storage / "history.json.gz")
    atomic_json(storage / "current_rosters.json", bundle)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    year = datetime.now(timezone.utc).year
    parser.add_argument("--years", nargs="+", type=int, default=[year - 1, year])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "local-data")
    parser.add_argument("--install", action="store_true", help="Merge into the Caedrel AI local cache after download")
    args = parser.parse_args()
    if any(year < 2014 or year > datetime.now(timezone.utc).year for year in args.years):
        parser.error("Years must be between 2014 and the current UTC year")
    try:
        download(args.output, args.years)
        if args.install:
            import os
            storage = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "CaedrelAI"
            report = install_history(args.output, storage)
            print(f"Installed {report.added:,} new records in {storage}. Restart Caedrel AI to load them.", flush=True)
    except KeyboardInterrupt:
        print("Cancelled. Previously published files were kept.", flush=True)
        return 130
    except (OSError, ValueError, requests.RequestException, RuntimeError) as exc:
        print(f"Download failed: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
