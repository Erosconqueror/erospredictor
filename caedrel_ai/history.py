"""Local competitive history. No Riot credentials, API calls or invented pro games."""
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import csv
import gzip
import json
from pathlib import Path
import unicodedata

from .domain import SIDES


def normalized(value):
    return "".join(c for c in unicodedata.normalize("NFKD", str(value)).casefold() if c.isalnum())


def timestamp(value):
    if isinstance(value, datetime):
        result = value
    else:
        result = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)


class Catalog:
    def __init__(self, names, mapping):
        self.names = {int(riot): names[str(index)] for riot, index in mapping.items() if str(index) in names}
        self.indices = {int(riot): int(index) for riot, index in mapping.items() if int(riot) in self.names}
        self.aliases = {normalized(name): riot for riot, name in self.names.items()}
        for alias, name in {"Nunu": "Nunu & Willump", "MonkeyKing": "Wukong", "RenataGlasc": "Renata Glasc"}.items():
            if normalized(name) in self.aliases:
                self.aliases[normalized(alias)] = self.aliases[normalized(name)]

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        return cls(json.loads((directory / "champion_names.json").read_text(encoding="utf-8")),
                   json.loads((directory / "champion_id.json").read_text(encoding="utf-8")))

    def resolve(self, value):
        number = str(value).strip()
        riot = int(number) if number.isdecimal() else self.aliases.get(normalized(value))
        if riot not in self.names:
            raise ValueError(f"Unknown champion: {value}")
        return riot

    def __contains__(self, champion):
        return champion in self.names


ROLE_ALIASES = {"top": 0, "jungle": 1, "jng": 1, "mid": 2, "middle": 2,
                "bot": 3, "bottom": 3, "adc": 3, "sup": 4, "support": 4, "utility": 4}


@dataclass(frozen=True)
class Record:
    game_id: str
    date: str
    event: str
    patch: str
    team: str
    side: str
    role: int
    player: str  # Stable player ID preferred over display name.
    player_name: str
    champion: int
    win: bool

    @property
    def key(self):
        return self.game_id, self.side, self.role


def parse_row(row, catalog):
    def field(*keys, default=""):
        return next((row[k] for k in keys if k in row and row[k] is not None and str(row[k]).strip()), default)
    raw_role = field("role", "position")
    if str(raw_role).casefold() == "team":
        return None
    role = int(raw_role) if str(raw_role) in ("0", "1", "2", "3", "4") else ROLE_ALIASES.get(normalized(raw_role))
    if role is None:
        raise ValueError(f"Unknown role: {raw_role}")
    side = str(field("side")).strip().casefold()
    if side not in SIDES:
        raise ValueError("Missing/invalid side")
    game_id, team = str(field("game_id", "gameid")).strip(), str(field("team", "teamname")).strip()
    name = str(field("player_name", "playername", "player")).strip()
    if not game_id or not team or not name:
        raise ValueError("Missing game ID, team or player")
    event = str(field("event", "tournament")).strip()
    if not event:
        event = " · ".join(str(field(k)).strip() for k in ("league", "year", "split") if str(field(k)).strip())
        if str(field("playoffs")) == "1":
            event += " · Playoffs"
    if not event:
        raise ValueError("Missing event/league")
    win = str(field("win", "result")).strip().casefold()
    if win not in ("true", "false", "1", "0", "1.0", "0.0"):
        raise ValueError("Missing/invalid result")
    player = str(field("player_id", "playerid", *(["player"] if "player_name" in row else []))).strip() or "name:" + normalized(name)
    return Record(game_id, timestamp(field("date")).isoformat(), event, str(field("patch")),
                  team, side, role, player, name, catalog.resolve(field("champion")),
                  win in ("true", "1", "1.0"))


@dataclass
class ImportReport:
    added: int = 0
    duplicates: int = 0
    ignored: int = 0
    errors: int = 0
    examples: tuple = ()


class History:
    def __init__(self, records=()):
        self.records = {r.key: r for r in records}

    def import_file(self, path, catalog, *, cancelled=lambda: False):
        path = Path(path)
        report, examples = ImportReport(), []
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if path.suffix.casefold() == ".csv":
                rows = csv.DictReader(stream)
                if not rows.fieldnames or "champion" not in rows.fieldnames:
                    raise ValueError("CSV header must contain champion and participant fields")
            else:
                document = json.load(stream)
                rows = document.get("records") if isinstance(document, dict) else document
                if not isinstance(rows, list):
                    raise ValueError("Expected a JSON array or a records array")
            for index, row in enumerate(rows, 2):
                if cancelled():
                    break
                try:
                    if not isinstance(row, dict):
                        raise ValueError("Expected a record object")
                    record = parse_row(row, catalog)
                    if record is None:
                        report.ignored += 1
                    elif record.key in self.records:
                        report.duplicates += 1
                    else:
                        self.records[record.key] = record
                        report.added += 1
                except (ValueError, TypeError, KeyError) as exc:
                    report.errors += 1
                    if len(examples) < 5:
                        examples.append(f"{index}: {exc}")
        report.examples = tuple(examples)
        return report

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            json.dump({"version": 1, "records": [asdict(r) for r in self.records.values()]}, stream)
        temporary.replace(path)

    @classmethod
    def load(cls, path, catalog):
        path = Path(path)
        if not path.exists():
            return cls()
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            doc = json.load(stream)
        if doc.get("version") != 1:
            raise ValueError("Unsupported history cache")
        # Revalidate cached data through the same importer boundary.
        return cls(parse_row(row, catalog) for row in doc["records"])

    def before(self, cutoff):
        cutoff = timestamp(cutoff).isoformat()
        return sorted((r for r in self.records.values() if r.date <= cutoff), key=lambda r: (r.date, r.game_id))

    def teams(self):
        return sorted({r.team for r in self.records.values()}, key=str.casefold)

    def events(self):
        dates = {}
        for r in self.records.values():
            dates[r.event] = max(dates.get(r.event, ""), r.date)
        return sorted(dates, key=dates.get, reverse=True)

    def roster(self, team, cutoff):
        result = {}
        for r in self.before(cutoff):
            if r.team == team:
                result[r.role] = (r.player, r.player_name)
        return result


class Context:
    """Frozen search evidence: role priors + last X role games + event meta.

    Scores guide search and add a small, labelled plan preference. They are not
    pro-calibrated win probabilities. Every count respects the history cutoff.
    """
    def __init__(self, catalog, role_data, history, teams, rosters, event="", last_x=30,
                 cutoff=None, tier="MIXED", games_left=0, strengths=None, solo_history=None):
        self.catalog, self.role_data, self.tier = catalog, role_data, tier
        self.teams, self.rosters, self.event = teams, rosters, event
        self.games_left = games_left
        self.strengths = strengths or {}
        cutoff = cutoff or datetime.now(timezone.utc)
        rows = history.before(cutoff)
        by_player_role, by_team = defaultdict(list), defaultdict(list)
        solo_by_player_role = defaultdict(list)
        if solo_history is not None:
            for row in solo_history.before(cutoff):
                solo_by_player_role[row.player, row.role].append(row)
        event_roles = defaultdict(Counter)
        for row in rows:
            by_player_role[row.player, row.role].append(row)
            by_team[row.team].append(row)
            if row.event == event:
                event_roles[row.role][row.champion] += 1
        self.players, self.meta, self.sources = {}, {}, {}
        self.personal_samples = {}
        self._base = {}
        self._preferences, self._eligibility, self._assignments, self._reserves = {}, {}, {}, {}
        for champion in catalog.names:
            tiers = role_data.get("tiers", {})
            item = tiers.get(tier, {}).get(str(champion)) or tiers.get("MIXED", {}).get(str(champion), {})
            probabilities = item.get("probabilities", [0.2] * 5)
            self._base[champion] = (tuple(probabilities), item.get("total", 0))
        for side, team in zip(SIDES, teams):
            current = [r for r in by_team[team] if r.event == event] if event else []
            games = len({r.game_id for r in current})
            boundary = min((r.date for r in current), default=timestamp(cutoff).isoformat())
            previous = [r for r in by_team[team] if r.event != event and r.date < boundary]
            prior_event = previous[-1].event if previous else ""
            fallback = [r for r in previous if r.event == prior_event] if event and games < 5 else []
            self.sources[side] = dict(event=event, games=games,
                                      fallback=prior_event if fallback else "",
                                      fallback_games=len({r.game_id for r in fallback}))
            for role in range(5):
                player = rosters.get(side, {}).get(role, ("", ""))[0]
                personal = by_player_role[player, role][-max(1, int(last_x)):]
                solo = solo_by_player_role[player, role][-max(1, int(last_x)):]
                self.personal_samples[side, role] = {"pro": len(personal), "solo": len(solo)}
                personal = personal + solo
                counts = Counter(r.champion for r in personal)
                wins = Counter(r.champion for r in personal if r.win)
                self.players[side, role] = (counts, wins, len(personal))
                now = event_roles[role]
                old = Counter(r.champion for r in fallback if r.role == role)
                blend = min(1.0, games / 5) if old else 1.0
                self.meta[side, role] = (now, old, blend)

    def eligible(self, side, champion, role):
        key = side, champion, role
        if key in self._eligibility:
            return self._eligibility[key]
        probabilities, sample = self._base[champion]
        played = self.players[side, role][0][champion]
        now, old, _ = self.meta[side, role]
        value = (sample > 0 and probabilities[role] >= .05) or played > 0 or now[champion] + old[champion] >= 2
        self._eligibility[key] = value
        return value

    def preference(self, side, champion, role):
        key = side, champion, role
        if key in self._preferences:
            return self._preferences[key]
        probabilities, sample = self._base[champion]
        base = probabilities[role] if sample else .2
        counts, wins, n = self.players[side, role]
        frequency = counts[champion] / max(counts.values(), default=1)
        personal = frequency * n / (n + 5)
        if counts[champion]:
            personal *= .8 + .4 * (wins[champion] + 3) / (counts[champion] + 6)
        now, old, blend = self.meta[side, role]
        current = now[champion] / max(now.values(), default=1)
        previous = old[champion] / max(old.values(), default=1)
        meta = blend * current + (1 - blend) * previous
        rate, count = self.strengths.get((champion, role), (50, 0))
        quality = .5 + max(-.5, min(.5, (rate - 50) / 12)) * count / (count + 100)
        value = .25 * base + .15 * quality + .35 * personal + .25 * meta
        self._preferences[key] = value
        return value

    def assignments(self, game, side, limit=2):
        """All legal flex placements, then the strongest plausible roster fits."""
        picks, locks = game.picks(side), game.locks(side)
        key = side, tuple(sorted(picks)), tuple(sorted(locks.items()))
        if key in self._assignments:
            return self._assignments[key][:limit]
        results = []
        def visit(index, slots, score):
            if index == len(picks):
                results.append((score, tuple(slots)))
                return
            champion = picks[index]
            for role in range(5):
                if slots[role] != -1 or (champion in locks and locks[champion] != role):
                    continue
                if champion not in locks and not self.eligible(side, champion, role):
                    continue
                slots[role] = champion
                visit(index + 1, slots, score + self.preference(side, champion, role))
                slots[role] = -1
        visit(0, [-1] * 5, 0)
        results.sort(key=lambda row: (-row[0], row[1]))
        if len(self._assignments) > 20000:
            self._assignments.clear()
        self._assignments[key] = results
        return results[:limit]

    def proposals(self, game, width):
        """Pool/role-aware expansion with opponent-pool denial candidates."""
        if not game.turn:
            return []
        kind, side = game.turn
        enemy = "red" if side == "blue" else "blue"
        placements = self.assignments(game, side, 4)
        enemy_places = self.assignments(game, enemy, 4)
        open_roles = {r for _, slots in placements for r, c in enumerate(slots) if c == -1}
        enemy_roles = {r for _, slots in enemy_places for r, c in enumerate(slots) if c == -1}
        candidates = []
        for champion in self.catalog.names.keys() - game.used:
            own = max((self.preference(side, champion, r) for r in open_roles
                       if self.eligible(side, champion, r)), default=-1)
            threat = max((self.preference(enemy, champion, r) for r in enemy_roles
                          if self.eligible(enemy, champion, r)), default=-1)
            if kind == "pick":
                if own < 0:
                    continue
                score = own + .18 * max(0, threat)
            else:
                if threat < 0:
                    continue
                score = threat - .12 * max(0, own)
            candidates.append((score, champion))
        candidates.sort(key=lambda item: (-item[0], self.catalog.names[item[1]]))
        # Mix globally strong pool choices with the best option for each open role.
        chosen = [c for _, c in candidates[:max(1, width // 2)]]
        target, roles = (enemy, enemy_roles) if kind == "ban" else (side, open_roles)
        for role in sorted(roles):
            pool = [(self.preference(target, c, role), c) for _, c in candidates
                    if self.eligible(target, c, role)]
            pool.sort(key=lambda item: (-item[0], self.catalog.names[item[1]]))
            if pool and pool[0][1] not in chosen:
                chosen.append(pool[0][1])
        chosen.extend(c for _, c in candidates if c not in chosen)
        if kind == "pick":
            chosen = (c for c in chosen if self.assignments(game.apply(c), side, 1))
        result = []
        for champion in chosen:
            result.append(champion)
            if len(result) == width:
                break
        return result

    def plan_adjustment(self, blue, red):
        fits = {side: sum(self.preference(side, c, r) for r, c in enumerate(team)) / 5
                for side, team in (("blue", blue), ("red", red))}
        # At most three plan points. Raw model percentage is displayed separately.
        return 3 * (fits["blue"] - fits["red"])

    def reserve_value(self, game):
        if not self.games_left:
            return 0.0
        # Bans reset next game; only picks consume the series champion pool.
        unavailable = game.excluded | frozenset(a.champion for a in game.actions if a.kind == "pick")
        if unavailable in self._reserves:
            return self._reserves[unavailable]
        values = {}
        for side in SIDES:
            reserve = []
            for role in range(5):
                choices = sorted((self.preference(side, c, role) for c in self.catalog.names
                                  if c not in unavailable and self.eligible(side, c, role)), reverse=True)
                reserve.append(sum(choices[:self.games_left]) / self.games_left)
            values[side] = sum(reserve) / 5
        value = 1.5 * (values["blue"] - values["red"])
        self._reserves[unavailable] = value
        return value
