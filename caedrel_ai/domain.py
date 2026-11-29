"""Draft legality and series persistence, independent of Qt and model indices."""
from dataclasses import dataclass, replace
import json
from pathlib import Path

SIDES = ("blue", "red")
ROLES = ("Top", "Jungle", "Mid", "ADC", "Support")


def other(side):
    if side not in SIDES:
        raise ValueError("Invalid side")
    return "red" if side == "blue" else "blue"


def sequence(first="blue"):
    second = other(first)
    return ([("ban", s) for s in (first, second) * 3]
            + [("pick", s) for s in (first, second, second, first, first, second)]
            + [("ban", s) for s in (second, first, second, first)]
            + [("pick", s) for s in (second, first, first, second)])


@dataclass(frozen=True)
class Action:
    kind: str
    side: str
    champion: int  # Riot ID, NEVER a mutable neural-model index.
    role: int | None = None

    def to_dict(self):
        return dict(kind=self.kind, side=self.side, champion=self.champion, role=self.role)


@dataclass(frozen=True)
class Game:
    teams: tuple[str, str] = ("Team A", "Team B")
    first: str = "blue"
    excluded: frozenset[int] = frozenset()
    actions: tuple[Action, ...] = ()

    @property
    def turn(self):
        return sequence(self.first)[len(self.actions)] if len(self.actions) < 20 else None

    @property
    def used(self):
        return self.excluded | frozenset(a.champion for a in self.actions)

    def picks(self, side):
        return tuple(a.champion for a in self.actions if a.kind == "pick" and a.side == side)

    def bans(self, side):
        return tuple(a.champion for a in self.actions if a.kind == "ban" and a.side == side)

    def locks(self, side):
        return {a.champion: a.role for a in self.actions
                if a.kind == "pick" and a.side == side and a.role is not None}

    def apply(self, champion, role=None):
        if self.turn is None:
            raise ValueError("Draft is complete")
        if type(champion) is not int or champion <= 0 or champion in self.used:
            raise ValueError("Champion is unavailable")
        kind, side = self.turn
        if role is not None and (type(role) is not int or role not in range(5) or kind != "pick"):
            raise ValueError("Invalid role lock")
        if role is not None and role in self.locks(side).values():
            raise ValueError("This role is already locked")
        return replace(self, actions=self.actions + (Action(kind, side, champion, role),))

    def set_role(self, champion, role):
        found = next((a for a in self.actions if a.kind == "pick" and a.champion == champion), None)
        if found is None or (role is not None and (type(role) is not int or role not in range(5))):
            raise ValueError("Invalid pick or role")
        if role is not None and any(c != champion and r == role for c, r in self.locks(found.side).items()):
            raise ValueError("This role is already locked")
        return replace(self, actions=tuple(replace(a, role=role) if a is found else a for a in self.actions))

    def undo(self):
        return replace(self, actions=self.actions[:-1])

    def to_dict(self):
        return dict(teams=list(self.teams), first=self.first, actions=[a.to_dict() for a in self.actions])

    @classmethod
    def from_dict(cls, value, excluded=frozenset()):
        if not isinstance(value, dict):
            raise ValueError("Invalid game object")
        teams = value["teams"]
        if (not isinstance(teams, list) or len(teams) != 2
                or any(not isinstance(t, str) or not t.strip() or len(t) > 150 for t in teams)
                or teams[0].casefold() == teams[1].casefold()):
            raise ValueError("Two distinct teams are required")
        game = cls(tuple(teams), value.get("first", "blue"), frozenset(excluded))
        other(game.first)
        actions = value.get("actions", [])
        if not isinstance(actions, list) or len(actions) > 20:
            raise ValueError("Invalid action list")
        for item in actions:
            if not isinstance(item, dict):
                raise ValueError("Invalid action object")
            if (item.get("kind"), item.get("side")) != game.turn:
                raise ValueError("Invalid draft order")
            game = game.apply(item["champion"], item.get("role"))
        return game


@dataclass(frozen=True)
class Series:
    best_of: int = 5
    fearless: bool = True
    completed: tuple = ()  # (Game, winner team identity), sides may change.
    current: Game = Game()

    @property
    def score(self):
        return {team: sum(winner == team for _, winner in self.completed) for team in self.current.teams}

    @property
    def over(self):
        return any(n >= self.best_of // 2 + 1 for n in self.score.values())

    @property
    def games_left(self):
        return max(0, self.best_of - len(self.completed) - 1)

    def finish(self, winner, *, swap=False, first="blue"):
        if self.over or self.current.turn is not None or winner not in self.current.teams:
            raise ValueError("Complete the draft and choose its winning team")
        completed = self.completed + ((self.current, winner),)
        excluded = frozenset(a.champion for game, _ in completed for a in game.actions
                             if a.kind == "pick") if self.fearless else frozenset()
        teams = self.current.teams[::-1] if swap else self.current.teams
        other(first)
        return replace(self, completed=completed, current=Game(teams, first, excluded))

    def to_dict(self):
        return dict(version=1, best_of=self.best_of, fearless=self.fearless,
                    completed=[dict(game=g.to_dict(), winner=w) for g, w in self.completed],
                    current=self.current.to_dict())

    @classmethod
    def from_dict(cls, value, catalog=None):
        if not isinstance(value, dict):
            raise ValueError("Unsupported series file")
        if value.get("version") != 1 or type(value.get("best_of")) is not int or value["best_of"] not in (1, 3, 5):
            raise ValueError("Unsupported series file")
        if type(value.get("fearless")) is not bool:
            raise ValueError("Invalid fearless setting")
        completed = value.get("completed", [])
        if not isinstance(completed, list) or len(completed) > value["best_of"]:
            raise ValueError("Invalid series length")
        current = Game.from_dict(value["current"])
        series = cls(value["best_of"], value["fearless"], current=Game(current.teams))
        identity = set(current.teams)
        for item in completed:
            if not isinstance(item, dict):
                raise ValueError("Invalid completed game")
            if series.over:
                raise ValueError("Games recorded after the series ended")
            game = Game.from_dict(item["game"], series.current.excluded)
            if set(game.teams) != identity:
                raise ValueError("Teams changed within the series")
            series = replace(series, current=game).finish(item["winner"])
        current = Game.from_dict(value["current"], series.current.excluded)
        if series.over and current.actions:
            raise ValueError("Draft recorded after the series ended")
        series = replace(series, current=current)
        if catalog is not None:
            champions = [a.champion for g in [current] + [g for g, _ in series.completed] for a in g.actions]
            if any(c not in catalog for c in champions):
                raise ValueError("Series contains unknown champions; update the shared catalog")
        return series


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_series(path, series):
    atomic_json(path, series.to_dict())


def load_series(path, catalog=None):
    return Series.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), catalog)
