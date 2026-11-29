"""Bounded adversarial search with complete-draft model evaluation.

Branching is restricted to plausible pool/meta choices. At the search horizon,
policy rollouts complete the whole snake draft before any model is called. An
interrupted depth never replaces a completed, equally searched root ranking.
"""
from dataclasses import dataclass
from threading import Event
import math
import time


class Interrupted(Exception):
    pass


@dataclass(frozen=True)
class Line:
    champion: int
    score: float  # Blue plan utility; not a calibrated pro percentage.
    probability: float  # Raw shared-model blue percentage for this continuation.
    continuation: tuple
    blue: tuple
    red: tuple


@dataclass(frozen=True)
class Result:
    lines: tuple
    depth: int
    evaluations: int
    elapsed: float
    timed_out: bool
    cancelled: bool
    candidates: int


class Planner:
    def __init__(self, context, evaluator, *, cancelled=None, clock=time.monotonic):
        self.context, self.evaluator = context, evaluator
        self.cancelled, self.clock = cancelled or Event(), clock
        self.cache = {}
        self.evaluations = 0

    def check(self):
        if self.cancelled.is_set() or self.clock() >= self.deadline:
            raise Interrupted()

    def terminal(self, game):
        self.check()
        if game.turn is not None:
            raise ValueError("Only complete drafts may be evaluated")
        blue = self.context.assignments(game, "blue", 2)
        red = self.context.assignments(game, "red", 2)
        if not blue or not red:
            raise ValueError("No legal role assignment; set manual role locks")
        # Blue chooses its flex layout; red answers with its strongest layout.
        best = None
        for _, b in blue:
            worst = None
            for _, r in red:
                self.check()
                key = b, r
                if key not in self.cache:
                    value = float(self.evaluator(b, r))
                    if not math.isfinite(value) or not 0 <= value <= 100:
                        raise ValueError("Model returned an invalid probability")
                    self.cache[key] = value
                    self.evaluations += 1
                probability = self.cache[key]
                score = probability + self.context.plan_adjustment(b, r) + self.context.reserve_value(game)
                row = score, probability, game, b, r
                if worst is None or score < worst[0]:
                    worst = row
            if best is None or worst[0] > best[0]:
                best = worst
        return best

    def rollout(self, game):
        """Deterministic pool-aware completion, not partial-draft inference."""
        self.check()
        while game.turn:
            self.check()
            candidates = self.context.proposals(game, 1)
            if not candidates:
                raise ValueError("No legal continuation. Import more role history or unlock roles.")
            game = game.apply(candidates[0])
        return self.terminal(game)

    def node(self, game, depth, width, alpha=-math.inf, beta=math.inf):
        self.check()
        if not game.turn:
            return self.terminal(game)
        if depth <= 0:
            return self.rollout(game)
        # Spend early-draft branching on alternative picks and responses rather
        # than exhausting the budget on permutations of the first six bans.
        # The root ban is still compared explicitly; later ban phases branch.
        while game.turn and len(game.actions) < 6:
            self.check()
            candidates = self.context.proposals(game, 1)
            if not candidates:
                raise ValueError("No legal continuation. Check role locks and imported history.")
            game = game.apply(candidates[0])
        candidates = self.context.proposals(game, width)
        if not candidates:
            raise ValueError("No legal continuation. Check role locks and imported history.")
        maximize = game.turn[1] == "blue"
        best = None
        for champion in candidates:
            row = self.node(game.apply(champion), depth - 1, width, alpha, beta)
            if best is None or (row[0] > best[0] if maximize else row[0] < best[0]):
                best = row
            if maximize:
                alpha = max(alpha, best[0])
            else:
                beta = min(beta, best[0])
            if alpha >= beta:
                break
        return best

    def run(self, game, *, seconds=5, roots=8, width=3, max_depth=4, progress=None):
        started = self.clock()
        self.deadline = started + max(.01, seconds)
        if game.turn is None:
            raise ValueError("Draft is complete")
        candidates = self.context.proposals(game, roots)
        if not candidates:
            raise ValueError("No legal candidates. Shared role statistics or pro history are required.")
        lines, completed_depth, timed_out = (), -1, False
        for depth in range(max_depth + 1):
            iteration = []
            try:
                for champion in candidates:
                    row = self.node(game.apply(champion), depth, width)
                    score, probability, terminal, blue, red = row
                    iteration.append(Line(champion, score, probability,
                                          terminal.actions[len(game.actions):], blue, red))
            except Interrupted:
                timed_out = not self.cancelled.is_set()
                break
            reverse = game.turn[1] == "blue"
            lines = tuple(sorted(iteration, key=lambda row: row.score, reverse=reverse))
            completed_depth = depth
            if progress:
                progress(depth, self.evaluations)
            if depth >= 20 - max(6, len(game.actions) + 1):
                break
        return Result(lines, completed_depth, self.evaluations, self.clock() - started,
                      timed_out, self.cancelled.is_set(), len(candidates))
