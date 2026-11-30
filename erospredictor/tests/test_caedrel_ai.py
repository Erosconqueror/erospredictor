"""Independent app rules, evidence, adversarial search and lifecycle regressions."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from caedrel_ai.domain import Game, Series, SIDES, sequence, load_series, save_series
from caedrel_ai.history import Catalog, Context, History, Record, parse_row
from caedrel_ai.search import Planner


def catalog_fixture():
    mapping = {str(100 + r * 10 + c): r * 10 + c for r in range(5) for c in range(10)}
    names = {str(index): f"Champion {riot}" for riot, index in mapping.items()}
    catalog = Catalog(names, mapping)
    roles = {str(c): {"probabilities": [float(r == (c - 100) // 10) for r in range(5)], "total": 100}
             for c in catalog.names}
    return catalog, {"version": 1, "tiers": {"MIXED": roles}}


def complete_game(game=None, offset=0):
    game = game or Game()
    while game.turn:
        kind, side = game.turn
        if kind == "ban":
            champion = 1000 + offset + len(game.actions)
            role = None
        else:
            role = len(game.picks(side))
            champion = 100 + role * 10 + offset + SIDES.index(side)
        game = game.apply(champion, role)
    return game


def record(game, champion=100, date="2026-06-01T12:00:00+00:00", event="Summer", team="Team A",
           role=0, player="p1", win=True, side="blue"):
    return Record(game, date, event, "16.12", team, side, role, player, "Player " + player, champion, win)


class DraftRulesTests(unittest.TestCase):
    def test_standard_snake_and_independent_first_pick(self):
        for first in SIDES:
            order = sequence(first)
            self.assertEqual(len(order), 20)
            self.assertEqual(order[6], ("pick", first))
            for side in SIDES:
                self.assertEqual(order.count(("pick", side)), 5)
                self.assertEqual(order.count(("ban", side)), 5)
            self.assertEqual(complete_game(Game(first=first)).turn, None)

    def test_reject_duplicate_pick_ban_fearless_and_bad_ids(self):
        game = Game(excluded=frozenset({999})).apply(100)
        for champion in (100, 999, -1, True, 1.0, "100"):
            with self.subTest(champion=champion), self.assertRaises(ValueError):
                game.apply(champion)

    def test_role_locks_and_undo(self):
        game = Game()
        for c in range(1000, 1006):
            game = game.apply(c)
        game = game.apply(100, 0).apply(110, 1).apply(120, 2).apply(130, 3)
        with self.assertRaises(ValueError):
            game.set_role(130, 0)
        self.assertEqual(game.set_role(130, 4).locks("blue"), {100: 0, 130: 4})
        self.assertNotIn(130, game.set_role(130, None).locks("blue"))
        self.assertEqual(game.undo().turn, ("pick", "blue"))

    def test_fearless_carries_picks_of_both_teams_not_bans(self):
        first = complete_game()
        series = Series(current=first).finish("Team A", swap=True, first="red")
        self.assertEqual(series.current.teams, ("Team B", "Team A"))
        self.assertEqual(series.current.first, "red")
        self.assertEqual(len(series.current.excluded), 10)
        self.assertNotIn(first.bans("blue")[0], series.current.excluded)
        self.assertEqual(series.score, {"Team B": 0, "Team A": 1})
        with self.assertRaises(ValueError):
            series.current.apply(first.picks("red")[0])

    def test_bo5_game_five_has_forty_previous_picks(self):
        series = Series()
        for i, winner in enumerate(("Team A", "Team B", "Team A", "Team B")):
            series = replace(series, current=complete_game(series.current, i * 2)).finish(winner, swap=True)
        self.assertFalse(series.over)
        self.assertEqual(len(series.current.excluded), 40)
        final = complete_game(series.current, 8)
        self.assertEqual(len(final.used), 60)  # 40 prior picks + 10 picks + 10 bans.
        self.assertEqual(len(final.used - set(final.picks("blue") + final.picks("red"))), 50)
        series = replace(series, current=final).finish("Team A")
        self.assertTrue(series.over)

    def test_standard_mode_does_not_carry_picks(self):
        series = Series(best_of=3, fearless=False, current=complete_game()).finish("Team A")
        self.assertFalse(series.current.excluded)
        self.assertFalse(complete_game(series.current).turn)

    def test_finish_requires_complete_game_and_valid_winner(self):
        for series, winner in ((Series(), "Team A"), (Series(current=complete_game()), "Other team")):
            with self.assertRaises(ValueError):
                series.finish(winner)
        series = Series(best_of=1, current=complete_game()).finish("Team B")
        with self.assertRaises(ValueError):
            series.finish("Team B")

    def test_save_load_validates_replayed_actions_and_teams(self):
        series = Series(current=complete_game()).finish("Team B", swap=True)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "series.json"
            save_series(path, series)
            self.assertEqual(load_series(path), series)
        doc = series.to_dict()
        doc["completed"][0]["game"]["actions"][0]["kind"] = "pick"
        with self.assertRaises(ValueError):
            Series.from_dict(doc)
        doc = series.to_dict()
        doc["completed"][0]["game"]["teams"][0] = "Impostor"
        with self.assertRaises(ValueError):
            Series.from_dict(doc)

    def test_series_load_rejects_reused_fearless_champ_and_extra_game(self):
        series = Series(current=complete_game()).finish("Team A")
        doc = series.to_dict()
        doc["current"]["actions"] = [{"kind": "ban", "side": "blue", "champion": 100}]
        with self.assertRaises(ValueError):
            Series.from_dict(doc)

    def test_wrong_json_shapes_raise_reviewable_validation_errors(self):
        for value in ([], None, "text", 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Series.from_dict(value)
        doc = Series().to_dict()
        doc["current"]["actions"] = [7]
        with self.assertRaises(ValueError):
            Series.from_dict(doc)
        doc = Series(best_of=1, current=complete_game()).finish("Team A").to_dict()
        doc["current"]["actions"] = [{"kind": "ban", "side": "blue", "champion": 9999}]
        with self.assertRaises(ValueError):
            Series.from_dict(doc)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.catalog, self.roles = catalog_fixture()

    def test_import_oe_csv_skips_team_rows_reports_unknowns_and_deduplicates(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "oe.csv"
            path.write_text("gameid,date,league,year,split,side,position,playerid,playername,teamname,champion,result\n"
                            "g1,2026-06-01 12:00:00,LEC,2026,Spring,Blue,top,p1,Player 1,Team A,Champion 100,1\n"
                            "g1,2026-06-01 12:00:00,LEC,2026,Spring,Blue,team,,,Team A,,1\n"
                            "g2,2026-06-01 12:00:00,LEC,2026,Spring,Red,mid,p2,Player 2,Team B,Unknown,0\n", encoding="utf-8-sig")
            history = History()
            report = history.import_file(path, self.catalog)
            self.assertEqual((report.added, report.ignored, report.errors), (1, 1, 1))
            row = next(iter(history.records.values()))
            self.assertEqual(row.event, "LEC · 2026 · Spring")
            self.assertEqual(row.player, "p1")
            self.assertEqual(history.import_file(path, self.catalog).duplicates, 1)

    def test_import_rejects_wrong_formats_and_honors_cancellation(self):
        with TemporaryDirectory() as directory:
            for name, content in (("wrong.json", '{"unrelated": []}'), ("wrong.csv", "not,a,participant,file\n")):
                path = Path(directory) / name
                path.write_text(content, encoding="utf-8")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    History().import_file(path, self.catalog)
            path = Path(directory) / "valid.json"
            from dataclasses import asdict
            path.write_text(json.dumps([asdict(record("g1"))]), encoding="utf-8")
            history = History()
            report = history.import_file(path, self.catalog, cancelled=lambda: True)
            self.assertFalse(history.records)
            self.assertEqual(report.added, 0)

    def test_cache_round_trip_preserves_stable_player_identity(self):
        history = History([record("g1"), record("g2", side="red", win=False)])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "history.json.gz"
            history.save(path)
            restored = History.load(path, self.catalog)
            self.assertEqual(restored.records, history.records)

    def test_json_normalization_and_required_fields(self):
        row = dict(game_id="g", date="2026-06-01Z", tournament="Cup", team="A", side="Blue",
                   role="0", player_name="Player", player_id=None, champion=100, win=True)
        parsed = parse_row(row, self.catalog)
        self.assertEqual((parsed.role, parsed.player), (0, "name:player"))
        for field in ("date", "team", "champion", "win"):
            broken = dict(row)
            broken.pop(field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                parse_row(broken, self.catalog)

    def test_last_x_is_role_specific_player_history_and_cutoff_prevents_future(self):
        rows = [record(f"g{i}", champion=100 + i, date=f"2026-06-{i + 1:02d}T12:00:00+00:00",
                       team="Old team" if i < 3 else "Team A") for i in range(8)]
        rows += [record("other-role", role=1, champion=110), record("other-player", player="p2", champion=109)]
        context = Context(self.catalog, self.roles, History(rows), ("Team A", "Team B"),
                          {"blue": {0: ("p1", "Player")}}, last_x=3, cutoff="2026-06-06T23:59:00Z")
        counts, wins, n = context.players["blue", 0]
        self.assertEqual(n, 3)
        self.assertEqual(set(counts), {103, 104, 105})
        self.assertEqual(context.players["blue", 1][2], 0)

    def test_latest_roster_respects_cutoff(self):
        history = History([record("old", player="old"), record("new", date="2026-07-01T00:00:00Z", player="new")])
        self.assertEqual(history.roster("Team A", "2026-06-10Z")[0][0], "old")

    def test_previous_event_fallback_only_for_that_team_before_current_event(self):
        history = History([record("spring", event="Spring", champion=101, date="2026-04-01T00:00:00Z"),
                           record("summer", event="Summer", champion=100),
                           record("other-cup", event="Other", team="Other team", champion=102, date="2026-05-01T00:00:00Z"),
                           record("future", event="Future", champion=103, date="2026-12-01T00:00:00Z")])
        context = Context(self.catalog, self.roles, history, ("Team A", "Team B"), {},
                          event="Summer", cutoff="2026-07-01Z")
        self.assertEqual(context.sources["blue"]["fallback"], "Spring")
        self.assertEqual(context.meta["blue", 0][1], {101: 1})
        self.assertFalse(context.sources["red"]["fallback"])

    def test_five_current_games_remove_previous_event_fallback(self):
        rows = [record("old", event="Spring", date="2026-04-01T00:00:00Z")]
        rows += [record(f"new{i}") for i in range(5)]
        context = Context(self.catalog, self.roles, History(rows), ("Team A", "Team B"), {},
                          event="Summer", cutoff="2026-07-01Z")
        self.assertEqual(context.sources["blue"]["games"], 5)
        self.assertEqual(context.sources["blue"]["fallback"], "")

    def test_strict_five_percent_roles_and_manual_flex_override(self):
        self.roles["tiers"]["MIXED"]["100"]["probabilities"] = [.951, .049, 0, 0, 0]
        context = Context(self.catalog, self.roles, History(), ("A", "B"), {})
        self.assertFalse(context.eligible("blue", 100, 1))
        game = Game()
        for c in range(1000, 1006):
            game = game.apply(c)
        self.assertTrue(context.assignments(game.apply(100, 1), "blue"))
        self.assertEqual(context.assignments(game.apply(100, 1), "blue")[0][1][1], 100)

    def test_unknown_role_samples_not_fabricated(self):
        context = Context(self.catalog, {}, History(), ("A", "B"), {})
        self.assertFalse(context.proposals(Game(), 8))

    def test_past_bans_do_not_reduce_fearless_reserves(self):
        context = Context(self.catalog, self.roles, History(), ("A", "B"), {}, games_left=2)
        self.assertEqual(context.reserve_value(Game()), context.reserve_value(Game().apply(100)))

    def test_rollout_can_fill_both_teams_without_offrole_picks(self):
        context = Context(self.catalog, self.roles, History(), ("A", "B"), {})
        game = Game()
        while game.turn:
            proposal = context.proposals(game, 3)
            self.assertTrue(proposal)
            game = game.apply(proposal[0])
        for side in SIDES:
            slots = context.assignments(game, side)[0][1]
            self.assertEqual(len(set(slots)), 5)
            self.assertTrue(all(context.eligible(side, c, r) for r, c in enumerate(slots)))


class TwoPlyContext:
    def proposals(self, game, width):
        return ([1, 2] if game.turn[1] == "blue" else [3, 4])[:width]

    def assignments(self, game, side, limit=2):
        fixed = [a.champion for a in game.actions if a.kind == "pick" and a.side == side]
        return [(0, tuple(fixed))]

    def plan_adjustment(self, blue, red):
        return 0

    def reserve_value(self, game):
        return 0


def two_ply_game():
    game = Game()
    while len(game.actions) < 18:
        game = game.apply(1000 + len(game.actions))
    return game


class PlannerTests(unittest.TestCase):
    @staticmethod
    def evaluator(blue, red):
        assert len(blue) == len(red) == 5
        assert len(set(blue + red)) == 10
        return {(1, 3): 80, (1, 4): 20, (2, 3): 55, (2, 4): 52}[blue[-1], red[-1]]

    def test_non_greedy_pick_survives_opponents_best_response(self):
        game = two_ply_game()
        greedy = Planner(TwoPlyContext(), self.evaluator).run(game, max_depth=0, roots=2, width=2)
        planned = Planner(TwoPlyContext(), self.evaluator).run(game, max_depth=1, roots=2, width=2)
        self.assertEqual(greedy.lines[0].champion, 1)
        self.assertEqual(planned.lines[0].champion, 2)
        self.assertEqual(planned.lines[0].score, 52)
        self.assertEqual([a.champion for a in planned.lines[0].continuation], [2, 4])
        self.assertEqual(planned.depth, 1)

    def test_red_ranking_minimizes_blue_utility(self):
        game = two_ply_game().apply(1)
        result = Planner(TwoPlyContext(), self.evaluator).run(game, roots=2, width=2)
        self.assertEqual(result.lines[0].champion, 4)
        self.assertEqual(result.lines[0].score, 20)

    def test_timeout_keeps_only_last_fully_completed_depth(self):
        elapsed = [0.0]
        def evaluate(blue, red):
            elapsed[0] += 1
            return self.evaluator(blue, red)
        result = Planner(TwoPlyContext(), evaluate, clock=lambda: elapsed[0]).run(
            two_ply_game(), seconds=2.5, roots=2, width=2, max_depth=2)
        self.assertTrue(result.timed_out)
        self.assertEqual(result.depth, 0)
        self.assertEqual(len(result.lines), 2)

    def test_cancelled_partial_first_iteration_is_not_published(self):
        event = Event()
        def evaluate(blue, red):
            event.set()
            return self.evaluator(blue, red)
        result = Planner(TwoPlyContext(), evaluate, cancelled=event).run(two_ply_game(), roots=2)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.lines, ())
        self.assertEqual(result.depth, -1)

    def test_no_inference_on_incomplete_draft(self):
        catalog, roles = catalog_fixture()
        context = Context(catalog, roles, History(), ("A", "B"), {})
        seen = []
        def evaluate(blue, red):
            self.assertEqual(len(blue), 5)
            self.assertEqual(len(red), 5)
            self.assertNotIn(-1, blue + red)
            self.assertEqual(len(set(blue + red)), 10)
            seen.append((blue, red))
            return 50
        result = Planner(context, evaluate).run(Game(), roots=3, width=2, max_depth=1)
        self.assertTrue(result.lines)
        self.assertTrue(seen)
        self.assertTrue(all(len(line.continuation) == 20 for line in result.lines))

    def test_early_ban_search_also_branches_over_first_pick_responses(self):
        catalog, roles = catalog_fixture()
        context = Context(catalog, roles, History(), ("A", "B"), {})
        branched = []
        original = context.proposals
        def proposals(game, width):
            if width > 1:
                branched.append(len(game.actions))
            return original(game, width)
        context.proposals = proposals
        result = Planner(context, lambda b, r: 50).run(Game(), roots=2, width=2, max_depth=1)
        self.assertTrue(result.lines)
        self.assertIn(6, branched)
        self.assertFalse(any(0 < step < 6 for step in branched))

    def test_ban_search_excludes_opponent_threat_from_full_continuation(self):
        catalog, roles = catalog_fixture()
        history = History([record(f"g{i}", champion=100, player="enemy") for i in range(10)])
        context = Context(catalog, roles, history, ("A", "B"), {"red": {0: ("enemy", "Enemy")}})
        def evaluate(blue, red):
            return 20 if 100 in red else 60
        result = Planner(context, evaluate).run(Game(), roots=10, width=2, max_depth=0)
        self.assertEqual(result.lines[0].champion, 100)
        self.assertNotIn(100, result.lines[0].red)


class FakeModels:
    def __init__(self, catalog, tier="MIXED"):
        self.tier = tier

    def strengths(self):
        return {}

    def select(self, tier):
        self.tier = tier

    def evaluate(self, blue, red):
        return 50 + (sum(blue) - sum(red)) / 10000


class ApplicationTests(unittest.TestCase):
    def test_solo_cache_is_reloaded_on_next_analysis(self):
        before = self.window.context()
        row = record("KR_123", champion=266)
        self.window.rosters = {"blue": {0: (row.player, row.player_name)}}
        History([row]).save(Path(self.directory.name) / "solo_history.json.gz")
        after = self.window.context()
        self.assertIsNot(before, after)
        self.assertEqual(after.personal_samples["blue", 0]["solo"], 1)

    def test_collector_launch_uses_saved_role_target_and_separate_process(self):
        self.window.preferences["last_x"] = 75
        with patch("caedrel_ai.application.subprocess.Popen") as process:
            self.window.collect_solo()
            args = process.call_args.args[0]
            self.assertIn("caedrel_ai.solo_queue", args)
            self.assertEqual(args[args.index("--target") + 1], "75")
            self.assertEqual(args[args.index("--scan-limit") + 1], "375")
            self.window.solo_process = None

    def test_long_preparation_modes_reach_planner_and_survive_ui_rebuild(self):
        self.window.models = FakeModels(self.window.catalog)
        for seconds, roots, width in ((60, 16, 5), (180, 20, 5), (600, 24, 6)):
            with self.subTest(seconds=seconds):
                index = self.window.budget_box.findData(seconds)
                self.assertGreaterEqual(index, 0)
                self.window.budget_box.setCurrentIndex(index)
                with patch("caedrel_ai.application.Planner") as planner, patch.object(
                    self.window, "start_job", side_effect=lambda function, callback, status: function(Event(), lambda _: None)
                ):
                    self.window.plan()
                    options = planner.return_value.run.call_args.kwargs
                    self.assertEqual((options["seconds"], options["roots"], options["width"], options["max_depth"]),
                                     (seconds, roots, width, 19))
                saved = json.loads((Path(self.directory.name) / "settings.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["budget"], seconds)
                self.window.build_ui()
                self.assertEqual(self.window.budget_box.currentData(), seconds)

    @classmethod
    def setUpClass(cls):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = TemporaryDirectory()
        from caedrel_ai.application import MainWindow
        self.window = MainWindow(storage=self.directory.name, model_factory=FakeModels, autoload=False)

    def tearDown(self):
        if self.window.worker:
            self.window.cancel()
            self.wait_job()
        self.window.close()
        self.app.processEvents()
        self.directory.cleanup()

    def wait_job(self):
        from PyQt6.QtTest import QTest
        for _ in range(500):
            self.app.processEvents()
            if not self.window.worker:
                return
            QTest.qWait(5)
        self.fail("Worker did not finish")

    def test_startup_preloads_models_and_independent_settings(self):
        self.assertFalse(self.window.plan_button.isEnabled())
        self.window.bootstrap()
        self.wait_job()
        self.assertTrue(self.window.plan_button.isEnabled())
        self.assertEqual(self.window.models.tier, "MIXED")
        self.window.preferences["auto"] = True
        self.window.language = "hu"
        self.window.apply_champion(266)
        self.window.persist()
        saved = json.loads((Path(self.directory.name) / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["language"], "hu")
        self.assertTrue(saved["auto"])
        self.assertEqual(load_series(Path(self.directory.name) / "autosave.json").current.actions[0].champion, 266)

    def test_prediction_model_cannot_be_used_before_tier_load_succeeds(self):
        self.window.models = FakeModels(self.window.catalog)
        self.window.preferences["tier"] = "MASTER"
        self.window.refresh()
        self.assertFalse(self.window.plan_button.isEnabled())
        self.window.plan()
        self.assertFalse(self.window.busy)

    def test_plan_apply_undo_and_role_override(self):
        self.window.models = FakeModels(self.window.catalog)
        self.window.plan()
        self.wait_job()
        self.assertTrue(self.window.result.lines)
        self.assertEqual(self.window.table.rowCount(), len(self.window.result.lines))
        first = self.window.result.lines[0].champion
        self.window.apply_selected()
        self.assertEqual(self.window.series.current.actions[-1].champion, first)
        self.assertIsNone(self.window.result)
        self.window.undo()
        self.assertFalse(self.window.series.current.actions)

    def test_history_and_series_persist_separately_from_original_app(self):
        self.window.history = History([record("g", champion=266)])
        self.window.history.save(Path(self.directory.name) / "history.json.gz")
        self.window.bootstrap()
        self.wait_job()
        self.assertEqual(len(self.window.history.records), 1)
        self.assertEqual(self.window.coverage_label.text(), "1 games")

    def test_close_cancels_worker_before_quitting(self):
        from PyQt6.QtTest import QTest
        started = Event()
        def work(cancelled, progress):
            started.set()
            cancelled.wait(2)
        self.window.show()
        self.window.start_job(work, lambda _: None, "Planning…")
        for _ in range(100):
            self.app.processEvents()
            if started.is_set():
                break
            QTest.qWait(5)
        self.window.close()
        self.wait_job()
        self.assertFalse(self.window.isVisible())
        self.assertFalse(self.window.busy)

    def test_current_roster_reference_and_historical_cutoff(self):
        now = datetime.now(timezone.utc)
        self.window.history = History([record("old", champion=266, player="old-player", date=(now - timedelta(days=10)).isoformat())])
        self.window.roster_bundle = {"fetched_at": (now - timedelta(days=2)).isoformat(), "players": [
            {"player_id": "new-player", "player_name": "New player", "team": "Team A", "role": 0, "substitute": False,
             "role_seen_in_primary_history": True}]}
        self.assertEqual(self.window.preferred_roster("Team A")[0], ("new-player", "New player"))
        self.window.preferences["cutoff"] = (now - timedelta(days=5)).isoformat()
        self.assertEqual(self.window.preferred_roster("Team A")[0][0], "old-player")

    def test_ambiguous_current_starters_are_not_guessed(self):
        self.window.roster_bundle = {"fetched_at": "2020-01-01T00:00:00Z", "players": [
            {"player_id": "a", "player_name": "A", "team": "Team A", "role": 0, "role_seen_in_primary_history": True},
            {"player_id": "b", "player_name": "B", "team": "Team A", "role": 0, "role_seen_in_primary_history": True}]}
        self.assertEqual(self.window.preferred_roster("Team A"), {})

    def test_unconfirmed_role_is_not_automatically_filled(self):
        self.window.roster_bundle = {"fetched_at": "2020-01-01T00:00:00Z", "players": [
            {"player_id": "content-creator", "player_name": "Example", "team": "Team A", "role": 0,
             "role_seen_in_primary_history": False}]}
        self.assertEqual(self.window.preferred_roster("Team A"), {})

    def test_changing_opponent_preserves_my_manual_roster(self):
        self.window.rosters = {"blue": {0: ("manual", "My choice")}}
        self.window.team_boxes["red"].setCurrentText("Different opponent")
        self.window.teams_changed()
        self.assertEqual(self.window.rosters["blue"], {0: ("manual", "My choice")})


if __name__ == "__main__":
    unittest.main()
