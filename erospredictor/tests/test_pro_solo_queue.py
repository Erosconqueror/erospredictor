from dataclasses import replace
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from caedrel_ai.solo_queue import Collector, collector_lock, extract
from caedrel_ai.history import Context, History, Catalog, Record


class SoloQueueTests(unittest.TestCase):
    def test_only_one_collector_can_use_storage(self):
        with TemporaryDirectory() as d:
            with collector_lock(d):
                with self.assertRaises((RuntimeError, OSError)):
                    with collector_lock(d):
                        self.fail("Second collector acquired lock")
    def setUp(self):
        self.catalog = Catalog({"0": "Example"}, {"100": 0})
        self.player = dict(player_id="leaguepedia:Example", player_name="Example", role=2, accounts=[])
        self.raw = dict(metadata={"matchId": "KR_1"}, info=dict(queueId=420, gameDuration=1000,
            gameStartTimestamp=1780000000000, gameVersion="16.10.1", participants=[
                dict(puuid="p", teamPosition="MIDDLE", championId=100, win=True, teamId=100)]))

    def test_extract_uses_recorded_role_and_stable_player_identity(self):
        row = extract(self.raw, "p", self.player, self.catalog)
        self.assertEqual((row.role, row.player, row.champion), (2, "leaguepedia:Example", 100))
        self.raw["info"]["participants"][0]["teamPosition"] = ""
        self.assertIsNone(extract(self.raw, "p", self.player, self.catalog))

    def test_remakes_and_non_solo_queues_are_excluded(self):
        for field, value in (("gameDuration", 200), ("queueId", 440)):
            raw = dict(self.raw, info=dict(self.raw["info"], **{field: value}))
            self.assertIsNone(extract(raw, "p", self.player, self.catalog))

    def test_last_x_each_source_is_role_specific_and_does_not_change_event_meta(self):
        row = extract(self.raw, "p", self.player, self.catalog)
        pro = replace(row, event="Cup", team="Team A", date="2026-01-01T00:00:00+00:00")
        solo = [replace(row, game_id=f"KR_{i}", date=f"2026-02-{i+1:02d}T00:00:00+00:00") for i in range(5)]
        solo.append(replace(row, game_id="offrole", role=0))
        solo.append(replace(row, game_id="future", date="2030-01-01T00:00:00+00:00"))
        kwargs = dict(catalog=self.catalog, role_data={}, history=History([pro]), teams=("Team A", "B"),
            rosters={"blue": {2: (row.player, "Example")}}, event="Cup", last_x=3, cutoff="2026-12-01Z")
        baseline = Context(**kwargs)
        context = Context(**kwargs, solo_history=History(solo))
        self.assertEqual(context.personal_samples["blue", 2], {"pro": 1, "solo": 3})
        self.assertEqual(context.players["blue", 2][2], 4)
        self.assertEqual(context.meta, baseline.meta)
        self.assertEqual(context.sources, baseline.sources)

    def test_checkpoint_resume_does_not_fetch_finished_account_again(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            (path / "current_rosters.json").write_text(json.dumps({"players": [self.player]}), encoding="utf-8")
            with patch("caedrel_ai.solo_queue.load_catalog", return_value=self.catalog):
                collector = Collector(d, target=1)
                client = Mock()
                client.get_match_ids.return_value = ["KR_1"]
                collector.client = lambda: client
                collector.details = lambda *a: self.raw
                entry = ("kr:Example#123", self.player, "kr", "p")
                collector.account(entry)
                collector.account(entry)
                self.assertEqual(client.get_match_ids.call_count, 1)
                self.assertEqual(len(History.load(path / "solo_history.json.gz", self.catalog).records), 1)
                collector.db.close()
                resumed = Collector(d, target=1)
                resumed.client = Mock(side_effect=AssertionError("No client call expected"))
                resumed.account(entry)
                resumed.db.close()

    def test_ambiguous_accounts_are_never_attributed_to_either_player(self):
        with TemporaryDirectory() as d:
            players = [dict(self.player, player_id=name, accounts=[{"region": "kr", "riot_id": "Example#123"}])
                       for name in ("one", "two")]
            (Path(d) / "current_rosters.json").write_text(json.dumps({"players": players}), encoding="utf-8")
            with patch("caedrel_ai.solo_queue.load_catalog", return_value=self.catalog):
                collector = Collector(d)
                collector.resolve = lambda p, a: ("kr:Example#123", p, "kr", "same-puuid")
                collector.account = Mock(side_effect=AssertionError("Ambiguous account must not be collected"))
                collector.run()
                collector.account.assert_not_called()
                self.assertEqual(collector.state["ambiguous_accounts"], 1)


if __name__ == "__main__":
    unittest.main()
