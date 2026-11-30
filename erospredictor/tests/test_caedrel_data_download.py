"""Public-source download contract, import compatibility and conservative retries."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from caedrel_ai.download_data import (CargoClient, account_candidates, complete_games, download,
                                    canonicalize_players, fetch_matches, install_history, normalize_record,
                                    participant_rows, quoted, retry_delay)
from caedrel_ai.history import Catalog, History


def fixtures():
    mapping = {str(100 + role * 10 + side): role * 2 + side for role in range(5) for side in range(2)}
    catalog = Catalog({str(index): f"Champion {riot}" for riot, index in mapping.items()}, mapping)
    rows = []
    for role, name in enumerate(("Top", "Jungle", "Mid", "Bot", "Support")):
        for side in range(2):
            rows.append(dict(game_id="Game1", date="2026-11-01 12:00:00", event="League/2026/Finals", patch="26.20",
                team=f"Team {side}", side=str(side + 1), role=name, player_page=f"Player {role}-{side}",
                player_name=f"P{role}{side}", champion=catalog.names[100 + role * 10 + side],
                win="Yes" if side == 0 else "No", league="LoL Champions Korea"))
    return catalog, rows


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.catalog, self.rows = fixtures()

    def test_normalizes_side_outcome_and_stable_wiki_identity(self):
        row = normalize_record(self.rows[0], self.catalog)
        self.assertEqual((row.side, row.win, row.role, row.champion), ("blue", True, 0, 100))
        self.assertEqual(row.player, "leaguepedia:Player 0-0")
        self.assertEqual(row.game_id, "leaguepedia:Game1")
        self.assertTrue(row.date.endswith("+00:00"))

    def test_requires_explicit_result_side_and_canonical_player(self):
        for field, value in (("side", "unknown"), ("win", "unknown"), ("player_page", "")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                normalize_record(dict(self.rows[0], **{field: value}), self.catalog)

    def test_only_complete_ten_player_drafts_are_exported(self):
        records = [normalize_record(row, self.catalog) for row in self.rows]
        valid, invalid = complete_games(records)
        self.assertEqual(len(valid), 10)
        self.assertEqual(invalid, [])
        for broken in (records[:-1], [replace(records[0], champion=records[1].champion)] + records[1:],
                       [replace(records[0], win=False)] + records[1:]):
            valid, invalid = complete_games(broken)
            self.assertFalse(valid)
            self.assertEqual(invalid, ["leaguepedia:Game1"])

    def test_accounts_need_explicit_supported_region_and_riot_tag(self):
        rows = account_candidates("'''KR:''' Hide on bush#KR1<br>Old Name<br>'''EUW:''' Example # TAG<br>'''CN:''' Name#CN1")
        self.assertEqual(rows, [{"region": "kr", "riot_id": "Hide on bush#KR1", "verified": False},
                                {"region": "euw1", "riot_id": "Example#TAG", "verified": False}])
        self.assertFalse(account_candidates("Name#Tag without region"))

    def test_query_values_are_escaped(self):
        self.assertEqual(quoted("Anyone's Legend"), "'Anyone\\'s Legend'")

    def test_grouped_team_rows_expand_without_additional_requests(self):
        blue = [row for row in self.rows if row["side"] == "1"]
        group = dict(blue[0], participants=",".join("~".join(row[k] for k in ("role", "player_page", "player_name", "champion", "win")) for row in blue))
        client = Mock()
        expanded = participant_rows(client, group)
        self.assertEqual(len(expanded), 5)
        self.assertEqual([row["champion"] for row in expanded], [row["champion"] for row in blue])
        client.query.assert_not_called()

    def test_ambiguous_or_truncated_group_falls_back_to_original_participants(self):
        client = Mock()
        client.query.return_value = self.rows[:5]
        group = dict(self.rows[0], participants="truncated,data")
        self.assertEqual(participant_rows(client, group), self.rows[:5])
        self.assertEqual(client.query.call_count, 1)

    def test_match_checkpoint_skips_finished_year_on_restart(self):
        client = Mock()
        client.query.return_value = self.rows
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            rows, audit = fetch_matches(client, [2026], self.catalog, "2026-11-30Z", logger=lambda *a, **k: None, checkpoint=checkpoint)
            self.assertEqual(len(rows), 10)
            client.query.reset_mock()
            restored, audit = fetch_matches(client, [2026], self.catalog, "2026-11-30Z", logger=lambda *a, **k: None, checkpoint=checkpoint)
            client.query.assert_not_called()
            self.assertEqual(rows, restored)

    def test_download_outputs_csv_importable_by_existing_app(self):
        client = Mock()
        client.resolve_pages.return_value = {}
        roster = dict(player_name="P00", player_page="Player 0-0", team="Team 0", role="Top", substitute="0",
                      soloqueue_ids="'''KR:''' Public account#KR1")
        client.query.side_effect = lambda **kwargs: self.rows if kwargs["tables"].startswith("Scoreboard") else [roster]
        with TemporaryDirectory() as directory:
            path, summary = download(directory, [2026], client=client, catalog=self.catalog, logger=lambda *a, **k: None)
            history = History()
            report = history.import_file(path, self.catalog)
            self.assertEqual((report.added, report.errors), (10, 0))
            self.assertEqual(summary["games"], 1)
            self.assertEqual(summary["current_roster_players"], 1)
            self.assertEqual(summary["public_account_candidates"], 1)
            doc = json.loads((Path(directory) / "current_rosters.json").read_text(encoding="utf-8"))
            self.assertEqual(doc["players"][0]["player_id"], "leaguepedia:Player 0-0")
            self.assertIn("by-sa", summary["license"])
            self.assertFalse((Path(directory) / "download_checkpoint.json").exists())

    def test_empty_download_does_not_replace_existing_output(self):
        client = Mock()
        client.query.return_value = []
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tier1_2026_history.csv"
            path.write_text("previous", encoding="utf-8")
            with self.assertRaises(ValueError):
                download(directory, [2026], client=client, catalog=self.catalog, logger=lambda *a, **k: None)
            self.assertEqual(path.read_text(encoding="utf-8"), "previous")

    def test_install_preserves_settings_and_drafts_and_is_idempotent(self):
        client = Mock()
        client.resolve_pages.return_value = {}
        client.query.side_effect = lambda **kwargs: self.rows if kwargs["tables"].startswith("Scoreboard") else []
        with TemporaryDirectory() as directory:
            output, storage = Path(directory) / "download", Path(directory) / "app"
            download(output, [2026], client=client, catalog=self.catalog, logger=lambda *a, **k: None)
            storage.mkdir()
            for filename in ("settings.json", "autosave.json"):
                (storage / filename).write_text('{"manual":"keep"}', encoding="utf-8")
            first = install_history(output, storage, self.catalog)
            second = install_history(output, storage, self.catalog)
            self.assertEqual(first.added, 10)
            self.assertEqual((second.added, second.duplicates), (0, 10))
            self.assertEqual(len(History.load(storage / "history.json.gz", self.catalog).records), 10)
            self.assertTrue((storage / "history.before_pro_refresh.json.gz").exists())
            for filename in ("settings.json", "autosave.json"):
                self.assertEqual((storage / filename).read_text(encoding="utf-8"), '{"manual":"keep"}')

    def test_mediawiki_json_rate_limit_waits_and_retries_same_query(self):
        first, second = Mock(), Mock()
        first.status_code = second.status_code = 200
        first.json.return_value = {"error": {"code": "ratelimited"}}
        second.json.return_value = {"cargoquery": [{"title": {"ID": "Example"}}]}
        session = Mock(headers={})
        session.get.side_effect = [first, second]
        waits = []
        result = CargoClient(session, sleeper=waits.append, logger=lambda *a, **k: None).query(tables="Players", limit=1)
        self.assertEqual(result, [{"ID": "Example"}])
        self.assertGreaterEqual(sum(waits), 60)
        self.assertEqual(session.get.call_args_list[0], session.get.call_args_list[1])

    def test_http_retry_after_is_respected(self):
        response = Mock(status_code=429, headers={"Retry-After": "90"})
        self.assertGreaterEqual(retry_delay(response, 0), 90)
        response.headers = {"Retry-After": "nan"}
        self.assertEqual(retry_delay(response, 0), 60)

    def test_explicit_wiki_redirects_merge_player_identity_without_name_guessing(self):
        records = [normalize_record(self.rows[0], self.catalog)]
        client = Mock()
        client.resolve_pages.return_value = {records[0].player: "leaguepedia:Canonical page"}
        players = [{"player_id": records[0].player}]
        updated, players, aliases = canonicalize_players(client, records, players)
        self.assertEqual(updated[0].player, "leaguepedia:Canonical page")
        self.assertEqual(players[0]["player_id"], updated[0].player)

    def test_canonical_page_resolver_follows_normalization_and_redirects(self):
        response = Mock(status_code=200)
        response.json.return_value = {"query": {"normalized": [{"from": "old", "to": "Old"}],
            "redirects": [{"from": "Old", "to": "Current"}], "pages": [{"title": "Current"}]}}
        session = Mock(headers={}); session.get.return_value = response
        result = CargoClient(session, sleeper=lambda _: None, logger=lambda *a, **k: None).resolve_pages(["old"])
        self.assertEqual(result, {"leaguepedia:old": "leaguepedia:Current"})

    def test_non_json_shape_becomes_clear_error(self):
        response = Mock(status_code=200)
        response.json.return_value = ["not a Cargo response"]
        session = Mock(headers={})
        session.get.return_value = response
        with self.assertRaises(ValueError):
            CargoClient(session, sleeper=lambda _: None).query(tables="Players")


if __name__ == "__main__":
    unittest.main()
