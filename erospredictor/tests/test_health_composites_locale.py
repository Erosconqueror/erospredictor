import os
import unittest
from unittest.mock import patch

from services.champion_traits import TraitLibrary, extract_observations, team_summary, _balanced_tags
from services.frontline_metrics import frontline, rates
from services.composite_traits import combinations
from services.trait_metrics import tag_priority


class HealthAndFrontlineTests(unittest.TestCase):
    def test_full_roster_separate_health_axes_and_review_queue(self):
        lib = TraitLibrary(observations={}, overrides={})
        self.assertEqual(set(lib.basics['champions']), set(lib.health_damage['champions']))
        self.assertTrue(lib.health_damage['pending_review'])
        for riot, row in lib.health_damage['champions'].items():
            self.assertEqual(row['name'], lib.basics['champions'][riot]['name'])
            self.assertTrue(row['source'].startswith('https://ddragon.leagueoflegends.com/'))
            for value in row['values'].values():
                self.assertTrue(value is None or 1 <= value <= 5)
        self.assertEqual(lib.profile('145', 3)['values']['percent_health'], lib.health_damage['champions']['145']['values']['percent_health'])
        self.assertEqual(lib.profile('887', 0)['values']['percent_health'], 5)
        for riot in ('84', '166'):
            self.assertEqual(lib.profile(riot, 2)['values']['percent_health'], 1)
        self.assertTrue(all(set(row['values']) == {'percent_health'} for row in lib.health_damage['champions'].values()))
        self.assertEqual(lib.profile('67', 3)['values']['percent_health'], lib.health_damage['champions']['67']['values']['percent_health'])
        self.assertEqual(lib.profile('36', 0)['values']['percent_health'], lib.health_damage['champions']['36']['values']['percent_health'])
        self.assertEqual(lib.profile('86', 0)['values']['percent_health'], lib.health_damage['champions']['86']['values']['percent_health'])
        # The builder's baseline rules are separate from editable reviewed scores.
        import importlib.util
        from pathlib import Path
        spec=importlib.util.spec_from_file_location('hp_builder',Path(__file__).resolve().parents[2]/'dev-scripts/build_health_damage_profiles.py')
        builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        source={'version':'test','data':{name:{'name':name,'key':riot} for name,riot in
                [('Pyke','555'),('Urgot','6'),('Syndra','134'),('Gwen','887'),('Zed','238')]}}
        baseline=builder.build(source)['champions']
        for riot in ('555','6','134'):
            self.assertEqual(baseline[riot]['values']['percent_health'],1)
        self.assertIsNone(baseline['238']['values']['percent_health'])
        lib.overrides = {'67': {'3': {'percent_health': None}}}
        self.assertNotIn('percent_health', lib.profile('67', 3)['values'])

    def test_collection_derives_self_healing_from_same_participant_only(self):
        player = dict(championId=1, teamPosition='TOP', timePlayed=600, totalHeal=900, totalHealsOnTeammates=400)
        result = extract_observations({'participants': [player]})[0]['metrics']
        self.assertEqual(result['self_heal_per_min'], [50, 1])
        for change in ({'totalHealsOnTeammates': 1000}, {'totalHeal': None}, {'totalHealsOnTeammates': None}):
            result = extract_observations({'participants': [dict(player, **change)]})[0]['metrics']
            self.assertNotIn('self_heal_per_min', result)

    def test_frontline_guard_exact_data_preference_and_legacy_estimate(self):
        baseline = {('GOLD', key): (10000, 100) for key in ('taken_per_min', 'mitigated_per_min', 'self_heal_per_min')}
        metrics = {key: [20000, 100] for _, key in baseline}
        self.assertGreater(frontline(metrics, baseline, 'GOLD')['score'], 4)
        metrics['mitigated_per_min'] = [1000, 100]
        self.assertLessEqual(frontline(metrics, baseline, 'GOLD')['score'], 2.5)
        self.assertFalse(frontline(metrics, baseline, 'GOLD')['estimated'])
        metrics.pop('self_heal_per_min')
        self.assertIsNone(frontline(metrics, baseline, 'GOLD'))
        metrics.update(healing_per_min=[30000, 100], ally_heal_per_min=[20000, 100])
        self.assertTrue(frontline(metrics, baseline, 'GOLD')['estimated'])
        metrics['self_heal_per_min'] = [5000, 100]
        self.assertEqual(rates(metrics)['self_heal_per_min'], (50, 100, False))


class CompositeTests(unittest.TestCase):
    def test_unknown_is_not_a_weakness_and_coverage_is_required(self):
        self.assertEqual(combinations({}, 5), [])
        summary = {'range': dict(score=1, known=2), 'engage': dict(score=1, known=2)}
        self.assertEqual(combinations(summary, 5), [])
        self.assertEqual(combinations(summary, 2)[0]['key'], 'can_be_kited')
        positive = {key: dict(score=5, known=1) for key in ('engage', 'hard_cc', 'aoe_damage')}
        self.assertEqual(combinations(positive, 5)[0]['key'], 'wombo_combo')

    def test_one_slot_parent_priority_and_no_repeated_parent(self):
        summary = {key: dict(score=5, known=5) for key in ('engage', 'hard_cc', 'aoe_damage')}
        composite = combinations(summary, 5)[0]
        parents = [dict(key=key, tone='positive', score=5, priority=100, extreme=True,
                        measured=key == 'aoe_damage') for key in composite['parents']]
        selected = _balanced_tags(parents+[composite], team=True)
        self.assertEqual([item['key'] for item in selected], ['wombo_combo'])
        self.assertEqual(tag_priority(selected[0]), tag_priority(parents[-1]))
        self.assertLessEqual(len(composite['tooltip'].split()), 6)


class LocaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        from services.localization import set_language
        set_language('hu')

    def test_lossless_toggle_and_controller_values_unchanged(self):
        from services.localization import set_language, tr
        from view.localized_widgets import QLabel, QComboBox, QLineEdit
        from PyQt6.QtWidgets import QComboBox as NativeCombo
        set_language('en')
        label = QLabel('Beállítások')
        combo = QComboBox(); combo.addItem('Összes saját hős', 'canonical')
        line = QLineEdit(); line.setText('Az én hőseim')
        raw = QComboBox(); raw.addRawItem('Beállítások')
        self.assertEqual(label.text(), 'Settings')
        self.assertEqual(NativeCombo.itemText(combo, 0), 'All my champions')
        self.assertEqual(combo.currentText(), 'Összes saját hős')
        self.assertEqual(combo.currentData(), 'canonical')
        combo.setEditable(True); combo.setEditText('Aatr')
        self.assertEqual(combo.currentText(), 'Aatr')
        set_language('hu')
        self.assertEqual(label.text(), 'Beállítások')
        self.assertEqual(line.text(), 'Az én hőseim')
        self.assertEqual(combo.currentText(), 'Aatr')
        self.assertEqual(NativeCombo.itemText(raw, 0), 'Beállítások')
        self.assertEqual(tr('Can be kited out'), 'Könnyen kite-olható')
        set_language('en')
        self.assertEqual(label.text(), 'Settings')

    def test_latest_document_and_clear_survive_language_changes(self):
        from services.localization import set_language, tr
        from view.localized_widgets import QTextBrowser
        from services.ui_preferences import validated
        set_language('en')
        browser = QTextBrowser()
        browser.setHtml('<b>Beállítások</b>')
        browser.setPlainText('Bezárás')
        set_language('hu')
        self.assertEqual(browser.toPlainText(), 'Bezárás')
        browser.clear()
        set_language('en')
        self.assertEqual(browser.toPlainText(), '')
        self.assertEqual(tr('Draft elmentve: custom.json'), 'Draft saved: custom.json')
        self.assertEqual(validated({'language': 'hu'}), {'language': 'hu'})
        self.assertEqual(validated({'language': 'unknown'}), {})

    def test_rich_text_markup_not_translated_and_default_preferences_english(self):
        from services.localization import set_language, tr, language
        from view.main_window import MainWindow
        set_language('en')
        text = "<a href='Beállítások'>Beállítások</a>"
        self.assertEqual(tr(text), "<a href='Beállítások'>Settings</a>")
        with patch('view.main_window.load_ui_preferences', return_value={}), patch('view.main_window.save_ui_preferences', return_value=True):
            w = MainWindow(['Ahri'], {'Ahri': 0})
            self.assertEqual(language(), 'en')
            self.assertEqual(w.options_dialog.language_combo.currentData(), 'en')
            self.assertIn('Draft assistant', w.header_title.text())
            w.options_dialog.language_combo.setCurrentIndex(1)
            self.assertEqual(language(), 'hu')
            self.assertEqual(w._pending_ui_preferences['language'], 'hu')
            w.close()
