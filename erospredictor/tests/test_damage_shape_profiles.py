import os
import unittest
from unittest.mock import patch, MagicMock
from services.champion_traits import TraitLibrary, team_summary, _balanced_tags


class DamageShapeTests(unittest.TestCase):
    def test_all_champions_have_independent_sourced_ratings_and_geometry_is_qualified(self):
        lib = TraitLibrary(observations={}, overrides={})
        rows = lib.damage_shapes['champions']
        self.assertEqual(set(rows), set(lib.basics['champions']))
        for riot, row in rows.items():
            self.assertEqual(row['name'], lib.basics['champions'][riot]['name'])
            profile = lib.profile(riot, 0)
            for key in ('aoe_damage', 'single_target_damage'):
                self.assertTrue(1 <= profile['values'][key] <= 5)
                self.assertEqual(profile['evidence'][key], 'ability_estimate')
            self.assertTrue(row['reason'])
            self.assertEqual(set(row['cast_ranges']), set('QWER'))
        self.assertEqual(lib.profile('67', 3)['values']['aoe_damage'], 1)  # Vayne without item AoE.
        self.assertEqual(lib.profile('67', 3)['values']['single_target_damage'], 5)
        self.assertEqual(lib.profile('63', 2)['values']['aoe_damage'], 5)  # Brand is strong in both.
        self.assertEqual(lib.profile('63', 2)['values']['single_target_damage'], 4)
        for name, expected in [('Locke', (3.5,4.5)), ('Yunara', (4.5,4)), ('Aphelios', (4.5,4))]:
            row = next(row for row in rows.values() if row['name'] == name)
            self.assertEqual(tuple(row['values'][key] for key in ('aoe_damage','single_target_damage')), expected)

    def test_manual_overrides_unknown_and_team_aggregation(self):
        lib = TraitLibrary(observations={}, overrides={'67': {'3': {'aoe_damage': 3, 'single_target_damage': None}}})
        profile = lib.profile('67', 3)
        self.assertEqual(profile['values']['aoe_damage'], 3)
        self.assertEqual(profile['evidence']['aoe_damage'], 'manual')
        self.assertNotIn('single_target_damage', profile['values'])
        unknown = TraitLibrary({'champions': {'99999': {'name':'Future Mage','tags':['Mage']}}}, {}, {})
        self.assertNotIn('aoe_damage', unknown.profile('99999',0)['values'])
        profiles = [dict(values=dict(aoe_damage=score)) for score in (5,4,1)]
        self.assertAlmostEqual(team_summary(profiles)['aoe_damage']['score'], 4.65)

    def test_measured_tags_outrank_ability_estimates_but_not_damage_deficits(self):
        candidates = [dict(key='aoe_damage', priority=100, tone='positive', extreme=True),
                      dict(key='team_sustain', measured=True, priority=1, tone='positive', extreme=True),
                      dict(key='magic_damage', measured=True, priority=0, tone='negative', extreme=True)]
        self.assertEqual([c['key'] for c in _balanced_tags(candidates)], ['magic_damage','team_sustain','aoe_damage'])
        row = dict(champion=1,role=0,tier='GOLD',patch='16.7',metrics={
            'cc_seconds_per_min':[180,30], 'ally_heal_per_min':[9000,30], 'ally_shield_per_min':[9000,30]})
        lib = TraitLibrary({}, {'patches':['16.7'],'rows':[row]}, {'1': {'0': {'team_sustain':5}}})
        profile = lib.profile('1',0,'GOLD')
        self.assertEqual(profile['evidence']['cc_use'], 'measured')
        self.assertEqual(profile['evidence']['team_sustain'], 'manual')

    def test_full_review_table_opens_profile_without_model_calls(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PyQt6.QtWidgets import QApplication,QTabWidget
        from view.main_window import MainWindow
        from view.trait_dialog import TraitDialog
        from ui_test_support import isolate_preferences
        app = QApplication.instance() or QApplication([])
        isolate_preferences(self)
        lib = TraitLibrary(observations={}, overrides={})
        names = {c['name']:i for i,c in enumerate(lib.basics['champions'].values())}
        w = MainWindow(sorted(names), names)
        self.addCleanup(w.close)
        w._pool_mapping = {riot:names[c['name']] for riot,c in lib.basics['champions'].items()}
        w.controller = MagicMock()
        with patch.object(w,'_get_trait_library',return_value=lib):
            dialog = TraitDialog(w)
            self.addCleanup(dialog.close)
            self.assertEqual(dialog.damage_shape_table.rowCount(), len(names))
            self.assertIn('cast-range',dialog.damage_shape_evidence.toPlainText())
            name = dialog.damage_shape_table.item(0,0).text()
            dialog.edit_damage_shape_row(0,dialog.findChild(QTabWidget))
            self.assertEqual(dialog.champion.currentText(),name)
        w.controller.predict_match.assert_not_called()
        w.controller.recommend_champs.assert_not_called()
