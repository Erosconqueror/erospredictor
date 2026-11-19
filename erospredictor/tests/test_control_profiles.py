import os
import unittest
from unittest.mock import patch
from services.champion_traits import TraitLibrary, team_summary

KEYS = ('cc', 'hard_cc', 'soft_cc', 'cc_access', 'follow_up')


class ControlProfileTests(unittest.TestCase):
    def test_all_installed_champions_have_sourced_review_and_timing_metadata(self):
        library = TraitLibrary(observations={}, overrides={})
        rows = library.control_profiles['champions']
        self.assertEqual(set(rows), set(library.basics['champions']))
        for riot, row in rows.items():
            self.assertEqual(row['name'], library.basics['champions'][riot]['name'])
            profile = library.profile(riot, 0)
            for key in KEYS:
                self.assertTrue(1 <= profile['values'][key] <= 5, (riot, key))
                self.assertIn('Kísérleti CC/follow-up', profile['sources'][key])
            self.assertEqual(set(row['timing']), set('QWER'))
            self.assertTrue(row['reason'])
            self.assertTrue(row['source'].startswith('https://ddragon.leagueoflegends.com/'))

    def test_no_enemy_cc_is_different_from_unknown_and_user_corrections_are_applied(self):
        library = TraitLibrary(observations={}, overrides={})
        ezreal = library.profile('81', 3)['values']
        self.assertEqual(ezreal['hard_cc'], 1)
        self.assertEqual(ezreal['soft_cc'], 1)
        self.assertGreater(ezreal['follow_up'], 1)
        by_name = {row['name']: riot for riot, row in library.control_profiles['champions'].items()}
        for name, expected in [('Locke', (2,1,2,3,4)), ('Aphelios', (2.5,2.5,2.5,2.5,3)),
                               ('Gnar', (4,4.5,2.5,2.5,4)), ('Samira', (2,2,1,2,3.5))]:
            values = library.profile(by_name[name], 0)['values']
            self.assertEqual(tuple(values[key] for key in KEYS), expected)
        unknown = TraitLibrary({'champions': {'99999': {'name': 'Future Tank', 'tags': ['Tank']}}}, {}, {})
        self.assertNotIn('cc', unknown.profile('99999', 0)['values'])

    def test_manual_override_and_unknown_clear_take_precedence_without_measured_samples(self):
        library = TraitLibrary(observations={}, overrides={'12': {'0': {'hard_cc': 2, 'follow_up': None}}})
        profile = library.profile('12', 0)
        self.assertEqual(profile['values']['hard_cc'], 2)
        self.assertNotIn('follow_up', profile['values'])
        self.assertEqual(profile['samples'], 0)
        self.assertEqual(library.profile('12', 1)['values']['hard_cc'], 5)


class ControlListTests(unittest.TestCase):
    def test_review_list_displays_all_champions_and_opens_selected_profile_without_models(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt6.QtWidgets import QApplication, QTabWidget
        from unittest.mock import MagicMock
        from view.main_window import MainWindow
        from view.trait_dialog import TraitDialog
        from ui_test_support import isolate_preferences
        app = QApplication.instance() or QApplication([])
        isolate_preferences(self)
        library = TraitLibrary(observations={}, overrides={})
        names = {entry['name']: i for i, entry in enumerate(library.basics['champions'].values())}
        window = MainWindow(sorted(names), names)
        self.addCleanup(window.close)
        window._pool_mapping = {riot: names[entry['name']] for riot, entry in library.basics['champions'].items()}
        window.controller = MagicMock()
        with patch.object(window, '_get_trait_library', return_value=library):
            dialog = TraitDialog(window)
            self.addCleanup(dialog.close)
            self.assertEqual(dialog.control_table.rowCount(), len(names))
            self.assertIn('alap-CD', dialog.control_evidence.toPlainText())
            name = dialog.control_table.item(0,0).text()
            dialog.edit_control_row(0, dialog.findChild(QTabWidget))
            self.assertEqual(dialog.champion.currentText(), name)
            self.assertEqual(dialog.findChild(QTabWidget).currentIndex(), 2)
        window.controller.predict_match.assert_not_called()
        window.controller.recommend_champs.assert_not_called()
