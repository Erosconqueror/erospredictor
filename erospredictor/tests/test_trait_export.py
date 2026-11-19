import unittest
from unittest.mock import MagicMock, patch
import export_champion_traits as script


class ExportWindowTests(unittest.TestCase):
    def run_export(self, argv):
        db = MagicMock()
        db.get_trait_patches.return_value = ['16.18', '16.19', '16.20', '16.21', '16.22', '16.23']
        def export(db, patches, path, report):
            report.update(patches=patches, rows=10, phase_samples=0)
            return True
        with patch.object(script, 'DataManager', return_value=db), patch.object(script, 'export_observations', side_effect=export) as mocked, \
                patch('sys.argv', ['export_champion_traits.py']+argv), patch('builtins.print') as output:
            script.main()
        db.close.assert_called_once()
        return mocked.call_args.args[1], output

    def test_default_window_follows_database_and_warns_about_absent_new_measurements(self):
        patches, output = self.run_export([])
        self.assertEqual(patches, ['16.19', '16.20', '16.21', '16.22', '16.23'])
        self.assertTrue(any('No new 23/34-minute' in str(call) for call in output.call_args_list))

    def test_explicit_patch_window_is_preserved(self):
        patches, _ = self.run_export(['--patches', '16.20', '16.21'])
        self.assertEqual(patches, ['16.20', '16.21'])
