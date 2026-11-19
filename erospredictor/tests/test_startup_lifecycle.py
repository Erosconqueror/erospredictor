import unittest
from unittest.mock import MagicMock,patch

class ModelPreloadTests(unittest.TestCase):
    def test_switching_back_restores_models_weights_and_errors_without_io(self):
        from model.core_model import CoreModel
        core=CoreModel(MagicMock())
        core.load_ensemble_weights=MagicMock(side_effect=lambda div:setattr(core,'ensemble_weights',{'division':div}))
        with patch('model.core_model.torch',None):
            core.load_models('GOLD');gold=core.models;errors=core.load_errors
            core.load_models('IRON')
            core.load_models('GOLD')
        self.assertIs(core.models,gold)
        self.assertIs(core.load_errors,errors)
        self.assertEqual(core.ensemble_weights,{'division':'GOLD'})
        self.assertEqual(core.load_ensemble_weights.call_count,2)

    def test_preload_visits_all_ranks_and_restores_preferred_without_predictions(self):
        from model.core_model import CoreModel
        core=CoreModel(MagicMock());core.load_ensemble_weights=MagicMock()
        with patch('model.core_model.torch',None),patch.object(core,'predict_match') as predict:
            core.preload_models(['GOLD','MIXED','IRON'])
            self.assertEqual(core.active_div,'GOLD')
            self.assertEqual(core.load_ensemble_weights.call_count,3)
            core.load_models('IRON')
            self.assertEqual(core.load_ensemble_weights.call_count,3)
            predict.assert_not_called()
        with patch.object(core,'load_models') as load:
            core.preload_models(['GOLD','IRON'],cancelled=lambda:True)
            load.assert_not_called()


class ShutdownTests(unittest.TestCase):
    def test_close_hides_window_discards_callback_and_exits_after_worker(self):
        import os,threading
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtTest import QTest
        from view.main_window import MainWindow
        from ui_test_support import isolate_preferences
        type(self).app=QApplication.instance() or QApplication([])
        isolate_preferences(self)
        window=MainWindow(['Ahri'],{'Ahri':0});window.show()
        release=threading.Event();callback=MagicMock()
        window._start_task(lambda:release.wait(2),callback)
        window.close()
        self.assertTrue(window._close_requested)
        self.assertFalse(window.isVisible())
        release.set()
        for _ in range(100):
            QTest.qWait(10)
            if not window._busy:break
        self.assertFalse(window._busy)
        callback.assert_not_called()
        window.close()
