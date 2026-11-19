import sys
import json
import os
import ctypes
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer
from view.main_window import MainWindow
from controller.controller import Controller
from model.data_manager import DataManager
from services import feature_flags
from configs import TARGET_TIERS

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def run_predictor():
    """Starts the main predictor application and builds the MVC architecture."""
    try:
        appid = 'erosconqueror.erospredictor.app.1.0'
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(appid)
    except AttributeError:
        pass

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet("QToolTip { background-color: #101014; color: #F2F2F5; border: 1px solid #484852; padding: 5px; font-size: 12px; }")
    
    db = DataManager(False)
    names_dict = db.get_champion_names()
    names_list = sorted(list(names_dict.values()))
    name_map = {name: int(cid) for cid, name in names_dict.items()}
    
    meta_data = db.load_meta_champs() or {}
    
    view = MainWindow(names_list, name_map)
    view.set_meta_data(meta_data)
    view.show()
    def startup():
        if view._close_requested:
            return
        preferred = view.cb_rank.currentText()
        preferred = "MIXED" if preferred == "ALL RANKS" else preferred
        view.lbl_dash_title.setText("Loading models…")
        def load():
            ctrl = Controller()
            ctrl.core_model.preload_models(list(dict.fromkeys([preferred, "MIXED", *TARGET_TIERS])),
                                          cancelled=lambda: view._close_requested)
            return ctrl
        def ready(ctrl):
            ctrl.view = view
            view.set_controller_and_mapping(ctrl, name_map)
            view._reset_dash()
            if feature_flags.PERSONAL_HISTORY_ENABLED:
                QTimer.singleShot(0, view._on_startup_history)
        view._start_task(load, ready)
    QTimer.singleShot(0, startup)
    sys.exit(app.exec())

if __name__ == "__main__":
    run_predictor()
