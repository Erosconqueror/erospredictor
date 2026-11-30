"""The standalone Qt application. No imports from the existing app's UI."""
from dataclasses import replace
from datetime import datetime, timezone
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from threading import Event

from PyQt6.QtCore import Qt, QThread, QTimer, QDateTime, QSize, QTranslator, QLibraryInfo, pyqtSignal
from PyQt6.QtGui import QIcon, QColor, QFont
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QCheckBox, QSpinBox,
    QDateTimeEdit, QDialog, QDialogButtonBox, QFormLayout, QFileDialog,
    QMessageBox, QListWidget, QListWidgetItem, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QSplitter, QTextBrowser, QFrame, QCompleter,
)

from .domain import Game, Series, ROLES, SIDES, atomic_json, load_series, save_series
from .history import History, Context, normalized, timestamp
from .i18n import translate
from .search import Planner
from .shared import SHARED, TIERS, SharedModels, load_catalog, load_roles

LOG = logging.getLogger(__name__)
SEARCH_PRESETS = {
    5: ("Live · 5 s", 8, 3, 6),
    20: ("Preparation · 20 s", 12, 4, 10),
    60: ("Preparation · 1 min", 16, 5, 19),
    180: ("Preparation · 3 min", 20, 5, 19),
    600: ("Preparation · 10 min", 24, 6, 19),
}
STYLE = """
QWidget { background:#131820; color:#e2e8f2; font-family:'Segoe UI'; font-size:13px; }
QMainWindow, QDialog { background:#10141c; }
QLabel#title { font-size:25px; font-weight:700; color:#f1cf89; }
QLabel#muted { color:#8f9fb5; font-size:12px; }
QLabel#turn { font-size:20px; font-weight:700; }
QFrame#card { background:#1a2230; border:1px solid #303e51; border-radius:10px; }
QFrame#card QLabel { background:transparent; }
QPushButton { background:#263448; border:1px solid #3c506b; border-radius:5px; padding:8px 13px; }
QPushButton:hover { background:#344961; border-color:#85a8d2; }
QPushButton:disabled { color:#637188; background:#1a2330; border-color:#263244; }
QPushButton#primary { background:#2568ad; border-color:#438fd5; font-weight:700; }
QPushButton#primary:hover { background:#337fc6; }
QComboBox, QLineEdit, QSpinBox, QDateTimeEdit { background:#1b2635; border:1px solid #3b4d64;
    padding:6px; border-radius:4px; min-height:20px; }
QComboBox QAbstractItemView { background:#1b2635; selection-background-color:#335980; }
QListWidget, QTableWidget, QTextBrowser { background:#161e2a; border:1px solid #2e3c50;
    border-radius:5px; alternate-background-color:#1d2838; }
QListWidget::item { padding:8px 5px; border-bottom:1px solid #263347; }
QListWidget::item:selected, QTableWidget::item:selected { background:#294b70; color:white; }
QHeaderView::section { background:#202d3f; color:#9fb6d3; padding:9px; border:0; }
QTableWidget::item { padding:8px; }
QCheckBox { spacing:7px; }
QToolTip { background-color:#050505; color:#f5f5f5; border:1px solid #444; padding:5px; }
QSplitter::handle { background:#10141c; width:10px; }
QScrollBar:vertical { background:#18212e; width:11px; }
QScrollBar::handle:vertical { background:#465a73; min-height:25px; border-radius:4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0px; }
"""


def app_folder():
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "CaedrelAI"


class Worker(QThread):
    result = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function
        self.cancelled = Event()

    def run(self):
        try:
            self.result.emit(self.function(self.cancelled, self.progress.emit))
        except Exception as exc:
            LOG.exception("Background operation failed")
            self.error.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self, *, storage=None, model_factory=SharedModels, autoload=True):
        super().__init__()
        self.storage = Path(storage) if storage else app_folder()
        self.storage.mkdir(parents=True, exist_ok=True)
        self.model_factory = model_factory
        self.preferences = {}
        try:
            path = self.storage / "settings.json"
            if path.exists():
                self.preferences = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(self.preferences, dict):
                    self.preferences = {}
        except (OSError, ValueError, TypeError):
            LOG.exception("Could not read settings")
        self.language = self.preferences.get("language", "en")
        self.catalog = load_catalog()
        self.roles = load_roles()
        self.history, self.models, self.worker = History(), None, None
        self.solo_history, self._solo_stamp = History(), None
        self.solo_process = None
        self.series, self.rosters, self.result = Series(), {}, None
        self.roster_bundle = {}
        try:
            path = self.storage / "current_rosters.json"
            if path.exists():
                bundle = json.loads(path.read_text(encoding="utf-8"))
                if bundle.get("version") == 1 and isinstance(bundle.get("players"), list):
                    timestamp(bundle["fetched_at"])
                    self.roster_bundle = bundle
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            LOG.exception("Could not read current roster bundle")
        self._context_key, self._context_value = None, None
        self._closing, self._rebuilding = False, False
        self._qt_translator = None
        self.last_error = ""
        try:
            path = self.storage / "autosave.json"
            if path.exists():
                self.series = load_series(path, self.catalog)
            self.rosters = {side: {int(role): tuple(player) for role, player in bucket.items()}
                            for side, bucket in self.preferences.get("rosters", {}).items() if side in SIDES}
            aliases = self.roster_bundle.get("player_aliases", {})
            if isinstance(aliases, dict):
                self.rosters = {side: {role: (aliases.get(player[0], player[0]), player[1]) for role, player in bucket.items()}
                                for side, bucket in self.rosters.items()}
        except (OSError, ValueError, TypeError, KeyError):
            LOG.exception("Could not restore series/rosters")
            self.last_error = "Invalid series file"
        self.setWindowIcon(QIcon(str(SHARED / "assets/mainicon.png")))
        self.resize(1420, 880)
        self.setMinimumSize(1100, 720)
        self.setStyleSheet(STYLE)
        self.build_ui()
        self.refresh()
        if autoload:
            QTimer.singleShot(0, self.bootstrap)

    def tr(self, text):
        return translate(text, self.language)

    def label(self, text, muted=False):
        label = QLabel(self.tr(text))
        if muted:
            label.setObjectName("muted")
        return label

    def button(self, text, callback, primary=False):
        button = QPushButton(self.tr(text))
        if primary:
            button.setObjectName("primary")
        button.clicked.connect(callback)
        return button

    def build_ui(self):
        self._rebuilding = True
        self.sync_qt_language()
        self.setWindowTitle("Caedrel AI · " + self.tr("Pro draft planner"))
        old = self.takeCentralWidget()
        if old:
            old.deleteLater()
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 18, 22, 15)
        layout.setSpacing(13)
        header = QHBoxLayout()
        title = self.label("Caedrel AI")
        title.setObjectName("title")
        header.addWidget(title)
        header.addWidget(self.label("Pro draft planner", True))
        header.addStretch()
        self.import_button = self.button("Import history", self.import_history)
        self.import_button.setToolTip(self.tr("Import Oracle's Elixir CSV or normalized JSON."))
        self.new_button = self.button("New series", self.new_series)
        self.open_button = self.button("Open series", self.open_series)
        self.save_button = self.button("Save series", self.save_as)
        self.settings_button = self.button("Settings", self.settings)
        for widget in (self.import_button, self.new_button, self.open_button, self.save_button, self.settings_button):
            header.addWidget(widget)
        layout.addLayout(header)
        setup = QGridLayout()
        self.team_boxes = {}
        for column, side in enumerate(SIDES):
            box = QComboBox()
            box.setEditable(True)
            box.setMinimumWidth(200)
            box.addItems(self.history.teams())
            box.setCurrentText(self.series.current.teams[column])
            box.lineEdit().editingFinished.connect(self.teams_changed)
            box.activated.connect(self.teams_changed)
            self.team_boxes[side] = box
            setup.addWidget(self.label("Blue team" if side == "blue" else "Red team"), 0, column)
            setup.addWidget(box, 1, column)
        self.event_box = QComboBox()
        self.event_box.addItem(self.tr("No event selected"), "")
        for event in self.history.events():
            self.event_box.addItem(event, event)
        desired = self.preferences.get("event", "")
        self.event_box.setCurrentIndex(max(0, self.event_box.findData(desired)))
        self.event_box.currentIndexChanged.connect(self.event_changed)
        setup.addWidget(self.label("Tournament"), 0, 2)
        setup.addWidget(self.event_box, 1, 2)
        setup.setColumnStretch(2, 2)
        self.coverage_label = self.label("No imported pro history", True)
        setup.addWidget(self.coverage_label, 0, 3)
        self.series_label = self.label("")
        setup.addWidget(self.series_label, 1, 3)
        layout.addLayout(setup)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.pick_lists, self.roster_labels, self.ban_labels, self.source_labels = {}, {}, {}, {}
        splitter.addWidget(self.team_card("blue"))
        center = QWidget()
        middle = QVBoxLayout(center)
        middle.setContentsMargins(3, 0, 3, 0)
        self.turn_label = self.label("")
        self.turn_label.setObjectName("turn")
        middle.addWidget(self.turn_label)
        self.turn_hint = self.label("Ranking belongs to the team on turn.", True)
        middle.addWidget(self.turn_hint)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", self.tr("Champion"), self.tr("Plan score"), self.tr("Likely reply")])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setIconSize(QSize(32, 32))
        self.table.itemDoubleClicked.connect(self.details)
        middle.addWidget(self.table, 1)
        self.search_info = self.label("", True)
        self.search_info.setWordWrap(True)
        middle.addWidget(self.search_info)
        self.score_hint = self.label("Model estimate + pool fit + fearless reserves; not pro winrate.", True)
        self.score_hint.setWordWrap(True)
        middle.addWidget(self.score_hint)
        result_actions = QHBoxLayout()
        self.details_button = self.button("Details", self.details)
        self.apply_result_button = self.button("Apply selected", self.apply_selected)
        result_actions.addWidget(self.details_button)
        result_actions.addStretch()
        result_actions.addWidget(self.apply_result_button)
        middle.addLayout(result_actions)
        splitter.addWidget(center)
        splitter.addWidget(self.team_card("red"))
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([270, 800, 270])
        layout.addWidget(splitter, 1)

        self.excluded_label = self.label("", True)
        self.excluded_label.setWordWrap(True)
        self.excluded_label.setToolTip(self.tr("Previous picks, both teams. Current bans reset each game."))
        layout.addWidget(self.excluded_label)
        manual = QHBoxLayout()
        self.champion_box = QComboBox()
        self.champion_box.setEditable(True)
        self.champion_box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.champion_box.setMinimumWidth(230)
        self.champion_box.addItem(self.tr("Search champions…"), None)
        for riot, name in sorted(self.catalog.names.items(), key=lambda row: row[1].casefold()):
            self.champion_box.addItem(name, riot)
        self.champion_box.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.champion_box.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.role_box = QComboBox()
        self.role_box.addItem(self.tr("Auto / flex"), None)
        for i, role in enumerate(ROLES):
            self.role_box.addItem(self.tr(role), i)
        self.apply_button = self.button("Apply", self.apply_manual)
        self.undo_button = self.button("Undo", self.undo)
        self.finish_button = self.button("Finish game", self.finish_game)
        for widget in (self.champion_box, self.role_box, self.apply_button, self.undo_button):
            manual.addWidget(widget)
        manual.addStretch()
        manual.addWidget(self.finish_button)
        layout.addLayout(manual)
        footer = QHBoxLayout()
        self.plan_button = self.button("Plan draft", self.plan, True)
        self.budget_box = QComboBox()
        for seconds, (caption, _, _, _) in SEARCH_PRESETS.items():
            self.budget_box.addItem(self.tr(caption), seconds)
        self.budget_box.setCurrentIndex(max(0, self.budget_box.findData(self.preferences.get("budget", 5))))
        self.budget_box.currentIndexChanged.connect(self.budget_changed)
        self.auto_box = QCheckBox(self.tr("Auto replan"))
        self.auto_box.setChecked(bool(self.preferences.get("auto", False)))
        self.auto_box.setToolTip(self.tr("Automatic recommendations follow each applied action."))
        self.auto_box.toggled.connect(self.auto_changed)
        self.cancel_button = self.button("Cancel", self.cancel)
        self.status_label = self.label("Ready", True)
        footer.addWidget(self.plan_button)
        footer.addWidget(self.budget_box)
        footer.addWidget(self.auto_box)
        footer.addWidget(self.button("Collect solo queue", self.collect_solo))
        footer.addWidget(self.cancel_button)
        footer.addStretch()
        footer.addWidget(self.status_label)
        layout.addLayout(footer)
        self._rebuilding = False

    def sync_qt_language(self):
        app = QApplication.instance()
        if self._qt_translator is not None:
            app.removeTranslator(self._qt_translator)
            self._qt_translator.deleteLater()
            self._qt_translator = None
        if self.language == "hu":
            translator = QTranslator(self)
            if translator.load("qtbase_hu", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
                app.installTranslator(translator)
                self._qt_translator = translator

    def team_card(self, side):
        card = QFrame()
        card.setObjectName("card")
        card.setMinimumWidth(240)
        card.setMaximumWidth(350)
        layout = QVBoxLayout(card)
        heading = self.label("Blue team" if side == "blue" else "Red team")
        heading.setStyleSheet("color:" + ("#68b8ff" if side == "blue" else "#ff8e9b") + ";font-size:16px;font-weight:700")
        layout.addWidget(heading)
        roster = self.label("", True)
        roster.setWordWrap(True)
        self.roster_labels[side] = roster
        layout.addWidget(roster)
        button = self.button("Roster", lambda: self.edit_roster(side))
        layout.addWidget(button)
        picks = QListWidget()
        picks.setToolTip(self.tr("Double-click a pick to change its role."))
        picks.setIconSize(QSize(38, 38))
        picks.itemDoubleClicked.connect(lambda item: self.edit_role(item.data(Qt.ItemDataRole.UserRole)))
        self.pick_lists[side] = picks
        layout.addWidget(picks, 1)
        layout.addWidget(self.label("Current bans", True))
        bans = self.label("")
        bans.setWordWrap(True)
        bans.setMinimumHeight(42)
        self.ban_labels[side] = bans
        layout.addWidget(bans)
        source = self.label("", True)
        source.setWordWrap(True)
        self.source_labels[side] = source
        layout.addWidget(source)
        return card

    def icon(self, champion):
        return QIcon(str(SHARED / "assets/icons" / f"{self.catalog.indices[champion]}.png"))

    @property
    def busy(self):
        return self.worker is not None

    def cutoff(self):
        return self.preferences.get("cutoff") or datetime.now(timezone.utc).isoformat()

    def current_players(self):
        if not self.roster_bundle or timestamp(self.roster_bundle["fetched_at"]) > timestamp(self.cutoff()):
            return []
        return [p for p in self.roster_bundle["players"] if isinstance(p, dict)
                and type(p.get("role")) is int and p["role"] in range(5)
                and all(isinstance(p.get(k), str) and p[k].strip() for k in ("player_id", "player_name", "team"))]

    def preferred_roster(self, team):
        players = [p for p in self.current_players() if p["team"] == team]
        if not players:
            return self.history.roster(team, self.cutoff())
        roster = {}
        for role in range(5):
            candidates = [p for p in players if p["role"] == role and not p.get("substitute", False)
                          and not p.get("trainee", False) and p.get("role_seen_in_primary_history", False)]
            # A transitional roster with two starters requires a manual choice.
            if len(candidates) == 1:
                roster[role] = (candidates[0]["player_id"], candidates[0]["player_name"])
        return roster

    def available_teams(self):
        return sorted(set(self.history.teams()) | {p["team"] for p in self.current_players()}, key=str.casefold)

    def context(self):
        solo_path = self.storage / "solo_history.json.gz"
        try:
            stamp = solo_path.stat().st_mtime_ns if solo_path.exists() else None
            if stamp != self._solo_stamp:
                self.solo_history = History.load(solo_path, self.catalog)
                self._solo_stamp = stamp
        except (OSError, ValueError):
            LOG.exception("Could not refresh solo queue evidence")
        key = (id(self.history), len(self.history.records), id(self.solo_history), self.series.current.teams,
               tuple((side, tuple(sorted(bucket.items()))) for side, bucket in sorted(self.rosters.items())),
               self.preferences.get("event", ""), self.preferences.get("last_x", 30), self.preferences.get("cutoff"),
               self.preferences.get("tier", "MIXED"), self.series.games_left, self.series.fearless,
               id(self.models), getattr(self.models, "tier", None))
        if key == self._context_key:
            return self._context_value
        value = Context(self.catalog, self.roles, self.history, self.series.current.teams, self.rosters,
                       self.preferences.get("event", ""), self.preferences.get("last_x", 30),
                       self.cutoff(), self.preferences.get("tier", "MIXED"),
                       self.series.games_left if self.series.fearless else 0,
                       self.models.strengths() if self.models else {}, solo_history=self.solo_history)
        self._context_key, self._context_value = key, value
        return value

    def refresh(self, invalidate=False):
        if invalidate:
            self.result = None
        game = self.series.current
        self.series_label.setText(f"BO{self.series.best_of}  ·  {self.tr('Game')} {min(len(self.series.completed) + 1, self.series.best_of)}"
                                  f"  ·  {' : '.join(str(self.series.score[t]) for t in game.teams)}"
                                  f"  ·  {self.tr('Full fearless' if self.series.fearless else 'Standard')}")
        self.coverage_label.setText(f"{len({r.game_id for r in self.history.records.values()}):,} {self.tr('games')}"
                                   if self.history.records else self.tr("No imported pro history"))
        turn = game.turn
        if self.series.over:
            self.turn_label.setText(self.tr("Series complete"))
        elif turn:
            self.turn_label.setText(f"{game.teams[SIDES.index(turn[1])]} · {self.tr(turn[0].title())} · {len(game.actions) + 1}/20")
            self.turn_label.setStyleSheet("color:" + ("#68b8ff" if turn[1] == "blue" else "#ff8e9b"))
        else:
            self.turn_label.setText(self.tr("Draft complete"))
        context = self.context()
        for i, side in enumerate(SIDES):
            if self.team_boxes[side].currentText() != game.teams[i]:
                self.team_boxes[side].setCurrentText(game.teams[i])
            self.team_boxes[side].setEnabled(not self.busy and not game.actions and not self.series.completed)
            self.roster_labels[side].setText(" · ".join(self.rosters.get(side, {}).get(r, ("", "—"))[1] for r in range(5)))
            self.pick_lists[side].clear()
            placement = context.assignments(game, side, 1)
            inferred = {c: r for _, slots in placement for r, c in enumerate(slots) if c != -1}
            for champion in game.picks(side):
                role = game.locks(side).get(champion, inferred.get(champion))
                role_text = self.tr(ROLES[role]) if role is not None else self.tr("Auto / flex")
                if champion not in game.locks(side):
                    role_text += " ↔"
                item = QListWidgetItem(self.icon(champion), f"{self.catalog.names[champion]}\n{role_text}")
                item.setData(Qt.ItemDataRole.UserRole, champion)
                self.pick_lists[side].addItem(item)
            self.ban_labels[side].setText(" · ".join(self.catalog.names[c] for c in game.bans(side)) or "—")
            source = context.sources[side]
            samples = sum(context.players[side, role][2] for role in range(5))
            text = f"{samples} {self.tr('Role games').lower()}"
            solo_samples = sum(context.personal_samples[side, r]["solo"] for r in range(5))
            if solo_samples:
                text += f" · Pro {samples - solo_samples} / Solo {solo_samples}"
            if source["fallback"]:
                text += f"\n{self.tr('Fallback')}: {source['fallback']} ({source['fallback_games']})"
            self.source_labels[side].setText(text)
        excluded = sorted(game.excluded, key=self.catalog.names.get)
        self.excluded_label.setText(f"{self.tr('Unavailable')}: {len(excluded)}  ·  " +
                                    (", ".join(self.catalog.names[c] for c in excluded) or "—"))
        self.role_box.setEnabled(not self.busy and bool(turn and turn[0] == "pick"))
        for widget in (self.import_button, self.new_button, self.open_button, self.save_button,
                       self.settings_button, self.event_box, self.champion_box, self.budget_box, self.auto_box):
            widget.setEnabled(not self.busy)
        self.apply_button.setEnabled(not self.busy and bool(turn) and not self.series.over)
        self.undo_button.setEnabled(not self.busy and bool(game.actions))
        self.finish_button.setEnabled(not self.busy and turn is None and not self.series.over)
        model_ready = self.models is not None and self.models.tier == self.preferences.get("tier", "MIXED")
        self.plan_button.setEnabled(not self.busy and model_ready and bool(turn) and not self.series.over)
        self.cancel_button.setEnabled(self.busy)
        self.apply_result_button.setEnabled(not self.busy and bool(self.result and self.result.lines) and not self.series.over)
        self.details_button.setEnabled(not self.busy and bool(self.result and self.result.lines))
        self.render_results()

    def render_results(self):
        self.table.setRowCount(0)
        if not self.result or not self.result.lines:
            if not self.busy:
                self.search_info.setText("")
            return
        side = self.series.current.turn[1]
        for index, line in enumerate(self.result.lines):
            self.table.insertRow(index)
            reply = line.continuation[1] if len(line.continuation) > 1 else None
            reply_text = (self.tr(reply.kind.title()) + " " + self.catalog.names[reply.champion]) if reply else "—"
            score = line.score if side == "blue" else 100 - line.score
            for column, text in enumerate((str(index + 1), self.catalog.names[line.champion], f"{score:.2f}", reply_text)):
                item = QTableWidgetItem(text)
                if column == 1:
                    item.setIcon(self.icon(line.champion))
                if column == 2:
                    item.setForeground(QColor("#8edcb0" if score >= 50 else "#ffaaaa"))
                    item.setToolTip(self.tr("Model estimate + pool fit + fearless reserves; not pro winrate."))
                self.table.setItem(index, column, item)
            self.table.setRowHeight(index, 56)
        self.table.selectRow(0)
        depth = self.result.depth
        text = (f"{self.tr('Bounded search')}: {1 + max(0, depth)} {self.tr('decision layers')} + {self.tr('Policy rollout').lower()}"
                f" · {self.result.candidates} {self.tr('branches')} · {self.result.evaluations} {self.tr('evaluations')}"
                f" · {self.result.elapsed:.1f}s")
        self.search_info.setText(text)

    def persist(self):
        self.preferences["language"] = self.language
        self.preferences["rosters"] = self.rosters
        atomic_json(self.storage / "settings.json", self.preferences)
        save_series(self.storage / "autosave.json", self.series)

    def start_job(self, function, callback, status):
        if self.busy:
            return
        worker = Worker(function, self)
        self.worker = worker
        worker.result.connect(lambda value: callback(value) if not self._closing else None)
        worker.error.connect(self.show_error)
        worker.progress.connect(self.status_label.setText)
        worker.finished.connect(self.job_finished)
        self.status_label.setText(self.tr(status))
        self.refresh()
        worker.start()

    def job_finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.refresh()
        if self._closing:
            self.close()

    def show_error(self, message):
        self.last_error = message
        self.status_label.setText(self.tr("Error"))
        if not self._closing:
            QMessageBox.warning(self, self.tr("Error"), self.tr(message))

    def bootstrap(self):
        def load(cancelled, progress):
            history = History.load(self.storage / "history.json.gz", self.catalog)
            if cancelled.is_set():
                return None
            models = self.model_factory(self.catalog, self.preferences.get("tier", "MIXED"))
            return history, models
        def loaded(value):
            if value is None:
                return
            self.history, self.models = value
            self.reload_choices()
            self.status_label.setText(self.tr("Ready"))
        self.start_job(load, loaded, "Loading models…")

    def reload_choices(self):
        for side, combo in self.team_boxes.items():
            text = self.series.current.teams[SIDES.index(side)]
            combo.clear()
            combo.addItems(self.available_teams())
            combo.setCurrentText(text)
        self.event_box.blockSignals(True)
        self.event_box.clear()
        self.event_box.addItem(self.tr("No event selected"), "")
        for event in self.history.events():
            self.event_box.addItem(event, event)
        self.event_box.setCurrentIndex(max(0, self.event_box.findData(self.preferences.get("event", ""))))
        self.event_box.blockSignals(False)

    def teams_changed(self, *_):
        if self.busy or self._rebuilding:
            return
        teams = tuple(self.team_boxes[s].currentText().strip() for s in SIDES)
        if teams == self.series.current.teams:
            return
        if self.series.current.actions or self.series.completed:
            self.show_error("Changing teams requires a new series.")
        elif not all(teams) or normalized(teams[0]) == normalized(teams[1]):
            self.show_error("Two distinct teams are required")
        else:
            previous_teams = self.series.current.teams
            self.series = replace(self.series, current=replace(self.series.current, teams=teams))
            self.rosters = {side: self.preferred_roster(team) if previous_teams[index] != team else self.rosters.get(side, {})
                            for index, (side, team) in enumerate(zip(SIDES, teams))}
            self.persist()
        self.refresh(True)

    def event_changed(self):
        if self._rebuilding:
            return
        self.preferences["event"] = self.event_box.currentData() or ""
        self.persist()
        self.refresh(True)

    def budget_changed(self):
        if not self._rebuilding:
            self.preferences["budget"] = self.budget_box.currentData()
            self.persist()

    def auto_changed(self, checked):
        if not self._rebuilding:
            self.preferences["auto"] = checked
            self.persist()

    def apply_champion(self, champion, role=None):
        if self.busy or self.series.over:
            return
        if champion not in self.catalog:
            raise ValueError("Unavailable champion")
        self.series = replace(self.series, current=self.series.current.apply(champion, role))
        self.persist()
        self.refresh(True)
        if self.auto_box.isChecked() and self.series.current.turn and self.models:
            QTimer.singleShot(0, self.plan)

    def apply_manual(self):
        try:
            champion = self.catalog.resolve(self.champion_box.currentText())
            role = self.role_box.currentData() if self.series.current.turn[0] == "pick" else None
            self.apply_champion(champion, role)
        except (ValueError, TypeError, IndexError) as exc:
            self.show_error(str(exc))

    def apply_selected(self):
        index = self.table.currentRow()
        if self.result and 0 <= index < len(self.result.lines):
            try:
                self.apply_champion(self.result.lines[index].champion)
            except ValueError as exc:
                self.show_error(str(exc))

    def undo(self):
        if not self.busy:
            self.series = replace(self.series, current=self.series.current.undo())
            self.persist()
            self.refresh(True)

    def cancel(self):
        if self.worker:
            self.worker.cancelled.set()

    def collect_solo(self):
        if self.solo_process is not None and self.solo_process.poll() is None:
            self.status_label.setText(self.tr("Solo queue collection is running"))
            return
        from .solo_queue import collector_lock
        try:
            with collector_lock(self.storage):
                pass
        except (OSError, RuntimeError):
            self.status_label.setText(self.tr("Solo queue collection is running"))
            return
        executable = Path(sys.executable)
        if executable.name.casefold() == "pythonw.exe":
            executable = executable.with_name("python.exe")
        target = self.preferences.get("last_x", 30)
        self.solo_process = subprocess.Popen([str(executable), "-m", "caedrel_ai.solo_queue",
            "--storage", str(self.storage.resolve()), "--target", str(target), "--scan-limit", str(max(300, target * 5))],
            cwd=str(SHARED.parent), creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0)
        self.status_label.setText(self.tr("Solo queue collection is running"))
        QTimer.singleShot(2000, self.poll_solo_process)

    def poll_solo_process(self):
        if self.solo_process is None or self._closing:
            return
        if self.solo_process.poll() is None:
            QTimer.singleShot(2000, self.poll_solo_process)
        elif not self.busy:
            self.refresh(True)
            self.status_label.setText(self.tr("Solo queue collection finished" if self.solo_process.returncode == 0
                                             else "Solo queue collection stopped; checkpoint kept"))

    def plan(self):
        if (self.busy or self.models is None or self.models.tier != self.preferences.get("tier", "MIXED")
                or not self.series.current.turn or self.series.over):
            return
        context, game = self.context(), self.series.current
        seconds = self.budget_box.currentData()
        _, roots, width, max_depth = SEARCH_PRESETS[seconds]
        language = self.language
        self.result = None
        def search(cancelled, progress):
            return Planner(context, self.models.evaluate, cancelled=cancelled).run(
                game, seconds=seconds, roots=roots, width=width, max_depth=max_depth,
                progress=lambda depth, n: progress(f"{translate('Planning…', language)} {depth + 1} · {n}"))
        def completed(result):
            self.result = result
            if not result.lines:
                self.status_label.setText(self.tr("Cancelled" if result.cancelled else "No complete ranking in this time budget. Try Preparation."))
            else:
                self.status_label.setText(self.tr("Cancelled" if result.cancelled else "Time budget reached" if result.timed_out else "Ready"))
        self.start_job(search, completed, "Planning…")

    def details(self, *_):
        index = self.table.currentRow()
        if not self.result or not 0 <= index < len(self.result.lines):
            return
        import html
        line = self.result.lines[index]
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr("Follow-up plan"))
        dialog.resize(680, 660)
        layout = QVBoxLayout(dialog)
        side = self.series.current.turn[1]
        probability = line.probability if side == "blue" else 100 - line.probability
        layout.addWidget(self.label(f"{self.catalog.names[line.champion]} · {self.tr('Shared model estimate')}: {probability:.2f}%"))
        layout.addWidget(self.label("Model estimate + pool fit + fearless reserves; not pro winrate.", True))
        browser = QTextBrowser()
        rows = []
        game = self.series.current
        for number, action in enumerate(line.continuation, len(game.actions) + 1):
            team = html.escape(game.teams[SIDES.index(action.side)])
            champion = html.escape(self.catalog.names[action.champion])
            rows.append(f"<tr><td>{number}</td><td>{team}</td><td>{self.tr(action.kind.title())}</td><td><b>{champion}</b></td></tr>")
        teams = []
        for name, slots in zip(game.teams, (line.blue, line.red)):
            teams.append(f"<p><b>{html.escape(name)}</b><br>" + " · ".join(
                f"{self.tr(ROLES[r])}: {html.escape(self.catalog.names[c])}" for r, c in enumerate(slots)) + "</p>")
        browser.setHtml("<table cellspacing='10'>" + "".join(rows) + "</table>" + "".join(teams))
        layout.addWidget(browser)
        close = self.button("Close", dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def edit_role(self, champion):
        if self.busy or champion is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.catalog.names[champion])
        layout = QVBoxLayout(dialog)
        combo = QComboBox()
        combo.addItem(self.tr("Auto / flex"), None)
        for i, role in enumerate(ROLES):
            combo.addItem(self.tr(role), i)
        locked = next((a.role for a in self.series.current.actions if a.champion == champion), None)
        combo.setCurrentIndex(max(0, combo.findData(locked)))
        layout.addWidget(combo)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            try:
                self.series = replace(self.series, current=self.series.current.set_role(champion, combo.currentData()))
                self.persist()
                self.refresh(True)
            except ValueError as exc:
                self.show_error(str(exc))

    def edit_roster(self, side):
        if self.busy:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr("Roster") + " · " + self.series.current.teams[SIDES.index(side)])
        dialog.setMinimumWidth(400)
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        players = {r.player: r.player_name for r in self.history.before(self.cutoff())}
        players.update({p["player_id"]: p["player_name"] for p in self.current_players()})
        boxes = []
        for role, name in enumerate(ROLES):
            box = QComboBox()
            box.setEditable(True)
            box.addItem(self.tr("No selection"), "")
            for player, player_name in sorted(players.items(), key=lambda row: row[1].casefold()):
                box.addItem(player_name, player)
            current = self.rosters.get(side, {}).get(role, ("", ""))
            if current[0] and box.findData(current[0]) == -1:
                box.addItem(current[1], current[0])
            box.setCurrentIndex(max(0, box.findData(current[0])))
            boxes.append(box)
            form.addRow(self.tr(name), box)
        layout.addLayout(form)
        team = self.series.current.teams[SIDES.index(side)]
        has_current = any(p["team"] == team for p in self.current_players())
        latest = self.button("Current roster" if has_current else "Latest roster", lambda: fill_latest())
        def fill_latest():
            roster = self.preferred_roster(team)
            for role, box in enumerate(boxes):
                player, _ = roster.get(role, ("", ""))
                box.setCurrentIndex(max(0, box.findData(player)))
        layout.addWidget(latest)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            roster = {}
            for role, box in enumerate(boxes):
                name = box.currentText().strip()
                if name and name != box.itemText(0):
                    # Editable text is a name fallback, never another selected player's ID.
                    selected = box.currentIndex()
                    exact = selected if selected > 0 and box.itemText(selected) == name else box.findText(name, Qt.MatchFlag.MatchFixedString)
                    player = box.itemData(exact) if exact > 0 else "name:" + normalized(name)
                    roster[role] = (player, name)
            if len({p[0] for p in roster.values()}) != len(roster):
                self.show_error("A player cannot occupy two roles")
                return
            self.rosters[side] = roster
            self.persist()
            self.refresh(True)

    def import_history(self):
        if self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Import history"), "", "CSV / JSON (*.csv *.json)")
        if not path:
            return
        def run(cancelled, progress):
            history = History(self.history.records.values())
            report = history.import_file(path, self.catalog, cancelled=cancelled.is_set)
            if cancelled.is_set():
                return None
            history.save(self.storage / "history.json.gz")
            return history, report
        def done(value):
            if value is None:
                return
            self.history, report = value
            for side, team in zip(SIDES, self.series.current.teams):
                if not self.rosters.get(side):
                    self.rosters[side] = self.preferred_roster(team)
            self.reload_choices()
            self.persist()
            self.result = None
            self.status_label.setText(f"{report.added:,} {self.tr('added')} · {report.duplicates:,} {self.tr('duplicates')}")
            if report.errors:
                QMessageBox.information(self, self.tr("Import complete"),
                    f"{report.added:,} {self.tr('added')} · {report.errors:,} {self.tr('invalid')}\n" + "\n".join(report.examples))
        self.start_job(run, done, "Importing…")

    def new_series(self):
        if self.busy:
            return
        if self.series.current.actions or self.series.completed:
            answer = QMessageBox.question(self, self.tr("Start new series?"), self.tr("The current series is saved locally."))
            if answer != QMessageBox.StandardButton.Yes:
                return
            save_series(self.storage / "previous-series.json", self.series)
        teams = self.series.current.teams
        self.series = Series(self.preferences.get("best_of", 5), self.preferences.get("fearless", True),
                             current=Game(teams, self.preferences.get("first", "blue")))
        self.persist()
        self.refresh(True)

    def open_series(self):
        if self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Open series"), "", "Caedrel AI (*.json)")
        if path:
            try:
                series = load_series(path, self.catalog)
                if self.series.current.actions or self.series.completed:
                    save_series(self.storage / "previous-series.json", self.series)
                self.series = series
                self.rosters = {s: self.preferred_roster(t) for s, t in zip(SIDES, series.current.teams)}
                self.persist()
                self.refresh(True)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.show_error(str(exc))

    def save_as(self):
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save series"), "caedrel-series.json", "Caedrel AI (*.json)")
        if path:
            try:
                save_series(path, self.series)
            except OSError as exc:
                self.show_error(str(exc))

    def finish_game(self):
        if self.busy or self.series.current.turn or self.series.over:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr("Finish game"))
        layout = QFormLayout(dialog)
        winner = QComboBox()
        winner.addItems(self.series.current.teams)
        swap = QCheckBox(self.tr("Swap sides next game"))
        first = QComboBox()
        for side, label in zip(SIDES, ("Blue", "Red")):
            first.addItem(self.tr(label), side)
        layout.addRow(self.tr("Winner"), winner)
        layout.addRow(swap)
        layout.addRow(self.tr("First pick"), first)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec():
            self.series = self.series.finish(winner.currentText(), swap=swap.isChecked(), first=first.currentData())
            if swap.isChecked():
                self.rosters = {"blue": self.rosters.get("red", {}), "red": self.rosters.get("blue", {})}
            self.persist()
            self.refresh(True)

    def settings(self):
        if self.busy:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.tr("Settings"))
        layout = QFormLayout(dialog)
        language = QComboBox()
        language.addItem("English", "en")
        language.addItem("Magyar", "hu")
        language.setCurrentIndex(max(0, language.findData(self.language)))
        tier = QComboBox()
        for name in TIERS:
            tier.addItem(self.tr("ALL RANKS") if name == "MIXED" else name.title(), name)
        tier.setCurrentIndex(max(0, tier.findData(self.preferences.get("tier", "MIXED"))))
        games = QSpinBox()
        games.setRange(5, 200)
        games.setValue(self.preferences.get("last_x", 30))
        cutoff = QDateTimeEdit()
        cutoff.setDisplayFormat("yyyy-MM-dd HH:mm 'UTC'")
        cutoff.setDateTime(QDateTime.fromString(self.cutoff(), Qt.DateFormat.ISODate).toUTC())
        cutoff.setCalendarPopup(True)
        use_now = QCheckBox(self.tr("Automatic"))
        use_now.setChecked(not self.preferences.get("cutoff"))
        cutoff.setEnabled(not use_now.isChecked())
        use_now.toggled.connect(lambda checked: cutoff.setEnabled(not checked))
        bo = QComboBox()
        for n in (1, 3, 5):
            bo.addItem(f"BO{n}", n)
        bo.setCurrentIndex(bo.findData(self.series.best_of))
        mode = QComboBox()
        mode.addItem(self.tr("Standard"), False)
        mode.addItem(self.tr("Full fearless"), True)
        mode.setCurrentIndex(mode.findData(self.series.fearless))
        first = QComboBox()
        first.addItem(self.tr("Blue"), "blue")
        first.addItem(self.tr("Red"), "red")
        first.setCurrentIndex(first.findData(self.series.current.first))
        for widget in (bo, mode, first):
            widget.setEnabled(not self.series.current.actions and not self.series.completed)
        for caption, widget in (("Language", language), ("Model", tier), ("Role games", games),
                                ("History through", cutoff), ("", use_now), ("Series", bo),
                                ("Draft", mode), ("First pick", first)):
            layout.addRow(self.tr(caption), widget)
        layout.addRow(self.label("Pro histories are imported locally; no Riot API key is used.", True))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if not dialog.exec():
            return
        old_tier = self.preferences.get("tier", "MIXED")
        self.language = language.currentData()
        self.preferences.update(language=self.language, tier=tier.currentData(), last_x=games.value(),
            cutoff=None if use_now.isChecked() else cutoff.dateTime().toUTC().toString(Qt.DateFormat.ISODate),
            best_of=bo.currentData(), fearless=mode.currentData(), first=first.currentData())
        if not self.series.current.actions and not self.series.completed:
            self.series = replace(self.series, best_of=bo.currentData(), fearless=mode.currentData(),
                                  current=replace(self.series.current, first=first.currentData()))
        self.persist()
        self.result = None
        self.build_ui()
        self.refresh()
        if self.models and old_tier != tier.currentData():
            target_tier = tier.currentData()
            def select(cancelled, progress):
                self.models.select(target_tier)
            self.start_job(select, lambda _: self.status_label.setText(self.tr("Ready")), "Loading tier…")
        elif self.models is None:
            self.bootstrap()

    def closeEvent(self, event):
        try:
            self.persist()
        except OSError:
            LOG.exception("Could not save local state")
        if self.busy:
            self._closing = True
            self.cancel()
            self.hide()
            event.ignore()
            return
        if self._qt_translator is not None:
            QApplication.instance().removeTranslator(self._qt_translator)
            self._qt_translator = None
        event.accept()
        QApplication.instance().quit()


def main():
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("Caedrel AI")
    app.setOrganizationName("CaedrelAI")
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.show()
    return app.exec()
