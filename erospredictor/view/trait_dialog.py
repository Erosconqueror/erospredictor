"""Optional visual composition review, editable profiles and tag filters."""

from view.localized_widgets import (QDialog, QVBoxLayout, QHBoxLayout, QTabWidget, QWidget,
    QLabel, QGridLayout, QProgressBar, QComboBox, QPushButton, QScrollArea,
    QDoubleSpinBox, QFormLayout, QCheckBox, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QHeaderView, QTextEdit)
from PyQt6.QtCore import Qt
from services.champion_traits import LABELS, team_summary
from services.update_progress import atomic_json


def scroll(content):
    content.setObjectName("traitPanel")
    content.setStyleSheet("QWidget#traitPanel { background: #20202A; } QDoubleSpinBox { background: #292934; color: #E0E0E0; border: 1px solid #444450; padding: 4px; }")
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(content)
    return area


class TraitDialog(QDialog):
    def __init__(self, window, champion_id=None):
        super().__init__(window)
        self.window = window
        self.library = window._get_trait_library()
        inverse = {cid: riot for riot, cid in window._pool_mapping.items()}
        opposite = window.red_picks if window.grp_team.checkedId() == 0 else window.blue_picks
        self.library = self.library.for_opponents([inverse[cid] for cid in window._get_ids(opposite) if cid in inverse])
        self.setWindowTitle("Kísérleti csapatelemzés · a winrate változatlan")
        self.resize(900, 720)
        layout = QVBoxLayout(self)
        note = QLabel("Kísérleti profilok és mért adatok • Ismeretlen ≠ gyenge • A winrate változatlan")
        layout.addWidget(note)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        teams = QWidget()
        grid = QGridLayout(teams)
        summaries = []
        tier = window.cb_rank.currentText()
        self.tier = "MIXED" if tier == "ALL RANKS" else tier
        inverse = {cid: riot for riot, cid in window._pool_mapping.items()}
        for col, (side, picks, color) in enumerate((("Kék", window.blue_picks, "#42A5F5"),
                                                   ("Piros", window.red_picks, "#EF8088"))):
            other = window.red_picks if side == "Kék" else window.blue_picks
            contextual = self.library.for_opponents([inverse[cid] for cid in window._get_ids(other) if cid in inverse])
            profiles = [contextual.profile(inverse[cid], role, self.tier)
                        for role, cid in enumerate(window._get_ids(picks)) if cid in inverse]
            summary = team_summary(profiles)
            summaries.append(summary)
            grid.addWidget(QLabel(f"<b>{side} csapat</b> · {len(profiles)}/5 hős"), 0, col*2, 1, 2)
            for row, (key, caption) in enumerate(LABELS.items(), 1):
                if key in ("self_sustain", "team_sustain", "cc_use"):
                    continue
                value = summary[key]
                grid.addWidget(QLabel(caption), row, col*2)
                bar = QProgressBar()
                bar.setRange(0, 50)
                score = value["score"]
                bar.setValue(round(score*10) if score is not None else 0)
                missing = ("Mérés még nincs / kevés" if key in ("cc_use", "team_sustain", "physical_damage", "magic_damage", "overall_damage")
                           else "Profil nincs megadva")
                bar.setFormat(f"{score:.1f}/5 · {value['known']}/5 ismert" if score is not None else value.get("status", missing))
                bar.setStyleSheet("QProgressBar { background: #242936; border: 1px solid #485064; border-radius: 3px; color: white; text-align: center; min-height: 22px;}"
                                  f"QProgressBar::chunk {{ background: {color}; width: 12px; margin: 1px; border-radius: 0; border-top-left-radius: 0; border-bottom-left-radius: 0; }}")
                bar.setToolTip(value.get("detail", "") + "\nKísérleti profilösszesítés, nem győzelmi esély. A hiányzó profil nem nulla érték.")
                grid.addWidget(bar, row, col*2+1)
            mix = " · ".join(f"{key}: {value}" for key, value in summary["range_mix"].items())
            grid.addWidget(QLabel(mix), len(LABELS)+1, col*2, 1, 2)
            from services.champion_traits import composition_summary
            review = composition_summary(contextual, [(inverse[cid],role) for role,cid in enumerate(window._get_ids(picks)) if cid in inverse], self.tier)
            strengths = [tag['label'] for tag in review['tags'] if tag['tone'] != 'negative']
            weak = [tag['label'] for tag in review['tags'] if tag['tone'] == 'negative']
            caption = "Erősség: " + (", ".join(strengths[:2]) or "—") + "\nHiány: " + (", ".join(weak[:2]) or "—")
            grid.addWidget(QLabel(caption), len(LABELS)+2, col*2, 1, 2)
            damage = summary["damage_rates"]
            text = " · ".join(f"{caption}: {'~' if damage[kind]['estimated'] else ''}{damage[kind]['dpm']:.0f}/perc "
                f"(átlag {damage[kind]['baseline']:.0f}; {damage[kind]['known']}/{len(profiles)} ismert)"
                for kind, caption in (("physical", "Fizikai"), ("magic", "Mágikus"), ("true", "True")) if kind in damage)
            text = text or "Sebzés/perc: még nincs elegendő minta"
            damage_label = QLabel(text)
            damage_label.setWordWrap(True)
            damage_label.setToolTip("Abszolút sebzés/perc és rangon belüli, minden szerepkört tartalmazó referencia. A ~ régi aggregátumokból becsült értéket jelöl; nem normalizáljuk 100%-ra.")
            grid.addWidget(damage_label, len(LABELS)+3, col*2, 1, 2)
        tabs.addTab(scroll(teams), "Csapatok")
        filters = QWidget()
        form = QVBoxLayout(filters)
        self.checks = {}
        selected = window._trait_filters
        for key, caption in LABELS.items():
            checkbox = QCheckBox(caption)
            checkbox.setChecked(key in selected)
            self.checks[key] = checkbox
            form.addWidget(checkbox)
        self.threshold = QComboBox()
        self.threshold.addItems([str(i) for i in range(1, 6)])
        self.threshold.setCurrentText(str(window._trait_minimum))
        form.addWidget(QLabel("Elvárt minimum (1–5):"))
        form.addWidget(self.threshold)
        self.mode = QCheckBox("Minden kijelölt tulajdonság szükséges")
        self.mode.setChecked(window._trait_match_all)
        form.addWidget(self.mode)
        apply = QPushButton("Szűrők alkalmazása")
        apply.clicked.connect(self.apply_filters)
        form.addWidget(apply)
        tabs.addTab(scroll(filters), "Ajánlási tagszűrők")
        editor = QWidget()
        edit = QFormLayout(editor)
        self.champion = QComboBox()
        for name in sorted(window.name_map):
            cid = window.name_map[name]
            if cid in inverse:
                self.champion.addItem(name, inverse[cid])
        self.role = QComboBox()
        self.role.addItems(window.roles)
        self.role.setCurrentIndex(window.grp_role.checkedId())
        edit.addRow("Hős", self.champion)
        edit.addRow("Pozíció", self.role)
        self.controls = {}
        for key, caption in LABELS.items():
            spin = QDoubleSpinBox()
            spin.setRange(0, 5)
            spin.setSingleStep(.5)
            spin.setSpecialValueText("Nincs adat")
            self.controls[key] = spin
            edit.addRow(caption, spin)
        self.evidence = QLabel()
        self.evidence.setWordWrap(True)
        edit.addRow(self.evidence)
        self.metric_widget = QWidget()
        self.metric_layout = QFormLayout(self.metric_widget)
        edit.addRow(self.metric_widget)
        save = QPushButton("Hősprofil mentése ezen a gépen")
        save.clicked.connect(self.save_profile)
        edit.addRow(save)
        self.champion.currentIndexChanged.connect(self.load_profile)
        self.role.currentIndexChanged.connect(self.load_profile)
        tabs.addTab(scroll(editor), "Hősprofilok és adatok")
        self.mobility_table = QTableWidget(0, 4)
        self.mobility_table.setHorizontalHeaderLabels(["Hős", "Harci mobilitás", "Map presence", "Besorolás"])
        self.mobility_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mobility_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.mobility_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.mobility_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.mobility_table.setStyleSheet("QTableWidget { background:#20202A; color:#E0E0E0; gridline-color:#444450; } "
            "QHeaderView::section { background:#343440; color:#E0E0E0; padding:6px; }")
        self.mobility_table.setToolTip("Kísérleti képességprofilok, nem mért teljesítmény. Súgó: indoklás és forrás. Dupla kattintás: hősprofil szerkesztése.")
        self.mobility_table.cellDoubleClicked.connect(lambda row, _col: self._edit_mobility_row(row, tabs))
        tabs.addTab(self.mobility_table, "Mobilitáslista")
        self.role.currentIndexChanged.connect(self.refresh_mobility_table)
        self.refresh_mobility_table()
        control_page = QWidget()
        control_layout = QVBoxLayout(control_page)
        control_note = QLabel("1 = nincs/alig · 5 = kiemelkedő · Alkalmazhatóság: magasabb = könnyebben célba juttatható")
        control_note.setWordWrap(True)
        control_layout.addWidget(control_note)
        self.control_table = QTableWidget(0, 6)
        self.control_table.setHorizontalHeaderLabels(["Hős", "CC-erő", "Hard CC", "Soft CC", "Alkalmazhatóság", "Besorolás"])
        self.control_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.control_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.control_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.control_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.control_table.setStyleSheet(self.mobility_table.styleSheet())
        control_layout.addWidget(self.control_table)
        self.control_evidence = QTextEdit()
        self.control_evidence.setReadOnly(True)
        self.control_evidence.setMaximumHeight(155)
        self.control_evidence.setStyleSheet("background:#20202A; color:#E0E0E0;")
        control_layout.addWidget(self.control_evidence)
        self.control_table.currentCellChanged.connect(lambda row, *_: self.show_control_evidence(row))
        self.control_table.cellDoubleClicked.connect(lambda row, _col: self.edit_control_row(row, tabs))
        self.role.currentIndexChanged.connect(self.refresh_control_table)
        tabs.addTab(control_page, "CC lista")
        self.refresh_control_table()
        shape_page = QWidget()
        shape_layout = QVBoxLayout(shape_page)
        shape_note = QLabel("Két külön 1–5-ös sebzéspotenciál · nem mért AoE/ST arány · tárgyból kapott extra cleave nélkül")
        shape_note.setWordWrap(True)
        shape_layout.addWidget(shape_note)
        self.damage_shape_table = QTableWidget(0, 4)
        self.damage_shape_table.setHorizontalHeaderLabels(["Hős", "Területi sebzés", "Egycélpontos sebzés", "Besorolás"])
        self.damage_shape_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.damage_shape_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.damage_shape_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.damage_shape_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.damage_shape_table.setStyleSheet(self.mobility_table.styleSheet())
        shape_layout.addWidget(self.damage_shape_table)
        self.damage_shape_evidence = QTextEdit()
        self.damage_shape_evidence.setReadOnly(True)
        self.damage_shape_evidence.setMaximumHeight(165)
        self.damage_shape_evidence.setStyleSheet(self.control_evidence.styleSheet())
        shape_layout.addWidget(self.damage_shape_evidence)
        self.damage_shape_table.currentCellChanged.connect(lambda row, *_: self.show_damage_shape_evidence(row))
        self.damage_shape_table.cellDoubleClicked.connect(lambda row, _col: self.edit_damage_shape_row(row, tabs))
        self.role.currentIndexChanged.connect(self.refresh_damage_shape_table)
        tabs.addTab(shape_page, "AoE és célpontsebzés")
        self.refresh_damage_shape_table()
        health_page = QWidget()
        health_layout = QVBoxLayout(health_page)
        health_note = QLabel("Target HP only · 1 = absent · 5 = core repeated source · — = needs review. Own-HP scaling, item effects and fixed execute thresholds excluded.")
        health_note.setWordWrap(True)
        health_layout.addWidget(health_note)
        self.health_table = QTableWidget(0, 3)
        self.health_table.setHorizontalHeaderLabels(["Hős", "% HP damage", "Besorolás"])
        self.health_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.health_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.health_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.health_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.health_table.setStyleSheet(self.mobility_table.styleSheet())
        health_layout.addWidget(self.health_table)
        self.health_evidence = QTextEdit()
        self.health_evidence.setReadOnly(True)
        self.health_evidence.setMaximumHeight(185)
        self.health_evidence.setStyleSheet(self.control_evidence.styleSheet())
        health_layout.addWidget(self.health_evidence)
        self.health_table.currentCellChanged.connect(lambda row, *_: self.show_health_evidence(row))
        self.health_table.cellDoubleClicked.connect(lambda row, _col: self.edit_health_row(row, tabs))
        self.role.currentIndexChanged.connect(self.refresh_health_table)
        tabs.addTab(health_page, "% HP damage")
        self.refresh_health_table()
        poke_page = QWidget()
        poke_layout = QVBoxLayout(poke_page)
        note = QLabel("Poke: safe repeatable harassment · Engage: fight initiation · 1 = absent, 5 = exceptional")
        note.setWordWrap(True)
        poke_layout.addWidget(note)
        self.poke_engage_table = QTableWidget(0, 4)
        self.poke_engage_table.setHorizontalHeaderLabels(["Hős", "Poke", "Engage", "Besorolás"])
        self.poke_engage_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.poke_engage_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.poke_engage_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.poke_engage_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.poke_engage_table.setStyleSheet(self.mobility_table.styleSheet())
        poke_layout.addWidget(self.poke_engage_table)
        self.poke_engage_evidence = QTextEdit()
        self.poke_engage_evidence.setReadOnly(True)
        self.poke_engage_evidence.setMaximumHeight(190)
        self.poke_engage_evidence.setStyleSheet(self.control_evidence.styleSheet())
        poke_layout.addWidget(self.poke_engage_evidence)
        self.poke_engage_table.currentCellChanged.connect(lambda row,*_: self.show_poke_engage_evidence(row))
        self.poke_engage_table.cellDoubleClicked.connect(lambda row,_col:self.edit_poke_engage_row(row,tabs))
        self.role.currentIndexChanged.connect(self.refresh_poke_engage_table)
        tabs.addTab(poke_page,"Poke / Engage")
        self.refresh_poke_engage_table()
        review = QTextEdit()
        review.setReadOnly(True)
        review.setPlainText("Needs review — saved for your next pass\n\n" + "\n\n".join(
            f"{item['champion']} · {LABELS[item['trait']]}: {item['question']}"
            for item in self.library.health_damage.get("pending_review", [])))
        tabs.addTab(review, "Needs review")
        self.load_profile()
        if champion_id in inverse:
            self.champion.setCurrentIndex(self.champion.findData(inverse[champion_id]))
            self.role.setCurrentIndex(window.grp_role.checkedId())
            tabs.setCurrentIndex(2)
        close = QPushButton("Bezárás")
        close.clicked.connect(self.accept)
        layout.addWidget(close)

    def refresh_mobility_table(self):
        table = self.mobility_table
        table.setSortingEnabled(False)
        table.setRowCount(self.champion.count())
        for row in range(self.champion.count()):
            riot = self.champion.itemData(row)
            profile = self.library.profile(riot, self.role.currentIndex(), self.tier)
            review = self.library.capabilities.get("champions", {}).get(str(riot), {})
            values = [self.champion.itemText(row)] + [f"{profile['values'][key]:g}/5" if key in profile['values'] else "—"
                      for key in ("mobility", "map_presence")]
            values.append("Ellenfél ellopható R-jétől függ" if review.get("name") == "Sylas" else
                          "Felhasználói pontosítás" if review.get("review") == "user_confirmed" else "Képességalapú, kísérleti")
            if any(profile["sources"].get(key) == "kézzel megadott" for key in ("mobility", "map_presence")):
                values[-1] = "Helyi felülírás"
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, riot)
                item.setToolTip("Pozíció: " + self.role.currentText() + "\n" +
                    "\n".join(profile["sources"].get(key, "Ismeretlen") for key in ("mobility", "map_presence")))
                table.setItem(row, col, item)
        table.setSortingEnabled(True)
        table.sortItems(0)

    def _edit_mobility_row(self, row, tabs):
        riot = self.mobility_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        self.champion.setCurrentIndex(self.champion.findData(riot))
        tabs.setCurrentIndex(2)

    def load_profile(self):
        profile = self.library.profile(self.champion.currentData(), self.role.currentIndex(), self.tier)
        for key, spin in self.controls.items():
            spin.setValue(profile["values"].get(key, 0))
            spin.setToolTip(profile["sources"].get(key, "Ismeretlen; nem vezethető le megbízhatóan a rendelkezésre álló adatból."))
        self._loaded_values = {key: spin.value() for key, spin in self.controls.items()}
        lines = [f"Megfigyelt minta: {profile['samples']} · patchek: {', '.join(self.library.patches) or 'még nincs'}"]
        lines.append(f"Statikus alapadat: {self.library.basics.get('patch', '—')} · profil: osztálybecslés / kézi pontosítás")
        stats = self.library.basics.get("champions", {}).get(str(self.champion.currentData()), {}).get("stats", {})
        lines.append(f"Frontline alapadatok: HP {stats.get('hp', '—')}, HP/növekedés {stats.get('hpperlevel', '—')}, páncél {stats.get('armor', '—')}")
        lines.append(f"Alaptámadás hatótávja: {profile['attack_range'] or '—'}; külön a harci távolságtól.")
        self.evidence.setText("\n".join(lines))
        while self.metric_layout.rowCount():
            self.metric_layout.removeRow(0)
        captions = {"cc_seconds_per_min": ("Kontroll", "s/perc", 10),
                    "immobilizations_per_min": ("Immobilizálás", "/perc", 3),
                    "damage_per_min": ("Hőssebzés", "/perc", 1500),
                    "mitigated_per_min": ("Enyhített sebzés", "/perc", 3000),
                    "taken_per_min": ("Kapott sebzés", "/perc", 3000),
                    "self_heal_per_min": ("Self-healing", "/perc", 1500),
                    "healing_per_min": ("Gyógyítás összesen", "/perc", 1500),
                    "ally_heal_per_min": ("Csapattárs gyógyítása", "/perc", 1500),
                    "ally_shield_per_min": ("Csapattárs pajzsolása", "/perc", 1500),
                    "hp_end_max": ("End-of-match maximum HP", "HP", 6000),
                    "gold_per_min": ("Arany", "/perc", 700)}
        for key, caption in (("physical_share", "Fizikai sebzés"), ("magic_share", "Mágikus sebzés"), ("true_share", "True sebzés")):
            captions[key] = (caption, "%", 1)
        for key, (caption, unit, ceiling) in captions.items():
            total, count = profile["metrics"].get(key, (0, 0))
            bar = QProgressBar()
            bar.setRange(0, 100)
            mean = total/count if count else 0
            bar.setValue(round(min(1, mean/ceiling)*100))
            bar.setFormat(f"{mean*(100 if unit=='%' else 1):.1f} {unit} · n={count}" if count else "Nincs adat")
            bar.setStyleSheet("QProgressBar { border: 1px solid #485064; background: #242936; color: white; text-align: center; min-height: 20px;} QProgressBar::chunk {background:#477477; width:10px; margin:1px;}")
            bar.setToolTip("Mért átlag az öt patch érvényes mintáiból; a sáv megjelenítési skálája kísérleti. Nem hőserő vagy winrate-módosító.")
            self.metric_layout.addRow(caption, bar)

    def refresh_control_table(self):
        table = self.control_table
        table.setSortingEnabled(False)
        table.setRowCount(self.champion.count())
        keys = ("cc", "hard_cc", "soft_cc", "cc_access")
        for row in range(self.champion.count()):
            riot = self.champion.itemData(row)
            profile = self.library.profile(riot, self.role.currentIndex(), self.tier)
            review = self.library.control_profiles.get("champions", {}).get(str(riot), {})
            status = "Egyeztetésre vár" if review.get("status") == "pending_user" else "Kísérleti képességprofil"
            if not review:
                status = "Nincs besorolás"
            if review.get("status") == "user_confirmed":
                status = "Felhasználói pontosítás"
            if any(profile["sources"].get(key) == "kézzel megadott" for key in keys):
                status = "Helyi felülírás"
            texts = [self.champion.itemText(row)] + [f"{profile['values'][key]:g}/5" if key in profile["values"] else "—" for key in keys] + [status]
            for col, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, riot)
                item.setToolTip(profile["sources"].get(keys[col-1], "Ismeretlen") if 1 <= col <= 4 else review.get("reason", ""))
                table.setItem(row, col, item)
        table.setSortingEnabled(True)
        table.sortItems(0)
        if table.rowCount():
            table.setCurrentCell(0, 0)
            self.show_control_evidence(0)

    def edit_control_row(self, row, tabs):
        riot = self.control_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        self.champion.setCurrentIndex(self.champion.findData(riot))
        tabs.setCurrentIndex(2)

    def show_control_evidence(self, row):
        item = self.control_table.item(row, 0) if row >= 0 else None
        if item is None:
            return
        review = self.library.control_profiles.get("champions", {}).get(str(item.data(Qt.ItemDataRole.UserRole)), {})
        lines = [review.get("name", ""), review.get("reason", ""), review.get("source", "")]
        for slot, timing in review.get("timing", {}).items():
            cd = "/".join(f"{value:g}" for value in timing["cooldown_seconds"])
            lines.append(f"{slot} · {timing['name']} · alap-CD: {cd or 'ismeretlen'} s · spell időadatok: "
                         + (", ".join(timing["duration_literals"]) or "nincs feloldott időadat"))
            if timing["duration_parameters"]:
                lines.append("  Fel nem oldott kontrollparaméterek: " + ", ".join(timing["duration_parameters"]))
        lines.append("CD: képességszintenként, haste nélkül. A spell időadata nem feltétlenül CC-időtartam; nincs kitalált másodpercérték. A pontszámok kézi, kísérleti értékelések.")
        self.control_evidence.setPlainText("\n".join(lines))

    def save_profile(self):
        from services.client_settings import settings_path
        riot = str(self.champion.currentData())
        manual = self.library.overrides.setdefault(riot, {}).setdefault(str(self.role.currentIndex()), {})
        for key, spin in self.controls.items():
            if spin.value() != self._loaded_values[key]:
                manual[key] = spin.value() if spin.value() >= 1 else None
        try:
            atomic_json(settings_path().with_name("champion_trait_profiles.json"), self.library.overrides)
        except OSError:
            self.evidence.setText("A profil most nem menthető ezen a gépen. Próbáld újra.")
            return
        self.window._trait_library_cache = None
        self.window._invalidate_recommendations()
        self.refresh_mobility_table()
        self.refresh_control_table()
        self.refresh_damage_shape_table()
        self.evidence.setText("Profil elmentve. Új ajánláskor használja; a winrate-et nem módosítja.")

    def refresh_damage_shape_table(self):
        table = self.damage_shape_table
        table.setSortingEnabled(False)
        table.setRowCount(self.champion.count())
        keys = ("aoe_damage", "single_target_damage")
        for row in range(self.champion.count()):
            riot = self.champion.itemData(row)
            profile = self.library.profile(riot, self.role.currentIndex(), self.tier)
            review = self.library.damage_shapes.get("champions", {}).get(str(riot), {})
            status = "Felhasználói pontosítás" if review.get("status") == "user_confirmed" else "Kísérleti képességprofil"
            if not review or review.get("status") == "pending_user":
                status = "Egyeztetésre vár / ismeretlen"
            if any(profile["sources"].get(key) == "kézzel megadott" for key in keys):
                status = "Helyi felülírás"
            texts = [self.champion.itemText(row)] + [f"{profile['values'][key]:g}/5" if key in profile['values'] else "—" for key in keys] + [status]
            for col, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, riot)
                item.setToolTip(review.get("reason", ""))
                table.setItem(row, col, item)
        table.setSortingEnabled(True)
        table.sortItems(0)
        if table.rowCount():
            table.setCurrentCell(0, 0)
            self.show_damage_shape_evidence(0)

    def edit_damage_shape_row(self, row, tabs):
        riot = self.damage_shape_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        self.champion.setCurrentIndex(self.champion.findData(riot))
        tabs.setCurrentIndex(2)

    def show_damage_shape_evidence(self, row):
        item = self.damage_shape_table.item(row, 0) if row >= 0 else None
        if item is None:
            return
        review = self.library.damage_shapes.get("champions", {}).get(str(item.data(Qt.ItemDataRole.UserRole)), {})
        lines = [review.get("name", ""), review.get("reason", ""), review.get("source", "")]
        for slot, ranges in review.get("cast_ranges", {}).items():
            values = "/".join(str(value) for value in ranges["values"])
            cd = "/".join(str(value) for value in review.get("cooldowns", {}).get(slot, []))
            status = "nyers forrásérték" if ranges["status"] == "source_cast_range" else "öncast / globális / helykitöltő: bizonytalan"
            lines.append(f"{slot}: alap-CD {cd or '?'} s · cast-range {values or '?'} ({status})")
        lines.append("A cast-range nem a lövedék szélessége vagy a sebzés sugara. Méretadat itt nem érhető el, nem számolunk belőle találati valószínűséget. Formák, fejlődés és szokásos szerep szerint kísérleti értékek; nem mért DPM.")
        self.damage_shape_evidence.setPlainText("\n".join(lines))

    def apply_filters(self):
        w = self.window
        w._trait_filters = [key for key, checkbox in self.checks.items() if checkbox.isChecked()]
        w._trait_minimum = int(self.threshold.currentText())
        w._trait_match_all = self.mode.isChecked()
        for key, value in (("trait_filters", w._trait_filters), ("trait_minimum", w._trait_minimum), ("trait_match_all", w._trait_match_all)):
            w._remember_ui_preference(key, value)
        w._invalidate_recommendations()
        self.accept()


    def refresh_health_table(self):
        table = self.health_table
        table.setSortingEnabled(False)
        table.setRowCount(self.champion.count())
        keys = ("percent_health",)
        for row in range(self.champion.count()):
            riot = self.champion.itemData(row)
            profile = self.library.profile(riot, self.role.currentIndex(), self.tier)
            review = self.library.health_damage.get("champions", {}).get(str(riot), {})
            texts = [self.champion.itemText(row)] + [f"{profile['values'][key]:g}/5" if key in profile["values"] else "—" for key in keys]
            texts += ["Needs review" if review.get("status") == "needs_review" else "Ability estimate"]
            for col, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, riot)
                item.setToolTip(profile["sources"].get(keys[col-1], "") if col == 1 else review.get("source", ""))
                table.setItem(row, col, item)
        table.setSortingEnabled(True)
        table.sortItems(0)
        if table.rowCount():
            table.setCurrentCell(0, 0)
            self.show_health_evidence(0)

    def show_health_evidence(self, row):
        item = self.health_table.item(row, 0)
        if item is None:
            return
        review = self.library.health_damage.get("champions", {}).get(str(item.data(Qt.ItemDataRole.UserRole)), {})
        self.health_evidence.setPlainText(review.get("source", "") + "\n" + "\n".join(
            LABELS[key]+": "+reason for key, reason in review.get("reasons", {}).items()) + "\n\nOriginal Riot tooltip (English)\n" + "\n".join(
            entry["slot"]+": "+entry["text"] for entry in review.get("evidence", [])))

    def edit_health_row(self, row, tabs):
        item = self.health_table.item(row, 0)
        if item:
            self.champion.setCurrentIndex(self.champion.findData(item.data(Qt.ItemDataRole.UserRole)))
            tabs.setCurrentIndex(2)


    def refresh_poke_engage_table(self):
        table=self.poke_engage_table
        table.setSortingEnabled(False)
        table.setRowCount(self.champion.count())
        for row in range(self.champion.count()):
            riot=self.champion.itemData(row)
            profile=self.library.profile(riot,self.role.currentIndex(),self.tier)
            review=self.library.poke_engage.get('champions',{}).get(str(riot),{})
            status='Felhasználói pontosítás' if review.get('status')=='user_confirmed' else 'Kísérleti képességprofil'
            if any(profile['sources'].get(key)=='kézzel megadott' for key in ('poke','engage')):status='Helyi felülírás'
            texts=[self.champion.itemText(row)]+[f"{profile['values'][key]:g}/5" if key in profile['values'] else '—' for key in ('poke','engage')]+[status]
            for col,text in enumerate(texts):
                item=QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole,riot)
                item.setToolTip('Ability-based poke / initiation')
                table.setItem(row,col,item)
        table.setSortingEnabled(True)
        table.sortItems(0)
        if table.rowCount():table.setCurrentCell(0,0);self.show_poke_engage_evidence(0)

    def show_poke_engage_evidence(self,row):
        item=self.poke_engage_table.item(row,0)
        if item is None:return
        review=self.library.poke_engage.get('champions',{}).get(str(item.data(Qt.ItemDataRole.UserRole)),{})
        import re
        text=review.get('reason','')+'\n'+review.get('source','')+'\n\nOriginal Riot tooltip (English)\n'+'\n'.join(
            f"{slot}: {spell['name']} · CD {spell['cooldown']} · raw cast-range {spell['raw_cast_range']}\n"+re.sub('<[^>]+>',' ',spell['description']) for slot,spell in review.get('spells',{}).items())
        text+='\n\nClient delivery data (raw)\nRaw ranges may be global/self-cast placeholders; missing speed is unknown.\n'+(review.get('client_source') or '')
        for slot,evidence in review.get('client_delivery',{}).items():
            for variant in evidence.get('variants',[]):
                text+=f"\n{slot}: {variant['entry'].split('/')[-1]} · {variant['collision']} · speed {variant['missile_speed_fields'] or 'not exposed'} · cast {variant['cast_time']}"
        self.poke_engage_evidence.setPlainText(text)

    def edit_poke_engage_row(self,row,tabs):
        item=self.poke_engage_table.item(row,0)
        if item:
            self.champion.setCurrentIndex(self.champion.findData(item.data(Qt.ItemDataRole.UserRole)))
            tabs.setCurrentIndex(2)
