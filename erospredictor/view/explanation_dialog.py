"""Detailed view for a prediction focus or the selection plus ranked five."""

from services.localization import bind
from PyQt6.QtWidgets import QPushButton as NativeButton
from view.localized_widgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout
from services.explanation_format import explanations_html


class ExplanationDialog(QDialog):
    def __init__(self, records, champion_names, parent=None):
        super().__init__(parent)
        prediction = any(record.get("explanation_context") == "prediction" for record in records)
        self.setWindowTitle("Predikció: a fókuszhős részletes elemzése" if prediction else "Miért ezeket a hősöket ajánlja?")
        self.resize(850, 720)
        self.setStyleSheet("QDialog { background: #20202A; } "
                           "QTextBrowser { background: #181820; color: #E0E0E0; "
                           "font-size: 14px; padding: 12px; }")
        layout = QVBoxLayout(self)
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(False)
        self.details.setHtml(explanations_html(records, champion_names))
        layout.addWidget(self.details)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bind(close.button(QDialogButtonBox.StandardButton.Close), "setText", "Bezárás", NativeButton.setText)
        close.rejected.connect(self.reject)
        layout.addWidget(close)
