"""Presentation-only Qt captions; source combo values stay stable for controllers."""
from PyQt6.QtWidgets import *
from PyQt6 import QtWidgets as W
from PyQt6.QtGui import QAction as NativeAction
from services.localization import bind, tr, forget_content


def localized(base, caption=False):
    methods = {}
    for name in ('setText', 'setToolTip', 'setWindowTitle', 'setTitle', 'setFormat',
                 'setSpecialValueText', 'setPlaceholderText', 'setHtml', 'setPlainText', 'setStatusTip'):
        if not hasattr(base, name) or (base is W.QLineEdit and name == 'setText'):
            continue
        native = getattr(base, name)
        def setter(self, value, _native=native, _name=name):
            bind(self, _name, value, _native)
        methods[name] = setter
    def init(self, *args, **kwargs):
        base.__init__(self, *args, **kwargs)
        if base is W.QWidget:
            from PyQt6.QtCore import Qt
            self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        if caption:
            index = 0 if args and isinstance(args[0], str) else 1
            if len(args) > index and isinstance(args[index], str):
                self.setText(args[index]) if hasattr(base, 'setText') else self.setTitle(args[index])
    methods['__init__'] = init
    if hasattr(base, 'clear'):
        def clear(self):
            forget_content(self)
            base.clear(self)
        methods['clear'] = clear
    return type(base.__name__, (base,), methods)


for _name in ('QLabel', 'QPushButton', 'QCheckBox', 'QRadioButton', 'QGroupBox',
              'QProgressBar', 'QDialog', 'QMainWindow', 'QWidget', 'QTextEdit',
              'QTextBrowser', 'QDoubleSpinBox', 'QSpinBox', 'QLineEdit', 'QTableWidgetItem'):
    globals()[_name] = localized(getattr(W, _name), _name in {
        'QLabel', 'QPushButton', 'QCheckBox', 'QRadioButton', 'QGroupBox', 'QTableWidgetItem'})
QAction = localized(NativeAction, True)


class QComboBox(localized(W.QComboBox)):
    """Visible labels translated; callers get their original canonical strings."""
    def addItem(self, *args):
        index = self.count()
        W.QComboBox.addItem(self, *args)
        source = args[0] if isinstance(args[0], str) else args[1]
        bind(self, f'item:{index}', source, lambda obj, text, i=index: W.QComboBox.setItemText(obj, i, text))
        self._sources()[index] = source

    def _sources(self):
        if not hasattr(self, '_canonical'):
            self._canonical = {}
        return self._canonical

    def addRawItem(self, text, data=None):
        """User-defined list names are data, even when equal to a UI caption."""
        index = self.count()
        self._sources()[index] = text
        if not hasattr(self, '_raw_indexes'):
            self._raw_indexes = set()
        self._raw_indexes.add(index)
        W.QComboBox.addItem(self, text, data)

    def addItems(self, texts):
        for text in texts:
            self.addItem(text)

    def itemText(self, index):
        return self._sources().get(index, W.QComboBox.itemText(self, index))

    def currentText(self):
        if self.isEditable():
            return W.QComboBox.currentText(self)
        return self.itemText(self.currentIndex())

    def removeItem(self, index):
        sources = [self.itemText(i) for i in range(self.count()) if i != index]
        data = [self.itemData(i) for i in range(self.count()) if i != index]
        raw = [i in getattr(self, '_raw_indexes', set()) for i in range(self.count()) if i != index]
        selected = self.currentText()
        blocked = self.blockSignals(True)
        self.clear()
        for text, value, is_raw in zip(sources, data, raw):
            (self.addRawItem if is_raw else self.addItem)(text, value)
        self.setCurrentText(selected)
        self.blockSignals(blocked)

    def findText(self, text, *args):
        for index in range(self.count()):
            if text in (self.itemText(index), W.QComboBox.itemText(self, index)):
                return index
        return -1

    def setCurrentText(self, text):
        index = self.findText(text)
        if index >= 0:
            self.setCurrentIndex(index)
        elif self.isEditable():
            W.QComboBox.setCurrentText(self, text)

    def clear(self):
        from services.localization import _objects
        for name in list(_objects.get(id(self), (None, {}))[1]):
            if name.startswith('item:'):
                _objects[id(self)][1].pop(name)
        self._sources().clear()
        self._raw_indexes = set()
        W.QComboBox.clear(self)


class QTabWidget(localized(W.QTabWidget)):
    def addTab(self, *args):
        index = W.QTabWidget.addTab(self, *args)
        self.setTabText(index, args[-1])
        return index

    def setTabText(self, index, text):
        bind(self, f'tab:{index}', text, lambda obj, value, i=index: W.QTabWidget.setTabText(obj, i, value))


class QFormLayout(W.QFormLayout):
    def addRow(self, *args):
        if args and isinstance(args[0], str):
            args = (QLabel(args[0]),) + args[1:]
        return super().addRow(*args)


class QTableWidget(localized(W.QTableWidget)):
    def setHorizontalHeaderLabels(self, labels):
        for index, label in enumerate(labels):
            self.setHorizontalHeaderItem(index, QTableWidgetItem(label))


class QMenu(localized(W.QMenu)):
    def addAction(self, *args):
        action = W.QMenu.addAction(self, *args)
        if args and isinstance(args[0], str):
            bind(action, 'setText', args[0], NativeAction.setText)
        return action


class QFileDialog(W.QFileDialog):
    @staticmethod
    def getOpenFileName(parent=None, caption='', directory='', filter='', **kwargs):
        kwargs['options'] = kwargs.get('options', W.QFileDialog.Option(0)) | W.QFileDialog.Option.DontUseNativeDialog
        return W.QFileDialog.getOpenFileName(parent, tr(caption), directory, tr(filter), **kwargs)

    @staticmethod
    def getSaveFileName(parent=None, caption='', directory='', filter='', **kwargs):
        kwargs['options'] = kwargs.get('options', W.QFileDialog.Option(0)) | W.QFileDialog.Option.DontUseNativeDialog
        return W.QFileDialog.getSaveFileName(parent, tr(caption), directory, tr(filter), **kwargs)
