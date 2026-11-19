"""Separate local EN/HU catalogs. Canonical application data is never translated."""
import json
import re
import weakref
from functools import lru_cache
from pathlib import Path

_language = 'en'
_catalogs = {}
_objects = {}
_translator = None


def language():
    return _language


def catalog(code):
    if code not in _catalogs:
        path = Path(__file__).resolve().parents[1]/'data/locales'/f'{code}.json'
        _catalogs[code] = json.loads(path.read_text(encoding='utf-8'))
    return _catalogs[code]


@lru_cache(maxsize=2)
def _fragments(code):
    # Static source fragments only. Empty strings and punctuation are excluded.
    keys = [key for key in catalog(code) if len(key.strip()) >= 2 and
            catalog(code)[key] != key and re.search(r'[A-Za-záéíóöőúüűÁÉÍÓÖŐÚÜŰ]', key)]
    return re.compile('|'.join(re.escape(key) for key in sorted(keys, key=len, reverse=True)))


@lru_cache(maxsize=8192)
def tr(text):
    if not isinstance(text, str) or not text:
        return text
    data = catalog(_language)
    if text in data:
        return data[text] or text
    # Keep rich-text markup, links, CSS and base64 image bytes intact.
    def part(value):
        return data.get(value) or _fragments(_language).sub(lambda match: data.get(match[0]) or match[0], value)
    if re.search(r'<[a-zA-Z/!][^>]*>', text):
        from html import escape, unescape
        def markup(piece):
            return re.sub(r'''\b(title|alt)=(['"])(.*?)\2''',
                          lambda m: m[1]+'='+m[2]+escape(tr(unescape(m[3])), quote=True)+m[2], piece)
        return ''.join(markup(piece) if piece.startswith('<') else part(piece)
                       for piece in re.split(r'(<[^>]+>)', text))
    return part(text)


def bind(obj, name, source, setter):
    """Remember original captions so repeated language switches are lossless."""
    identity = id(obj)
    if identity not in _objects:
        _objects[identity] = (weakref.ref(obj, lambda _ref, key=identity: _objects.pop(key, None)), {})
    if name in ('setText', 'setHtml', 'setPlainText'):
        for previous in ('setText', 'setHtml', 'setPlainText'):
            _objects[identity][1].pop(previous, None)
    _objects[identity][1][name] = (source, setter)
    setter(obj, tr(source))


def forget_content(obj):
    for name in ('setText', 'setHtml', 'setPlainText'):
        _objects.get(id(obj), (None, {}))[1].pop(name, None)


def set_language(code):
    global _language, _translator
    if code not in ('en', 'hu'):
        code = 'en'
    _language = code
    tr.cache_clear()
    from PyQt6.QtCore import QLibraryInfo, QTranslator
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance()
    if app and _translator:
        app.removeTranslator(_translator)
        _translator = None
    if app and code == 'hu':
        translator = QTranslator(app)
        if translator.load('qtbase_hu', QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
            app.installTranslator(translator)
            _translator = translator
    for ref, sources in list(_objects.values()):
        obj = ref()
        if obj is None:
            continue
        try:
            blocked = obj.blockSignals(True) if hasattr(obj, 'blockSignals') else None
            typed = obj.currentText() if hasattr(obj, 'isEditable') and obj.isEditable() else None
            try:
                for source, setter in list(sources.values()):
                    setter(obj, tr(source))
                if typed is not None:
                    obj.setEditText(typed)
            finally:
                if blocked is not None:
                    obj.blockSignals(blocked)
        except RuntimeError:  # Qt may own/delete an item before its Python wrapper.
            continue
