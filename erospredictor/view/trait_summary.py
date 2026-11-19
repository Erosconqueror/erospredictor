"""Compact descriptive chips beside prediction, with evidence in tooltips."""

from services.localization import tr
from html import escape
from functools import lru_cache


@lru_cache(maxsize=512)
def _chip_image(text, tone, score):
    """Draw at the displayed size so rich-text image scaling cannot erase strokes."""
    from PyQt6.QtCore import QBuffer, QIODevice, QRectF, Qt
    from PyQt6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen
    level = max(0, min(1, ((3-score) if tone == "negative" else (score-3))/2))
    if tone == "descriptive":
        level = abs(score-3)/2
    muted, vivid = {"positive": ("#ADD8B8", "#BDFFCC"), "negative": ("#F1B5BC", "#FF929D"),
                    "descriptive": ("#ADDDE4", "#C0F6FF")}[tone]
    a, b = QColor(muted), QColor(vivid)
    tint = QColor(*(round(x+(y-x)*level) for x,y in zip(a.getRgb()[:3], b.getRgb()[:3])))
    font = QFont("Segoe UI")
    font.setPixelSize(12)
    font.setWeight(QFont.Weight.Bold if level >= .75 else QFont.Weight.DemiBold)
    metrics = QFontMetrics(font)
    width, height = metrics.horizontalAdvance(text)+12, metrics.height()+8
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    painter.setPen(QPen(tint, 1.5 if level >= .75 else 1))
    background = QColor({"positive": "#23392D", "negative": "#402930", "descriptive": "#243B44"}[tone])
    if level >= .75:
        background = background.lighter(120)
    painter.setBrush(background)
    painter.drawRoundedRect(QRectF(1, 1, width-2, height-2), 4, 4)
    painter.setFont(font)
    painter.drawText(QRectF(6, 3, width-12, height-6), Qt.AlignmentFlag.AlignCenter, text)
    painter.end()
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return "data:image/png;base64,"+bytes(buffer.data().toBase64()).decode("ascii"), width, height


def chip_html(label, tone, score=3, tooltip="", href=None):
    label, tooltip = tr(label), tr(tooltip)
    prefix = ""
    uri, width, height = _chip_image(prefix+label, tone, round(score, 2))
    html = (f"<img src='{uri}' width='{width}' height='{height}' "
            f"alt='{escape(prefix+label, quote=True)}' title='{escape(tooltip, quote=True)}'>")
    return (f"<a href='{escape(href, quote=True)}' title='{escape(tooltip, quote=True)}'>{html}</a>"
            if href else html)


def ordered_tags(tags):
    # Reorder the already selected set; selection priorities stay untouched.
    return sorted(tags, key=lambda tag: tag.get("tone", "negative" if tag.get("direction") == "low" and not tag.get("descriptive") else "positive") == "negative")


def short_hint(tag):
    hints = {
        "frontline":"Absorbs incoming damage", "engage":"Starts fights", "peel":"Protects teammates",
        "cc":"Controls enemies in fights", "hard_cc":"Stops enemy actions", "soft_cc":"Slows enemy movement",
        "cc_access":"Easy-to-land control", "burst":"Quick damage", "sustained":"Continuous damage",
        "percent_health":"Damage scales with enemy HP", "hp_stacking":"Frequent high-HP builds",
        "physical_damage":"Physical damage output", "magic_damage":"Magic damage output",
        "overall_damage":"Total damage output", "balanced_damage":"Mixed damage output",
        "team_sustain":"Ally healing and shields", "self_sustain":"Own healing", "true_damage":"Damage ignores resistances", "good_sustain":"Self-healing + ally support", "weak_sustain":"Low self-healing + ally support", "aoe_damage":"Hits multiple enemies",
        "single_target_damage":"Focused target damage", "waveclear":"Clears minion waves", "poke":"Harasses from distance",
        "mobility":"Movement during fights", "map_presence":"Reaches distant fights",
        "range":"Effective combat distance", "reach":"Long-distance threat", "spacing":"Keeps enemies away",
        "early":"Short-game results", "mid":"Mid-game results", "late":"Long-game results",
        "wombo_combo":"Engage + CC + AoE", "pick_potential":"Map presence + burst",
        "front_to_back":"Frontline + peel + damage", "tank_shred":"% HP + sustained damage",
        "poke_pressure":"Poke + long reach", "can_be_kited":"Short range + low engage",
        "fragile_engage":"Engage + weak frontline", "good_peel":"CC + healing/shields"}
    return tr(hints.get(tag.get("key"), "Champion trait"))


def summary_html(summary, title, color):
    html = f"<b style='color:{color};'>{escape(tr(title))}</b>"
    if summary.get("tags"):
        html += "<br>"
    for tag in ordered_tags(summary.get("tags", [])):
        tone = "descriptive" if tag["descriptive"] else "positive" if tag["direction"] == "high" else "negative"
        html += chip_html(tag["label"], tone, tag["score"], short_hint(tag)) + " "
    if not summary.get("tags"):
        empty = "Profile unavailable" if "nem elérhető" in summary.get("note", "") else "No standout traits"
        html += "<br><span style='color:#A0A0B5;'>" + escape(tr(empty)) + "</span>"
    return html, tr("Team strengths and weaknesses")


def digest_html(digest):
    if not digest.get("character") and not digest.get("needs"):
        return "<span style='color:#9CA7BB;'>" + escape(tr("No standout traits")) + "</span>"
    lines = []
    for key, fallback, caption, tone in (("character_tags", "character", "Strengths", "positive"),
                                         ("need_tags", "needs", "Needs", "negative")):
        tags = digest.get(key, [{"label": label, "score": 3} for label in digest.get(fallback, [])])
        if tags:
            lines.append(f"<b>{tr(caption)}:</b> " + " ".join(chip_html(tag["label"], tag.get("tone", tone),
                         tag.get("score", 3), short_hint(tag)) for tag in tags))
    return "<br>".join(lines)
