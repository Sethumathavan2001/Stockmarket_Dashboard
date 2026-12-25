"""Rupee amounts in Indian grouping for the P&L pages: {{ x|inr }} -> ₹1,23,456.78, −₹2,112.63; {{ x|inr:0 }} -> ₹1,23,457;
signed percentages: {{ x|pct }} -> +1.23%."""
from django import template

register = template.Library()


def _group(whole):
    if len(whole) <= 3:
        return whole
    head, tail = whole[:-3], whole[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


@register.filter
def inr(value, places=2):
    if value is None or value == "":
        return "—"
    try:
        x, places = float(value), int(places)
    except (TypeError, ValueError):
        return value
    whole, _, frac = f"{abs(x):.{places}f}".partition(".")
    text = "₹" + _group(whole) + (f".{frac}" if frac else "")
    return ("−" + text) if x < 0 and float(f"{abs(x):.{places}f}") else text


@register.filter
def tone(value):
    """up / down / '' for a number's colour."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return ""
    return "up" if x > 0 else "down" if x < 0 else ""


@register.filter
def get(mapping, key):
    """{{ sources|get:key }} - a dict's value, "Other" when it has none."""
    try:
        return mapping.get(key, "Other")
    except AttributeError:
        return "Other"


@register.filter
def pct(value, places=2):
    """{{ x|pct }} -> +1.23%, −0.45%, 0.00%; — for no value."""
    if value is None or value == "":
        return "—"
    try:
        x, places = float(value), int(places)
    except (TypeError, ValueError):
        return value
    text = f"{abs(x):.{places}f}%"
    if not float(text[:-1]):
        return text
    return ("+" if x > 0 else "−") + text


@register.filter
def signed(value):
    """{{ n|signed }} -> +3, −2, 0 (a count's change)."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "—"
    text = f"{abs(x):g}"
    return ("+" + text) if x > 0 else ("−" + text) if x < 0 else "0"


@register.filter
def held(minutes):
    """{{ t.held|held }} -> 1h 05m, 25m; — for no value."""
    try:
        m = int(minutes)
    except (TypeError, ValueError):
        return "—"
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m}m"


@register.filter
def num2(value):
    """{{ x|num2 }} -> 1.00 (a stop or target %); — for no value."""
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"
