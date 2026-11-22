"""Embed local interaction assets so exported reports work without a server."""
from pathlib import Path


def focus_assets():
    """Return CSS/JS markup for interactive box selection in report scenes."""
    static = Path(__file__).resolve().parents[1] / 'static'
    css = (static / 'box-focus.css').read_text(encoding='utf-8')
    script = (static / 'box-focus.js').read_text(encoding='utf-8')
    script += '\n' + (static / 'manual-boxes.js').read_text(encoding='utf-8')
    return '<style>' + css + '</style><script>' + script + '</script>'
