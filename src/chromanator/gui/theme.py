"""GUI themes. One Qt stylesheet template, several token sets.

Design rules shared by every theme:
  * Square corners, 1 px rules, no gradients or shadows.
  * Section titles are small inverted tabs (head_bg / head_fg).
  * One solid RUN action per page; STOP is an outline in the stop colour.
  * Monospace for anything you might copy: paths, settings, the log.
  * Colour is reserved for state: accent = focus/selection/progress,
    stop = stop/error, warn = needs attention, ok = done.
"""
from __future__ import annotations

THEMES = {
    # Neutral dark. Inverted section tabs; the RUN button is the brightest
    # thing on screen.
    "Graphite": dict(
        dark=True,
        bg="#131417", panel="#1a1c20", field="#101114", hover="#24272d",
        line="#3b4048", line_soft="#2a2e34",
        text="#e8e6e1", text2="#9b9ea5", text3="#5d6168",
        head_bg="#e8e6e1", head_fg="#131417",
        run_bg="#e8e6e1", run_fg="#131417", run_hover="#ffffff",
        chunk="#30486e", accent="#7fb0ff", stop="#ff6b5e", warn="#f2b347", ok="#6fcf97",
        top_bg="#0c0d0f", top_fg="#e8e6e1", top_meta="#7d8189",
        sans="'Segoe UI', Arial, sans-serif",
        mono="Consolas, 'Cascadia Mono', 'Courier New', monospace",
    ),
    # Amber terminal. Everything monospace; one hue for every accent.
    "Phosphor": dict(
        dark=True,
        bg="#0b0b0a", panel="#11110f", field="#080807", hover="#1d1b15",
        line="#4d4126", line_soft="#2a2416",
        text="#f1d9a6", text2="#b0976a", text3="#5f5440",
        head_bg="#ffb000", head_fg="#0b0b0a",
        run_bg="#ffb000", run_fg="#0b0b0a", run_hover="#ffc640",
        chunk="#5a4300", accent="#ffb000", stop="#ff5c49", warn="#ffd36b", ok="#9be564",
        top_bg="#000000", top_fg="#ffb000", top_meta="#8a7650",
        sans="Consolas, 'Cascadia Mono', 'Courier New', monospace",
        mono="Consolas, 'Cascadia Mono', 'Courier New', monospace",
    ),
    # Blue-slate. Quieter: section tabs are not inverted, RUN is the accent.
    "Midnight": dict(
        dark=True,
        bg="#0f131a", panel="#151b24", field="#0c1016", hover="#1d2531",
        line="#2d3a4d", line_soft="#1f2835",
        text="#dbe3ee", text2="#8d9bb0", text3="#4f5d70",
        head_bg="#263348", head_fg="#dbe3ee",
        run_bg="#5b8cff", run_fg="#0b1020", run_hover="#7aa2ff",
        chunk="#27427e", accent="#5b8cff", stop="#ff6b6b", warn="#e8b04a", ok="#5fd08f",
        top_bg="#0a0d12", top_fg="#dbe3ee", top_meta="#6b7b92",
        sans="'Segoe UI', Arial, sans-serif",
        mono="Consolas, 'Cascadia Mono', 'Courier New', monospace",
    ),
    # Light paper and ink.
    "Paper": dict(
        dark=False,
        bg="#f4f3ef", panel="#ffffff", field="#ffffff", hover="#e6e4dc",
        line="#111111", line_soft="#c9c7c0",
        text="#111111", text2="#5b5b5b", text3="#9a978e",
        head_bg="#111111", head_fg="#f4f3ef",
        run_bg="#111111", run_fg="#f4f3ef", run_hover="#2e2e2e",
        chunk="#c3c0b6", accent="#1f5fbf", stop="#b3261e", warn="#8a5a00", ok="#1e7a3c",
        top_bg="#111111", top_fg="#f4f3ef", top_meta="#a9a69d",
        sans="'Segoe UI', Arial, sans-serif",
        mono="Consolas, 'Cascadia Mono', 'Courier New', monospace",
    ),
}

DEFAULT_THEME = "Graphite"

_TEMPLATE = """
* {{ font-family: {sans}; font-size: 10pt; color: {text}; }}
QMainWindow, QWidget#Root, QWidget#Body, QWidget#Sidebar, QWidget#Content,
QDialog {{ background: {bg}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: {panel}; }}
QTabWidget > QWidget, QStackedWidget > QWidget {{ background: {panel}; }}

QFrame#TopBar {{ background: {top_bg}; border: none; border-bottom: 1px solid {line}; }}
QFrame#TopBar QLabel {{ color: {top_fg}; font-family: {mono}; font-size: 9pt; }}
QLabel#AppName {{ font-weight: 700; font-size: 10.5pt; letter-spacing: 3px; }}
QFrame#TopBar QLabel#TopMeta {{ color: {top_meta}; }}
QFrame#TopBar QLabel#TopWarn {{ color: {warn}; font-weight: 700; }}
QFrame#TopBar QToolButton {{
    background: transparent; border: 1px solid {top_meta}; color: {top_fg};
    font-family: {mono}; font-size: 9pt; padding: 1px 6px; min-height: 0;
}}
QFrame#TopBar QToolButton:hover {{ background: {top_fg}; color: {top_bg}; }}

QGroupBox {{
    font-family: {mono}; font-size: 8.5pt; font-weight: 700;
    background: {panel}; border: 1px solid {line}; border-radius: 0;
    margin-top: 16px; padding: 14px 10px 10px 10px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; subcontrol-position: top left;
    left: -1px; top: 0px; padding: 2px 7px;
    background: {head_bg}; color: {head_fg};
    font-family: {mono}; font-size: 8.5pt; font-weight: 700;
}}
QFrame[card="true"] {{ background: {panel}; border: 1px solid {line}; border-radius: 0; }}

QTabWidget::pane {{ border: 1px solid {line}; top: -1px; background: {panel}; }}
QTabBar::tab {{
    background: {bg}; color: {text2}; border: 1px solid {line}; border-bottom: none;
    padding: 6px 16px; margin-right: -1px; min-width: 90px;
    font-family: {mono}; font-size: 9pt; font-weight: 700;
}}
QTabBar::tab:selected {{ background: {head_bg}; color: {head_fg}; border-color: {head_bg}; }}
QTabBar::tab:hover:!selected {{ background: {hover}; color: {text}; }}

QPushButton, QToolButton {{
    background: {panel}; color: {text}; border: 1px solid {line};
    border-right: 2px solid {line}; border-bottom: 2px solid {line};
    border-radius: 0; padding: 4px 12px; min-height: 22px;
}}
QPushButton:hover, QToolButton:hover {{ background: {hover}; border-color: {text2}; }}
QPushButton:pressed, QToolButton:pressed {{ border: 1px solid {line}; padding: 5px 11px 3px 13px; background: {field}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {text3}; border-color: {line_soft}; background: {bg}; }}
QPushButton:focus {{ outline: none; border-color: {accent}; }}
QPushButton[variant="run"] {{
    background: {run_bg}; color: {run_fg}; border: 1px solid {run_bg};
    font-family: {mono}; font-weight: 700; letter-spacing: 1px; padding: 4px 16px;
}}
QPushButton[variant="run"]:hover {{ background: {run_hover}; border-color: {run_hover}; }}
QPushButton[variant="run"]:disabled {{ background: {line_soft}; color: {text3}; border-color: {line_soft}; }}
QPushButton[variant="stop"] {{
    color: {stop}; border: 1px solid {stop}; border-right: 2px solid {stop};
    border-bottom: 2px solid {stop}; font-family: {mono}; font-weight: 700;
}}
QPushButton[variant="stop"]:disabled {{ color: {text3}; border-color: {line_soft}; background: {bg}; }}
QPushButton[variant="warning"] {{ color: {warn}; border: 1px solid {warn}; border-right: 2px solid {warn}; border-bottom: 2px solid {warn}; }}
QToolButton::menu-indicator {{ image: none; width: 0px; height: 0px; }}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QTextEdit, QPlainTextEdit {{
    background: {field}; color: {text}; border: 1px solid {line}; border-radius: 0;
    padding: 3px 6px; selection-background-color: {accent}; selection-color: {bg};
}}
QComboBox:hover, QSpinBox:hover, QLineEdit:hover {{ border-color: {text2}; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus,
QTextEdit:focus, QPlainTextEdit:focus {{ border: 1px solid {accent}; }}
QComboBox QAbstractItemView {{
    background: {field}; color: {text}; border: 1px solid {line}; outline: 0;
    selection-background-color: {head_bg}; selection-color: {head_fg};
}}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 12px; height: 12px; border: 1px solid {text2}; background: {field}; }}
QCheckBox::indicator:hover {{ border-color: {accent}; }}
QCheckBox::indicator:checked {{ background: {text}; border-color: {text}; }}
QCheckBox::indicator:disabled {{ border-color: {line_soft}; }}

QLabel {{ background: transparent; }}
QLabel[role="subtitle"] {{ color: {text2}; }}
QLabel[role="path"], QLabel[role="muted-path"] {{
    font-family: {mono}; font-size: 9pt; background: {field};
    border: 1px solid {line_soft}; padding: 4px 6px;
}}
QLabel[role="muted-path"] {{ color: {text3}; border-style: dashed; }}
QLabel[role="mono"] {{ font-family: {mono}; font-size: 8.5pt; color: {text}; }}
QLabel[role="chip"] {{ font-family: {mono}; border: 1px solid {line}; padding: 2px 6px; }}
QLabel[role="head"] {{
    font-family: {mono}; font-size: 8.5pt; font-weight: 700; color: {text2};
    letter-spacing: 1px;
}}
QLabel[role="warn"] {{ font-family: {mono}; font-size: 8.5pt; font-weight: 700; color: {warn}; }}
QLabel[role="info"] {{
    font-family: {mono}; font-size: 8pt; font-weight: 700; color: {text2};
    border: 1px solid {line}; padding: 0px 4px;
}}
QLabel[role="info"]:hover {{ color: {head_fg}; background: {head_bg}; border-color: {head_bg}; }}
QLabel[role="drop"] {{
    font-family: {mono}; font-size: 9pt; color: {text2};
    border: 1px dashed {line}; padding: 14px; background: {field};
}}

QProgressBar {{
    background: {field}; border: 1px solid {line}; border-radius: 0;
    text-align: center; font-family: {mono}; font-size: 9pt; color: {text};
}}
QProgressBar::chunk {{ background: {chunk}; }}
QProgressBar#CpuBar, QProgressBar#RamBar, QProgressBar#GpuBar {{ border: 1px solid {line}; max-height: 8px; }}
QProgressBar#CpuBar::chunk, QProgressBar#RamBar::chunk, QProgressBar#GpuBar::chunk {{ background: {text2}; }}

QTextEdit#LogConsole {{
    background: {field}; border: 1px solid {line}; font-family: {mono}; font-size: 9pt;
}}
QSplitter::handle {{ background: {bg}; }}
QSplitter::handle:vertical {{ height: 7px; image: none; border-top: 1px dashed {line_soft}; }}
QStatusBar {{ background: {top_bg}; color: {top_meta}; font-family: {mono}; font-size: 9pt; border-top: 1px solid {line}; }}
QStatusBar QLabel {{ color: {top_meta}; }}
QMenu {{ background: {panel}; border: 1px solid {line}; padding: 2px; }}
QMenu::item {{ padding: 4px 18px; font-family: {mono}; font-size: 9pt; }}
QMenu::item:selected {{ background: {head_bg}; color: {head_fg}; }}
QMenu::separator {{ height: 1px; background: {line_soft}; margin: 3px 0; }}

QToolTip {{
    background: {panel}; color: {text}; border: 1px solid {head_bg};
    padding: 6px 8px; font-family: {sans}; font-size: 9pt;
}}

QScrollBar:vertical {{ background: {bg}; width: 10px; margin: 0; border-left: 1px solid {line_soft}; }}
QScrollBar::handle:vertical {{ background: {line}; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {text2}; }}
QScrollBar:horizontal {{ background: {bg}; height: 10px; margin: 0; border-top: 1px solid {line_soft}; }}
QScrollBar::handle:horizontal {{ background: {line}; min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
"""


def tokens(name: str = DEFAULT_THEME) -> dict:
    return THEMES.get(name, THEMES[DEFAULT_THEME])


def build_stylesheet(name: str = DEFAULT_THEME) -> str:
    return _TEMPLATE.format(**tokens(name))


def apply_theme(app, name: str = DEFAULT_THEME) -> None:
    """Set the palette (Fusion draws arrows, check marks and focus frames
    from it) and the stylesheet on a QApplication."""
    from PyQt6.QtGui import QColor, QPalette
    t = tokens(name)
    p = QPalette()
    R = QPalette.ColorRole
    for role, key in ((R.Window, "bg"), (R.WindowText, "text"), (R.Base, "field"),
                      (R.AlternateBase, "panel"), (R.Text, "text"),
                      (R.Button, "panel"), (R.ButtonText, "text"),
                      (R.Highlight, "accent"), (R.HighlightedText, "bg"),
                      (R.ToolTipBase, "panel"), (R.ToolTipText, "text"),
                      (R.PlaceholderText, "text3"), (R.Link, "accent"),
                      (R.BrightText, "stop")):
        p.setColor(role, QColor(t[key]))
    for role in (R.Text, R.ButtonText, R.WindowText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(t["text3"]))
    app.setPalette(p)
    app.setStyleSheet(build_stylesheet(name))


def tip(title: str, body: str = "", extra: str = "") -> str:
    """Hover text in the house format: a monospace caps title, a plain
    explanation, and an optional grey note (e.g. 'changes the numbers')."""
    t = tokens(_CURRENT[0])
    parts = [f"<p style='margin:0'><span style=\"font-family:Consolas,monospace;"
             f"font-weight:700;letter-spacing:1px\">{title.upper()}</span></p>"]
    if body:
        parts.append(f"<p style='margin:4px 0 0 0'>{body}</p>")
    if extra:
        parts.append(f"<p style='margin:4px 0 0 0;color:{t['text2']}'>{extra}</p>")
    return "<qt>" + "".join(parts) + "</qt>"


_CURRENT = [DEFAULT_THEME]


def set_current(name: str) -> None:
    _CURRENT[0] = name if name in THEMES else DEFAULT_THEME
