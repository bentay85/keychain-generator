"""The look of the app and its setup page.

frontend/build.py puts COLORS, FONT and the sizes into frontend/*.xaml, so a
change here restyles both windows.
"""

from __future__ import annotations

# Windows groups windows with the same id under one taskbar button; the setup
# page uses it too, so both show as one application
APP_ID = "bentay85.KeychainGenerator"

FONT = "Segoe UI"
FONT_SIZE = 13  # px, like every size here
HEADING_SIZE = 14
TITLE_SIZE = 18
SIDE_COLUMN_WIDTH = 340  # control columns are fixed-width and scrollable
SETUP_COLUMN_WIDTH = 560  # the centred column of the setup page
GAP = 12  # between cards

COLORS = {
    "window": "#14181D",
    "bar": "#191E24",  # header and status bar
    "card": "#1B2027",
    "canvas": "#808080",  # behind the previews: every colour shows on it
    "border": "#2E3641",
    "input": "#232932",
    "input_border": "#3A434F",
    "hover": "#2D3540",
    "text": "#E6E9ED",
    "muted": "#98A2AF",
    "disabled": "#66707C",
    "accent": "#2F6FD0",
    "accent_hover": "#3B7DDD",
    "link": "#7CA9F5",
    "ok": "#35C24A",
    "warn": "#E8B339",
    "bad": "#E5483D",
}

def tokens() -> dict[str, str]:
    """Every shared value by name, for the .xaml files."""
    return {
        **COLORS,
        "font": FONT,
        "font_size": str(FONT_SIZE),
        "heading_size": str(HEADING_SIZE),
        "title_size": str(TITLE_SIZE),
        "side_column_width": str(SIDE_COLUMN_WIDTH),
        "setup_column_width": str(SETUP_COLUMN_WIDTH),
        "gap": str(GAP),
        "app_id": APP_ID,
    }
