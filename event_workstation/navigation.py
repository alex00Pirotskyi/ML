"""Shared navigation for the workstation's server-rendered pages."""
from pathlib import Path

from fastapi.responses import HTMLResponse


NAV_CSS = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
LOGIN = Path(__file__).with_name("login.html")
PAGES = (("/", "TAP"), ("/muscle-activity", "MUSCLE ACTIVITY"), ("/fit-check", "FIT CHECK"))


def render_page(template: Path, current: str | None, no_auth: bool, *, show_v2=False):
    html = template.read_text(encoding="utf-8")
    if no_auth:
        html = html.replace("const OPEN_ACCESS = false;", "const OPEN_ACCESS = true;")
    elif "<!-- workstation-login -->" in html:
        html = html.replace("<!-- workstation-login -->", LOGIN.read_text(encoding="utf-8"))
    nav = ""
    if current is not None:
        html = html.replace("/* workstation-nav */", NAV_CSS)
        pages = PAGES + (("/tap-score-v2", "TAP SCORE V2"),) if show_v2 else PAGES
        links = []
        for path, label in pages:
            active = ' aria-current="page"' if path == current else ""
            links.append(f'<a href="{path}"{active}>{label}</a>')
        nav = '<nav aria-label="Workstation">' + "".join(links) + "</nav>"
    return HTMLResponse(html.replace("<!-- workstation-nav -->", nav))
