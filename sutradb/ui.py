"""
Embedded Developer Workbench for SutraDB.
Serves the zero-CDN Bento Grid console HTML/CSS/JS directly from the shared
asset `src/ui_assets/workbench.html` (embedded in both Rust `sutradb-server`
and the Python extension module).
"""

from pathlib import Path


def _load_workbench_template() -> str:
    asset_path = Path(__file__).resolve().parent.parent / "src" / "ui_assets" / "workbench.html"
    if asset_path.is_file():
        return asset_path.read_text(encoding="utf-8")
    try:
        from sutradb._sutradb import workbench_html

        return workbench_html()
    except ImportError as exc:
        raise FileNotFoundError(
            "Unable to locate SutraDB Workbench UI asset in src/ui_assets/workbench.html or _sutradb"
        ) from exc


def get_dashboard_html(version: str = "6.0.1") -> str:
    """Returns the standalone HTML/CSS/JS developer workbench string."""
    return _load_workbench_template().replace("__VERSION__", version)
