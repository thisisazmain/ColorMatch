"""v2.10.4: strict macOS (Apple HIG) typography token system."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "desktop" / "index.html").read_text()
CSS = HTML.split("<style>")[1].split("</style>")[0]

TOKENS = {
    "--text-title2": "600 17px/22px var(--font)",
    "--text-title": "600 15px/20px var(--font)",
    "--text-headline": "600 13px/16px var(--font)",
    "--text-body": "400 13px/16px var(--font)",
    "--text-body-medium": "500 13px/16px var(--font)",
    "--text-subhead": "400 12px/16px var(--font)",
    "--text-subhead-medium": "500 12px/16px var(--font)",
    "--text-footnote": "400 11px/14px var(--font)",
    "--text-label": "600 11px/14px var(--font)",
    "--text-caption": "600 10px/13px var(--font)",
}


def test_sf_pro_system_stack_and_smoothing():
    assert ('--font:-apple-system,BlinkMacSystemFont,"SF Pro Text",'
            '"Helvetica Neue",sans-serif') in CSS
    assert "Segoe UI" not in CSS
    assert "font-optical-sizing:auto" in CSS
    assert "-webkit-font-smoothing:antialiased" in CSS


def test_only_token_sizes_weights_line_heights():
    for name, value in TOKENS.items():
        assert f"{name}:{value}" in CSS
    # Every px font size in the stylesheet is on the HIG scale.
    sizes = {float(x) for x in re.findall(r"(\d+(?:\.\d+)?)px/", CSS)}
    sizes |= {float(x) for x in re.findall(r"font-size:(\d+(?:\.\d+)?)px", CSS)}
    assert sizes <= {17, 15, 13, 12, 11, 10}, sizes
    assert min(sizes) >= 10
    weights = {int(x) for x in re.findall(r"font-weight:(\d+)", CSS)}
    weights |= {int(x) for x in re.findall(r"--text-[\w-]+:(\d+) ", CSS)}
    assert weights <= {400, 500, 600}, weights
    # No unitless/relative line-height cramping; only token leading.
    assert not re.findall(r"line-height:(?!0[;}])[\d.]+[;}]", CSS)
    leadings = {float(x) for x in re.findall(r"px/(\d+(?:\.\d+)?)px", CSS)}
    assert leadings <= {22, 20, 16, 14, 13}, leadings


def test_tracking_and_case_discipline():
    assert "text-transform" not in CSS
    for value in re.findall(r"letter-spacing:([^;}]+)", CSS):
        assert value in ("0", ".02em"), value


def test_controls_and_tabular_numerals():
    assert "button{font:var(--text-body-medium)" in CSS
    assert "min-height:32px" in CSS
    assert ".source button{padding:0 10px;min-height:28px" in CSS
    assert ".node .nm{display:block;color:var(--text);font:var(--text-headline)" in CSS
    assert "font:var(--text-subhead);letter-spacing:0;\n  font-variant-numeric:tabular-nums" in CSS
    assert CSS.count("font-variant-numeric:tabular-nums") >= 6


def test_version_2102():
    assert 'APP_VERSION = "2.10.5"' in (ROOT / "desktop_server.py").read_text()
    assert "## 2.10.5" in (ROOT / "CHANGELOG.md").read_text()
