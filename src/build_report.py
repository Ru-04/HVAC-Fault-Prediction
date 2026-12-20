"""Turn docs/report.md into docs/report.pdf (A4) with a local Edge or Chrome. Nothing is uploaded.

    python src/build_report.py
"""

import base64
import os
import re
import subprocess
import tempfile
from pathlib import Path

import mistune

ROOT = Path(__file__).resolve().parents[1]
BROWSERS = [Path(os.environ.get(variable, "")) / tail for variable in ["PROGRAMFILES(X86)", "PROGRAMFILES"]
            for tail in ["Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"]]
STYLE = """
@page { size: A4; margin: 13mm 14mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 9.6pt; line-height: 1.34; color: #1a1a1a; margin: 0; }
h1 { font-size: 15pt; margin: 0 0 6px; }
h2 { font-size: 11.5pt; margin: 9px 0 3px; border-bottom: 1px solid #bbb; }
p, ul, ol { margin: 4px 0; } li { margin: 1px 0; } ul, ol { padding-left: 18px; }
table { border-collapse: collapse; width: 100%; font-size: 8.6pt; margin: 5px 0; }
th, td { border: 1px solid #bbb; padding: 2px 5px; text-align: left; }
img { width: 92%; display: block; margin: 5px auto; }
code { font-family: Consolas, monospace; font-size: 9pt; }
"""


def embed(match):
    data = base64.b64encode((ROOT / "docs" / match.group(1)).resolve().read_bytes()).decode()
    return f'src="data:image/png;base64,{data}"'


def main():
    text = (ROOT / "docs" / "report.md").read_text(encoding="utf-8")
    body = re.sub(r'src="([^"]+\.png)"', embed, mistune.create_markdown(plugins=["table"])(text))
    browser = next((b for b in BROWSERS if b.exists()), None)
    if browser is None:
        raise SystemExit("No Edge or Chrome found; print docs/report.md to PDF by hand.")
    target = ROOT / "docs" / "report.pdf"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = Path(folder) / "report.html"
        page.write_text(f'<!doctype html><meta charset="utf-8"><style>{STYLE}</style>{body}', encoding="utf-8")
        subprocess.run([str(browser), "--headless", "--disable-gpu", f"--user-data-dir={folder}/profile",
                        "--no-pdf-header-footer", f"--print-to-pdf={target}", page.as_uri()],
                       check=True, timeout=120, capture_output=True)
    pages = len(re.findall(rb"/Type\s*/Page\b", target.read_bytes()))
    print(f"wrote {target.relative_to(ROOT)}: {pages} pages")


if __name__ == "__main__":
    main()
