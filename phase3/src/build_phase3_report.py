"""Turn phase3/docs/technical_report.md into phase3/docs/technical_report.pdf (A4) with a local Edge or Chrome. Nothing is uploaded.
   python phase3/src/build_phase3_report.py      (reuses the style of src/build_report.py, which is not modified)"""
import base64, re, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import mistune
import build_report as B

DOCS = ROOT / "phase3" / "docs"


def embed(m):
    return 'src="data:image/png;base64,' + base64.b64encode((DOCS / m.group(1)).resolve().read_bytes()).decode() + '"'


def main(name="technical_report"):
    text = (DOCS / f"{name}.md").read_text(encoding="utf-8")
    body = re.sub(r'src="([^"]+\.png)"', embed, mistune.create_markdown(plugins=["table"])(text))
    browser = next((b for b in B.BROWSERS if b.exists()), None)
    if browser is None:
        raise SystemExit("No Edge or Chrome found")
    target = DOCS / f"{name}.pdf"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = Path(folder) / "r.html"
        page.write_text(f'<!doctype html><meta charset="utf-8"><style>{B.STYLE}</style>{body}', encoding="utf-8")
        subprocess.run([str(browser), "--headless", "--disable-gpu", f"--user-data-dir={folder}/profile", "--no-pdf-header-footer", f"--print-to-pdf={target}", page.as_uri()],
                       check=True, timeout=120, capture_output=True)
    print(f"wrote {target.relative_to(ROOT)}: {len(re.findall(rb'/Type\s*/Page\b', target.read_bytes()))} pages")


if __name__ == "__main__":
    main(*sys.argv[1:])
