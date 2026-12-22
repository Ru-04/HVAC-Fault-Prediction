"""Security review of the working tree. Findings are reported by file and line only; matched text is never printed or saved.

    python phase3/src/v5/security_check.py   ->  phase3/outputs_v5/security_report.json

What it checks: credential patterns in text files (notebooks without their embedded images), environment files, unsafe calls in Python source (AST),
network libraries, deserialisation of artefacts, files that git tracks but should not, review archive contents, dependency pinning.
What it cannot check offline: known vulnerabilities of the pinned dependency versions (no vulnerability database is queried; nothing is sent anywhere).
"""
import ast
import json
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "data", "cache", "cache_phase2", "oof", "oof_phase2", "models"}
TEXT = {".py", ".md", ".json", ".jsonl", ".txt", ".sh", ".toml", ".cfg", ".yml", ".yaml", ".ps1", ".ipynb", ".html", ".csv", ".log"}
PATTERNS = {
    "aws_access_key": r"AKIA[0-9A-Z]{16}",
    "private_key_block": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    "github_token": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "api_key_literal": r"(?i)(?:api[_-]?key|secret|access[_-]?token|auth[_-]?token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]",
    "password_literal": r"(?i)password\s*[:=]\s*['\"][^'\"\s]{4,}['\"]",
    "google_api_key": r"AIza[0-9A-Za-z_\-]{35}",
    "firebase_config": r"(?i)firebaseConfig|firebaseio\.com|\.firebaseapp\.com",
    "bearer_header": r"(?i)authorization['\"]?\s*[:=]\s*['\"]bearer\s+\S{10,}",
}
UNSAFE_CALLS = {"eval", "exec", "compile", "__import__"}
NETWORK_MODULES = {"requests", "urllib", "urllib3", "http", "socket", "ftplib", "smtplib", "httpx", "aiohttp", "websocket"}


def text_files():
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix in TEXT and not (set(path.relative_to(ROOT).parts) & SKIP_DIRS) and path.stat().st_size < 5_000_000:
            yield path


def readable(path):
    """Text of a file; for notebooks only code, markdown and text outputs (embedded images are base64 and would only produce false matches)."""
    raw = path.read_text(errors="ignore")
    if path.suffix != ".ipynb":
        return raw
    try:
        nb = json.loads(raw)
    except ValueError:
        return raw
    parts = []
    for cell in nb.get("cells", []):
        parts.append("".join(cell.get("source", [])))
        for out in cell.get("outputs", []):
            parts.append("".join(out.get("text", [])))
            parts.append("".join(out.get("data", {}).get("text/plain", [])))
    return "\n".join(parts)


def scan_secrets():
    findings = []
    for path in text_files():
        if path == Path(__file__).resolve():          # the pattern definitions above would match themselves
            continue
        text = readable(path)
        for name, pattern in PATTERNS.items():
            for m in re.finditer(pattern, text):
                findings.append({"file": path.relative_to(ROOT).as_posix(), "line": text.count("\n", 0, m.start()) + 1, "type": name})
    return findings


def scan_python():
    unsafe, network, loads = [], [], []
    for path in ROOT.rglob("*.py"):
        if set(path.relative_to(ROOT).parts) & SKIP_DIRS:
            continue
        rel = path.relative_to(ROOT).as_posix()
        try:
            tree = ast.parse(path.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for name in ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]):
                    if name.split(".")[0] in NETWORK_MODULES:
                        network.append({"file": rel, "line": node.lineno, "module": name})
            if isinstance(node, ast.Call):
                fn = node.func
                label = fn.id if isinstance(fn, ast.Name) else (f"{fn.value.id}.{fn.attr}" if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) else None)
                if label in UNSAFE_CALLS or label in ("os.system", "pickle.load", "pickle.loads", "yaml.load"):
                    unsafe.append({"file": rel, "line": node.lineno, "call": label})
                if label == "subprocess.run" or label == "subprocess.Popen":
                    shell = any(k.arg == "shell" and getattr(k.value, "value", False) is True for k in node.keywords)
                    unsafe.append({"file": rel, "line": node.lineno, "call": label + (" shell=True" if shell else "")})
                if label in ("joblib.load", "pickle.load", "pickle.loads"):
                    loads.append({"file": rel, "line": node.lineno})
    return unsafe, network, loads


def main():
    report = {}
    secrets = scan_secrets()
    report["credential_patterns"] = {"findings": secrets, "files_scanned": sum(1 for _ in text_files())}
    report["environment_files"] = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob(".env*") if ".venv" not in p.parts)
    unsafe, network, loads = scan_python()
    report["unsafe_calls"] = unsafe
    report["network_modules_imported"] = network
    report["joblib_pickle_loads"] = {"count": len(loads), "note": "all load project-local artefacts; the V5 holdout stage hash-checks the forests against the freeze file first"}
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    report["tracked_confidential_or_secret_looking_files"] = [f for f in tracked if re.search(r"\.docx$|\.env|secret|credential|\.pem$|\.key$", f, re.I)]
    archive = ROOT / "dist" / "hvac_fault_prediction_review.zip"
    if archive.exists():
        names = zipfile.ZipFile(archive).namelist()
        report["review_archive"] = {"entries": len(names), "entries_naming_sealed_sets": [n for n in names if re.search(r"final_test|\.docx$|\.env", n)]}
    pins = [l for l in (ROOT / "requirements.txt").read_text().splitlines() if l and not l.startswith("#")]
    report["dependencies"] = {"direct_requirements": len(pins), "unpinned": [l for l in pins if "==" not in l],
                              "lock_file_lines": len((ROOT / "requirements-lock.txt").read_text().splitlines()),
                              "known_vulnerability_check": "NOT RUN: needs an online vulnerability database; nothing is sent from this machine"}
    report["clean"] = not secrets and not report["environment_files"] and not network and not report["tracked_confidential_or_secret_looking_files"] \
        and not report.get("review_archive", {}).get("entries_naming_sealed_sets")
    out = ROOT / "phase3" / "outputs_v5" / "security_report.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: (v if not isinstance(v, (list, dict)) else (len(v) if isinstance(v, list) else {kk: (len(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()})) for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
