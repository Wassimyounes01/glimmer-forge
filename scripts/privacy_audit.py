#!/usr/bin/env python3
"""
GlimmerForge Privacy, Portability & Artifact Hygiene Audit (`scripts/privacy_audit.py`).

Scans the entire working tree AND (optionally) full `git log -p` + git commit author metadata for:
  1. Workstation-specific absolute user/drive paths (Windows & Unix home dirs, non-portable drive prefixes).
  2. API tokens, cloud keys, authorization-header credentials, and private key headers.
  3. Non-allowlisted personal email addresses.
  4. Forbidden large binary files (GGUF, safetensors, imatrix, checkpoints, databases, logs).
  5. Optional custom denylist terms supplied via `--denylist-file` or `GLIMMERFORGE_AUDIT_DENYLIST`.
  6. Clean git commit metadata (verifies commit authors/emails match the project allowlist).

Exit code 0 = zero findings across all checked surfaces. Non-zero = findings detected.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB max per tracked text/asset file

FORBIDDEN_EXTENSIONS = {
    ".gguf",
    ".safetensors",
    ".imatrix",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".hkv",
    ".pyc",
    ".pyo",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".log",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
}

ALLOWED_EMAIL_DOMAINS = {
    "glimmerforge.dev",
    "example.com",
    "example.org",
    "example.net",
    "users.noreply.github.com",
}

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
}


def _build_builtin_patterns() -> List[Tuple[str, re.Pattern[str]]]:
    """Build portable regex detectors without embedding literal sensitive strings."""
    win_users = r"(?i)\b[a-z]:[/\\]us" + r"ers[/\\]"
    win_alt_drives = r"(?i)(?:^|[\s'\"(=,`\[])[d-z]:[/\\]"
    unix_home = r"(?i)(?:^|[\s'\"(=,`\[])/(?:Users|home)/[A-Za-z0-9._-]+/"
    gh_tok = r"\b" + "gh" + r"[opsu]_[A-Za-z0-9]{20,}"
    oai_tok = r"\b" + "sk" + r"-[A-Za-z0-9_-]{16,}"
    gcp_tok = r"\b" + "AI" + r"za[0-9A-Za-z_-]{25,}"
    aws_tok = r"\b" + "AK" + r"IA[0-9A-Z]{16}\b"
    auth_hdr_tok = r"(?i)\bBear" + r"er\s+[A-Za-z0-9._~+/=-]{12,}"
    priv_key = r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+|DSA\s+)?PRIVATE\s+KEY-----"
    cloud_sync = r"(?i)\bOne" + r"Drive\b"
    return [
        ("host_windows_user_path", re.compile(win_users)),
        ("host_windows_secondary_drive", re.compile(win_alt_drives)),
        ("host_unix_home_path", re.compile(unix_home)),
        ("github_token", re.compile(gh_tok)),
        ("api_sk_token", re.compile(oai_tok)),
        ("google_api_key", re.compile(gcp_tok)),
        ("aws_access_key", re.compile(aws_tok)),
        ("auth_header_credential", re.compile(auth_hdr_tok)),
        ("private_key_block", re.compile(priv_key)),
        ("cloud_sync_path_ref", re.compile(cloud_sync)),
    ]


BUILTIN_PATTERNS = _build_builtin_patterns()
EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")


def is_probably_binary(data: bytes) -> bool:
    if not data:
        return False
    return b"\x00" in data[:8192]


def load_custom_denylist(
    denylist_file: Optional[Path] = None,
    extra_terms: Sequence[str] = (),
) -> List[str]:
    terms: List[str] = []
    if denylist_file is not None and denylist_file.is_file():
        for raw_line in denylist_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#"):
                terms.append(line)
    env_terms = os.environ.get("GLIMMERFORGE_AUDIT_DENYLIST", "").strip()
    if env_terms:
        for part in env_terms.split(","):
            s = part.strip()
            if s:
                terms.append(s)
    for t in extra_terms:
        cleaned = t.strip("\r\n")
        if cleaned:
            terms.append(cleaned)
    # Deduplicate preserving order (case-insensitive)
    seen = set()
    uniq: List[str] = []
    for t in terms:
        low = t.lower()
        if low not in seen:
            seen.add(low)
            uniq.append(t)
    return uniq


def scan_text(
    source_label: str,
    text: str,
    *,
    denylist: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    lines = text.splitlines()
    deny_patterns = [(term, re.compile(re.escape(term), re.IGNORECASE)) for term in denylist]

    for lineno, line in enumerate(lines, start=1):
        for rule_name, pat in BUILTIN_PATTERNS:
            m = pat.search(line)
            if m:
                findings.append(
                    {
                        "source": source_label,
                        "line": lineno,
                        "rule": rule_name,
                        "match": m.group(0)[:80],
                    }
                )
        for email_match in EMAIL_RE.finditer(line):
            email = email_match.group(1)
            domain = email.rsplit("@", 1)[-1].lower()
            if domain not in ALLOWED_EMAIL_DOMAINS:
                findings.append(
                    {
                        "source": source_label,
                        "line": lineno,
                        "rule": "non_allowlisted_email",
                        "match": email[:80],
                    }
                )
        for term, dpat in deny_patterns:
            if dpat.search(line):
                findings.append(
                    {
                        "source": source_label,
                        "line": lineno,
                        "rule": "custom_denylist",
                        "match": f"<matched denylist term len={len(term)}>",
                    }
                )
    return findings


def resolve_git_exe(explicit_git: Optional[str] = None) -> Optional[str]:
    if explicit_git and Path(explicit_git).is_file():
        return explicit_git
    env_git = os.environ.get("GLIMMERFORGE_GIT_EXE", "").strip()
    if env_git and Path(env_git).is_file():
        return env_git
    found = shutil.which("git")
    if found:
        return found
    prog = os.environ.get("ProgramFiles", "")
    if prog:
        for rel in ("Git/cmd/git.exe", "Git/bin/git.exe"):
            cand = Path(prog) / rel
            if cand.is_file():
                return str(cand)
    return None


def iter_repo_files(repo_root: Path) -> Iterable[Path]:
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for fname in sorted(files):
            yield Path(root) / fname


def audit_repository(
    repo_root: Path,
    *,
    check_git_log: bool = False,
    denylist: Sequence[str] = (),
    git_exe: Optional[str] = None,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> Dict[str, Any]:
    repo_root = repo_root.resolve()
    findings: List[Dict[str, Any]] = []
    files_scanned = 0
    commits_scanned = 0

    for fpath in iter_repo_files(repo_root):
        rel = fpath.relative_to(repo_root).as_posix()
        files_scanned += 1

        # Filename checks (denylist + forbidden extensions)
        ext = fpath.suffix.lower()
        if ext in FORBIDDEN_EXTENSIONS:
            findings.append(
                {
                    "source": rel,
                    "line": 0,
                    "rule": "forbidden_binary_extension",
                    "match": ext,
                }
            )
            continue

        for term in denylist:
            if term.lower() in rel.lower():
                findings.append(
                    {
                        "source": rel,
                        "line": 0,
                        "rule": "custom_denylist_filename",
                        "match": rel,
                    }
                )

        size = fpath.stat().st_size
        if size > max_file_bytes:
            findings.append(
                {
                    "source": rel,
                    "line": 0,
                    "rule": "file_too_large",
                    "match": f"{size} bytes > {max_file_bytes}",
                }
            )
            continue

        raw = fpath.read_bytes()
        if is_probably_binary(raw):
            findings.append(
                {
                    "source": rel,
                    "line": 0,
                    "rule": "unexpected_binary_file",
                    "match": f"{size} bytes",
                }
            )
            continue

        text = raw.decode("utf-8", errors="replace")
        findings.extend(scan_text(rel, text, denylist=denylist))

    # Optional git history & commit author metadata verification
    git_checked = False
    if check_git_log and (repo_root / ".git").exists():
        git_bin = resolve_git_exe(git_exe)
        if not git_bin:
            findings.append(
                {
                    "source": ".git",
                    "line": 0,
                    "rule": "git_binary_missing",
                    "match": "Unable to locate git binary for --check-git-log",
                }
            )
        else:
            git_checked = True
            # Check if HEAD exists (repo might have 0 commits yet)
            rev = subprocess.run(
                [git_bin, "-C", str(repo_root), "rev-parse", "--verify", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if rev.returncode == 0:
                meta = subprocess.run(
                    [
                        git_bin,
                        "-C",
                        str(repo_root),
                        "log",
                        "--all",
                        "--format=%H|%an|%ae|%cn|%ce|%s",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                for line in meta.stdout.splitlines():
                    if not line.strip():
                        continue
                    commits_scanned += 1
                    parts = line.split("|", 5)
                    sha, an, ae, cn, ce, subj = (parts + [""] * 6)[:6]
                    for label, email in (("author_email", ae), ("committer_email", ce)):
                        dom = email.rsplit("@", 1)[-1].lower() if "@" in email else ""
                        if dom not in ALLOWED_EMAIL_DOMAINS:
                            findings.append(
                                {
                                    "source": f"git:{sha[:10]}",
                                    "line": 0,
                                    "rule": f"git_{label}_not_allowlisted",
                                    "match": email,
                                }
                            )
                    findings.extend(
                        scan_text(f"git-meta:{sha[:10]}", f"{an} {ae} {cn} {ce} {subj}", denylist=denylist)
                    )

                patch = subprocess.run(
                    [git_bin, "-C", str(repo_root), "log", "--all", "-p", "--no-color"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=True,
                )
                findings.extend(scan_text("git-log-patch", patch.stdout, denylist=denylist))

    return {
        "passed": len(findings) == 0,
        "repo_root": str(repo_root),
        "files_scanned": files_scanned,
        "git_checked": git_checked,
        "commits_scanned": commits_scanned,
        "finding_count": len(findings),
        "findings": findings,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="GlimmerForge zero-leak privacy & artifact hygiene auditor")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--check-git-log", action="store_true", help="Also scan full git log -p and commit metadata")
    ap.add_argument("--denylist-file", type=Path, default=None, help="Optional newline-delimited denylist outside repo")
    ap.add_argument("--deny", action="append", default=[], help="Additional case-insensitive term to forbid")
    ap.add_argument("--git-exe", default=None, help="Optional explicit git executable path")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    denylist = load_custom_denylist(args.denylist_file, args.deny)
    report = audit_repository(
        args.repo_root,
        check_git_log=args.check_git_log,
        denylist=denylist,
        git_exe=args.git_exe,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"[privacy_audit] {status} | files={report['files_scanned']} "
            f"| git_checked={report['git_checked']} (commits={report['commits_scanned']}) "
            f"| findings={report['finding_count']}"
        )
        for item in report["findings"][:50]:
            print(
                f"  - {item['source']}:{item['line']} [{item['rule']}] {item['match']}"
            )
        if report["finding_count"] > 50:
            print(f"  ... ({report['finding_count'] - 50} more findings omitted)")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
