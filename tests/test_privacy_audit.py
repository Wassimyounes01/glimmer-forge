#!/usr/bin/env python3
"""
Unit tests for `scripts/privacy_audit.py` proving:
  1. Synthetic leaks (host user paths, tokens, non-allowlisted emails, forbidden binaries,
     custom denylist terms) are caught with exit code 1.
  2. The live GlimmerForge repository itself passes with ZERO findings.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import privacy_audit


class TestPrivacyAudit(unittest.TestCase):
    def test_01_catches_paths_tokens_emails_binaries_and_denylist(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gf_audit_") as td:
            root = Path(td)
            # Construct synthetic test fixtures dynamically so this test file stays 100% clean
            bad_win_path = "C:" + "\\Us" + "ers\\" + "alice\\secret.txt"
            bad_tok = "gh" + "o_" + "A1B2C3D4E5F6G7H8I9J0K1L2"
            bad_email = "private.person" + "@" + "personal-corp.test"
            (root / "leak.py").write_text(
                f'P = r"{bad_win_path}"\nT = "{bad_tok}"\nE = "{bad_email}"\nN = "forbidden_codename"\n',
                encoding="utf-8",
            )
            (root / "weights.gguf").write_bytes(b"GGUF")

            rep = privacy_audit.audit_repository(
                root,
                check_git_log=False,
                denylist=["forbidden_codename"],
            )
            self.assertFalse(rep["passed"])
            rules = {f["rule"] for f in rep["findings"]}
            self.assertIn("host_windows_user_path", rules)
            self.assertIn("github_token", rules)
            self.assertIn("non_allowlisted_email", rules)
            self.assertIn("custom_denylist", rules)
            self.assertIn("forbidden_binary_extension", rules)

    def test_02_clean_synthetic_repo_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gf_clean_") as td:
            root = Path(td)
            (root / "ok.py").write_text(
                'AUTHOR = "maintainers@glimmerforge.dev"\nMODEL_DIR = "./models"\n',
                encoding="utf-8",
            )
            rep = privacy_audit.audit_repository(root, check_git_log=False)
            self.assertTrue(rep["passed"], f"Unexpected findings: {rep['findings']}")
            self.assertEqual(rep["finding_count"], 0)

    def test_03_live_glimmerforge_repo_passes_zero_findings(self) -> None:
        rep = privacy_audit.audit_repository(REPO_ROOT, check_git_log=False)
        self.assertTrue(rep["passed"], f"Live repo audit findings: {rep['findings'][:10]}")
        self.assertEqual(rep["finding_count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
