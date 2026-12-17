"""Runs the JavaScript tests for the extension and the dashboard (Node's built-in test runner)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_extension_javascript():
    result = subprocess.run(["node", "--test", "tests/js/render.test.js", "tests/js/dashboard.test.js"],
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stdout + result.stderr
