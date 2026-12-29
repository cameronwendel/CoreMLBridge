"""Safety checks for the packaged runtime installer; no downloads."""
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64", "Apple Silicon installer")
class RuntimeInstallSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.resources = self.root / "resources"
        self.support = self.root / "support"
        self.resources.mkdir()
        self.support.mkdir()
        for name in ("uv.lock", "pyproject.toml"):
            (self.resources / name).touch()
        uv = self.resources / "uv"
        uv.write_text('#!/bin/bash\nmkdir -p "$UV_PROJECT_ENVIRONMENT"\nexit 42\n')
        uv.chmod(0o755)

    def install(self):
        return subprocess.run(["/bin/bash", str(ROOT / "scripts/install-runtime.sh"),
                               str(self.resources), str(self.support)],
                              env={**os.environ, "HOME": str(self.root)},
                              capture_output=True, text=True)

    def test_failed_install_removes_created_environment_and_lock(self):
        result = self.install()
        self.assertEqual(result.returncode, 42)
        self.assertFalse((self.support / ".venv").exists())
        self.assertFalse((self.support / "install.lock").exists())

    def test_existing_environment_is_never_replaced(self):
        existing = self.support / ".venv"
        existing.mkdir()
        (existing / "sentinel").write_text("keep")
        result = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((existing / "sentinel").read_text(), "keep")
        self.assertFalse((self.support / "install.lock").exists())


if __name__ == "__main__":
    unittest.main()
