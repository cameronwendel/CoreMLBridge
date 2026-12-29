"""Evidence exports must stay outside repositories, including through aliases."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'ane-trace-export.sh'


class TraceExportTest(unittest.TestCase):
    def setUp(self):
        # The suite sets TMPDIR inside the checkout. A positive export needs a non-repository parent.
        self.temp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        subprocess.run(['git', 'init', '-q', str(self.repo)], check=True)
        self.trace = self.root / 'source.trace'
        self.trace.mkdir()
        tools = self.root / 'bin'
        tools.mkdir()
        xcrun = tools / 'xcrun'
        xcrun.write_text('#!/bin/sh\nwhile [ "$#" -gt 0 ]; do\n'
                         '  if [ "$1" = --output ]; then shift; echo "<trace/>" > "$1"; exit 0; fi\n'
                         '  shift\ndone\nexit 1\n')
        xcrun.chmod(0o755)
        self.env = dict(os.environ, PATH=f'{tools}:{os.environ["PATH"]}')

    def run_export(self, destination):
        return subprocess.run([str(SCRIPT), str(self.trace), str(destination)], cwd=self.repo,
                              env=self.env, capture_output=True, text=True)

    def test_refuses_parent_traversal_and_symlink(self):
        alias = self.root / 'alias'
        alias.symlink_to(self.repo, target_is_directory=True)
        for destination in (self.repo / 'missing' / '..' / 'evidence', alias / 'evidence'):
            result = self.run_export(destination)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('refusing OUTPUT_DIR', result.stderr)
        self.assertFalse((self.repo / 'evidence').exists())

    def test_refuses_unrelated_repository(self):
        other = self.root / 'other'
        other.mkdir()
        subprocess.run(['git', 'init', '-q', str(other)], check=True)
        self.assertEqual(self.run_export(other / 'new' / 'evidence').returncode, 2)
        self.assertFalse((other / 'new').exists())

    def test_exports_outside_repository_and_refuses_overwrite(self):
        destination = self.root / 'evidence'
        result = self.run_export(destination)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((destination / 'toc.xml').read_text().strip(), '<trace/>')
        self.assertEqual(self.run_export(destination).returncode, 2)


if __name__ == '__main__':
    unittest.main()
