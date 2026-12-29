import contextlib
import io
import pathlib
import tempfile
import unittest

from mlxdlss.tools.cli import main


class WeightsCLITests(unittest.TestCase):
    def test_incomplete_library_returns_actionable_error_without_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            source, output = root / "loader.dll", root / "weights"
            source.write_bytes(b"MZ")
            message = io.StringIO()
            with contextlib.redirect_stderr(message):
                self.assertEqual(main(["all", str(source), str(output)]), 2)
            self.assertIn("full nvngx_dlssnr.dll", message.getvalue())
            self.assertFalse(output.exists())
