"""Offline diagnostic verification without ADB, OpenCV, or user game assets."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from test_autocal import make_frame
from royale_ai.phone.replay import replay


class ReplayTests(unittest.TestCase):
    def test_zip_and_directory_compare_old_and_new(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            diag=root/"session"/"diagnostics"
            diag.mkdir(parents=True)
            image=diag/"000001.png"
            image.write_bytes(b"synthetic-image")
            image.with_suffix(".json").write_text(json.dumps({"hud_detected":False,"elixir":None}))
            zip_path=root/"phone.zip"
            with zipfile.ZipFile(zip_path,"w") as archive:
                archive.write(image,"session/diagnostics/000001.png")
                archive.write(image.with_suffix(".json"),"session/diagnostics/000001.json")
            for source in (root,zip_path,image,diag):
                with self.subTest(source=source):
                    rows=replay(source,decoder=lambda raw:make_frame(8))
                    self.assertEqual(len(rows),1)
                    self.assertFalse(rows[0]["old_hud"])
                    self.assertTrue(rows[0]["hud"])
                    self.assertEqual(rows[0]["elixir"],8)
                    self.assertEqual(rows[0]["visible_slots"],4)
                    self.assertTrue(rows[0]["geometry_verified"])

    def test_version_and_replay_bypass_adb(self):
        from royale_ai.phone.cli import handle
        from royale_ai import __version__
        from royale_ai.phone.autocal import VISION_REVISION
        with patch("royale_ai.phone.cli._client",side_effect=AssertionError("must not access ADB")):
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(handle(argparse.Namespace(phone_command="version")),0)
            info=json.loads(stream.getvalue())
            self.assertEqual(info["software_version"],__version__)
            self.assertEqual(info["vision_revision"],VISION_REVISION)
            self.assertTrue(info["autocal_source"].endswith("autocal.py"))
            with patch("royale_ai.phone.replay.replay_cli",return_value=0) as cli:
                self.assertEqual(handle(argparse.Namespace(phone_command="replay",source=Path("."))),0)
                cli.assert_called_once_with(Path("."))

    def test_empty_directory_is_explicit_error(self):
        with tempfile.TemporaryDirectory() as work:
            with self.assertRaisesRegex(ValueError,"Не найдено"):
                replay(Path(work),decoder=lambda raw:make_frame(8))


if __name__=="__main__":
    unittest.main()
