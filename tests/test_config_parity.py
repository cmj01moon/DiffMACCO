import copy
import unittest
from unittest.mock import patch
from helpers import ROOT, config
from diffmacco2.utils.config import assert_config_parity, checked_path, load_config


class ConfigTests(unittest.TestCase):
    def test_parity(self):
        a = config()
        b = load_config(ROOT / "configs/diffcomp_macco_l14.yaml")
        assert_config_parity(a, b)
        b["training"]["lr"] *= 2
        with self.assertRaises(ValueError):
            assert_config_parity(a, b)

    def test_server_paths_rejected_before_io(self):
        with patch("pathlib.Path.open", side_effect=AssertionError("must not access filesystem")):
            for path in ("/data/example", "/local_datasets/example"):
                with self.assertRaises(PermissionError):
                    checked_path(path)

    def test_no_config_path_access(self):
        # Config parsing only reads the config, never manifest or checkpoint values.
        a = config()
        self.assertTrue(a["data"]["manifest"].startswith("/data/"))
        self.assertFalse(a["runtime"]["allow_server_paths"])
