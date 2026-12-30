#!/usr/bin/env python


##############################################################################
# Copyright 2017-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
##############################################################################

import json
import os
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

BENCHMARK_DIR: str = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir, os.pardir)
)
sys.path.append(BENCHMARK_DIR)

from run_bench import RunBench

RUN_BENCH: str = os.path.join(BENCHMARK_DIR, "run_bench.py")


class RunBenchUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.app = RunBench()

    def _runMain(self, cli_args, lab_result, status=0) -> None:
        """Run run_bench.py as a script with a stubbed LabDriver."""
        from utils import utilities

        def labRun():
            # Record the run status the way the drivers do.
            utilities.setRunStatus(status)
            return lab_result

        with tempfile.TemporaryDirectory() as config_dir:
            with open(os.path.join(config_dir, "config.txt"), "w") as f:
                json.dump({}, f)
            argv = [RUN_BENCH, "--config_dir", config_dir] + cli_args
            # Start from an empty run status and restore the previous one,
            # including on SystemExit.
            with (
                patch.dict(utilities.run_statuses, clear=True),
                patch("lab_driver.LabDriver") as lab_driver,
                patch.object(sys, "argv", argv),
            ):
                lab_driver.return_value.run.side_effect = labRun
                runpy.run_path(RUN_BENCH, run_name="__main__")

    def test_main_exits_with_run_status(self) -> None:
        with self.assertRaises(SystemExit) as cm:
            self._runMain([], lab_result=2, status=2)
        self.assertEqual(cm.exception.code, 2)

    def test_main_query_mode_does_not_exit(self) -> None:
        # --list_devices returns the device list, not a run status.
        try:
            self._runMain(["--list_devices"], lab_result=[{"device": "d"}])
        except SystemExit as e:
            self.fail(f"--list_devices exited with {e.code!r}")

    def test_getUnknownArgs(self) -> None:
        self.app.unknowns = "--remote -b /home/mobilenet_v3.json\
                             --platform android --framework pytorch\
                             --devices SM-G981U1-11-30 --buck_target".split()
        expected = {
            "--remote": None,
            "-b": "/home/mobilenet_v3.json",
            "--platform": "android",
            "--framework": "pytorch",
            "--devices": "SM-G981U1-11-30",
            "--buck_target": None,
        }
        self.assertEqual(self.app._getUnknownArgs(), expected)

        self.app.unknowns = "--remote True -b --platform android\
                             --framework pytorch --devices SM-G981U1-11-30\
                             Pixel_5 --buck_target".split()
        expected = {
            "--remote": "True",
            "-b": None,
            "--platform": "android",
            "--framework": "pytorch",
            "--devices": "SM-G981U1-11-30",
            "--buck_target": None,
        }
        self.assertEqual(self.app._getUnknownArgs(), expected)

        self.app.unknowns = "--remote -b --platform\
                             --framework -d --buck_target -c -e".split()
        expected = {
            "--remote": None,
            "-b": None,
            "--platform": None,
            "--framework": None,
            "-d": None,
            "--buck_target": None,
            "-c": None,
            "-e": None,
        }
        self.assertEqual(self.app._getUnknownArgs(), expected)

        self.app.unknowns = "--remote -b --platform android\
                             --framework pytorch --devices\
                             SM-G981U1-11-30,Pixel_5 SM-A530W-9-28".split()
        expected = {
            "--remote": None,
            "-b": None,
            "--platform": "android",
            "--framework": "pytorch",
            "--devices": "SM-G981U1-11-30,Pixel_5",
        }
        self.assertEqual(self.app._getUnknownArgs(), expected)


if __name__ == "__main__":
    unittest.main()
