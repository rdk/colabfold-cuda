"""Pure-CPU unit tests for af2/dropout_test.py guards and A3M parsing."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dropout_test


def _write_matching_prediction(pdb_path, ca):
    lines = [
        f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C\n"
        for i, (x, y, z) in enumerate(ca)
    ]
    pdb_path.write_text("".join(lines) + "END\n", encoding="utf-8")
    n = len(ca)
    raw = {
        "plddt": [90.0] * n,
        "ptm": 0.9,
        "pae": [0.0] * (n * n),
    }
    pdb_path.with_name(pdb_path.stem + "_raw_confidences.json").write_text(
        json.dumps(raw), encoding="utf-8"
    )


def _setup_oracle_pass0(oracle_dir):
    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [3.8, 3.8, 0.0]], dtype=np.float64)
    np.savez(
        oracle_dir / "pass-0.npz",
        ca=ca,
        plddt=np.full(len(ca), 90.0, dtype=np.float64),
        ptm=np.array(0.9, dtype=np.float64),
        pae=np.zeros((len(ca), len(ca)), dtype=np.float64),
    )
    return ca


class DropoutTestGuardsTests(unittest.TestCase):
    def test_reference_rejects_negative_and_nonfinite_relrms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oracle = root / "oracle"
            oracle.mkdir()
            ca = _setup_oracle_pass0(oracle)

            def make_runner(atom_rms):
                def fake_run(path, flags, env):
                    if path.name == "oracle.pdb":
                        return (
                            f"  atom37 positions         relRMS {atom_rms}\n"
                            "  evoformer pair           relRMS 1.0e-06\n"
                            "  evoformer block 0 pair   relRMS 1.0e-06\n"
                        )
                    _write_matching_prediction(path, ca)
                    return ""
                return fake_run

            # Valid finite non-negative relRMS passes.
            with contextlib.redirect_stdout(io.StringIO()):
                dropout_test.reference(oracle, "exact", make_runner("1.0e-06"), root, templates=0)

            for bad in ("-1.0", "nan", "inf", "-inf", "not-a-number"):
                with self.subTest(relrms=bad):
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(AssertionError):
                        dropout_test.reference(oracle, "exact", make_runner(bad), root, templates=0)

    def test_wrapped_a3m_query_passes_full_sequence_in_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a3m = root / "wrapped.a3m"
            a3m.write_text(">query\nACDE\nFGHI\n>hit\nACDEFGHI\n", encoding="utf-8")

            captured = []

            class _Stop(Exception):
                pass

            def fake_run(cmd, **kwargs):
                captured.append(cmd)
                raise _Stop()

            args = argparse.Namespace(
                binary="./cf-af2",
                a3m=a3m,
                template="t1.cif,t2.cif,t3.cif,t4.cif",
                weights_dir=None,
            )
            with mock.patch.object(dropout_test.subprocess, "run", side_effect=fake_run):
                with self.assertRaises(_Stop):
                    dropout_test.sample(args, root)
            self.assertEqual(len(captured), 1)
            self.assertIn("--sequence=ACDEFGHI", captured[0])

    def test_read_query_a3m_comments_blanks_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            commented = root / "commented.a3m"
            commented.write_text(
                "#8\t1\n\n>query\nACDE\n# mid comment\n\nFGHI\n>hit\nZZZZ\n",
                encoding="utf-8",
            )
            self.assertEqual(dropout_test.read_query_a3m(commented), "ACDEFGHI")

            single = root / "single.a3m"
            single.write_text(">query\nACDE\nFGHI\n", encoding="utf-8")
            self.assertEqual(dropout_test.read_query_a3m(single), "ACDEFGHI")

            for name, content in (
                ("empty_file.a3m", "# comment only\n\n"),
                ("empty_query.a3m", ">query\n>hit\nACDEFGHI\n"),
            ):
                with self.subTest(name=name):
                    bad = root / name
                    bad.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        dropout_test.read_query_a3m(bad)

    def test_reference_enforces_relrms_bound_under_python_O(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oracle = root / "oracle"
            oracle.mkdir()
            ca = _setup_oracle_pass0(oracle)
            # Pre-stage normal.pdb so an assert-stripped -O run completes cleanly with exit 0.
            _write_matching_prediction(root / "normal.pdb", ca)

            script = (
                "import sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(HERE)!r})\n"
                "import dropout_test\n"
                f"root = Path({str(root)!r})\n"
                f"oracle = Path({str(oracle)!r})\n"
                "def fake_run(path, flags, env):\n"
                "    if path.name == 'oracle.pdb':\n"
                "        return (\n"
                "            '  atom37 positions relRMS 999.0\\n'\n"
                "            '  evoformer pair relRMS 1.0e-06\\n'\n"
                "            '  evoformer block 0 pair relRMS 1.0e-06\\n'\n"
                "        )\n"
                "    return ''\n"
                "dropout_test.reference(oracle, 'exact', fake_run, root, templates=0)\n"
            )
            proc = subprocess.run(
                [sys.executable, "-O", "-c", script],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("AssertionError", proc.stderr)


if __name__ == "__main__":
    unittest.main()
