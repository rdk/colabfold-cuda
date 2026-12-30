import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bonds


SAMPLE_NUCLEOTIDE_CIF = """data_DA
_chem_comp.id DA
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1' C 0.000 0.000 0.000
"C2'" C 1.520 0.000 0.000
'O3' O 2.950 0.000 0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
C1' "C2'"
"C2'" 'O3'
"""


def _pdb_atom(serial, name, resname, chain, resseq, x, y=0.0, z=0.0, record="ATOM"):
    def _fmt(v):
        return f"{v:>8}" if isinstance(v, str) else f"{v:8.3f}"
    atom_field = f" {name:<3}" if len(name) < 4 else f"{name:<4}"
    return (
        f"{record:<6}{serial:5d} {atom_field} {resname:>3} {chain}{resseq:4d}    "
        f"{_fmt(x)}{_fmt(y)}{_fmt(z)}  1.00 20.00           C\n"
    )


def _load_gate(rel_path, mod_name):
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import gate_baseline
    spec = importlib.util.spec_from_file_location(mod_name, REPO / rel_path)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [str(REPO / rel_path)]), \
         mock.patch.object(gate_baseline, "cuda_baseline", return_value=str(REPO / rel_path).replace(".py", "-baseline.json")):
        spec.loader.exec_module(mod)
    return mod


class BondsCifQuoteTests(unittest.TestCase):
    def test_unquoted_primed_atom_names_are_preserved(self):
        atoms, atom_bonds = bonds.component_atoms_and_bonds(SAMPLE_NUCLEOTIDE_CIF)
        names = [a[0] for a in atoms]
        self.assertEqual(names, ["C1'", "C2'", "O3"])
        self.assertEqual(atom_bonds, [(0, 1), (1, 2)])
        ideal = bonds.component_bonds(atoms, atom_bonds)
        self.assertEqual([(a, b) for a, b, _ in ideal], [("C1'", "C2'"), ("C2'", "O3")])

    def test_single_row_unlooped_primed_name(self):
        single_cif = "_chem_comp_atom.atom_id C1'\n_chem_comp_atom.type_symbol C\n"
        cols, rows = bonds.loop_of(single_cif, "_chem_comp_atom")
        self.assertEqual(cols, ["atom_id", "type_symbol"])
        self.assertEqual(rows, [["C1'", "C"]])


class BondsNonFiniteAndReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(HERE / "reference-conformers.json", encoding="utf-8") as f:
            cls.conformers = json.load(f)

    def test_healthy_structure_and_crystal_backward_compatible(self):
        # Minimal synthetic conformer for exact analytical check across all 5 classes.
        mini_conf = {
            "A": {
                "internal": [
                    {"name": "N", "pos": [0.0, 0.0, 0.0]},
                    {"name": "CA", "pos": [1.458, 0.0, 0.0]},
                    {"name": "C", "pos": [1.458, 1.525, 0.0]},
                    {"name": "CB", "pos": [1.458, 0.0, 1.521]},
                ]
            }
        }
        pdb = (
            _pdb_atom(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0)
            + _pdb_atom(2, "CA", "ALA", "A", 1, 1.468, 0.0, 0.0)      # +0.010 mainchain error
            + _pdb_atom(3, "C", "ALA", "A", 1, 1.468, 1.525, 0.0)     # 0.000 CA-C error
            + _pdb_atom(4, "CB", "ALA", "A", 1, 1.468, 0.0, 1.541)    # +0.020 sidechain error
            + _pdb_atom(5, "N", "ALA", "A", 2, 1.468, 2.864, 0.0)     # 1.339 -> +0.010 peptide error
            + _pdb_atom(6, "C1'", "DA", "B", 1, 0.0, 0.0, 0.0)
            + _pdb_atom(7, "C2'", "DA", "B", 1, 1.535, 0.0, 0.0)      # +0.015 nucleic error
            + _pdb_atom(8, "C1", "LIG", "C", 1, 0.0, 0.0, 0.0, record="HETATM")
            + _pdb_atom(9, "O1", "LIG", "C", 1, 1.425, 0.0, 0.0, record="HETATM")  # +0.025 ligand error
        )
        components = {"DA": [("C1'", "C2'", 1.520)], "LIG": [("C1", "O1", 1.400)]}
        res = bonds.bond_geometry(pdb, mini_conf, components)
        self.assertEqual(res["mainchain"][1], 2)
        self.assertEqual(res["sidechain"][1], 1)
        self.assertEqual(res["peptide"][1], 1)
        self.assertEqual(res["nucleic"][1], 1)
        self.assertEqual(res["ligand"][1], 1)
        report = bonds.bond_report(res)
        self.assertEqual(
            report,
            "mainchain 0.007 (2)  sidechain 0.020 (1)  peptide 0.010 (1)  nucleic 0.015 (1)  ligand 0.025 (1)",
        )

        # Real crystal fixture smoke check with reference-conformers.json.
        crystal = REPO / "fixtures" / "6mrr-crystal.pdb"
        if crystal.is_file():
            res_c = bonds.bond_geometry(crystal.read_text(encoding="utf-8"), self.conformers, {})
            for cls in ("mainchain", "sidechain", "peptide"):
                self.assertIsNotNone(res_c[cls][0])
                self.assertTrue(math.isfinite(res_c[cls][0]))
                self.assertGreater(res_c[cls][1], 0)
            self.assertEqual(res_c["nucleic"], (None, 0))
            self.assertEqual(res_c["ligand"], (None, 0))
            rep_c = bonds.bond_report(res_c)
            self.assertTrue(rep_c.endswith("nucleic -  ligand -"))

    def test_nonfinite_peptide_bond_not_dropped_as_chain_break(self):
        cases = [
            ("nan", "0.000", math.isnan, "peptide NaN (1)"),
            ("inf", "0.000", math.isinf, "peptide Infinity (1)"),
            ("-inf", "0.000", math.isinf, "peptide Infinity (1)"),
            ("inf", "inf", math.isnan, "peptide NaN (1)"),
        ]
        for c_x, n_x, pred, expected_token in cases:
            with self.subTest(c_x=c_x, n_x=n_x):
                pdb = (
                    _pdb_atom(1, "C", "ALA", "A", 1, c_x)
                    + _pdb_atom(2, "N", "ALA", "A", 2, n_x)
                )
                res = bonds.bond_geometry(pdb, {"A": {}}, {})
                rms, count = res["peptide"]
                self.assertEqual(count, 1)
                self.assertIsNotNone(rms)
                self.assertTrue(pred(rms), f"unexpected rms={rms!r}")
                report = bonds.bond_report(res)
                self.assertIn(expected_token, report)
                self.assertNotIn("peptide -", report)

        # Mix of 1 healthy peptide bond + 1 NaN peptide bond reports count 2 and NaN.
        pdb_mix = (
            _pdb_atom(1, "C", "ALA", "A", 1, 0.0)
            + _pdb_atom(2, "N", "ALA", "A", 2, 1.329)
            + _pdb_atom(3, "C", "ALA", "A", 2, "nan")
            + _pdb_atom(4, "N", "ALA", "A", 3, 2.658)
        )
        res_mix = bonds.bond_geometry(pdb_mix, {"A": {}}, {})
        self.assertEqual(res_mix["peptide"][1], 2)
        self.assertTrue(math.isnan(res_mix["peptide"][0]))
        self.assertIn("peptide NaN (2)", bonds.bond_report(res_mix))

    def test_finite_chain_break_still_skipped(self):
        # Genuine finite chain break (> PEPTIDE_BROKEN = 2.5) stays omitted.
        for dist, expected_count in ((4.0, 0), (2.501, 0), (2.500, 1)):
            with self.subTest(dist=dist):
                pdb = (
                    _pdb_atom(1, "C", "ALA", "A", 1, 0.0)
                    + _pdb_atom(2, "N", "ALA", "A", 2, dist)
                )
                res = bonds.bond_geometry(pdb, {"A": {}}, {})
                rms, count = res["peptide"]
                self.assertEqual(count, expected_count)
                report = bonds.bond_report(res)
                if expected_count == 0:
                    self.assertIsNone(rms)
                    self.assertIn("peptide -", report)
                else:
                    self.assertAlmostEqual(rms, abs(dist - bonds.PEPTIDE_ANGSTROMS), places=6)
                    self.assertIn("peptide 1.171 (1)", report)

    def test_nonfinite_coords_in_all_bond_classes_format_without_crashing(self):
        mini_conf = {
            "A": {
                "internal": [
                    {"name": "N", "pos": [0.0, 0.0, 0.0]},
                    {"name": "CA", "pos": [1.458, 0.0, 0.0]},
                    {"name": "CB", "pos": [1.458, 1.521, 0.0]},
                ]
            }
        }
        components = {"DA": [("C1'", "C2'", 1.520)], "LIG": [("C1", "O1", 1.400)]}

        for bad_val, expected_str, pred in (
            ("nan", "NaN", math.isnan),
            ("inf", "Infinity", math.isinf),
            ("-inf", "Infinity", math.isinf),
        ):
            # mainchain
            with self.subTest(cls="mainchain", bad_val=bad_val):
                pdb = _pdb_atom(1, "N", "ALA", "A", 1, bad_val) + _pdb_atom(2, "CA", "ALA", "A", 1, 1.458)
                res = bonds.bond_geometry(pdb, mini_conf, {})
                self.assertEqual(res["mainchain"][1], 1)
                self.assertTrue(pred(res["mainchain"][0]))
                self.assertIn(f"mainchain {expected_str} (1)", bonds.bond_report(res))

            # sidechain
            with self.subTest(cls="sidechain", bad_val=bad_val):
                pdb = _pdb_atom(1, "CA", "ALA", "A", 1, 0.0) + _pdb_atom(2, "CB", "ALA", "A", 1, bad_val)
                res = bonds.bond_geometry(pdb, mini_conf, {})
                self.assertEqual(res["sidechain"][1], 1)
                self.assertTrue(pred(res["sidechain"][0]))
                self.assertIn(f"sidechain {expected_str} (1)", bonds.bond_report(res))

            # nucleic
            with self.subTest(cls="nucleic", bad_val=bad_val):
                pdb = _pdb_atom(1, "C1'", "DA", "A", 1, bad_val) + _pdb_atom(2, "C2'", "DA", "A", 1, 1.520)
                res = bonds.bond_geometry(pdb, {}, components)
                self.assertEqual(res["nucleic"][1], 1)
                self.assertTrue(pred(res["nucleic"][0]))
                self.assertIn(f"nucleic {expected_str} (1)", bonds.bond_report(res))

            # ligand
            with self.subTest(cls="ligand", bad_val=bad_val):
                pdb = (
                    _pdb_atom(1, "C1", "LIG", "A", 1, bad_val, record="HETATM")
                    + _pdb_atom(2, "O1", "LIG", "A", 1, 1.400, record="HETATM")
                )
                res = bonds.bond_geometry(pdb, {}, components)
                self.assertEqual(res["ligand"][1], 1)
                self.assertTrue(pred(res["ligand"][0]))
                self.assertIn(f"ligand {expected_str} (1)", bonds.bond_report(res))

    def test_to_fixed3_nonfinite_overflow_and_rounding(self):
        self.assertEqual(bonds.to_fixed3(float("nan")), "NaN")
        self.assertEqual(bonds.to_fixed3(float("inf")), "Infinity")
        self.assertEqual(bonds.to_fixed3(float("-inf")), "-Infinity")
        self.assertEqual(bonds.to_fixed3(1e30), "1e+30")
        self.assertEqual(bonds.to_fixed3(0.0), "0.000")
        self.assertEqual(bonds.to_fixed3(0.0005), "0.001")
        self.assertEqual(bonds.to_fixed3(0.0625), "0.063")  # exact binary tie rounds half-up
        self.assertEqual(bonds.to_fixed3(0.1244), "0.124")
        self.assertEqual(bonds.to_fixed3(0.1245), "0.124")  # binary float < 0.1245, matches JS toFixed(3)
        self.assertEqual(bonds.to_fixed3(0.1255), "0.126")

    def test_downstream_gates_reject_nonfinite_and_accept_healthy(self):
        af3_gate = _load_gate("af3/gate.py", "af3_gate_bonds_check")
        bioemu2_gate = _load_gate("bioemu2/gate.py", "bioemu2_gate_bonds_check")

        components = {"DA": [("C1'", "C2'", 1.520)], "GOL": [("C1", "O1", 1.400)]}

        def report_for(resname, a, b, x_bad, record="ATOM"):
            pdb = (
                _pdb_atom(1, a, resname, "A", 1, x_bad, record=record)
                + _pdb_atom(2, b, resname, "A", 1, 1.520 if resname == "DA" else 1.400, record=record)
            )
            return bonds.bond_report(bonds.bond_geometry(pdb, {}, components)) + "\n"

        # 1. af3/gate.py fails closed on NaN / Infinity reports and accepts healthy reports.
        with tempfile.TemporaryDirectory() as tmp:
            af3_gate.TMP = tmp
            for resname, a, b, codes, cls, record in (
                ("GOL", "C1", "O1", "GOL", "ligand", "HETATM"),
                ("DA", "C1'", "C2'", "DA", "nucleic", "ATOM"),
            ):
                for bad_val in ("nan", "inf", "-inf"):
                    out_line = report_for(resname, a, b, bad_val, record=record)
                    pdb_path = Path(tmp) / f"bad_{cls}.pdb"
                    calls = {"n": 0}

                    def fake_run(cmd, **kw):
                        calls["n"] += 1
                        if calls["n"] == 1:
                            pdb_path.write_text(_pdb_atom(1, "CA", "ALA", "A", 1, 0.0), encoding="utf-8")
                            return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00  pTM 0.8500\ntotal 10.0 ms\n", "")
                        return subprocess.CompletedProcess(cmd, 0, out_line, "")

                    with self.subTest(gate="af3", cls=cls, bad_val=bad_val), \
                         mock.patch.object(af3_gate.subprocess, "run", side_effect=fake_run):
                        got = af3_gate.run(f"bad_{cls}", "af3", [], [], None, codes=codes)
                    self.assertIn("error", got)
                    self.assertIn(cls, got["error"])

                ok_line = report_for(resname, a, b, 0.020, record=record)
                pdb_ok = Path(tmp) / f"ok_{cls}.pdb"
                calls = {"n": 0}

                def fake_run_ok(cmd, **kw):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        pdb_ok.write_text(_pdb_atom(1, "CA", "ALA", "A", 1, 0.0), encoding="utf-8")
                        return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00  pTM 0.8500\ntotal 10.0 ms\n", "")
                    return subprocess.CompletedProcess(cmd, 0, ok_line, "")

                with self.subTest(gate="af3", cls=cls, ok=True), \
                     mock.patch.object(af3_gate.subprocess, "run", side_effect=fake_run_ok):
                    got = af3_gate.run(f"ok_{cls}", "af3", [], [], None, codes=codes)
                self.assertNotIn("error", got)
                self.assertAlmostEqual(got[cls], 0.020, places=3)

        # 2. bioemu2/gate.py fails closed on NaN / Infinity reports and accepts healthy reports.
        for resname, a, b, codes, cls, record in (
            ("GOL", "C1", "O1", "GOL", "ligand", "HETATM"),
            ("DA", "C1'", "C2'", "DA", "nucleic", "ATOM"),
        ):
            for bad_val in ("nan", "inf", "-inf"):
                out_line = report_for(resname, a, b, bad_val, record=record)
                child = subprocess.CompletedProcess(["bonds.py"], 0, out_line, "")
                with self.subTest(gate="bioemu2", cls=cls, bad_val=bad_val), \
                     mock.patch.object(bioemu2_gate.subprocess, "run", return_value=child):
                    got = bioemu2_gate.bonds("dummy.pdb", codes, required=cls)
                self.assertIn("error", got)
                self.assertIn(cls, got["error"])

            ok_line = report_for(resname, a, b, 0.020, record=record)
            child = subprocess.CompletedProcess(["bonds.py"], 0, ok_line, "")
            with self.subTest(gate="bioemu2", cls=cls, ok=True), \
                 mock.patch.object(bioemu2_gate.subprocess, "run", return_value=child):
                got = bioemu2_gate.bonds("dummy.pdb", codes, required=cls)
            self.assertNotIn("error", got)
            self.assertAlmostEqual(got[cls], 0.020, places=3)

    def test_parse_pdb_residues_rejects_truncated_blank_and_stars(self):
        bad_lines = [
            ("truncated_z", "ATOM      1  CA  ALA A   1       1.000   2.000\n"),
            ("truncated_short", "ATOM      1  CA  ALA A   1\n"),
            ("blank_x", _pdb_atom(1, "CA", "ALA", "A", 1, "        ", 2.0, 3.0)),
            ("blank_y", _pdb_atom(1, "CA", "ALA", "A", 1, 1.0, "        ", 3.0)),
            ("blank_z", _pdb_atom(1, "CA", "ALA", "A", 1, 1.0, 2.0, "        ")),
            ("stars", _pdb_atom(1, "CA", "ALA", "A", 1, "********", 2.0, 3.0)),
            ("altloc_b_blank",
             "ATOM      1  CA AALA A   1       1.000   2.000   3.000  1.00 20.00           C\n"
             "ATOM      2  CA BALA A   1               2.000   3.000  1.00 20.00           C\n"),
            ("shift_x_10000", _pdb_atom(1, "CA", "ALA", "A", 1, 10000.001, 1234.567, 2345.678)),
            ("shift_x_neg1000", _pdb_atom(1, "CA", "ALA", "A", 1, -1000.001, 1234.567, 2345.678)),
            ("shift_x_1e20", _pdb_atom(1, "CA", "ALA", "A", 1, 1e20, 0.0, 0.0)),
            ("shift_z_10000", _pdb_atom(1, "CA", "ALA", "A", 1, 0.0, 0.0, 10000.001)),
            ("shift_x_notail", "ATOM      1  CA  ALA A   1    10000.0011234.5672345.678\n"),
            ("bfactor_nan", "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00    nan           C\n"),
        ]
        for label, text in bad_lines:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    bonds.parse_pdb_residues(text)

        # Valid 54-column record without tail and valid %8.3f boundary coordinates parse cleanly.
        exact54 = (
            "ATOM      1  CA  ALA A   1       1.000   2.000   3.000\n"
            + _pdb_atom(2, "CA", "ALA", "A", 2, 9999.999, -999.999, 1234.567)
        )
        parsed = bonds.parse_pdb_residues(exact54)
        self.assertEqual(parsed[0]["atoms"]["CA"], (1.0, 2.0, 3.0))
        self.assertEqual(parsed[1]["atoms"]["CA"], (9999.999, -999.999, 1234.567))

    def test_cli_main_exits_nonzero_on_empty_nonfinite_rms_and_unbonded_nonfinite(self):
        import contextlib
        import io

        def run_cli(pdb_text):
            with tempfile.TemporaryDirectory() as tmp:
                pdb_path = Path(tmp) / "in.pdb"
                pdb_path.write_text(pdb_text, encoding="utf-8")
                out = io.StringIO()
                with mock.patch.object(sys, "argv", ["bonds.py", str(pdb_path)]), \
                     contextlib.redirect_stdout(out):
                    try:
                        bonds.main()
                        return 0, out.getvalue(), ""
                    except SystemExit as exc:
                        code = exc.code if isinstance(exc.code, int) else 1
                        msg = "" if isinstance(exc.code, int) else str(exc.code)
                        return code, out.getvalue(), msg

        # Empty / zero-atom PDB must fail.
        code, _, msg = run_cli("END\n")
        self.assertNotEqual(code, 0)
        self.assertIn("no ATOM/HETATM", msg)

        # Non-finite bonded atom prints NaN report and exits non-zero.
        code, out, msg = run_cli(_pdb_atom(1, "N", "ALA", "A", 1, "nan") + _pdb_atom(2, "CA", "ALA", "A", 1, 1.458))
        self.assertNotEqual(code, 0)
        self.assertIn("mainchain NaN (1)", out)
        self.assertIn("non-finite", msg)

        # Non-finite unbonded HETATM (no bond partners) must still exit non-zero.
        code, _, msg = run_cli(
            _pdb_atom(1, "N", "ALA", "A", 1, 0.0)
            + _pdb_atom(2, "CA", "ALA", "A", 1, 1.458)
            + _pdb_atom(3, "MG", "MG", "B", 1, "inf", record="HETATM")
        )
        self.assertNotEqual(code, 0)
        self.assertIn("non-finite coordinates", msg)

        # Non-finite altLoc B must still exit non-zero.
        code, _, msg = run_cli(
            "ATOM      1  N  AALA A   1       0.000   0.000   0.000  1.00 20.00           N\n"
            "ATOM      2  N  BALA A   1         nan   0.000   0.000  1.00 20.00           N\n"
            "ATOM      3  CA AALA A   1       1.458   0.000   0.000  1.00 20.00           C\n"
        )
        self.assertNotEqual(code, 0)
        self.assertIn("non-finite coordinates", msg)

        # Healthy PDB exits 0.
        code, out, _ = run_cli(_pdb_atom(1, "N", "ALA", "A", 1, 0.0) + _pdb_atom(2, "CA", "ALA", "A", 1, 1.458))
        self.assertEqual(code, 0)
        self.assertRegex(out, r"mainchain 0\.\d{3} \(1\)")


class DownloadTests(unittest.TestCase):
    @staticmethod
    def answers(*steps):
        page = mock.MagicMock()
        page.__enter__.return_value.read.return_value = b"data_X"
        return mock.patch.object(bonds.urllib.request, "urlopen", side_effect=[page if s is None else s for s in steps])

    def test_dropped_connection_is_tried_again(self):
        with self.answers(bonds.urllib.error.URLError("reset"), ConnectionResetError(), bonds.http.client.IncompleteRead(b""), None) as u:
            self.assertEqual(bonds.download("u", pause=0), "data_X")
        self.assertEqual(u.call_count, 4)

    def test_gives_up_after_the_last_try(self):
        with self.answers(*[bonds.urllib.error.URLError("reset")] * 4) as u, self.assertRaises(OSError):
            bonds.download("u", pause=0)
        self.assertEqual(u.call_count, 4)

    def test_a_missing_page_is_final(self):
        with self.answers(bonds.urllib.error.HTTPError("u", 404, "no", None, None), None) as u, self.assertRaises(bonds.urllib.error.HTTPError):
            bonds.download("u", pause=0)
        self.assertEqual(u.call_count, 1)

    def test_a_busy_server_is_tried_again(self):
        with self.answers(bonds.urllib.error.HTTPError("u", 503, "busy", None, None), None):
            self.assertEqual(bonds.download("u", pause=0), "data_X")


if __name__ == "__main__":
    unittest.main()
