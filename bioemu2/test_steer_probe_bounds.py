"""Pure-CPU regression tests for bioemu2/steer-probe.cpp bounds, --shrink, and JSON validation.

Usage:
    python3 bioemu2/test_steer_probe_bounds.py
    STEER_PROBE_BIN=/path/to/steer-probe python3 bioemu2/test_steer_probe_bounds.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


def minimal_host():
    return {
        "atom_pad_mask": [1, 1],
        "atom_chain_id": [0, 0],
        "atom_vdw_radius": [1.7, 1.7],
        "chain_sizes": [2],
        "symmetric_chain_pairs": [],
        "interchain_steric_atom_mask": [0, 0],
        "polymer_steric_atom_mask": [0, 0],
        "interchain_bonded_pair_key": [],
        "polymer_bonded_pair_key": [],
        "polymer_local_clash_index": [[], []],
        "bond_index": [[0], [1]],
        "angle_index": [[], [], []],
        "rdkit_bounds_index": [],
        "rdkit_bounds_bond_mask": [],
        "rdkit_bounds_angle_mask": [],
        "rdkit_upper_bounds": [],
        "rdkit_lower_bounds": [],
        "chiral_atom_index": [],
        "chiral_atom_orientations": [],
        "stereo_bond_index": [],
        "stereo_bond_orientations": [],
        "planar_improper_index": [],
        "bond_lower.8": [1.4],
        "bond_upper.8": [1.6],
        "angle_lower.9": [],
        "angle_upper.9": [],
    }


def minimal_topology():
    return {
        "steer": {
            "host": minimal_host(),
            "times": [{"t": 0.5}],
        },
        "coords": [[0.0, 0.0, 0.0, 1.5, 0.0, 0.0]],
    }


def minimal_sample_dump(rot_entry=None, trans_entry=None):
    ident = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    r = ident if rot_entry is None else rot_entry
    tr = [0.0, 0.0, 0.0] if trans_entry is None else trans_entry
    steps = 2
    return {
        "particles": 1,
        "steps": steps,
        "gd_steps": 1,
        "ref": [0.0, 0.0, 0.0, 1.5, 0.0, 0.0],
        "draws": {
            "x0": [[0.0, 0.0, 0.0, 1.5, 0.0, 0.0]],
            "rot": [[r] for _ in range(steps)],
            "trans": [[tr] for _ in range(steps)],
            "eps": [[[0.0] * 6] for _ in range(steps)],
            "uniform": [[0.5] for _ in range(steps)],
        },
    }


class TestSteerProbeBounds(unittest.TestCase):
    _tmp = None
    _bin = None

    @classmethod
    def setUpClass(cls):
        env_bin = os.environ.get("STEER_PROBE_BIN")
        if env_bin:
            cls._bin = env_bin
            return
        root = Path(__file__).resolve().parents[1]
        src = root / "bioemu2" / "steer-probe.cpp"
        cls._tmp = TemporaryDirectory()
        out_bin = Path(cls._tmp.name) / "steer-probe"
        cmd = [
            "g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-pthread",
            str(src), "-o", str(out_bin),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile steer-probe:\n{res.stderr}")
        cls._bin = str(out_bin)

    @classmethod
    def tearDownClass(cls):
        if cls._tmp is not None:
            cls._tmp.cleanup()

    def run_probe(self, *args):
        return subprocess.run([self._bin, *args], capture_output=True, text=True, timeout=60)

    def test_valid_potentials_bench_and_sample(self):
        with TemporaryDirectory() as tmp:
            topo = Path(tmp) / "topo.json"
            samp = Path(tmp) / "sample.json"
            topo.write_text(json.dumps(minimal_topology()), encoding="utf-8")
            samp.write_text(json.dumps(minimal_sample_dump()), encoding="utf-8")

            r_pot = self.run_probe("potentials", str(topo))
            self.assertEqual(r_pot.returncode, 0, r_pot.stderr)
            parsed = json.loads(r_pot.stdout)
            self.assertEqual(len(parsed["times"]), 1)

            r_bench = self.run_probe("bench", str(topo), "--shrink=0.5")
            self.assertEqual(r_bench.returncode, 0, r_bench.stderr)
            self.assertIn("BondLengthPotential", r_bench.stdout)

            r_samp = self.run_probe("sample", str(samp), str(topo))
            self.assertEqual(r_samp.returncode, 0, r_samp.stderr)
            parsed_s = json.loads(r_samp.stdout)
            self.assertIn("edm_gd", parsed_s)
            self.assertIn("edm_fk", parsed_s)
            self.assertIn("edm_fkc", parsed_s)

    def test_rejects_oversized_rot_without_stack_overflow(self):
        with TemporaryDirectory() as tmp:
            topo = Path(tmp) / "topo.json"
            samp = Path(tmp) / "sample_bad_rot.json"
            topo.write_text(json.dumps(minimal_topology()), encoding="utf-8")
            samp.write_text(json.dumps(minimal_sample_dump(rot_entry=[1.0] * 12)), encoding="utf-8")
            res = self.run_probe("sample", str(samp), str(topo))
            self.assertEqual(res.returncode, 1, f"rc={res.returncode} stderr={res.stderr}")
            self.assertIn("9 elements", res.stderr)
            self.assertNotIn("AddressSanitizer", res.stderr)

    def test_rejects_short_trans_without_oob(self):
        with TemporaryDirectory() as tmp:
            topo = Path(tmp) / "topo.json"
            samp = Path(tmp) / "sample_bad_trans.json"
            topo.write_text(json.dumps(minimal_topology()), encoding="utf-8")
            samp.write_text(json.dumps(minimal_sample_dump(trans_entry=[0.0])), encoding="utf-8")
            res = self.run_probe("sample", str(samp), str(topo))
            self.assertEqual(res.returncode, 1, f"rc={res.returncode} stderr={res.stderr}")
            self.assertIn("3 elements", res.stderr)
            self.assertNotIn("AddressSanitizer", res.stderr)

    def test_rejects_nonfinite_and_nonpositive_shrink(self):
        with TemporaryDirectory() as tmp:
            topo = Path(tmp) / "topo.json"
            topo.write_text(json.dumps(minimal_topology()), encoding="utf-8")
            for bad in ("inf", "+inf", "Infinity", "nan", "-1", "0"):
                res = self.run_probe("bench", str(topo), f"--shrink={bad}")
                self.assertEqual(res.returncode, 1, f"--shrink={bad}: rc={res.returncode} stderr={res.stderr}")
                self.assertIn("positive finite factor", res.stderr)

    def test_rejects_missing_and_wrong_type_json_keys(self):
        with TemporaryDirectory() as tmp:
            topo = Path(tmp) / "topo.json"
            topo.write_text(json.dumps(minimal_topology()), encoding="utf-8")

            bad_topos = [
                ("empty_obj", {}, ("potentials", "bench")),
                ("null_steer", {"steer": None}, ("potentials", "bench")),
                ("missing_host", {"steer": {}}, ("potentials", "bench")),
                ("missing_bond_index", {"steer": {"host": {"atom_pad_mask": [1], "atom_chain_id": [0], "atom_vdw_radius": [1.7], "chain_sizes": [1]}}}, ("potentials", "bench")),
                ("missing_coords", {"steer": {"host": minimal_host(), "times": [{"t": 0.5}]}}, ("potentials", "bench")),
                ("empty_coords", {"steer": {"host": minimal_host(), "times": [{"t": 0.5}]}, "coords": []}, ("bench",)),
            ]
            for name, payload, modes in bad_topos:
                p = Path(tmp) / f"{name}.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                for mode in modes:
                    res = self.run_probe(mode, str(p))
                    self.assertEqual(res.returncode, 1, f"{mode}/{name}: rc={res.returncode} stderr={res.stderr}")
                    self.assertNotIn("AddressSanitizer", res.stderr)
                    self.assertNotIn("runtime error:", res.stderr)
                    self.assertNotIn("SEGV", res.stderr)

            bad_sample = Path(tmp) / "bad_sample.json"
            bad_sample.write_text(json.dumps({"particles": 1, "steps": 2, "ref": [0] * 6, "draws": {}}), encoding="utf-8")
            res = self.run_probe("sample", str(bad_sample), str(topo))
            self.assertEqual(res.returncode, 1, f"sample/missing_draws: rc={res.returncode} stderr={res.stderr}")
            self.assertNotIn("AddressSanitizer", res.stderr)
            self.assertNotIn("runtime error:", res.stderr)

            res_toy = self.run_probe("toy", str(topo), "-3")
            self.assertEqual(res_toy.returncode, 1, f"toy/-3: rc={res_toy.returncode} stderr={res_toy.stderr}")
            self.assertNotIn("AddressSanitizer", res_toy.stderr)
            self.assertNotIn("runtime error:", res_toy.stderr)

    def test_rejects_non_integer_and_overflow_host_ints_without_ub(self):
        with TemporaryDirectory() as tmp:
            bad_fields = [
                ("null_pad", {"atom_pad_mask": [None, 1]}),
                ("huge_chain", {"atom_chain_id": [1e20, 0]}),
                ("frac_chain", {"atom_chain_id": [0.5, 0]}),
                ("null_inter_key", {"interchain_bonded_pair_key": [None]}),
                ("huge_inter_key", {"interchain_bonded_pair_key": [1e20]}),
                ("frac_poly_key", {"polymer_bonded_pair_key": [1.25]}),
            ]
            for name, patch in bad_fields:
                topo = minimal_topology()
                topo["steer"]["host"].update(patch)
                p = Path(tmp) / f"{name}.json"
                p.write_text(json.dumps(topo), encoding="utf-8")
                res = self.run_probe("potentials", str(p))
                self.assertEqual(res.returncode, 1, f"{name}: rc={res.returncode} stderr={res.stderr}")
                self.assertIn("finite integer", res.stderr)
                self.assertNotIn("runtime error:", res.stderr)
                self.assertNotIn("AddressSanitizer", res.stderr)

    def test_rejects_short_host_arrays_and_short_uniform(self):
        with TemporaryDirectory() as tmp:
            short_cases = [
                ("short_chain", {"atom_chain_id": [0]}),
                ("short_radius", {"atom_vdw_radius": [1.7]}),
                ("short_inter_mask", {"interchain_steric_atom_mask": [1]}),
                ("short_poly_mask", {"polymer_steric_atom_mask": [1]}),
                ("short_bond_lower", {"bond_lower.8": []}),
                ("short_bond_upper", {"bond_upper.8": []}),
                ("short_rb_bond", {
                    "rdkit_bounds_index": [[0], [1]],
                    "rdkit_bounds_bond_mask": [],
                    "rdkit_bounds_angle_mask": [0],
                    "rdkit_upper_bounds": [2.0],
                    "rdkit_lower_bounds": [1.0],
                }),
                ("short_rb_upper", {
                    "rdkit_bounds_index": [[0], [1]],
                    "rdkit_bounds_bond_mask": [1],
                    "rdkit_bounds_angle_mask": [0],
                    "rdkit_upper_bounds": [],
                    "rdkit_lower_bounds": [1.0],
                }),
                ("short_chiral_ori", {
                    "chiral_atom_index": [[0], [1], [0], [1]],
                    "chiral_atom_orientations": [],
                }),
                ("short_stereo_ori", {
                    "stereo_bond_index": [[0], [1], [0], [1]],
                    "stereo_bond_orientations": [],
                }),
                ("oob_bond_index", {"bond_index": [[0], [999]]}),
                ("neg_bond_index", {"bond_index": [[-1], [1]]}),
                ("oob_chiral_index", {
                    "chiral_atom_index": [[0], [1], [0], [5]],
                    "chiral_atom_orientations": [1],
                }),
            ]
            for name, patch in short_cases:
                topo = minimal_topology()
                topo["steer"]["host"].update(patch)
                p = Path(tmp) / f"{name}.json"
                p.write_text(json.dumps(topo), encoding="utf-8")
                res = self.run_probe("potentials", str(p))
                self.assertEqual(res.returncode, 1, f"{name}: rc={res.returncode} stderr={res.stderr}")
                self.assertNotIn("AddressSanitizer", res.stderr)
                self.assertNotIn("runtime error:", res.stderr)

            topo_p = Path(tmp) / "topo.json"
            topo_p.write_text(json.dumps(minimal_topology()), encoding="utf-8")
            samp = minimal_sample_dump()
            samp["draws"]["uniform"] = [[], []]
            samp_p = Path(tmp) / "short_uniform.json"
            samp_p.write_text(json.dumps(samp), encoding="utf-8")
            res = self.run_probe("sample", str(samp_p), str(topo_p))
            self.assertEqual(res.returncode, 1, f"short_uniform: rc={res.returncode} stderr={res.stderr}")
            self.assertIn("shorter than groups", res.stderr)
            self.assertNotIn("AddressSanitizer", res.stderr)

    def test_json_output_escapes_control_chars_and_serializes_nonfinite_as_null(self):
        with TemporaryDirectory() as tmp:
            # 1. Invalid YAML echoing control characters (\t / \x01) in error message must produce valid JSON.
            bad_yaml = Path(tmp) / "bad_ctrl.yaml"
            bad_yaml.write_text("potentials:\n  - type: \"Bad\tKind\x01Name\"\n", encoding="utf-8")
            res = self.run_probe("specs", str(bad_yaml))
            self.assertEqual(res.returncode, 0, res.stderr)
            parsed = json.loads(res.stdout)
            self.assertIn("error", parsed)

            # 2. Potentials producing Inf (overflowing distance) must produce strict RFC-8259 JSON (null, not bare inf).
            topo = minimal_topology()
            topo["coords"] = [[0.0, 0.0, 0.0, 1e308, 1e308, 1e308]]
            topo["note"] = 'literal "NaN" and Infinity and -Infinity inside string'
            p = Path(tmp) / "inf_coords.json"
            p.write_text(json.dumps(topo), encoding="utf-8")
            res_pot = self.run_probe("potentials", str(p))
            self.assertEqual(res_pot.returncode, 0, res_pot.stderr)

            def reject_constant(val):
                raise ValueError(f"Non-standard JSON constant: {val}")

            parsed_pot = json.loads(res_pot.stdout, parse_constant=reject_constant)
            self.assertEqual(len(parsed_pot["times"]), 1)
            self.assertNotIn("AddressSanitizer", res_pot.stderr)
            self.assertNotIn("runtime error:", res_pot.stderr)


if __name__ == "__main__":
    unittest.main()
