import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

import pool


def _write_run(root, ref_rows, raw_rows, targets=None, raw_tables=None, eval_targets=None):
    ref_dir = os.path.join(root, "eval", "run")
    raw_dir = os.path.join(ref_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    if targets is not None:
        with open(os.path.join(root, "run.json"), "w", encoding="utf-8") as f:
            json.dump({"targets": list(targets)}, f)
    with open(os.path.join(ref_dir, "prediction_reference.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "seed", "sample", "ranking_score"])
        w.writerows(ref_rows)
    if raw_tables is None:
        raw_tables = {pool.FILES[0]: raw_rows}
    for fname, rows in raw_tables.items():
        if rows is None:
            continue
        with open(os.path.join(raw_dir, fname), "w", newline="") as f:
            if isinstance(rows, str):
                f.write(rows)
            else:
                w = csv.writer(f)
                w.writerow(list(pool.RAW_HEADER))
                w.writerows(rows)
    if eval_targets is not None:
        tdir = os.path.join(root, "eval", "targets")
        os.makedirs(tdir, exist_ok=True)
        for task, pids in eval_targets.items():
            with open(os.path.join(tdir, f"{task}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["pdb_id"])
                for pid in pids:
                    w.writerow([pid])


def _write_manifest(path, task_map):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "tasks"])
        for pid, tasks in task_map.items():
            w.writerow([pid, " ".join(tasks)])


class PoolTopTests(unittest.TestCase):
    def test_nan_ranking_score_does_not_beat_finite_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "mode-run")
            _write_run(
                run,
                ref_rows=[
                    ["8abc", "42", "0", "nan"],
                    ["8abc", "42", "1", "0.85"],
                    ["8abc", "42", "2", "0.40"],
                ],
                raw_rows=[
                    ["8abc", "A", "B", "42", "0", "0.01"],
                    ["8abc", "A", "B", "42", "1", "0.75"],
                    ["8abc", "A", "B", "42", "2", "0.30"],
                ],
            )
            got = pool.top(run)
            self.assertEqual(got, {("8abc", "A", "B"): 0.75})

    def test_raw_target_missing_from_reference_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "mode-run")
            _write_run(
                run,
                ref_rows=[["8abc", "42", "0", "0.90"]],
                raw_rows=[
                    ["8abc", "A", "B", "42", "0", "0.60"],
                    ["9missing", "A", "B", "42", "0", "0.80"],
                ],
            )
            got = pool.top(run + os.sep)
            self.assertEqual(got, {("8abc", "A", "B"): 0.60})

    def test_target_without_a_finite_ranking_is_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, listed = os.path.join(tmp, "mode-run"), set()
            _write_run(
                run,
                ref_rows=[["8abc", "0", "0", "nan"], ["8abc", "1", "0", ""], ["8xyz", "0", "0", "0.90"]],
                raw_rows=[["8abc", "A", "B", "0", "0", "0.30"], ["8xyz", "A", "B", "0", "0", "0.60"]],
            )
            self.assertEqual(pool.top(run, listed), {("8xyz", "A", "B"): 0.60})
            self.assertEqual(listed, {("8abc", "A", "B"), ("8xyz", "A", "B")})

    def test_runs_are_paired_by_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = {}
            for arm in "ab":
                for seed in (0, 1):
                    runs[arm, seed] = os.path.join(tmp, f"{arm}{seed}")
                    _write_run(runs[arm, seed], [["8abc", str(seed), "0", "0.9"]], [["8abc", "A", "B", str(seed), "0", "0.6"]])
            a = [runs["a", 0], runs["a", 1]]
            self.assertEqual(pool.paired_by_seed(a, [runs["b", 1], runs["b", 0]]), [runs["b", 0], runs["b", 1]])
            self.assertEqual(pool.paired_by_seed(a[:1], [runs["b", 1]]), [runs["b", 1]])

    def test_invalid_dockq_score_rejected(self):
        for bad in ("nan", "NaN", "inf", "-inf", "-0.01", "1.01", "corrupt"):
            with self.subTest(dockq=bad), tempfile.TemporaryDirectory() as tmp:
                run = os.path.join(tmp, "bad-run")
                _write_run(
                    run,
                    ref_rows=[["8abc", "42", "0", "0.90"]],
                    raw_rows=[["8abc", "A", "B", "42", "0", bad]],
                )
                with self.assertRaisesRegex(ValueError, "dockq_score"):
                    pool.top(run)

    def test_blank_dockq_score_remains_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, listed = os.path.join(tmp, "blank-run"), set()
            _write_run(
                run,
                ref_rows=[["8abc", "42", "0", "0.90"], ["8xyz", "42", "0", "0.90"]],
                raw_rows=[["8abc", "A", "B", "42", "0", "   "], ["8xyz", "A", "B", "42", "0", "0.70"]],
            )
            self.assertEqual(pool.top(run, listed), {("8xyz", "A", "B"): 0.70})
            self.assertEqual(listed, {("8abc", "A", "B"), ("8xyz", "A", "B")})


class PoolRequestedTableTests(unittest.TestCase):
    def _run_pool(self, cwd, *args):
        return subprocess.run(
            [sys.executable, pool.__file__, *args],
            check=False, cwd=cwd, capture_output=True, text=True,
        )

    def _assert_rejected(self, res, *needles):
        self.assertNotEqual(res.returncode, 0, res.stdout)
        self.assertNotIn("Traceback", res.stderr)
        self.assertNotIn("pooled", res.stdout)
        self.assertNotIn("PASS", res.stdout)
        for needle in needles:
            self.assertIn(needle, res.stderr)

    def _build_fixture(self, root, *, include_ppi_csv=True, dna_mode="normal",
                       subset_targets=None, with_eval_targets=False,
                       manifest_at_grandparent=False):
        # 150-target layout mirroring DAYLIT's controls:
        # 26 PPI targets + 21 DNA targets (1 = 7uyn-assembly1, 20 other DNA) +
        # 20 Ab-Ag + 10 peptide + 15 RNA + 58 monomer/ligand targets = 150 total.
        ppi_ids = [f"ppi{i:02d}-assembly1" for i in range(26)]
        dna_ids = ["7uyn-assembly1"] + [f"dna{i:02d}-assembly1" for i in range(20)]
        abag_ids = [f"ab{i:02d}-assembly1" for i in range(20)]
        pep_ids = [f"pep{i:02d}-assembly1" for i in range(10)]
        rna_ids = [f"rna{i:02d}-assembly1" for i in range(15)]
        other_ids = [f"oth{i:02d}-assembly1" for i in range(58)]
        all_targets = ppi_ids + dna_ids + abag_ids + pep_ids + rna_ids + other_ids

        task_map = {}
        for t in ppi_ids: task_map[t] = ["interface_protein_protein"]
        for t in dna_ids: task_map[t] = ["interface_protein_dna"]
        for t in abag_ids: task_map[t] = ["interface_antibody_antigen"]
        for t in pep_ids: task_map[t] = ["interface_protein_peptide"]
        for t in rna_ids: task_map[t] = ["interface_protein_rna"]
        for t in other_ids: task_map[t] = ["monomer_protein"]

        manifest_path = os.path.join(root, "manifest.csv")
        _write_manifest(manifest_path, task_map)

        runs_parent = os.path.join(root, "reference") if manifest_at_grandparent else root
        os.makedirs(runs_parent, exist_ok=True)
        ref_rows = [[t, "44", "0", "0.90"] for t in all_targets]

        dna_rows = []
        if dna_mode == "normal":
            dna_rows = [[t, "A", "B", "44", "0", "0.75"] for t in dna_ids[1:]] + [
                ["7uyn-assembly1", "A", "C", "44", "0", ""],
                ["7uyn-assembly1", "B", "C", "44", "0", ""],
            ]
        elif dna_mode == "7uyn_blank":
            dna_rows = [
                ["7uyn-assembly1", "A", "C", "44", "0", ""],
                ["7uyn-assembly1", "B", "C", "44", "0", ""],
            ]
        elif dna_mode == "header_only":
            dna_rows = []

        raw_tables = {
            "interface_protein_protein_ost.csv": (
                [[t, "A", "B", "44", "0", "0.80"] for t in ppi_ids] if include_ppi_csv else None
            ),
            "interface_antibody_antigen_ost.csv": [[t, "A", "B", "44", "0", "0.70"] for t in abag_ids],
            "interface_protein_peptide_ost.csv": [[t, "A", "B", "44", "0", "0.85"] for t in pep_ids],
            "interface_protein_dna_dockqv2.csv": dna_rows,
            "interface_protein_rna_dockqv2.csv": [[t, "A", "B", "44", "0", "0.65"] for t in rna_ids],
        }
        eval_targets = None
        if with_eval_targets:
            eval_targets = {
                "interface_protein_protein": ppi_ids,
                "interface_antibody_antigen": abag_ids,
                "interface_protein_peptide": pep_ids,
                "interface_protein_dna": dna_ids,
                "interface_protein_rna": rna_ids,
                "monomer_protein": other_ids,
            }
        for arm in ("default", "mode"):
            _write_run(
                os.path.join(runs_parent, arm),
                ref_rows, [],
                targets=all_targets,
                raw_tables=raw_tables,
                eval_targets=eval_targets,
            )
        subset_path = None
        if subset_targets is not None:
            subset_path = os.path.join(root, "subset.txt")
            with open(subset_path, "w", encoding="utf-8") as f:
                f.write("\n".join(subset_targets) + "\n")
        return {
            "runs_parent": runs_parent,
            "manifest": manifest_path,
            "subset": subset_path,
            "ppi": ppi_ids,
            "dna": dna_ids,
            "all": all_targets,
            "no_ppi_124": dna_ids + abag_ids + pep_ids + rna_ids + other_ids,
            "only_7uyn_dna_130": ppi_ids + ["7uyn-assembly1"] + abag_ids + pep_ids + rna_ids + other_ids,
        }

    def test_daylit_control1_124_targets_without_ppi_passes_without_ppi_csv(self):
        # 124-target subset excluding all PPI targets: missing PPI CSV on both arms still works.
        for mode in ("explicit_manifest", "grandparent_manifest", "eval_targets"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                fx = self._build_fixture(
                    tmp,
                    include_ppi_csv=False,
                    with_eval_targets=(mode == "eval_targets"),
                    manifest_at_grandparent=(mode == "grandparent_manifest"),
                )
                if mode == "eval_targets":
                    os.remove(fx["manifest"])
                subset_file = os.path.join(tmp, "no_ppi_124.txt")
                with open(subset_file, "w", encoding="utf-8") as f:
                    f.write("\n".join(fx["no_ppi_124"]) + "\n")
                pair = f"{os.path.join(fx['runs_parent'], 'default')}:{os.path.join(fx['runs_parent'], 'mode')}"
                args = [pair, f"--subset={subset_file}"]
                if mode == "explicit_manifest":
                    args.append(f"--manifest={fx['manifest']}")
                res = self._run_pool(tmp, *args)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("PASS", res.stdout)

    def test_daylit_control2_full_150_missing_ppi_csv_on_both_arms_fails_before_pooling(self):
        for mode in ("explicit_manifest", "grandparent_manifest", "eval_targets"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                fx = self._build_fixture(
                    tmp,
                    include_ppi_csv=False,
                    with_eval_targets=(mode == "eval_targets"),
                    manifest_at_grandparent=(mode == "grandparent_manifest"),
                )
                if mode == "eval_targets":
                    os.remove(fx["manifest"])
                pair = f"{os.path.join(fx['runs_parent'], 'default')}:{os.path.join(fx['runs_parent'], 'mode')}"
                args = [pair]
                if mode == "explicit_manifest":
                    args.append(f"--manifest={fx['manifest']}")
                res = self._run_pool(tmp, *args)
                self._assert_rejected(res, "interface_protein_protein_ost.csv", "missing requested task table")

    def test_daylit_control3_dna_selection_with_only_7uyn_passes_with_zero_scorable_rows(self):
        for dna_mode in ("header_only", "7uyn_blank"):
            with self.subTest(dna_mode=dna_mode), tempfile.TemporaryDirectory() as tmp:
                fx = self._build_fixture(tmp, include_ppi_csv=True, dna_mode=dna_mode)
                subset_file = os.path.join(tmp, "only_7uyn.txt")
                with open(subset_file, "w", encoding="utf-8") as f:
                    f.write("\n".join(fx["only_7uyn_dna_130"]) + "\n")
                pair = f"{os.path.join(fx['runs_parent'], 'default')}:{os.path.join(fx['runs_parent'], 'mode')}"
                res = self._run_pool(tmp, pair, f"--subset={subset_file}", f"--manifest={fx['manifest']}")
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("PASS", res.stdout)

    def test_missing_or_bad_header_in_single_seed_directory_rejected_before_pooling(self):
        for kind in ("missing", "empty_file", "wrong_header", "duplicate_col"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                targets = ["t_ppi", "t_rna"]
                manifest = os.path.join(tmp, "manifest.csv")
                _write_manifest(manifest, {
                    "t_ppi": ["interface_protein_protein"],
                    "t_rna": ["interface_protein_rna"],
                })
                for arm in ("a", "b"):
                    for seed in ("44", "45"):
                        tables = {
                            "interface_protein_protein_ost.csv": [["t_ppi", "A", "B", seed, "0", "0.80"]],
                            "interface_protein_rna_dockqv2.csv": [["t_rna", "A", "B", seed, "0", "0.70"]],
                        }
                        if arm == "b" and seed == "45":
                            if kind == "missing":
                                tables["interface_protein_rna_dockqv2.csv"] = None
                            elif kind == "empty_file":
                                tables["interface_protein_rna_dockqv2.csv"] = ""
                            elif kind == "wrong_header":
                                tables["interface_protein_rna_dockqv2.csv"] = "pdb_id,rmsd,lddt-pli\nt_rna,1.0,0.9\n"
                            elif kind == "duplicate_col":
                                tables["interface_protein_rna_dockqv2.csv"] = (
                                    "pdb_id,pdb_id,interface_chain_id_1,interface_chain_id_2,seed,sample,dockq_score\n"
                                )
                        _write_run(
                            os.path.join(tmp, f"{arm}{seed}"),
                            [[t, seed, "0", "0.90"] for t in targets],
                            [],
                            targets=targets,
                            raw_tables=tables,
                        )
                res = self._run_pool(tmp, "a44,a45:b44,b45", f"--manifest={manifest}")
                expected = "missing requested task table" if kind == "missing" else "invalid header"
                self._assert_rejected(res, "b45", "interface_protein_rna_dockqv2.csv", expected)

    def test_arguments_keeps_two_tuple_and_manifest_flag_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(pool.arguments(["a:b"]), (["a:b"], None))
            manifest = os.path.join(tmp, "manifest.csv")
            _write_manifest(manifest, {"other": ["interface_protein_protein"]})
            for arm in ("default", "mode"):
                _write_run(
                    os.path.join(tmp, arm),
                    [["8abc", "42", "0", "0.90"]],
                    [["8abc", "A", "B", "42", "0", "0.80"]],
                    targets=["8abc"],
                )
            res = self._run_pool(tmp, "default:mode", f"--manifest={manifest}")
            self._assert_rejected(res, "absent from manifest")
            res_empty = self._run_pool(tmp, "default:mode", "--manifest=")
            self._assert_rejected(res_empty, "--manifest needs a file")
            res_dup = self._run_pool(tmp, "default:mode", f"--manifest={manifest}", f"--manifest={manifest}")
            self._assert_rejected(res_dup, "--manifest may be given only once")

    def test_empty_stale_or_mismatched_eval_targets_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = self._build_fixture(tmp, include_ppi_csv=False, with_eval_targets=True)
            os.remove(fx["manifest"])
            # Delete PPI target file on both arms -> selected PPI targets are now uncovered in eval/targets.
            for arm in ("default", "mode"):
                os.remove(os.path.join(fx["runs_parent"], arm, "eval/targets/interface_protein_protein.csv"))
            pair = f"{os.path.join(fx['runs_parent'], 'default')}:{os.path.join(fx['runs_parent'], 'mode')}"
            res = self._run_pool(tmp, pair)
            self._assert_rejected(res, "absent from eval/targets")

        # Arm A and arm B disagreeing on eval/targets tasks for the same target -> rejected.
        with tempfile.TemporaryDirectory() as tmp:
            targets = ["t01"]
            _write_run(
                os.path.join(tmp, "default"),
                [["t01", "44", "0", "0.90"]], [],
                targets=targets,
                raw_tables={"interface_protein_protein_ost.csv": [["t01", "A", "B", "44", "0", "0.80"]]},
                eval_targets={"interface_protein_protein": ["t01"]},
            )
            _write_run(
                os.path.join(tmp, "mode"),
                [["t01", "44", "0", "0.90"]], [],
                targets=targets,
                raw_tables={"interface_protein_protein_ost.csv": [["t01", "A", "B", "44", "0", "0.80"]]},
                eval_targets={"monomer_protein": ["t01"]},
            )
            res = self._run_pool(tmp, "default:mode")
            self._assert_rejected(res, "task mismatch")

    def test_readme_data_manifest_layout_and_malformed_manifests_handled(self):
        # README layout: <fb>/runs/{default,mode} with <fb>/data/manifest.csv
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = os.path.join(tmp, "runs")
            data_dir = os.path.join(tmp, "data")
            os.makedirs(runs_dir)
            os.makedirs(data_dir)
            _write_manifest(os.path.join(data_dir, "manifest.csv"), {
                "t_ppi": ["interface_protein_protein"],
                "t_rna": ["interface_protein_rna"],
            })
            for arm in ("default", "mode"):
                _write_run(
                    os.path.join(runs_dir, arm),
                    [["t_ppi", "44", "0", "0.90"], ["t_rna", "44", "0", "0.90"]],
                    [],
                    targets=["t_ppi", "t_rna"],
                    raw_tables={"interface_protein_rna_dockqv2.csv": [["t_rna", "A", "B", "44", "0", "0.70"]]},
                )
            res = self._run_pool(tmp, "runs/default:runs/mode")
            self._assert_rejected(res, "interface_protein_protein_ost.csv", "missing requested task table")

            # Also verify pool.checked_pairs() enforces the check directly (protecting compare.py).
            with self.assertRaisesRegex(SystemExit, "interface_protein_protein_ost.csv"):
                pool.checked_pairs([f"{os.path.join(runs_dir, 'default')}:{os.path.join(runs_dir, 'mode')}"])

        # Malformed manifests must fail closed instead of silently dropping tasks.
        bad_manifests = (
            "pdb_id,tasks,tasks\nt1,interface_protein_protein,interface_protein_rna\n",
            "pdb_id,tasks\nt1\n",
            "pdb_id,tasks\nt1,\n",
            "pdb_id,tasks\nt1,interface_protein_protein,extra\n",
            "pdb_id,tasks\nt1,interface_protein_protein\nt1,monomer_protein\n",
        )
        for idx, text in enumerate(bad_manifests):
            with self.subTest(bad=idx), tempfile.TemporaryDirectory() as tmp:
                mpath = os.path.join(tmp, "manifest.csv")
                with open(mpath, "w", encoding="utf-8") as f:
                    f.write(text)
                with self.assertRaises(ValueError):
                    pool.load_manifest_tasks(mpath)

        # Partial overlapping auto-discovered manifest must fail closed instead of falling through.
        with tempfile.TemporaryDirectory() as tmp:
            _write_manifest(os.path.join(tmp, "manifest.csv"), {"t_rna": ["interface_protein_rna"]})
            for arm in ("default", "mode"):
                _write_run(
                    os.path.join(tmp, arm),
                    [["t_ppi", "44", "0", "0.90"], ["t_rna", "44", "0", "0.90"]],
                    [],
                    targets=["t_ppi", "t_rna"],
                    raw_tables={"interface_protein_rna_dockqv2.csv": [["t_rna", "A", "B", "44", "0", "0.70"]]},
                )
            res = self._run_pool(tmp, "default:mode")
            self._assert_rejected(res, "absent from manifest")

    def test_stale_manifest_vs_eval_targets_disagreement_refused_in_both_orders(self):
        # PLUMB scenario: data/manifest.csv says A=PPI, B=monomer-only, while both runs'
        # eval/targets also request RNA for B and both RNA CSVs are missing.
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = os.path.join(tmp, "runs")
            data_dir = os.path.join(tmp, "data")
            os.makedirs(runs_dir)
            os.makedirs(data_dir)
            manifest = os.path.join(data_dir, "manifest.csv")
            _write_manifest(manifest, {
                "A": ["interface_protein_protein"],
                "B": ["monomer_protein"],
            })
            eval_targets = {
                "interface_protein_protein": ["A"],
                "monomer_protein": ["B"],
                "interface_protein_rna": ["B"],
            }
            for arm in ("default", "mode"):
                _write_run(
                    os.path.join(runs_dir, arm),
                    [["A", "44", "0", "0.90"], ["B", "44", "0", "0.90"]],
                    [],
                    targets=["A", "B"],
                    raw_tables={"interface_protein_protein_ost.csv": [["A", "A", "B", "44", "0", "0.80"]]},
                    eval_targets=eval_targets,
                )
            for pair in ("runs/default:runs/mode", "runs/mode:runs/default"):
                with self.subTest(pair=pair):
                    res = self._run_pool(tmp, pair)
                    self._assert_rejected(res, "requested task mismatch", manifest, "eval/targets")

            # Also refused if the stale manifest is passed explicitly via --manifest.
            res_explicit = self._run_pool(tmp, "runs/default:runs/mode", f"--manifest={manifest}")
            self._assert_rejected(res_explicit, "requested task mismatch", manifest, "eval/targets")

            # Once the manifest agrees with eval/targets, missing RNA CSV is caught, and a valid
            # header-only RNA CSV passes.
            _write_manifest(manifest, {
                "A": ["interface_protein_protein"],
                "B": ["monomer_protein", "interface_protein_rna"],
            })
            res_missing = self._run_pool(tmp, "runs/default:runs/mode")
            self._assert_rejected(res_missing, "interface_protein_rna_dockqv2.csv", "missing requested task table")
            for arm in ("default", "mode"):
                with open(os.path.join(runs_dir, arm, "eval/run/raw/interface_protein_rna_dockqv2.csv"), "w", newline="") as f:
                    csv.writer(f).writerow(list(pool.RAW_HEADER))
            res_ok = self._run_pool(tmp, "runs/default:runs/mode")
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            self.assertIn("PASS", res_ok.stdout)

    def test_separate_parent_manifests_reversed_order_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm_a_runs = os.path.join(tmp, "arm_a", "runs")
            arm_a_data = os.path.join(tmp, "arm_a", "data")
            arm_b_runs = os.path.join(tmp, "arm_b", "runs")
            arm_b_data = os.path.join(tmp, "arm_b", "data")
            for d in (arm_a_runs, arm_a_data, arm_b_runs, arm_b_data):
                os.makedirs(d)
            manifest_a = os.path.join(arm_a_data, "manifest.csv")
            manifest_b = os.path.join(arm_b_data, "manifest.csv")
            _write_manifest(manifest_a, {
                "A": ["interface_protein_protein"],
                "B": ["monomer_protein"],
            })
            _write_manifest(manifest_b, {
                "A": ["interface_protein_protein"],
                "B": ["monomer_protein", "interface_protein_rna"],
            })
            run_a = os.path.join(arm_a_runs, "default")
            run_b = os.path.join(arm_b_runs, "mode")
            for run in (run_a, run_b):
                _write_run(
                    run,
                    [["A", "44", "0", "0.90"], ["B", "44", "0", "0.90"]],
                    [],
                    targets=["A", "B"],
                    raw_tables={"interface_protein_protein_ost.csv": [["A", "A", "B", "44", "0", "0.80"]]},
                )
            for pair in (f"{run_a}:{run_b}", f"{run_b}:{run_a}"):
                with self.subTest(disagree_pair=pair):
                    res = self._run_pool(tmp, pair)
                    self._assert_rejected(res, "requested task mismatch", manifest_a, manifest_b)

            # When both separate parent manifests agree, both arm orders pass.
            _write_manifest(manifest_b, {
                "A": ["interface_protein_protein"],
                "B": ["monomer_protein"],
            })
            for pair in (f"{run_a}:{run_b}", f"{run_b}:{run_a}"):
                with self.subTest(agree_pair=pair):
                    res = self._run_pool(tmp, pair)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertIn("PASS", res.stdout)

    def test_unknown_task_spellings_rejected_and_legacy_raw_only_preserved(self):
        # Typo like interface_protein_rnaa in a selected manifest row must fail closed.
        for tasks_b in (["interface_protein_rnaa"], ["monomer_protein", "interface_protein_rnaa"]):
            for use_flag in (False, True):
                with self.subTest(tasks_b=tasks_b, use_flag=use_flag), tempfile.TemporaryDirectory() as tmp:
                    manifest = os.path.join(tmp, "manifest.csv")
                    _write_manifest(manifest, {
                        "A": ["interface_protein_protein"],
                        "B": tasks_b,
                    })
                    for arm in ("default", "mode"):
                        _write_run(
                            os.path.join(tmp, arm),
                            [["A", "44", "0", "0.90"], ["B", "44", "0", "0.90"]],
                            [],
                            targets=["A", "B"],
                            raw_tables={"interface_protein_protein_ost.csv": [["A", "A", "B", "44", "0", "0.80"]]},
                        )
                    args = ["default:mode"] + ([f"--manifest={manifest}"] if use_flag else [])
                    res = self._run_pool(tmp, *args)
                    self._assert_rejected(res, manifest, "unknown task", "interface_protein_rnaa", "'B'")

        # Unknown task on an unselected row does not reject a --subset excluding that row.
        with tempfile.TemporaryDirectory() as tmp:
            manifest = os.path.join(tmp, "manifest.csv")
            _write_manifest(manifest, {
                "A": ["interface_protein_protein"],
                "B": ["interface_protein_rnaa"],
            })
            subset_file = os.path.join(tmp, "only_a.txt")
            with open(subset_file, "w", encoding="utf-8") as f:
                f.write("A\n")
            for arm in ("default", "mode"):
                _write_run(
                    os.path.join(tmp, arm),
                    [["A", "44", "0", "0.90"], ["B", "44", "0", "0.90"]],
                    [],
                    targets=["A", "B"],
                    raw_tables={"interface_protein_protein_ost.csv": [["A", "A", "B", "44", "0", "0.80"]]},
                )
            res = self._run_pool(tmp, "default:mode", f"--subset={subset_file}")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("PASS", res.stdout)

        # Unknown task CSV inside eval/targets/ is also rejected.
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("default", "mode"):
                _write_run(
                    os.path.join(tmp, arm),
                    [["A", "44", "0", "0.90"]],
                    [],
                    targets=["A"],
                    raw_tables={"interface_protein_protein_ost.csv": [["A", "A", "B", "44", "0", "0.80"]]},
                    eval_targets={"interface_protein_protein": ["A"], "interface_protein_rnaa": ["A"]},
                )
            res = self._run_pool(tmp, "default:mode")
            self._assert_rejected(res, "unknown task table", "interface_protein_rnaa")

        # Legacy raw-only fallback (no manifest, no eval/targets): matching raw CSVs pass,
        # and a table present on one arm but missing on the other is still caught.
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("default", "mode"):
                _write_run(
                    os.path.join(tmp, arm),
                    [["A", "44", "0", "0.90"]],
                    [],
                    targets=["A"],
                    raw_tables={"interface_protein_protein_ost.csv": [["A", "A", "B", "44", "0", "0.80"]]},
                )
            res_ok = self._run_pool(tmp, "default:mode")
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            self.assertIn("PASS", res_ok.stdout)

            with open(os.path.join(tmp, "default/eval/run/raw/interface_protein_rna_dockqv2.csv"), "w", newline="") as f:
                csv.writer(f).writerow(list(pool.RAW_HEADER))
            res_miss = self._run_pool(tmp, "default:mode")
            self._assert_rejected(res_miss, "mode", "interface_protein_rna_dockqv2.csv", "missing requested task table")


if __name__ == "__main__":
    unittest.main()
