"""CPU-only tests of the A/B runner using a subprocess fixture."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from dev.tools.af3 import sparse_ab


CASE = ("grid80", 601, 9, "ranked")
RESULT = {
    "schema": 1, **dict(zip(sparse_ab.CASE_FIELDS, CASE)), "device": "a" * 32,
    "cc": 86, "driver": 13000, "runtime": 13000, "selection": "b" * 16, "output": "c" * 16,
    "max_abs": 0.0001, "rel_rms": 0.001, "ms": [3.0, 2.0, 100.0],
}


class PairedRunnerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.log = self.directory / "calls"

    def binary(self, label, responses, cases=(CASE, CASE)):
        path = self.directory / label
        requests = [list(map(str, (*case, 3))) for case in cases]
        path.write_text(
            "#!/usr/bin/env python3\n"
            "from pathlib import Path\n"
            "import sys\n"
            f"log = Path({str(self.log)!r})\n"
            "previous = log.read_text() if log.exists() else ''\n"
            f"label = {label!r}\n"
            "index = previous.splitlines().count(label)\n"
            f"assert sys.argv[1:] == {requests!r}[index]\n"
            "log.write_text(previous + label + '\\n')\n"
            f"responses = {responses!r}\n"
            "print(responses[index])\n"
        )
        path.chmod(0o755)
        return path

    def compare(self, changes=None, second=None, exact_output=False):
        baseline = self.binary("A", [json.dumps(RESULT)] * 2)
        candidate_result = {**RESULT, "ms": [1., 2., 1.], **(changes or {})}
        candidate = self.binary("B", [json.dumps(candidate_result),
                                      json.dumps({**candidate_result, **(second or {})})])
        return sparse_ab.compare_case(baseline, candidate, CASE, 2, 3, 5, exact_output)

    def test_process_order_pair_medians_and_raw_samples(self):
        summary = self.compare({"output": "d" * 16}, {"ms": [4., 4., 8.]})
        self.assertEqual(self.log.read_text(), "A\nB\nB\nA\n")
        self.assertEqual(summary["median_speedup"], 1.875)
        self.assertEqual(summary["first_baseline_median_speedup"], 3.)
        self.assertEqual(summary["first_candidate_median_speedup"], 0.75)
        self.assertEqual(summary["pairs"][1]["candidate"]["ms"], [4., 4., 8.])
        self.assertFalse(summary["cross_build_bitwise_output"])

    def test_refuses_different_device(self):
        with self.assertRaisesRegex(ValueError, "GPU or CUDA version changed"):
            self.compare({"device": "0" * 32})

    def test_refuses_changed_selection(self):
        with self.assertRaisesRegex(ValueError, "selected keys or masks changed"):
            self.compare({"selection": "9" * 16})

    def test_refuses_nondeterministic_candidate(self):
        with self.assertRaisesRegex(ValueError, "candidate output changed"):
            self.compare(second={"output": "0" * 16})

    def test_optional_cross_build_exactness(self):
        with self.assertRaisesRegex(ValueError, "differs bitwise"):
            self.compare({"output": "0" * 16}, exact_output=True)

    def test_reports_failed_kernel_process(self):
        failure = self.directory / "failure"
        failure.write_text("#!/bin/sh\necho 'workspace guard overwritten' >&2\nexit 1\n")
        failure.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "workspace guard overwritten"):
            sparse_ab.execute(failure, CASE, 3, 5)

    def test_times_out_fixture_process(self):
        hanging = self.directory / "hanging"
        hanging.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(10)\n")
        hanging.chmod(0o755)
        with self.assertRaises(subprocess.TimeoutExpired):
            sparse_ab.execute(hanging, CASE, 3, 0.1)

    def run_cli(self, second_device=RESULT["device"]):
        second_case = ("other-fixture", 602, 11, "shifted")
        second_result = {**RESULT, **dict(zip(sparse_ab.CASE_FIELDS, second_case)), "device": second_device}
        responses = [json.dumps(RESULT)] * 2 + [json.dumps(second_result)] * 2
        cases = (CASE, CASE, second_case, second_case)
        baseline = self.binary("A", responses, cases)
        candidate = self.binary("B", responses, cases)
        return self.invoke_cli(baseline, candidate, CASE, second_case), baseline

    def invoke_cli(self, baseline, candidate, *cases):
        command = [sys.executable, sparse_ab.__file__, "--baseline", str(baseline), "--candidate", str(candidate),
                   "--pairs", "2", "--reps", "3", "--exact-output"]
        for case in cases:
            command.extend(("--case", ",".join(map(str, case))))
        return subprocess.run(command, capture_output=True, text=True, timeout=20)

    def test_cli_multiple_cases_and_binary_digest(self):
        completed, baseline = self.run_cli()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertTrue(report["exact_output"])
        self.assertEqual(report["baseline"]["sha256"], hashlib.sha256(baseline.read_bytes()).hexdigest())
        self.assertEqual(self.log.read_text(), "A\nB\nB\nA\n" * 2)
        self.assertEqual([case["case"]["n"] for case in report["cases"]], [601, 602])

    def test_cli_refuses_device_change_between_cases(self):
        completed, _ = self.run_cli(second_device="1" * 32)
        self.assertEqual(completed.returncode, 1)
        self.assertEqual(completed.stdout, "")
        self.assertIn("GPU or CUDA version changed across cases", completed.stderr)

    def test_cli_refuses_atomic_executable_rebuild_between_pairs(self):
        baseline = self.binary("A", [json.dumps(RESULT)] * 2)
        alternate = self.binary("next-build", [json.dumps({**RESULT, "ms": [9., 9., 9.]})])
        candidate = self.binary("B", [json.dumps(RESULT)] * 2)
        with candidate.open("a") as source:
            source.write(f"next_build = Path({str(alternate)!r})\n"
                         f"if next_build.exists(): next_build.replace({str(baseline)!r})\n")
        completed = self.invoke_cli(baseline, candidate, CASE)
        self.assertEqual(completed.returncode, 1)
        self.assertEqual(completed.stdout, "")
        self.assertIn("benchmark executable changed during comparison", completed.stderr)
        self.assertEqual(self.log.read_text(), "A\nB\nB\n")

    def run_repeated_case(self, changes, separate=False):
        cases = [CASE]
        results = [RESULT]
        if separate:
            cases.append(("grid80", 602, 9, "ranked"))
            results.append({**RESULT, "n": 602})
        cases.append(CASE)
        results.append({**RESULT, "ms": [5., 6., 7.], **changes})
        responses = [json.dumps(result) for result in results for _ in range(2)]
        arguments = [case for case in cases for _ in range(2)]
        baseline = self.binary("A", responses, arguments)
        candidate = self.binary("B", responses, arguments)
        return self.invoke_cli(baseline, candidate, *cases)

    def test_cli_keeps_new_timings_for_a_repeated_case(self):
        completed = self.run_repeated_case({})
        self.assertEqual(completed.returncode, 0, completed.stderr)
        first, second = json.loads(completed.stdout)["cases"]
        self.assertEqual(first["case"], second["case"])
        self.assertEqual(second["pairs"][0]["baseline"]["ms"], [5., 6., 7.])

    def test_cli_refuses_output_drift_between_repeated_cases(self):
        completed = self.run_repeated_case({"output": "d" * 16})
        self.assertEqual(completed.returncode, 1)
        self.assertEqual(completed.stdout, "")
        self.assertIn("fingerprints changed across repeated cases", completed.stderr)

    def test_cli_refuses_selection_drift_between_nonadjacent_repeats(self):
        completed = self.run_repeated_case({"selection": "d" * 16}, separate=True)
        self.assertEqual(completed.returncode, 1)
        self.assertEqual(completed.stdout, "")
        self.assertIn("fingerprints changed across repeated cases", completed.stderr)


class ResultValidationTest(unittest.TestCase):
    def test_rejects_wrong_case_and_sample_count(self):
        for changes, message in [
            ({"n": 600}, "wrong case"), ({"n": 601.}, "wrong case"), ({"ms": [1.]}, "sample count"),
            ({"device": 10 ** 31}, "device fingerprint"),
            ({"rel_rms": True}, "invalid rel_rms"), ({"max_abs": -0.1}, "invalid max_abs"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                sparse_ab.parse_result(json.dumps({**RESULT, **changes}), CASE, 3)

    def test_rejects_nonfinite_and_boolean_samples(self):
        for bad in (float("nan"), float("inf"), 0., -1., True, 10 ** 309):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "sample count or value"):
                sparse_ab.parse_result(json.dumps({**RESULT, "ms": [1., bad, 2.]}), CASE, 3)
