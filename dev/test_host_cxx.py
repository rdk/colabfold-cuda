"""Regression tests for the host probes' macOS compiler flags."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .probes import host_cxx
else:
    from probes import host_cxx


class CompilerFlagsTests(unittest.TestCase):
    @patch.object(host_cxx.sys, "platform", "darwin")
    def test_sdk_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            sdk = str(Path(directory) / "Selected SDK")
            headers = Path(sdk) / "usr/include/c++/v1"
            headers.mkdir(parents=True)
            (headers / "array").touch()
            cases = [
                (["-isysroot", sdk], []),
                (["-isysroot" + sdk], []),
                (["--sysroot=" + sdk], ["-isysroot", sdk]),
                (["--sysroot", sdk], ["-isysroot", sdk]),
                (["-isysroot", sdk, "--sysroot=/linker-root"], []),
            ]
            for compiler in ("clang++", "g++"):
                includes = ["-isystem", str(headers)] if compiler == "clang++" else []
                for options, extra in cases:
                    command = [compiler, *options]
                    with self.subTest(command=command), patch.object(
                        host_cxx.subprocess, "check_output", return_value=compiler
                    ) as output:
                        self.assertEqual(host_cxx.compiler_flags(command), extra + includes)
                        output.assert_called_once_with([*command, "--version"], text=True)

    @patch.object(host_cxx.sys, "platform", "linux")
    def test_other_platforms_keep_compiler_command(self):
        with patch.object(host_cxx.subprocess, "check_output") as output:
            self.assertEqual(host_cxx.compiler_flags(["c++", "--sysroot=/sdk"]), [])
            output.assert_not_called()


if __name__ == "__main__":
    unittest.main()
