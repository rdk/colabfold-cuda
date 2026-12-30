"""Pure-CPU unit tests for dev/fastcc/nvcc cache soundness and pass-through guards.

Run from the repository root: python3 -m unittest dev/fastcc/test_nvcc.py
"""
import contextlib
import io
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
NVCC_WRAPPER = REPO / "dev" / "fastcc" / "nvcc"


class _PassThrough(BaseException):
    def __init__(self, path, argv):
        self.path = path
        self.argv = argv


class FastccNvccTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.tree = self.tmp / "repo"
        self.cache = self.tmp / "cache"
        (self.tree / "af3" / "src").mkdir(parents=True)
        (self.tree / "build.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        self.src = self.tree / "af3" / "src" / "unit.cu"
        self.src.write_text("#ifdef LF_USED\nint x = LF_USED;\n#endif\n", encoding="utf-8")
        self.real_nvcc = "/fake/cuda/bin/nvcc"

    def _run_wrapper(self, argv, extra_env=None, fake_compile=None, cwd=None, realpath_side_effect=None):
        """Execute dev/fastcc/nvcc in-process with fake nvcc/g++ and captured execv/exit."""
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                (
                    "FASTCC_",
                    "NVCC_",
                    "CPATH",
                    "CPLUS_INCLUDE_PATH",
                    "C_INCLUDE_PATH",
                    "INCLUDES",
                    "SYSTEM_INCLUDES",
                    "CUDAFE_FLAGS",
                    "PTXAS_FLAGS",
                    "NVVM_FLAGS",
                    "OCG_FLAGS",
                    "NV_NVVM_VERSION",
                    "DEPENDENCIES_OUTPUT",
                    "SUNPRO_DEPENDENCIES",
                    "COMPILER_PATH",
                    "GCC_EXEC_PREFIX",
                )
            )
        }
        env["FASTCC_REAL"] = self.real_nvcc
        env["FASTCC_DIR"] = str(self.cache)
        if extra_env:
            env.update(extra_env)

        calls = []

        def fake_execv(path, exec_argv):
            raise _PassThrough(path, exec_argv)

        def fake_subproc_run(cmd, *args, **kwargs):
            if cmd == [self.real_nvcc, "--version"]:
                return subprocess.CompletedProcess(cmd, 0, b"Cuda compilation tools, release 12.8\n", b"")
            if cmd == ["g++", "--version"]:
                return subprocess.CompletedProcess(cmd, 0, b"g++ (Ubuntu 13.3.0) 13.3.0\n", b"")
            calls.append(list(cmd))
            if fake_compile is not None:
                return fake_compile(cmd)
            out_idx = cmd.index("-o")
            Path(cmd[out_idx + 1]).write_text("OBJ:" + "|".join(cmd[1:]), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        out_buf = io.StringIO()
        patches = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(sys, "argv", [str(NVCC_WRAPPER), *argv]),
            mock.patch.object(os, "execv", side_effect=fake_execv),
            mock.patch.object(subprocess, "run", side_effect=fake_subproc_run),
        ]
        if realpath_side_effect is not None:
            patches.append(mock.patch.object(os.path, "realpath", side_effect=realpath_side_effect))

        old_cwd = os.getcwd()
        os.chdir(cwd or self.tree)
        try:
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                with contextlib.redirect_stdout(out_buf):
                    try:
                        runpy.run_path(str(NVCC_WRAPPER), run_name="__main__")
                        return ("exit", 0, out_buf.getvalue(), calls)
                    except SystemExit as exc:
                        return ("exit", exc.code, out_buf.getvalue(), calls)
                    except _PassThrough as pt:
                        return ("passthrough", pt.argv, out_buf.getvalue(), calls)
        finally:
            os.chdir(old_cwd)

    def test_normal_build_caches_and_elides_unused_lf_defines(self):
        out1 = self.tmp / "u1.o"
        out2 = self.tmp / "u2.o"
        out3 = self.tmp / "u3.o"
        base_args = [
            "-O1",
            "-std=c++17",
            "-arch=sm_89",
            "--default-stream",
            "per-thread",
            "-Xptxas",
            "--split-compile=0",
            "-c",
            str(self.src),
        ]
        kind1, code1, log1, calls1 = self._run_wrapper([*base_args, "-DLF_UNUSED=1", "-DLF_USED=1", "-o", str(out1)])
        self.assertEqual((kind1, code1), ("exit", 0))
        self.assertEqual(len(calls1), 1)
        self.assertIn("fastcc compiled", log1)

        # Changing an unused -DLF_* switch must still hit the cache.
        kind2, code2, log2, calls2 = self._run_wrapper([*base_args, "-DLF_UNUSED=2", "-DLF_USED=1", "-o", str(out2)])
        self.assertEqual((kind2, code2), ("exit", 0))
        self.assertEqual(calls2, [])
        self.assertIn("fastcc reused", log2)
        self.assertEqual(out2.read_bytes(), out1.read_bytes())

        # Changing a used -DLF_* switch must miss and recompile.
        kind3, code3, log3, calls3 = self._run_wrapper([*base_args, "-DLF_UNUSED=2", "-DLF_USED=2", "-o", str(out3)])
        self.assertEqual((kind3, code3), ("exit", 0))
        self.assertEqual(len(calls3), 1)
        self.assertIn("fastcc compiled", log3)

    def test_unused_first_define_does_not_hide_the_rest_of_a_list(self):
        args = ["-c", str(self.src), "-o", str(self.tmp / "unit.o")]
        for value, expected in [(7, 1), (9, 1), (9, 0), (None, 1)]:
            flags = [] if value is None else [f"-DLF_UNUSED=1,LF_USED={value}"]
            kind, code, _, calls = self._run_wrapper([*flags, *args])
            self.assertEqual((kind, code, len(calls)), ("exit", 0, expected), flags)

    def test_incremental_dependency_flags_pass_through(self):
        # build.sh --incremental passes -MD -MT qb-unit -MF <dep> alongside -c ... -o ...;
        # a cache hit would exit 0 without creating <dep>.
        out1 = self.tmp / "inc.o"
        dep1 = self.tmp / "inc.d"
        argv = ["-O1", "-MD", "-MT", "qb-unit", "-MF", str(dep1), "-c", str(self.src), "-o", str(out1)]
        kind, payload, stdout, calls = self._run_wrapper(argv)
        self.assertEqual(kind, "passthrough")
        self.assertEqual(payload, [self.real_nvcc, *argv])
        self.assertEqual(stdout, "")
        self.assertEqual(calls, [])

    def test_dryrun_and_keep_pass_through(self):
        # dev/check_param_layout.sh invokes nvcc --dryrun --keep --keep-dir D -c ... -o D/o.o.
        out = self.tmp / "dry.o"
        argv = [
            "--dryrun",
            "--keep",
            "--keep-dir",
            str(self.tmp),
            "-c",
            "-std=c++17",
            "-Xcompiler",
            "-Wabi=16",
            str(self.src),
            "-o",
            str(out),
        ]
        kind, payload, stdout, _ = self._run_wrapper(argv)
        self.assertEqual(kind, "passthrough")
        self.assertEqual(payload, [self.real_nvcc, *argv])
        self.assertEqual(stdout, "")

    def test_untracked_flags_and_trailing_dash_o_pass_through(self):
        out = self.tmp / "o.o"
        cases = [
            ["-c", str(self.src), "-o"],  # trailing -o must not raise IndexError
            ["-I=inc", "-c", str(self.src), "-o", str(out)],
            ["-Ifirst,second", "-c", str(self.src), "-o", str(out)],
            ["-I=first,second", "-c", str(self.src), "-o", str(out)],
            ["--include-path=" + str(self.tmp), "-c", str(self.src), "-o", str(out)],
            ["--include-path", str(self.tmp), "-c", str(self.src), "-o", str(out)],
            ["--pre-include=" + str(self.src), "-c", str(self.src), "-o", str(out)],
            ["-iquote", str(self.tmp), "-c", str(self.src), "-o", str(out)],
            ["-idirafter", str(self.tmp), "-c", str(self.src), "-o", str(out)],
            ["-ccbin", "g++-13", "-c", str(self.src), "-o", str(out)],
            ["--compiler-bindir=/usr/bin/g++-13", "-c", str(self.src), "-o", str(out)],
            ["-Xcompiler", "-I" + str(self.tmp), "-c", str(self.src), "-o", str(out)],
            ["-Xpreprocessor", "-DFOO=1", "-c", str(self.src), "-o", str(out)],
            ["@" + str(self.tmp / "rsp.txt"), "-c", str(self.src), "-o", str(out)],
            ["-arch=native", "-c", str(self.src), "-o", str(out)],
            ["-arch", "native", "-c", str(self.src), "-o", str(out)],
            ["--gpu-architecture=native", "-c", str(self.src), "-o", str(out)],
            ["--gpu-architecture", "native", "-c", str(self.src), "-o", str(out)],
            ["-E", "-c", str(self.src), "-o", str(out)],
            ["--ptx", "-c", str(self.src), "-o", str(out)],
            ["--save-temps", "-c", str(self.src), "-o", str(out)],
            ["-Xptxas=-optf=opts", "-c", str(self.src), "-o", str(out)],
            ["--ptxas-options=--options-file=opts", "-c", str(self.src), "-o", str(out)],
            ["-Xptxas", "-O2,-optf=opts", "-c", str(self.src), "-o", str(out)],
            ["-Xptxas=-v", "-c", str(self.src), "-o", str(out)],
            ["--ptxas-options=--verbose", "-c", str(self.src), "-o", str(out)],
            ["-Xptxas", "-O2,-v", "-c", str(self.src), "-o", str(out)],
            ["-Xptxas=--verbose2", "-c", str(self.src), "-o", str(out)],
            ["-Xptxas", "-O2 -optf=opts", "-c", str(self.src), "-o", str(out)],
            ["-Xptxas=-optf opts", "-c", str(self.src), "-o", str(out)],
            ["--ptxas-options", "-O2\t-v", "-c", str(self.src), "-o", str(out)],
            ['-Xptxas=-O2,"-v"', "-c", str(self.src), "-o", str(out)],
            [r"-Xptxas=\-v", "-c", str(self.src), "-o", str(out)],
            ["-time", "timing.csv", "-c", str(self.src), "-o", str(out)],
            ["--time=-", "-c", str(self.src), "-o", str(out)],
            ["-fdevice-time-trace=trace", "-c", str(self.src), "-o", str(out)],
            ["--fdevice-time-trace", "-", "-c", str(self.src), "-o", str(out)],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                kind, payload, _, _ = self._run_wrapper(argv)
                self.assertEqual(kind, "passthrough")
                self.assertEqual(payload, [self.real_nvcc, *argv])

    def test_nvcc_prepend_and_env_overrides_cannot_cause_stale_hit(self):
        # Regression: NVCC_PREPEND_FLAGS="-DFOO=LF_BAR" made fastcc elide -DLF_BAR=1 vs -DLF_BAR=2
        # when LF_BAR did not appear in the source text, returning the wrong cached object.
        src = self.tree / "af3" / "src" / "env_macro.cu"
        src.write_text("int f() { return FOO; }\n", encoding="utf-8")
        out1 = self.tmp / "e1.o"
        out2 = self.tmp / "e2.o"
        env = {"NVCC_PREPEND_FLAGS": "-DFOO=LF_BAR"}
        k1, _, _, _ = self._run_wrapper(["-c", str(src), "-DLF_BAR=1", "-o", str(out1)], extra_env=env)
        k2, _, _, _ = self._run_wrapper(["-c", str(src), "-DLF_BAR=2", "-o", str(out2)], extra_env=env)
        self.assertEqual(k1, "passthrough")
        self.assertEqual(k2, "passthrough")

        for var in (
            "NVCC_APPEND_FLAGS",
            "NVCC_CCBIN",
            "INCLUDES",
            "SYSTEM_INCLUDES",
            "CUDAFE_FLAGS",
            "PTXAS_FLAGS",
            "NVVM_FLAGS",
            "OCG_FLAGS",
            "NV_NVVM_VERSION",
            "DEPENDENCIES_OUTPUT",
            "SUNPRO_DEPENDENCIES",
            "COMPILER_PATH",
            "GCC_EXEC_PREFIX",
        ):
            with self.subTest(var=var):
                k, _, _, _ = self._run_wrapper(["-c", str(self.src), "-o", str(out1)], extra_env={var: "val"})
                self.assertEqual(k, "passthrough")

    def test_retargeted_include_with_both_candidates_still_present(self):
        self.src.write_text('#include <config.h>\nint x = VALUE;\n')
        for name, value in [("first", 3), ("second", 7)]:
            (self.tree / name).mkdir()
            (self.tree / name / "config.h").write_text(f"#define VALUE {value}\n")
        args = ["-Iselected", "-Ifirst", "-Isecond", "-c", str(self.src), "-o", "unit.o"]
        link = self.tree / "selected"
        for target, expected in [("first", 1), ("second", 1), ("second", 0), ("first", 0)]:
            link.unlink(missing_ok=True)
            try:
                link.symlink_to(target, target_is_directory=True)
            except OSError as exc:
                self.skipTest(str(exc))
            kind, code, _, calls = self._run_wrapper(args)
            self.assertEqual((kind, code, len(calls)), ("exit", 0, expected), target)

    def test_parent_after_directory_symlink(self):
        src = self.src.parent
        (src / "actual" / "child").mkdir(parents=True)
        try:
            (src / "linked").symlink_to("actual/child", target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        self.src.write_text('#include "linked/../defs.h"\nint x = VALUE;\n')
        real = src / "actual" / "defs.h"
        decoy = src / "defs.h"
        decoy.write_text("#define VALUE 0\n")
        args = ["-c", str(self.src), "-o", "unit.o"]
        for path, value, expected in [(real, 3, 1), (real, 7, 1), (decoy, 9, 0)]:
            path.write_text(f"#define VALUE {value}\n")
            kind, code, _, calls = self._run_wrapper(args)
            self.assertEqual((kind, code, len(calls)), ("exit", 0, expected))

        # The translation unit itself can be reached through the same path.
        args[1] = str(src / "linked" / ".." / "unit.cu")
        for value, expected in [(3, 1), (7, 1), (7, 0)]:
            (src / "actual" / "unit.cu").write_text(f"int x = {value};\n")
            kind, code, _, calls = self._run_wrapper(args)
            self.assertEqual((kind, code, len(calls)), ("exit", 0, expected))

    def test_symlinked_header_tracks_sibling_beside_symlink(self):
        # GCC/nvcc resolves `#include "leaf.h"` inside `left/link.h -> ../right/start.h`
        # beside `left/link.h` (`left/leaf.h`), NOT beside `right/start.h`.
        left = self.tree / "af3" / "src" / "left"
        right = self.tree / "af3" / "src" / "right"
        left.mkdir()
        right.mkdir()
        start_h = right / "start.h"
        start_h.write_text('#include "leaf.h"\n#include "../left/link.h"\n', encoding="utf-8")
        left_leaf = left / "leaf.h"
        left_leaf.write_text("#ifdef LF_SYM_ONLY\n#define VAL LF_SYM_ONLY\n#else\n#define VAL 1\n#endif\n", encoding="utf-8")
        (right / "leaf.h").write_text("#define VAL 999\n", encoding="utf-8")
        link_h = left / "link.h"
        src = self.tree / "af3" / "src" / "sym.cu"
        src.write_text('#include "left/link.h"\nint v() { return VAL; }\n', encoding="utf-8")

        real_realpath = os.path.realpath
        use_mock = False
        try:
            os.symlink(os.path.relpath(start_h, left), link_h)
        except OSError:
            # Windows without symlink privilege: simulate symlink target via realpath.
            shutil.copyfile(start_h, link_h)
            use_mock = True

        link_norm = os.path.normcase(os.path.abspath(str(link_h)))
        start_real = real_realpath(str(start_h))

        def fake_realpath(p):
            if os.path.normcase(os.path.abspath(p)) == link_norm:
                return start_real
            return real_realpath(p)

        rp = fake_realpath if use_mock else None
        out1 = self.tmp / "s1.o"
        out2 = self.tmp / "s2.o"
        out3 = self.tmp / "s3.o"
        k1, c1, log1, calls1 = self._run_wrapper(
            ["-c", str(src), "-DLF_SYM_ONLY=1", "-o", str(out1)], realpath_side_effect=rp
        )
        self.assertEqual((k1, c1), ("exit", 0))
        self.assertEqual(len(calls1), 1)
        self.assertIn("fastcc compiled", log1)

        # Changing -DLF_SYM_ONLY (used only inside left/leaf.h) must miss and recompile.
        k2, c2, log2, calls2 = self._run_wrapper(
            ["-c", str(src), "-DLF_SYM_ONLY=2", "-o", str(out2)], realpath_side_effect=rp
        )
        self.assertEqual((k2, c2), ("exit", 0))
        self.assertEqual(len(calls2), 1, "stale cache hit when -DLF_* used in symlink-sibling header changed")
        self.assertIn("fastcc compiled", log2)

        # Edit `left/leaf.h`: must miss the cache and recompile!
        left_leaf.write_text("#define VAL 42\n", encoding="utf-8")
        k3, c3, log3, calls3 = self._run_wrapper(
            ["-c", str(src), "-DLF_SYM_ONLY=2", "-o", str(out3)], realpath_side_effect=rp
        )
        self.assertEqual((k3, c3), ("exit", 0))
        self.assertEqual(len(calls3), 1, "stale cache hit after editing sibling header beside symlink")
        self.assertIn("fastcc compiled", log3)

    def test_missing_gxx_version_passes_through(self):
        out = self.tmp / "nogxx.o"
        orig_run = subprocess.run

        def fail_gxx(cmd, *args, **kwargs):
            if cmd == ["g++", "--version"]:
                raise FileNotFoundError("g++")
            return subprocess.CompletedProcess(cmd, 0, b"Cuda compilation tools, release 12.8\n", b"")

        # Run via custom patch on subprocess.run for g++ --version failure.
        env = {"FASTCC_REAL": self.real_nvcc, "FASTCC_DIR": str(self.cache)}
        old_cwd = os.getcwd()
        os.chdir(self.tree)
        try:
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(sys, "argv", [str(NVCC_WRAPPER), "-c", str(self.src), "-o", str(out)]), \
                    mock.patch.object(os, "execv", side_effect=lambda p, a: (_ for _ in ()).throw(_PassThrough(p, a))), \
                    mock.patch.object(subprocess, "run", side_effect=fail_gxx):
                with self.assertRaises(_PassThrough):
                    runpy.run_path(str(NVCC_WRAPPER), run_name="__main__")
        finally:
            os.chdir(old_cwd)
        _ = orig_run

    def test_copy_failure_cleans_up_partial_cache_temp_file(self):
        out = self.tmp / "fail.o"
        real_copyfile = shutil.copyfile

        def failing_copyfile(src, dst):
            Path(dst).write_bytes(b"partial")
            raise OSError("simulated ENOSPC")

        with mock.patch.object(shutil, "copyfile", side_effect=failing_copyfile):
            kind, code, log, calls = self._run_wrapper(["-c", str(self.src), "-o", str(out)])
        self.assertEqual((kind, code), ("exit", 0))
        self.assertEqual(len(calls), 1)
        self.assertIn("compiled, not kept", log)
        leftovers = list(self.cache.iterdir()) if self.cache.exists() else []
        self.assertEqual(leftovers, [], f"orphaned temp file(s) left in cache: {leftovers}")
        _ = real_copyfile

    def test_system_include_flag_bypasses_cache(self):
        sysinc = self.tmp / "sysinc"
        sysinc.mkdir()
        (sysinc / "defs.h").write_text("#define X 1\n", encoding="utf-8")
        out = self.tmp / "sysinc.o"
        for flag in (f"--system-include={sysinc}", "--system-include"):
            argv = ["-c", str(self.src), flag] + ([str(sysinc)] if flag == "--system-include" else []) + ["-o", str(out)]
            kind, _, _, _ = self._run_wrapper(argv)
            self.assertEqual(kind, "passthrough", f"{flag} must bypass cache")

    def test_first_include_after_utf8_bom(self):
        self.src.write_text('#include "front.h"\nint x = VALUE;\n', encoding="utf-8")
        self.src.with_name("front.h").write_text('#include "defs.h"\n', encoding="utf-8-sig")
        defs = self.src.with_name("defs.h")
        args = ["-c", str(self.src), "-o", str(self.tmp / "unit.o")]
        for value, expected in [(3, "compiled"), (7, "compiled"), (7, "reused")]:
            defs.write_text(f"#define VALUE {value}\n", encoding="utf-8")
            _, _, log, _ = self._run_wrapper(args)
            self.assertIn("fastcc " + expected, log)

    def test_block_comment_and_digraph_include_bypass_cache(self):
        hdr = self.src.parent / "hidden.h"
        hdr.write_text("#define V 1\n", encoding="utf-8")
        out = self.tmp / "inc.o"
        for label, snippet in (
            ("same-line block comment", '/* c */ #include "hidden.h"\n'),
            ("multi-line block comment", '/* line1\nline2 */ #include "hidden.h"\n'),
            ("digraph %:include", '%:include "hidden.h"\n'),
            ("comment between # and include", '#/* c */include "hidden.h"\n'),
            ("multiline comment between # and include", '# /* line1\nline2 */ include "hidden.h"\n'),
            ("comment between %: and include", '%:/* c */include "hidden.h"\n'),
        ):
            src = self.src.parent / "tricky.cu"
            src.write_text(snippet + "int f() { return V; }\n", encoding="utf-8")
            kind, _, _, _ = self._run_wrapper(["-c", str(src), "-o", str(out)])
            self.assertEqual(kind, "passthrough", f"{label} must bypass cache")

    def test_root_normalization_requires_path_boundary(self):
        # Two sibling trees `a` and `b` passing external defines `/tmp/.../a_ext` vs `/tmp/.../b_ext`
        # must NOT collide on `-DP=@_ext` in the shared cache.
        tree_a = self.tmp / "a"
        tree_b = self.tmp / "b"
        for td in (tree_a, tree_b):
            td.mkdir()
            (td / "build.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (td / "u.cu").write_text("int f() { return 1; }\n", encoding="utf-8")
        out_a = self.tmp / "a.o"
        out_b = self.tmp / "b.o"
        ext_a = os.path.realpath(str(tree_a)) + "_ext"
        ext_b = os.path.realpath(str(tree_b)) + "_ext"
        old_tree = self.tree
        try:
            self.tree = tree_a
            k1, c1, log1, calls1 = self._run_wrapper(["-c", str(tree_a / "u.cu"), f"-DP={ext_a}", "-o", str(out_a)])
            self.assertEqual((k1, c1), ("exit", 0))
            self.assertEqual(len(calls1), 1)
            self.assertIn("fastcc compiled", log1)

            self.tree = tree_b
            k2, c2, log2, calls2 = self._run_wrapper(["-c", str(tree_b / "u.cu"), f"-DP={ext_b}", "-o", str(out_b)])
            self.assertEqual((k2, c2), ("exit", 0))
            self.assertEqual(len(calls2), 1, "sibling tree external path define falsely hit other tree's cache")
            self.assertIn("fastcc compiled", log2)

            # Left-side suffix collision: `/backup` + realpath(tree_a) vs `/backup` + realpath(tree_b) must NOT collide.
            suf_a = "/backup" + os.path.realpath(str(tree_a))
            suf_b = "/backup" + os.path.realpath(str(tree_b))
            self.tree = tree_a
            k3, c3, log3, calls3 = self._run_wrapper(["-c", str(tree_a / "u.cu"), f"-DP={suf_a}", "-o", str(out_a)])
            self.assertEqual((k3, c3), ("exit", 0))
            self.assertEqual(len(calls3), 1)
            self.assertIn("fastcc compiled", log3)

            self.tree = tree_b
            k4, c4, log4, calls4 = self._run_wrapper(["-c", str(tree_b / "u.cu"), f"-DP={suf_b}", "-o", str(out_b)])
            self.assertEqual((k4, c4), ("exit", 0))
            self.assertEqual(len(calls4), 1, "left-side suffix path define falsely hit other tree's cache")
            self.assertIn("fastcc compiled", log4)
        finally:
            self.tree = old_tree


if __name__ == "__main__":
    unittest.main(verbosity=2)
