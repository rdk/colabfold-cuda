"""CPU check of cf-msap's flag reading: a blank value is refused, not folded into "the flag was not given", and
--jacobian-full is not accepted where it writes nothing.

`--weights=` (blank) read weights/ beside the binary, `--chain-breaks=` (blank) left the alignment's own breaks (or
none: a complex folded as one chain), `--jacobian=` (blank) ran no variant pass, and `--jacobian-full` without
--jacobian wrote no jacobian.npy - each exit 0, without a word. main()'s own flag loop and its checks down to the
weights being read are taken out of msap/src/msap.cu and compiled for the host (as mfold/test_weights_flag.py does)
with cpp/featurise's real run_flags.h and weights_dir.h and this port's select.cuh. Nothing past the weights check runs: no card.

    python3 msap/test_flags.py
"""
from pathlib import Path
import os
import subprocess
import tempfile


def host_source(root):
    src = (root / "msap/src/msap.cu").read_text(encoding="utf-8")
    main = src[src.index("int main(int argc, char** argv) {"):]
    head = main[:main.index("  M.load(weights);")]
    assert "--weights=" in head and 'weights = dir + "/weights";' in head and "/model.idx" in head
    # what makes each blank the same as absent, past the part compiled here: every later read is a test for empty
    assert "if (weights.empty()) {" in head
    assert "    if (!breaksArg.empty()) {" in main and main.count("breaksArg") == 5, main.count("breaksArg")
    assert "int K = (int)jacobian.size();" in main and "  if (conservation || K) {" in main
    assert "      if (jacobianFull) jacFull.assign(J.begin(), J.end());" in main
    at = main.index("    if (K) {\n      const float* fx")
    assert at < main.index("if (jacobianFull) jacFull.assign"), "jacobianFull is read only under if (K)"
    featurise = (root / "cpp/featurise").as_posix()
    select = (root / "msap/src/select.cuh").as_posix()
    return f"""
#include <unistd.h>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "{featurise}/run_flags.h"
#include "{featurise}/weights_dir.h"
static void lfExit(int code) {{ std::exit(code); }}
#include "{select}"
static bool FAST, QUERY_BIAS = true, checking;
static struct {{ bool on = false; }} STAGE;
static const char* USAGE = "usage\\n";
// (processSettings' one step that touches --weights=: the old spellings rewritten, af3/src/common.cuh)
static void processSettings(int& argc, char** argv) {{ lf::canonicalWeightsArgs(argc, argv); }}
{head}
  printf("LOAD %s\\n", weights.c_str());      // (where M.load(weights) stands)
  printf("PARSED jacobian=[%s] jacobianFull=%d breaks=[%s]\\n", jacobian.c_str(), (int)jacobianFull, breaksArg.c_str());
  return 0;
}}
"""


def test_flags():
    root = Path(__file__).resolve().parents[1]
    if not (root / "cpp/featurise/run_flags.h").exists():
        raise SystemExit("cpp/ is not checked out: git submodule update --init")
    cpp = host_source(root)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        env = dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp)
        Path(tmp, "check.cpp").write_text(cpp, encoding="utf-8")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-w", "check.cpp", "-o", "check"],
                       cwd=tmp, env=env, check=True)
        for d in ("weights", "custom"):          # the default beside the binary, and another the user names
            os.makedirs(os.path.join(tmp, d))
            Path(tmp, d, "model.idx").write_text("m meta/depth 1\n", encoding="utf-8")
        custom = os.path.join(tmp, "custom")

        def run(*flags):
            return subprocess.run([os.path.join(tmp, "check"), "--a3m=x.a3m", "--out=o", *flags], cwd=tmp, env=env,
                                  capture_output=True, text=True)

        # the controls: every flag with a value is read, and absent is the default
        r = run()
        assert r.returncode == 0 and "LOAD " in r.stdout and r.stdout.split("\n")[0].endswith("/weights"), (r.returncode, r.stdout, r.stderr)
        r = run("--weights=" + custom, "--chain-breaks=50,120", "--jacobian=CERN", "--jacobian-full")
        assert r.returncode == 0 and ("LOAD " + custom) in r.stdout, (r.returncode, r.stdout, r.stderr)
        assert "jacobian=[CERN] jacobianFull=1 breaks=[50,120]" in r.stdout, r.stdout
        r = run("--jacobian", "--jacobian-full")
        assert r.returncode == 0 and "jacobian=[ARNDCEQGHILKMFPSTWYV] jacobianFull=1" in r.stdout, (r.returncode, r.stdout, r.stderr)
        r = run("--weights=" + os.path.join(tmp, "absent"))
        assert r.returncode == 1 and "no MSA Pairformer weights" in r.stderr, (r.returncode, r.stdout, r.stderr)
        # a blank value (an unset shell variable, say) names nothing: refused, never read as the flag not given
        failed = []
        for blank, name in (("--weights=", "--weights"), ("--bundle=", "--weights"), ("--chain-breaks=", "--chain-breaks"),
                            ("--jacobian=", "--jacobian")):
            r = run(blank)
            if "LOAD" in r.stdout or r.returncode != 1 or name not in r.stderr:
                failed.append(f"{blank} (blank) was accepted: rc={r.returncode} {r.stdout.strip()!r}")
        # --jacobian-full adds jacobian.npy to a --jacobian run; alone it wrote nothing and exited 0
        r = run("--jacobian-full")
        if "LOAD" in r.stdout or r.returncode != 1 or "--jacobian-full" not in r.stderr:
            failed.append(f"--jacobian-full without --jacobian was accepted: rc={r.returncode} {r.stdout.strip()!r}")
        assert not failed, "\n" + "\n".join(failed)
    print("PASS: cf-msap refuses a blank --weights=, --chain-breaks= and --jacobian=, and --jacobian-full without --jacobian.")


if __name__ == "__main__":
    test_flags()
