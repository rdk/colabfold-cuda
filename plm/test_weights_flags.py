"""CPU check of cf-plm's --weights= and --weights-dir= reading: a blank value is refused, not read as the flag left out.

`--weights=` (blank) fetched and loaded af3-any-model's default checkpoint, and `--weights-dir=` (blank) fetched into
~/.cache/localfold - each exit 0, without a word; `--weights= --weights-dir=DIR` also slipped past "give one".
--layer=, --sae= and --masked-log-probs= already refuse a blank value in the same loop. run()'s flag loop and its
checks down to the weights being read are taken out of plm/src/plm.cu and compiled for the host (as
mfold/test_weights_flag.py does) with cpp/featurise's real weights_dir.h; the fetch is a stand-in that says where it
would fetch into. Nothing past the weights' resolution runs: no card, no network.

    python3 plm/test_weights_flags.py
"""
from pathlib import Path
import os
import subprocess
import tempfile


def host_source(root):
    src = (root / "plm/src/plm.cu").read_text(encoding="utf-8")
    helpers = src[src.index("static const std::string ALPHABET"):src.index("// Integer counterpart of openNpy")]
    run = src[src.index("static int run(int argc, char** argv) {"):]
    run = run[:run.index("  FAST = !exact;")]
    assert 'bundle = a.substr(10);' in run and 'home = a.substr(14);' in run
    # what makes a blank the same as absent: the only reads are tests for empty, and the default is fetched under them
    assert "  if (bundle.empty()) {\n    if (home.empty()) home = lf::fetch::home();" in run
    assert "if (!home.empty() && !bundle.empty())" in run
    featurise = (root / "cpp/featurise").as_posix()
    return f"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "{featurise}/weights_dir.h"
#define LF_PLM_ESMC_SLAB_DIRECT 0
static bool FAST;
static const char* USAGE = "usage\\n";
// (processSettings' one step that touches --weights=: the old spellings rewritten, af3/src/common.cuh)
static void processSettings(int& argc, char** argv) {{ lf::canonicalWeightsArgs(argc, argv); }}
namespace lf {{ namespace fetch {{
inline std::string home() {{ return "HOME-CACHE"; }}
inline std::string blob(const std::string& root, const std::string& name) {{
  printf("FETCH %s into [%s]\\n", name.c_str(), root.c_str());
  return root + "/af3am-" + name;
}}
}} }}
namespace masked {{ struct Head {{ int vocab = 0; Head(const std::string&, int, bool) {{}} }}; }}
namespace sae {{ struct Encoder {{ int layer = 0, k = 0; Encoder(const std::string&, int, int, int) {{}} }}; }}
namespace esm3forward {{
inline int embeddings(std::string, const std::string&, const std::string& bundle, const std::string&, bool) {{
  printf("LOAD %s\\n", bundle.c_str()); return 0;
}}
}}
{helpers}
{run}
  printf("LOAD %s\\n", bundle.c_str());      // (where M.loadBundle(bundle, ...) stands)
  return 0;
}}
int main(int argc, char** argv) {{
  try {{ return run(argc, argv); }}
  catch (const std::exception& ex) {{ fprintf(stderr, "cf-plm: %s\\n", ex.what()); return 1; }}
}}
"""


def test_weights_flags():
    root = Path(__file__).resolve().parents[1]
    if not (root / "cpp/featurise/weights_dir.h").exists():
        raise SystemExit("cpp/ is not checked out: git submodule update --init")
    cpp = host_source(root)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        env = dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp)
        Path(tmp, "check.cpp").write_text(cpp, encoding="utf-8")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-w", "check.cpp", "-o", "check"],
                       cwd=tmp, env=env, check=True)
        custom = os.path.join(tmp, "custom")     # a checkpoint the user names (af3-any-model's: a *.bin.zst)
        os.makedirs(custom)
        Path(custom, "esmc_600m.int8.bin.zst").write_bytes(b"")

        def run(model, *flags):
            return subprocess.run([os.path.join(tmp, "check"), "--model=" + model, "--sequence=ACDEFGHIK", *flags],
                                  cwd=tmp, env=env, capture_output=True, text=True)

        failed = []
        for model in ("esmc-600m", "esm2-3b", "esm3-small"):
            # the controls: no flag fetches into the default cache, --weights-dir= into the one named, --weights= fetches nothing
            r = run(model)
            assert r.returncode == 0 and "into [HOME-CACHE]" in r.stdout and "LOAD HOME-CACHE/af3am-" in r.stdout, (model, r.returncode, r.stdout, r.stderr)
            r = run(model, "--weights-dir=elsewhere")
            assert r.returncode == 0 and "into [elsewhere]" in r.stdout and "LOAD elsewhere/af3am-" in r.stdout, (model, r.returncode, r.stdout, r.stderr)
            r = run(model, "--weights=" + custom)
            assert r.returncode == 0 and r.stdout.strip() == "LOAD " + custom, (model, r.returncode, r.stdout, r.stderr)
            r = run(model, "--weights=" + custom, "--weights-dir=elsewhere")
            assert r.returncode == 1 and "give one" in r.stderr, (model, r.returncode, r.stdout, r.stderr)
            # a blank value (an unset shell variable, say) names nothing: refused, never the default checkpoint or cache
            for blanks, name in ((("--weights=",), "--weights="), (("--bundle=",), "--weights="),
                                 (("--weights-dir=",), "--weights-dir="),
                                 (("--weights=", "--weights-dir=elsewhere"), "--weights="),
                                 (("--weights=" + custom, "--weights-dir="), "--weights-dir=")):
                r = run(model, *blanks)
                if "LOAD" in r.stdout or "FETCH" in r.stdout or r.returncode != 1 or name not in r.stderr:
                    failed.append(f"{model} {' '.join(blanks)}: a blank was accepted: rc={r.returncode} "
                                  f"{r.stdout.strip()!r}")
        assert not failed, "\n" + "\n".join(failed)
    print("PASS: cf-plm fetches the default weights only when --weights= and --weights-dir= are absent; a blank one is refused.")


if __name__ == "__main__":
    test_weights_flags()
