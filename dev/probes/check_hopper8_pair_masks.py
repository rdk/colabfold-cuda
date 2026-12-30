#!/usr/bin/env python3
"""Check the packed Hopper8 PAIR8 mask reader with a host C++17 compiler."""
import argparse
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .check_hopper16_masks import compiler_command, compiler_flags, excerpt
else:
    from check_hopper16_masks import compiler_command, compiler_flags, excerpt

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="", help="optional C++ sanitizers, e.g. address,undefined")
    args = parser.parse_args()
    src = args.repo / "af3" / "src"
    try:
        kernel = (src / "flash90_4x4_8_tu.cu").read_text()
        common = (src / "flash90_4x4_common.cuh").read_text()
        reader = excerpt(kernel, "  auto getItemMask =", "\n  };")
        group = excerpt(common, "struct JointGroups {", "\n};")
        compiler = compiler_command()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    flags = compiler_flags(compiler)
    if args.sanitize:
        flags += [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"]
    with tempfile.TemporaryDirectory(prefix="hopper8-pair-mask-") as directory:
        tmp = Path(directory)
        (tmp / "reader.inc").write_text(reader + "\n")
        (tmp / "group.inc").write_text(group + "\n")
        binary = tmp / "pair_masks"
        subprocess.run([*compiler, *flags, "-std=c++17", "-O2", f"-I{tmp}",
                        str(HERE / "hopper8_pair_mask_cases.cpp"), "-o", str(binary)], check=True, timeout=45)
        subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    main()
