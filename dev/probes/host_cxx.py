"""Select the C++ compiler and SDK flags for host-only probes."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def compiler_command():
    command = shlex.split(os.environ.get("CXX", ""))
    if command:
        if not shutil.which(command[0]):
            raise ValueError(f"CXX compiler command {command[0]!r} was not found")
        return command
    detected = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not detected:
        raise ValueError("no C++ compiler found on PATH; set CXX to a compiler command")
    return [detected]


def compiler_flags(compiler):
    if sys.platform != "darwin":
        return []
    # CXX may already select an SDK. Keep its headers and libraries together.
    header_sdk = None
    sysroot = None
    args = iter(compiler[1:])
    for arg in args:
        if arg == "-isysroot":
            header_sdk = next(args, "")
        elif arg.startswith("-isysroot"):
            header_sdk = arg[len("-isysroot"):]
        elif arg == "--sysroot":
            sysroot = next(args, "")
        elif arg.startswith("--sysroot="):
            sysroot = arg[len("--sysroot="):]
    sdk = header_sdk if header_sdk is not None else sysroot
    if sdk is None:
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    # Apple Clang uses -isysroot for SDK headers even with a GNU --sysroot.
    flags = ["-isysroot", sdk] if header_sdk is None else []
    libcxx = Path(sdk) / "usr/include/c++/v1"
    version = subprocess.check_output([*compiler, "--version"], text=True)
    if "clang" in version.lower() and (libcxx / "array").is_file():
        flags += ["-isystem", str(libcxx)]
    return flags
