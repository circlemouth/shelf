import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_compile_commands(build, rocm):
    database = json.loads((build / "compile_commands.json").read_text())
    for name, hip in (("src/shelf/core/memory/tensor.cpp", False),
                      ("tests/unit/test_wave32_matrix.hip", True)):
        entry = next((e for e in database if e["file"].endswith("/" + name)), None)
        require(entry is not None, f"コンパイルコマンドが見つかりません: {name}")
        args = entry.get("arguments") or shlex.split(entry["command"])
        include = str(rocm / "include")
        require(any(args[i:i+2] == ["-isystem", include] for i in range(len(args) - 1)),
                f"選択した ROCm のヘッダーが明示されていません: {name}")
        if hip:
            require(f"--rocm-path={rocm}" in args,
                    f"選択した ROCm が HIP コンパイラーに指定されていません: {name}")


def check_runpaths(build, rocm, libcxx, env):
    readelf = rocm / "lib/llvm/bin/llvm-readelf"
    for relative in ("shelf-compute", "libshelf_hy4_flash.so", "tests/test_wave32_matrix"):
        path = build / relative
        dynamic = subprocess.check_output([readelf, "-d", path], text=True, timeout=20)
        runpath = re.search(r"\bRUNPATH\b[^\n]*\[([^\]]*)\]", dynamic)
        require(runpath is not None, f"RUNPATH がありません: {relative}")
        directories = runpath[1].split(":")
        for directory in (libcxx / "lib", rocm / "lib"):
            require(str(directory) in directories, f"RUNPATH に {directory.name} がありません: {relative}")
        cxx_libraries = {"libc++.so.1", "libc++abi.so.1"}
        required = set(re.findall(r"\bNEEDED\b[^\n]*\[([^\]]*)\]", dynamic))
        require(cxx_libraries <= required,
                f"libc++ と libc++abi は直接依存する必要があります: {relative}")
        dependencies = subprocess.check_output(["ldd", path], env=env, text=True, timeout=20)
        libraries = {name: libcxx / "lib" for name in cxx_libraries}
        libraries.update({name: rocm / "lib" for name in required if name.startswith("libamdhip64.so.")})
        for name, directory in libraries.items():
            loaded = re.search(r"^\s*" + re.escape(name) + r" => (.+) \(0x[0-9a-f]+\)$",
                               dependencies, re.MULTILINE)
            require(loaded is not None and Path(loaded[1]).resolve() == (directory / name).resolve(),
                    f"意図したライブラリがロードされません: {relative}: {name}")


def check_help(build, env):
    for program in (build / "shelf-compute", build / "shelf-bench"):
        if program.name == "shelf-bench" and not program.exists():
            continue
        result = subprocess.run([program, "--help"], env=env, text=True, capture_output=True, timeout=20)
        require(result.returncode == 0, f"{program.name} --help: {result.stderr}")


if __name__ == "__main__":
    build, rocm, libcxx = (Path(path) for path in sys.argv[1:])
    env = {k: v for k, v in os.environ.items() if k not in {"LD_LIBRARY_PATH", "LD_PRELOAD"}}
    env["LC_ALL"] = "C"
    check_compile_commands(build, rocm)
    check_runpaths(build, rocm, libcxx, env)
    check_help(build, env)
    print("PASS: gfx1151 の HIP ヘッダー指定、RUNPATH と直接依存、環境変数なしの CLI 起動")
