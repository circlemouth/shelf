#!/usr/bin/env python3
"""gfx1151 のビルド結果を検査。GPU による検証は --device 指定時だけ行う。"""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
HOST_CONTRACT = {
    "test_auto_arena_budget",
    "test_rdna4_arch_and_wgp_guards",
    "test_wave32_layout",
    "test_strix_no_mcu",
    "test_strix_isolated_toolchain",
    "test_hipblaslt_abi",
    "test_kernel_spill_contract",
}
# 入力はすべて合成データ。別途モデルを用意する必要はない。
# RDNA4 の協調グリッド、MCU、複数 GPU を前提とする試験は含めない。
DEVICE_TESTS = {
    "test_" + name
    for name in """
        wave32_matrix fp8_wmma_subnormal gemm_bf16_wmma gemm_bf16_smallm
        gemm_lt gemm_fp8_optimized fp8_ptpc mxfp4_linear
        exl3_mul24_grouped exl3_mul24_linear exl3_rate12_fast6
        plamo_exl3_projection qsa_sparse_attention qsa_key_path paged_attention
        kv_rotg4 gdn_recurrence gdn_recurrence_exact_history
        hyper_apply_rmsnorm_program lm_head_int8 head_screen
        inkling2_gpu inkling2_exl3_gpu hy4_5bit_linear hy4_dfly_head
        plamo3_exl3_synthetic qwen35moe_exl3 qwen35moe_rows_parity
    """.split()
}


def check_cache(build):
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line and not line.startswith(("#", "//")) and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":", 1)[0]] = value
    if Path(cache.get("CMAKE_HOME_DIRECTORY", "/")).resolve() != ROOT:
        raise ValueError("このソースから作成したビルドを指定してください")
    for k, expected in {
        "CMAKE_HIP_ARCHITECTURES": "gfx1151",
        "CMAKE_BUILD_TYPE": "Release",
        "SHELF_BUILD_TESTS": "ON",
    }.items():
        if cache.get(k) != expected:
            raise ValueError(f"{k}={expected} が必要です。現在値: {cache.get(k)!r}")
    if cache.get("GPU_BUILD_TARGETS", "gfx1151") != "gfx1151":
        raise ValueError("過去の GPU ターゲットが混在しています")
    for program in ("shelf-compute", "shelf-bench", "shelf-server"):
        proc = subprocess.run([build / program, "--help"], capture_output=True, text=True, timeout=60)
        if proc.returncode or (program == "shelf-compute" and "gfx1151" not in proc.stdout):
            raise ValueError(f"{program} --help: ビルドと依存ライブラリを確認してください\n{proc.stderr}")


def check_results(root, expected, *, exact_inventory=False):
    tests = root.findall(".//testcase")
    names = {t.get("name") for t in tests}
    if None in names or len(tests) != len(names):
        raise ValueError("テスト名の欠落または重複")
    missing = expected - names
    if missing:
        raise ValueError("テスト未登録: " + ", ".join(sorted(missing)))
    if exact_inventory and names != expected:
        raise ValueError("対象外テストを実行: " + ", ".join(sorted(names - expected)))
    not_passed = [t.get("name") for t in tests if t.get("status") not in (None, "run", "passed")
                  or any(t.find(k) is not None for k in ("skipped", "failure", "error"))]
    if not_passed:
        raise ValueError(f"合格 {len(tests) - len(not_passed)}/{len(tests)} 件。失敗またはスキップ: "
                         + ", ".join(not_passed))
    for t in tests:
        if t.get("name") in ("test_kernel_spill_contract", "test_wave32_matrix"):
            details = t.findtext("system-out", "").strip()
            if details:
                print(details, flush=True)
    return len(tests)


def run_tests(build, device, jobs):
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if device:
        if any(k.startswith("HSA_OVERRIDE_GFX_VERSION") and v for k, v in env.items()):
            raise ValueError("GPU の偽装を解除してください: HSA_OVERRIDE_GFX_VERSION")
        index = env.get("HIP_VISIBLE_DEVICES", "0")
        if not re.fullmatch(r"[0-9]{1,2}", index):
            raise ValueError("HIP_VISIBLE_DEVICES に gfx1151 の番号を 1 個指定してください")
        # DRM ノードの通し番号と HIP の番号が一致するとは限らない。
        env["HIP_VISIBLE_DEVICES"] = env["SHELF_TEST_GPUS"] = index
        env.setdefault("SHELF_TEST_GPU_BUDGET_GB", "4")
        if int(env["SHELF_TEST_GPU_BUDGET_GB"]) < 4:
            raise ValueError("テストの最大予約枠は 4 GiB です")
        env.pop("EXL3_BENCH", None)
        probe = subprocess.run([build / "tests/test_wave32_matrix", "--probe-device"], env=env, timeout=60)
        if probe.returncode == 77:
            raise ValueError("GPU 実機テスト未実施。gfx1151 が HIP に見えていません")
        probe.check_returncode()
        expected = DEVICE_TESTS
        filters = ["-L", "^gpu1$", "-R", "^(" + "|".join(sorted(expected)) + ")$"]
        jobs = 1
    else:
        expected = HOST_CONTRACT
        filters = ["-L", "^cpu$"]
    with tempfile.TemporaryDirectory() as tmpdir:
        result = Path(tmpdir) / "ctest.xml"
        proc = subprocess.run(["ctest", "--test-dir", build, "--no-tests=error", "--output-on-failure",
                               "--output-junit", result, "-j", str(jobs), *filters], env=env)
        if not result.is_file():
            proc.check_returncode()
            raise ValueError("CTest の JUnit 結果がありません")
        count = check_results(ET.parse(result).getroot(), expected, exact_inventory=device)
        proc.check_returncode()
    print(f"PASS: {count} {'gfx1151 GPU' if device else 'CPU/ISA'} tests; 0 skipped.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build-strix-halo")
    parser.add_argument("--jobs", type=int, default=3, help="CPU テストの並行数")
    parser.add_argument("--device", action="store_true", help="CPU/ISA 検証に続いて GPU も検証する")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    build = args.build_dir.resolve()
    try:
        check_cache(build)
        run_tests(build, False, args.jobs)
        if args.device:
            run_tests(build, True, 1)
        else:
            print("GPU tests NOT RUN. Use --device on the target gfx1151.")
    except (OSError, ValueError, subprocess.SubprocessError, ET.ParseError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
