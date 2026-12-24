#!/usr/bin/env python3
"""Inspect compiled gfx1201 HIP binaries (.so / .o / .hsaco) for native Int8 WMMA usage and register spills.

Structural gate for R9700 (gfx1201) FitQ 2.0 kernels: verifies that hot matrix kernels emit
`v_wmma_i32_16x16x16_iu8` (383 Int8 TOPS) rather than falling back to FP16 WMMA / scalar FMA,
and reports VGPR scratch spills per matched kernel symbol.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import site
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def _candidate_llvm_bins() -> list[Path]:
    cands: list[Path] = []
    for env_var, suffix in (("ROCM_LLVM_BIN", ""), ("ROCM_PATH", "llvm/bin"), ("ROCM_HOME", "llvm/bin")):
        val = os.environ.get(env_var)
        if val:
            cands.append(Path(val) / suffix if suffix else Path(val))
    for sp in (*site.getsitepackages(), site.getusersitepackages()):
        if sp:
            cands.append(Path(sp) / "_rocm_sdk_devel" / "llvm" / "bin")
    cands.append(Path("/opt/rocm/llvm/bin"))
    return cands


def find_tool(name: str) -> str:
    for d in _candidate_llvm_bins():
        preferred = d / name
        if preferred.is_file():
            return str(preferred)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Could not find {name} (checked ROCM_LLVM_BIN, ROCM_PATH, site-packages, /opt/rocm/llvm/bin, and PATH)")


def _unbundle_one(bundler: str, bundle_path: Path, td: Path, idx: int) -> list[Path]:
    out = subprocess.check_output(
        [bundler, "-type=o", f"-input={bundle_path}", "-list"],
        text=True,
        stderr=subprocess.STDOUT,
    )
    targets = [line.strip() for line in out.splitlines() if "gfx1201" in line]
    hsacos: list[Path] = []
    for t_i, target in enumerate(targets):
        hsaco = td / f"b{idx}_{t_i}.hsaco"
        subprocess.check_call(
            [bundler, "-type=o", f"-targets={target}", f"-input={bundle_path}", f"-output={hsaco}", "-unbundle"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        hsacos.append(hsaco)
    return hsacos


def _extract_fatbin_bundles(data: bytes) -> list[bytes]:
    """Slice concatenated CCOB (compressed) or uncompressed clang offload bundles from .hip_fatbin."""
    bundles: list[bytes] = []
    pos = 0
    n = len(data)
    while pos < n:
        if data[pos : pos + 4] == b"CCOB":
            # CCOB header: magic[4], version[u16], method[u16], total_file_size[u64] (v2+)
            if pos + 16 > n:
                break
            total_size = struct.unpack_from("<Q", data, pos + 8)[0]
            if total_size < 16 or pos + total_size > n:
                break
            bundles.append(data[pos : pos + total_size])
            pos = (pos + total_size + 4095) & ~4095
        elif data[pos : pos + 24] == b"__CLANG_OFFLOAD_BUNDLE__":
            nxt = data.find(b"__CLANG_OFFLOAD_BUNDLE__", pos + 24)
            end = nxt if nxt > 0 else n
            bundles.append(data[pos:end])
            pos = end
        else:
            nxt_c = data.find(b"CCOB", pos + 1)
            nxt_u = data.find(b"__CLANG_OFFLOAD_BUNDLE__", pos + 1)
            cands = [x for x in (nxt_c, nxt_u) if x >= 0]
            if not cands:
                break
            pos = min(cands)
    return bundles


def disassemble_gfx1201(binary: Path, pattern: str) -> list[dict]:
    objdump = find_tool("llvm-objdump")
    if binary.suffix == ".hsaco":
        disasm = subprocess.check_output([objdump, "-d", "--mcpu=gfx1201", str(binary)], text=True)
        return parse_kernels(disasm, pattern)

    bundler = find_tool("clang-offload-bundler")
    objcopy = find_tool("llvm-objcopy")
    rx = re.compile(pattern)

    with tempfile.TemporaryDirectory(prefix="fitq2_objdump_") as td_s:
        td = Path(td_s)
        hsacos: list[Path] = []
        # Try direct offload bundle first (.o files)
        try:
            hsacos = _unbundle_one(bundler, binary, td, 0)
        except subprocess.CalledProcessError:
            hsacos = []

        # Otherwise extract .hip_fatbin from linked .so / executable
        if not hsacos:
            fb = td / "hip_fatbin.bin"
            subprocess.check_call(
                [objcopy, "--dump-section", f".hip_fatbin={fb}", str(binary)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            slices = _extract_fatbin_bundles(fb.read_bytes())
            for idx, raw in enumerate(slices):
                bp = td / f"bundle_{idx}.bin"
                bp.write_bytes(raw)
                hsacos.extend(_unbundle_one(bundler, bp, td, idx))

        if not hsacos:
            raise RuntimeError(f"No gfx1201 device code object found in {binary}")

        # Fast pre-filter by symbol table so large multi-TU .so files stay snappy
        readelf = find_tool("llvm-readelf")
        results: list[dict] = []
        for hsaco in hsacos:
            syms = subprocess.check_output([readelf, "--syms", "--demangle", str(hsaco)], text=True)
            if not rx.search(syms):
                continue
            disasm = subprocess.check_output(
                [objdump, "-d", "--demangle", "--mcpu=gfx1201", str(hsaco)], text=True
            )
            results.extend(parse_kernels(disasm, pattern))
        return results


def parse_kernels(disasm: str, pattern: str) -> list[dict]:
    rx = re.compile(pattern)
    sym_rx = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:")
    results = []
    cur_name: str | None = None
    counts = None

    def flush():
        if cur_name is not None and counts is not None and rx.search(cur_name):
            results.append({"symbol": cur_name, **counts})

    for line in disasm.splitlines():
        m = sym_rx.match(line)
        if m:
            flush()
            cur_name = m.group(1)
            counts = {
                "wmma_iu8": 0,
                "dot4_i8": 0,
                "wmma_f16": 0,
                "wmma_bf16": 0,
                "scratch_spills": 0,
            }
            continue
        if counts is None:
            continue
        if "v_wmma_i32_16x16x16_iu8" in line:
            counts["wmma_iu8"] += 1
        elif "v_dot4_i32_i8" in line or "v_dot4_i32_iu8" in line or "v_dot4_u32_u8" in line:
            counts["dot4_i8"] += 1
        elif "v_wmma_f32_16x16x16_f16" in line or "v_wmma_f16_16x16x16_f16" in line:
            counts["wmma_f16"] += 1
        elif "v_wmma_f32_16x16x16_bf16" in line or "v_wmma_bf16_16x16x16_bf16" in line:
            counts["wmma_bf16"] += 1
        if "scratch_load" in line or "scratch_store" in line:
            counts["scratch_spills"] += 1
    flush()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=Path, help="Path to compiled .so, .o, or .hsaco containing gfx1201 code")
    ap.add_argument("--pattern", default="fitq2|igemm", help="Regex matching kernel symbols to audit")
    ap.add_argument("--require-wmma-iu8", action="store_true", help="Fail if any matched kernel has 0 wmma_iu8 and 0 dot4_i8")
    ap.add_argument("--forbid-spills", action="store_true", help="Fail if any matched kernel has VGPR scratch spills")
    args = ap.parse_args()

    rows = disassemble_gfx1201(args.binary, args.pattern)
    if not rows:
        print(f"No gfx1201 kernel symbols matched /{args.pattern}/ in {args.binary}", file=sys.stderr)
        return 2

    failed = False
    print(f"{'wmma_iu8':>8} {'dot4_i8':>7} {'wmma_f16':>8} {'spills':>6}  symbol")
    for r in rows:
        print(
            f"{r['wmma_iu8']:8d} {r['dot4_i8']:7d} {r['wmma_f16']:8d} {r['scratch_spills']:6d}  {r['symbol']}"
        )
        if args.require_wmma_iu8 and r["wmma_iu8"] == 0 and r["dot4_i8"] == 0:
            failed = True
        if args.forbid_spills and r["scratch_spills"] > 0:
            failed = True

    if failed:
        print("FAIL: gfx1201 Int8 WMMA / zero-spill gate violated.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
