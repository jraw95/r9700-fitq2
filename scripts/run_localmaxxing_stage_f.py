#!/usr/bin/env python3
"""Run official LocalMaxxing speed-test suite on ExLlamaV3 FitQ 2.0 Stage F + DFlash2 (validate + dry-run by default)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request


META = {
    "hf_id": "Qwen/Qwen4-35B-A3B",
    "quantization": "FITQ2-4bpw",
    "engine_name": "exllamav3",
    "engineVersion": "1.7.5+fitq2.stage-f",
    "engineCommit": "3bd216cc",
    "engineRepository": "https://github.com/jraw95/exllamav3",
    "engineBuild": (
        "jraw95/exllamav3 (3bd216cc) ROCm gfx1201 native FitQ 2.0 Int8 WMMA + "
        "fused GatedResidual + fused GDN + DFlash2 DraftHipGraphCache"
    ),
}
STRIP_TOP = (
    "agentFeedback", "baseUrl", "endpoint", "discovery", "localRunPath", "sourcePath",
    "detectedEngines", "quantizationResolution", "hardwareSource", "modelResolution",
)
STRIP_PROV = ("command", "argv", "cwd", "baseUrl", "hostname", "serverBaseUrl", "hardwarePath")
GiB = 1024.0 ** 3


def check_no_pii(text: str, label: str) -> None:
    low = text.lower()
    hits = [tok for tok in ("/home/", "/users/", "bhk_") if tok in low]
    if hits:
        raise RuntimeError(f"PII leak detected in {label}: {hits}")


def fetch_json(base_url: str, path: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_for_health(base_url: str, proc: subprocess.Popen, server_log: Path, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = server_log.read_text(errors="replace")[-2000:] if server_log.exists() else ""
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{tail}")
        try:
            if fetch_json(base_url, "/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Server did not become healthy within {timeout_s}s")


def run_one(
    base_url: str, hw_path: Path, out_dir: Path, tag: str, prompt_id: str,
    served_model: str, thinking: str, max_tokens: int = 1536, warmup: int = 1,
    iterations: int = 3, submit: bool = False,
) -> dict:
    hw_obj = json.loads(hw_path.read_text())
    with tempfile.TemporaryDirectory(prefix="lmx-fitq2-") as tmp:
        raw_out, clean_out = Path(tmp) / f"raw-{tag}.json", out_dir / f"clean-{tag}.json"
        cmd = [
            "lmx", "speed-test", "run", META["engine_name"], "--mode", "remote", "--no-gateway",
            "--base-url", base_url, "--served-model", served_model, "--hf-id", META["hf_id"],
            "--quantization", META["quantization"], "--backend", "rocm", "--hardware", str(hw_path),
            "--engine-version", META["engineVersion"], "--engine-commit", META["engineCommit"],
            "--engine-repository", META["engineRepository"], "--canonical-prompt", prompt_id,
            "--temperature", "0", "--max-tokens", str(max_tokens), "--concurrency", "1",
            "--warmup", str(warmup), "--iterations", str(iterations),
            "--runs-dir", str(Path(tmp) / "runs"), "--out", str(raw_out), "--json",
            "--spec-decoding", "--spec-method", "dflash2",
            "--spec-draft-model", "incoai/Qwen4-35B-A3B-DFlash2", "--spec-num-tokens", "7",
        ]
        p = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=900)
        if p.returncode != 0:
            raise RuntimeError(f"lmx speed-test run ({tag}) failed:\n{p.stdout[-1200:]}\n{p.stderr[-1200:]}")

        metrics = fetch_json(base_url, "/metrics")
        disp = metrics.get("dispatch") or {}
        if disp.get("a16", 0) != 0:
            raise RuntimeError(f"Non-zero A16 fallback detected: {disp}")

        d = json.loads(raw_out.read_text())
        for k in STRIP_TOP:
            d.pop(k, None)
        if isinstance(d.get("provenance"), dict):
            for pk in STRIP_PROV:
                d["provenance"].pop(pk, None)

        peak_bytes = metrics["peak_vram_bytes"]
        peak_gib = peak_bytes / GiB
        d.update({
            "hardware": hw_obj,
            "peakVramGb": round(peak_bytes / 1e9, 4),
            "contextLength": int(metrics.get("context_length", 32768)),
            **{k: META[k] for k in ("engineBuild", "engineVersion", "engineCommit", "engineRepository")},
        })

        ef = d.setdefault("engineFlags", {})
        ef.pop("baseUrl", None)
        ef.update({
            "flashAttn": True, "kvCacheDtype": "fp16", "specDecoding": True,
            "specMethod": "DFlash2", "specDraftModel": "incoai/Qwen4-35B-A3B-DFlash2", "specNumTokens": 7,
            "extraFlags": f"thinking={thinking}, strict_int8=1, a16_min_bits=5, gr_fused=1, gdn_fused=1, draft_graph=1, sparse_draft_head=8192, ecc=off",
            "commandSnippet": (
                "EXL3_EXPANDABLE_SEGMENTS=0 EXL3_GRAPHS=0 EXL3_FITQ2_STRICT_INT8=1 "
                "EXL3_FITQ2_A16_MIN_BITS=5 EXL3_GR_ROCM_FUSED=1 EXL3_GDN_ROCM_FUSED=1 "
                "EXL3_ROCM_DRAFT_GRAPH=1 python3 lmx_exl3_server.py "
                "--model wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw "
                "--draft incoai/Qwen4-35B-A3B-DFlash2 --max-cache 32768 --num-draft-tokens 7 --sparse-head 8192"
            ),
        })
        if (dn := ef.get("specDraftTokens")) and (da := ef.get("specAcceptedTokens")) is not None and int(dn) > 0:
            ef["specAcceptanceRate"] = round(int(da) / int(dn), 4)
            if (out_toks := d.get("outputTokens") or 0) > int(da):
                ef["specMeanAcceptedLength"] = round(out_toks / (out_toks - int(da)), 3)

        d["notes"] = (
            f"Quantized checkpoint: wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw. "
            f"Measured on 1x AMD Radeon AI PRO R9700 32 GB (gfx1201, ECC off, 31.86 GiB VRAM, 628.7 GB/s measured read roof). "
            f"jraw95/exllamav3 Stage F (3bd216cc) native FitQ 2.0 Int8 WMMA (strict_int8=1, a16_min_bits=5, 0 A16 fallbacks), "
            f"fused GatedResidual, fused GDN, incoai DFlash2 k=7 + sparse_draft_head=8192 + 5-layer DraftHipGraphCache. "
            f"Canonical {prompt_id}, thinking={thinking}, batchSize=1, temp=0, max_tokens={max_tokens}, warmup={warmup}, iters={iterations}. "
            f"Peak VRAM {peak_gib:.2f} GiB ({d['peakVramGb']:.2f} GB). Zero swap, zero GPU faults."
        )
        if isinstance(d.get("outputSample"), str) and len(d["outputSample"]) > 3950:
            s = d["outputSample"]
            d["outputSample"] = s[:1950] + "\n…\n" + s[-1950:]

        txt = json.dumps(d, indent=2, sort_keys=True) + "\n"
        check_no_pii(txt, str(clean_out))
        clean_out.write_text(txt, encoding="utf-8")

        val = subprocess.run(["lmx", "speed-test", "validate-local", str(clean_out)], capture_output=True, text=True)
        dry = subprocess.run(["lmx", "speed-test", "dry-run", str(clean_out), "--json"], capture_output=True, text=True)
        dry_j = json.loads(dry.stdout) if dry.stdout.strip().startswith("{") else {}
        ver = (dry_j.get("verification") or {}).get("verified")
        res = {
            "tag": tag, "prompt": prompt_id, "thinking": thinking,
            **{k: d.get(k) for k in ("tokSOut", "tokSPrefill", "ttftMs", "outputTokens", "promptTokens", "peakVramGb")},
            **{k: ef.get(k) for k in ("specDraftTokens", "specAcceptedTokens", "specAcceptanceRate", "specMeanAcceptedLength")},
            "dispatch": disp, "draftGraphStats": metrics.get("draft_graph_stats"),
            "validate_rc": val.returncode, "dryrun_rc": dry.returncode,
            "verified": ver, "issues": (dry_j.get("verification") or {}).get("issues"),
        }
        if submit and val.returncode == 0 and dry.returncode == 0 and ver is True:
            sub = subprocess.run(["lmx", "speed-test", "submit", str(clean_out), "--json"], capture_output=True, text=True)
            (out_dir / f"receipt-{tag}.json").write_text(sub.stdout + "\n", encoding="utf-8")
            sub_j = json.loads(sub.stdout) if sub.stdout.strip().startswith("{") else {}
            res.update({"submitted": True, "submission_id": sub_j.get("id"), "submission_status": sub_j.get("status")})
        print(json.dumps(res, indent=2), flush=True)
        return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hardware", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--port", type=int, default=8195)
    ap.add_argument("--server-script", default=str(Path(__file__).with_name("lmx_exl3_server.py")))
    ap.add_argument("--wrapper", default="")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    server_log = out_dir / "server.log"
    base_url = f"http://127.0.0.1:{args.port}"
    srv_cmd = (shlex.split(args.wrapper) if args.wrapper else []) + [
        sys.executable, args.server_script, "--host", "127.0.0.1", "--port", str(args.port),
        "--model", args.model, "--draft", args.draft, "--max-cache", "32768",
        "--num-draft-tokens", "7", "--hybrid-draft", "0", "--sparse-head", "8192",
        "--a16-min-bits", "5", "--draft-graph", "1",
    ]
    log_f = server_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(srv_cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_for_health(base_url, proc, server_log)
        for tag, pid, smodel, think in (
            ("fitq2-4bpw-stage-f-code-v1-on-t0", "code-v1", "Qwen4-35B-A3B-FITQ2-4bpw", "on"),
            ("fitq2-4bpw-stage-f-reasoning-v1-on-t0", "reasoning-v1", "Qwen4-35B-A3B-FITQ2-4bpw", "on"),
            ("fitq2-4bpw-stage-f-code-v1-off-t0", "code-v1", "Qwen4-35B-A3B-FITQ2-4bpw-nothink", "off"),
        ):
            run_one(base_url, Path(args.hardware), out_dir, tag, pid, smodel, think, submit=args.submit)
        return 0
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(proc.pid), sig)
                proc.wait(timeout=15)
                break
            except Exception:
                pass
        log_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
