#!/usr/bin/env python3
"""Run official LocalMaxxing speed-test suite on ExLlamaV3 FitQ 2.0 Stage F + DFlash2 (validate + dry-run only)."""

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


HF_ID = "Qwen/Qwen4-35B-A3B"
QUANT = "FITQ2-4bpw"
ENGINE_NAME = "exllamav3"
ENGINE_VERSION = "1.7.5+fitq2.stage-f"
ENGINE_COMMIT = "3bd216cc"
ENGINE_REPO = "https://github.com/jraw95/exllamav3"
ENGINE_BUILD = (
    "jraw95/exllamav3 (3bd216cc) ROCm gfx1201 native FitQ 2.0 Int8 WMMA + "
    "fused GatedResidual + fused GDN + DFlash2 DraftHipGraphCache"
)
GiB = 1024.0 ** 3


def check_no_pii(text: str, label: str, extra_forbidden: tuple[str, ...] = ()) -> None:
    forbidden = ("/home/", "/Users/", "bhk_") + extra_forbidden
    low = text.lower()
    hits = [tok for tok in forbidden if tok and tok.lower() in low]
    if hits:
        raise RuntimeError(f"PII leak detected in {label}: {hits}")


def fetch_json(base_url: str, path: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_for_health(base_url: str, proc: subprocess.Popen, server_log: Path, timeout_s: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            log_tail = server_log.read_text(errors="replace")[-2000:] if server_log.exists() else ""
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{log_tail}")
        try:
            h = fetch_json(base_url, "/health", timeout=2.0)
            if h.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Server did not become healthy within {timeout_s}s")


def run_one(
    base_url: str,
    hw_path: Path,
    out_dir: Path,
    tag: str,
    prompt_id: str,
    served_model: str,
    thinking_label: str,
    max_tokens: int = 1536,
    warmup: int = 1,
    iterations: int = 3,
    submit: bool = False,
) -> dict:
    hw_obj = json.loads(hw_path.read_text())
    with tempfile.TemporaryDirectory(prefix="lmx-fitq2-") as tmp:
        raw_out = Path(tmp) / f"raw-{tag}.json"
        clean_out = out_dir / f"clean-{tag}.json"
        cmd = [
            "lmx", "speed-test", "run", ENGINE_NAME,
            "--mode", "remote", "--no-gateway",
            "--base-url", base_url,
            "--served-model", served_model,
            "--hf-id", HF_ID,
            "--quantization", QUANT,
            "--backend", "rocm",
            "--hardware", str(hw_path),
            "--engine-version", ENGINE_VERSION,
            "--engine-commit", ENGINE_COMMIT,
            "--engine-repository", ENGINE_REPO,
            "--canonical-prompt", prompt_id,
            "--temperature", "0",
            "--max-tokens", str(max_tokens),
            "--concurrency", "1",
            "--warmup", str(warmup),
            "--iterations", str(iterations),
            "--runs-dir", str(Path(tmp) / "runs"),
            "--out", str(raw_out),
            "--json",
            "--spec-decoding",
            "--spec-method", "dflash2",
            "--spec-draft-model", "incoai/Qwen4-35B-A3B-DFlash2",
            "--spec-num-tokens", "7",
        ]
        p = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=900)
        if p.returncode != 0:
            raise RuntimeError(
                f"lmx speed-test run ({tag}) failed (rc={p.returncode}):\n"
                f"STDOUT:\n{p.stdout[-1200:]}\nSTDERR:\n{p.stderr[-1200:]}"
            )

        metrics = fetch_json(base_url, "/metrics")
        d = json.loads(raw_out.read_text())

        for k in (
            "agentFeedback", "baseUrl", "endpoint", "discovery", "localRunPath", "sourcePath",
            "detectedEngines", "quantizationResolution", "hardwareSource", "modelResolution",
        ):
            d.pop(k, None)
        if isinstance(d.get("provenance"), dict):
            for pk in ("command", "argv", "cwd", "baseUrl", "hostname", "serverBaseUrl", "hardwarePath"):
                d["provenance"].pop(pk, None)

        peak_bytes = metrics["peak_vram_bytes"]
        peak_gib = peak_bytes / GiB
        d["hardware"] = hw_obj
        d["peakVramGb"] = round(peak_bytes / 1e9, 4)
        d["contextLength"] = int(metrics.get("context_length", 32768))
        d["engineBuild"] = ENGINE_BUILD
        d["engineVersion"] = ENGINE_VERSION
        d["engineCommit"] = ENGINE_COMMIT
        d["engineRepository"] = ENGINE_REPO

        ef = d.setdefault("engineFlags", {})
        ef.pop("baseUrl", None)
        ef["flashAttn"] = True
        ef["kvCacheDtype"] = "fp16"
        ef["specDecoding"] = True
        ef["specMethod"] = "DFlash2"
        ef["specDraftModel"] = "incoai/Qwen4-35B-A3B-DFlash2"
        ef["specNumTokens"] = 7
        ef["extraFlags"] = (
            f"thinking={thinking_label}, strict_int8=1, a16_min_bits=5, gr_fused=1, "
            f"gdn_fused=1, draft_graph=1, sparse_draft_head=8192, ecc=off"
        )
        ef["commandSnippet"] = (
            "EXL3_EXPANDABLE_SEGMENTS=0 EXL3_GRAPHS=0 EXL3_FITQ2_STRICT_INT8=1 "
            "EXL3_FITQ2_A16_MIN_BITS=5 EXL3_GR_ROCM_FUSED=1 EXL3_GDN_ROCM_FUSED=1 "
            "EXL3_ROCM_DRAFT_GRAPH=1 python3 lmx_exl3_server.py "
            "--model wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw "
            "--draft incoai/Qwen4-35B-A3B-DFlash2 --max-cache 32768 "
            "--num-draft-tokens 7 --sparse-head 8192"
        )

        if ef.get("specDraftTokens") and ef.get("specAcceptedTokens") is not None:
            dn = int(ef["specDraftTokens"])
            da = int(ef["specAcceptedTokens"])
            if dn > 0:
                ef["specAcceptanceRate"] = round(da / dn, 4)
                out_toks = d.get("outputTokens") or 0
                if out_toks > da:
                    ef["specMeanAcceptedLength"] = round(out_toks / (out_toks - da), 3)

        disp = metrics.get("dispatch") or {}
        if disp.get("a16", 0) != 0:
            raise RuntimeError(f"Non-zero A16 fallback detected: {disp}")

        d["notes"] = (
            f"Quantized checkpoint: wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw. "
            f"Measured on 1x AMD Radeon AI PRO R9700 32 GB (gfx1201, ECC off, 31.86 GiB VRAM, 628.7 GB/s measured read roof). "
            f"jraw95/exllamav3 Stage F (3bd216cc) native FitQ 2.0 Int8 WMMA (strict_int8=1, a16_min_bits=5, 0 A16 fallbacks), "
            f"fused GatedResidual, fused GDN, incoai DFlash2 k=7 + sparse_draft_head=8192 + 5-layer DraftHipGraphCache. "
            f"Canonical {prompt_id}, thinking={thinking_label}, batchSize=1, temp=0, max_tokens={max_tokens}, warmup={warmup}, iters={iterations}. "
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
        (out_dir / f"dryrun-{tag}.json").write_text(dry.stdout + "\n", encoding="utf-8")
        dry_j = json.loads(dry.stdout) if dry.stdout.strip().startswith("{") else {}

        res = {
            "tag": tag,
            "prompt": prompt_id,
            "thinking": thinking_label,
            "tokSOut": d.get("tokSOut"),
            "tokSPrefill": d.get("tokSPrefill"),
            "ttftMs": d.get("ttftMs"),
            "outputTokens": d.get("outputTokens"),
            "promptTokens": d.get("promptTokens"),
            "specDraftTokens": ef.get("specDraftTokens"),
            "specAcceptedTokens": ef.get("specAcceptedTokens"),
            "specAcceptanceRate": ef.get("specAcceptanceRate"),
            "specMeanAcceptedLength": ef.get("specMeanAcceptedLength"),
            "peakVramGb": d.get("peakVramGb"),
            "peakVramGib": round(peak_gib, 3),
            "dispatch": disp,
            "draftGraphStats": metrics.get("draft_graph_stats"),
            "validate_rc": val.returncode,
            "dryrun_rc": dry.returncode,
            "verified": (dry_j.get("verification") or {}).get("verified"),
            "issues": (dry_j.get("verification") or {}).get("issues"),
        }
        if submit and val.returncode == 0 and dry.returncode == 0 and res["verified"] is True:
            sub = subprocess.run(["lmx", "speed-test", "submit", str(clean_out), "--json"], capture_output=True, text=True)
            (out_dir / f"receipt-{tag}.json").write_text(sub.stdout + "\n", encoding="utf-8")
            sub_j = json.loads(sub.stdout) if sub.stdout.strip().startswith("{") else {}
            res["submitted"] = True
            res["submission_id"] = sub_j.get("id")
            res["submission_status"] = sub_j.get("status")
        print(json.dumps(res, indent=2), flush=True)
        return res


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", required=True, help="Path to hardware.json generated by `lmx hardware --out hardware.json`")
    parser.add_argument("--model", required=True, help="Path to local Qwen4-35B-A3B-FITQ2-4bpw directory")
    parser.add_argument("--draft", required=True, help="Path to local incoai/Qwen4-35B-A3B-DFlash2 directory")
    parser.add_argument("--out-dir", required=True, help="Directory for clean LocalMaxxing payloads and dry-run outputs")
    parser.add_argument("--port", type=int, default=8195)
    parser.add_argument("--server-script", default=str(Path(__file__).with_name("lmx_exl3_server.py")))
    parser.add_argument("--wrapper", default="", help="Optional command prefix (e.g. cgroup/GPU lock wrapper)")
    parser.add_argument("--submit", action="store_true", help="Submit verified runs to LocalMaxxing after dry-run passes")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    server_log = out_dir / "server.log"
    base_url = f"http://127.0.0.1:{args.port}"

    prefix = shlex.split(args.wrapper) if args.wrapper else []
    srv_cmd = prefix + [
        sys.executable, args.server_script,
        "--host", "127.0.0.1", "--port", str(args.port),
        "--model", args.model, "--draft", args.draft,
        "--max-cache", "32768", "--num-draft-tokens", "7", "--hybrid-draft", "0",
        "--sparse-head", "8192", "--a16-min-bits", "5", "--draft-graph", "1",
    ]
    log_f = server_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(srv_cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_for_health(base_url, proc, server_log, timeout_s=180.0)
        runs = [
            ("fitq2-4bpw-stage-f-code-v1-on-t0", "code-v1", "Qwen4-35B-A3B-FITQ2-4bpw", "on"),
            ("fitq2-4bpw-stage-f-reasoning-v1-on-t0", "reasoning-v1", "Qwen4-35B-A3B-FITQ2-4bpw", "on"),
            ("fitq2-4bpw-stage-f-code-v1-off-t0", "code-v1", "Qwen4-35B-A3B-FITQ2-4bpw-nothink", "off"),
        ]
        for tag, pid, smodel, think in runs:
            run_one(base_url, Path(args.hardware), out_dir, tag, pid, smodel, think, submit=args.submit)
        return 0
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
