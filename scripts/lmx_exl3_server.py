#!/usr/bin/env python3
"""Minimal low-overhead OpenAI-compatible SSE server for ExLlamaV3 FitQ 2.0 Stage F + DFlash2."""

from __future__ import annotations

import argparse
from collections import Counter
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import threading
import time
import uuid

import torch

from exllamav3 import Cache, Config, Generator, GreedySampler, Job, Model, Tokenizer
from exllamav3.modules.linear import Linear
from exllamav3.modules.quant.fitq2 import LinearFITQ2


THINK_END_ID = 248069  # </think>
STOP_IDS = [248044, 248046]  # <|endoftext|>, <|im_end|>


def read_vram_used_bytes(vram_sysfs: str | None) -> int:
    if vram_sysfs:
        try:
            return int(Path(vram_sysfs).read_text().strip())
        except Exception:
            pass
    return int(torch.cuda.memory_allocated(0))


def all_fitq2_inners(model: Model) -> list[LinearFITQ2]:
    out = []
    seen = set()

    def walk(m):
        if id(m) in seen:
            return
        seen.add(id(m))
        if isinstance(m, Linear) and isinstance(m.inner, LinearFITQ2):
            out.append(m.inner)
        for c in getattr(m, "modules", []):
            walk(c)

    for m in model.modules:
        walk(m)
    return out


def sum_dispatch(inners: list[LinearFITQ2]) -> dict[str, int]:
    c = Counter()
    for inn in inners:
        c.update(inn.dispatch_counts)
    return dict(c)


def format_qwen4_chat(messages: list[dict], enable_thinking: bool) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n")
    return "".join(parts)


def resolve_default_model() -> str:
    env_dir = os.environ.get("FITQ2_MODEL_DIR")
    if env_dir:
        return env_dir
    hub_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snaps = sorted(glob.glob(str(hub_root / "models--wrldsuksgo2mars--Qwen4-35B-A3B-FITQ2-4bpw/snapshots/*")))
    if snaps:
        return snaps[-1]
    raise RuntimeError("Pass --model <path> or set FITQ2_MODEL_DIR")


class StageFEngine:
    def __init__(self, args: argparse.Namespace):
        os.environ.setdefault("EXL3_EXPANDABLE_SEGMENTS", "0")
        os.environ.setdefault("EXL3_GRAPHS", "0")
        os.environ["EXL3_FITQ2_STRICT_INT8"] = "1"
        os.environ["EXL3_FITQ2_MODE"] = "int8"
        os.environ["EXL3_FITQ2_A16_MIN_BITS"] = str(args.a16_min_bits)
        os.environ["EXL3_GR_ROCM_FUSED"] = "1"
        os.environ["EXL3_GDN_ROCM_FUSED"] = "1"
        os.environ["EXL3_ROCM_DRAFT_GRAPH"] = "1" if args.draft_graph else "0"

        model_dir = args.model or resolve_default_model()
        draft_dir = args.draft or os.environ.get("FITQ2_DRAFT_DIR")
        if not draft_dir:
            raise RuntimeError("Pass --draft <path> or set FITQ2_DRAFT_DIR")

        t0 = time.perf_counter()
        self.cfg = Config.from_directory(model_dir)
        self.model = Model.from_config(self.cfg)
        self.dcfg = Config.from_directory(draft_dir)
        self.draft_model = Model.from_config(self.dcfg)

        max_hist = max(args.num_draft_tokens, args.hybrid_draft, 16)
        self.cache = Cache(self.model, max_num_tokens=args.max_cache, max_history=max_hist)
        self.draft_cache = Cache(self.draft_model, max_num_tokens=args.max_cache, max_history=max_hist)

        self.model.load(device="cuda:0", progressbar=False)
        self.draft_model.load(device="cuda:0", progressbar=False)
        self.draft_model.attach_to(self.model)
        self.tokenizer = Tokenizer.from_config(self.cfg)
        torch.cuda.synchronize()

        self.gen = Generator(
            model=self.model,
            cache=self.cache,
            tokenizer=self.tokenizer,
            max_batch_size=1,
            draft_model=self.draft_model,
            draft_cache=self.draft_cache,
            num_draft_tokens=args.num_draft_tokens,
            hybrid_draft_tokens=args.hybrid_draft,
            sparse_draft_head=args.sparse_head,
            record_draft_stats=True,
            recurrent_cache_size=67108864,
            disk_cache_size=0,
        )

        self.inners = all_fitq2_inners(self.model)
        self.lock = threading.Lock()
        self.req_counter = 0
        self.vram_sysfs = args.vram_sysfs
        self.peak_vram_bytes = read_vram_used_bytes(self.vram_sysfs)
        self.load_s = time.perf_counter() - t0
        self.last_stats: dict = {}
        self.args = args

        self._warmup()
        self.peak_vram_bytes = max(self.peak_vram_bytes, read_vram_used_bytes(self.vram_sysfs))
        print(
            f"[server] Ready in {self.load_s:.2f}s | ctx={args.max_cache} | "
            f"vram_used={self.peak_vram_bytes / (1024**3):.2f} GiB | "
            f"draft_graph={args.draft_graph} | k={args.num_draft_tokens} hybrid={args.hybrid_draft}",
            flush=True,
        )

    @torch.inference_mode()
    def _warmup(self):
        prompt = format_qwen4_chat([{"role": "user", "content": "Write a 5-line Python hello world."}], False)
        ids = self.tokenizer.encode(prompt, encode_special_tokens=True)
        job = Job(
            input_ids=ids,
            max_new_tokens=32,
            sampler=GreedySampler(),
            stop_conditions=STOP_IDS,
            cache_salt="warmup-0",
        )
        self.gen.enqueue(job)
        while self.gen.num_remaining_jobs():
            self.gen.iterate()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def stream_chat(
        self,
        messages: list[dict],
        model_name: str,
        max_tokens: int,
        enable_thinking: bool,
        emit_fn,
    ) -> dict:
        with self.lock:
            self.req_counter += 1
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            prompt = format_qwen4_chat(messages, enable_thinking)
            ids = self.tokenizer.encode(prompt, encode_special_tokens=True)
            prompt_n = int(ids.shape[-1])

            job = Job(
                input_ids=ids,
                max_new_tokens=max_tokens,
                sampler=GreedySampler(),
                stop_conditions=STOP_IDS,
                decode_special_tokens=False,
                cache_salt=f"req-{self.req_counter}-{uuid.uuid4().hex[:8]}",
            )
            self.gen.enqueue(job)

            in_thinking = enable_thinking
            gen_n = 0
            reasoning_n = 0
            t_start = time.perf_counter()
            t_first = None
            eos_res = None
            finish_reason = "length"

            while self.gen.num_remaining_jobs():
                for res in self.gen.iterate():
                    if res["stage"] != "streaming":
                        continue
                    tids_t = res.get("token_ids")
                    tids = tids_t.view(-1).tolist() if tids_t is not None else []
                    text = res.get("text", "")

                    if tids:
                        if t_first is None:
                            t_first = time.perf_counter()
                        gen_n += len(tids)

                        if in_thinking and THINK_END_ID in tids:
                            idx = tids.index(THINK_END_ID)
                            left = tids[:idx]
                            right = tids[idx + 1:]
                            reasoning_n += len(left)
                            if left:
                                left_txt = self.tokenizer.decode(torch.tensor(left, dtype=torch.long))
                                if isinstance(left_txt, list):
                                    left_txt = "".join(left_txt)
                                if left_txt:
                                    emit_fn({
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": {"reasoning_content": left_txt}, "finish_reason": None}],
                                    })
                            in_thinking = False
                            if right:
                                right_txt = self.tokenizer.decode(torch.tensor(right, dtype=torch.long))
                                if isinstance(right_txt, list):
                                    right_txt = "".join(right_txt)
                                if right_txt:
                                    emit_fn({
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": {"content": right_txt}, "finish_reason": None}],
                                    })
                        elif text:
                            if in_thinking:
                                reasoning_n += len(tids)
                                delta = {"reasoning_content": text}
                            else:
                                delta = {"content": text}
                            emit_fn({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            })
                        elif in_thinking:
                            reasoning_n += len(tids)
                    elif text:
                        if t_first is None:
                            t_first = time.perf_counter()
                        delta = {"reasoning_content": text} if in_thinking else {"content": text}
                        emit_fn({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        })

                    if res.get("eos"):
                        eos_res = res
                        reason = res.get("eos_reason", "")
                        finish_reason = "stop" if reason in ("stop_token", "stop_string") else "length"

            t_end = time.perf_counter()
            self.peak_vram_bytes = max(self.peak_vram_bytes, read_vram_used_bytes(self.vram_sysfs))

            prompt_ms = ((t_first or t_end) - t_start) * 1000.0
            decode_ms = max((t_end - (t_first or t_start)) * 1000.0, 1e-3)
            acc = int((eos_res or {}).get("accepted_draft_tokens", 0))
            rej = int((eos_res or {}).get("rejected_draft_tokens", 0))
            draft_n = acc + rej
            rounds = len(getattr(job, "draft_stats", None) or [])

            usage = {
                "prompt_tokens": prompt_n,
                "completion_tokens": gen_n,
                "total_tokens": prompt_n + gen_n,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": reasoning_n},
            }
            timings = {
                "prompt_n": prompt_n,
                "prompt_ms": round(prompt_ms, 3),
                "prompt_per_second": round(prompt_n / max(prompt_ms / 1000.0, 1e-6), 3),
                "predicted_n": gen_n,
                "predicted_ms": round(decode_ms, 3),
                "predicted_per_second": round(max(gen_n - 1, 1) / max(decode_ms / 1000.0, 1e-6), 3),
                "cache_n": 0,
                "draft_n": draft_n,
                "draft_n_accepted": acc,
            }

            emit_fn({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": usage,
                "timings": timings,
            })

            stats = {
                "req": self.req_counter,
                "model": model_name,
                "thinking": enable_thinking,
                "prompt_n": prompt_n,
                "gen_n": gen_n,
                "reasoning_n": reasoning_n,
                "prompt_ms": round(prompt_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "decode_tok_s": round(max(gen_n - 1, 1) / max(decode_ms / 1000.0, 1e-6), 2),
                "draft_n": draft_n,
                "accepted": acc,
                "rounds": rounds,
                "mean_acc_len": round(gen_n / max(rounds, 1), 3),
                "peak_vram_bytes": self.peak_vram_bytes,
            }
            self.last_stats = stats
            print(
                f"[req {self.req_counter}] model={model_name} think={enable_thinking} "
                f"pp={prompt_n} ({prompt_ms:.1f}ms) out={gen_n} ({stats['decode_tok_s']:.1f} tok/s) "
                f"acc={acc}/{draft_n} rounds={rounds} mal={stats['mean_acc_len']:.3f}",
                flush=True,
            )
            return stats

    def get_metrics(self) -> dict:
        self.peak_vram_bytes = max(self.peak_vram_bytes, read_vram_used_bytes(self.vram_sysfs))
        dg_cache = getattr(self.draft_model, "_draft_hip_graph_cache", None)
        dg_stats = None
        if dg_cache is not None and hasattr(dg_cache, "stats"):
            st = dg_cache.stats
            dg_stats = st() if callable(st) else dict(st)
        return {
            "peak_vram_bytes": self.peak_vram_bytes,
            "peak_vram_gib": round(self.peak_vram_bytes / (1024.0 ** 3), 4),
            "dispatch": sum_dispatch(self.inners),
            "draft_graph_stats": dg_stats,
            "last_request": self.last_stats,
            "context_length": self.args.max_cache,
        }


class NoDelayHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def finish_request(self, request, client_address):
        try:
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        super().finish_request(request, client_address)


def make_handler(engine: StageFEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {"id": "Qwen4-35B-A3B-FITQ2-4bpw", "object": "model", "created": now, "owned_by": "exllamav3"},
                        {"id": "Qwen4-35B-A3B-FITQ2-4bpw-nothink", "object": "model", "created": now, "owned_by": "exllamav3"},
                    ],
                })
            elif self.path == "/metrics":
                self._send_json(200, engine.get_metrics())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            model_name = body.get("model", "Qwen4-35B-A3B-FITQ2-4bpw")
            messages = body.get("messages", [])
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1536)
            stream = bool(body.get("stream", False))

            ctk = body.get("chat_template_kwargs") or {}
            if "enable_thinking" in ctk:
                enable_thinking = bool(ctk["enable_thinking"])
            elif model_name.endswith("-nothink"):
                enable_thinking = False
            else:
                enable_thinking = True

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(chunk: dict):
                    payload = f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()

                engine.stream_chat(messages, model_name, max_tokens, enable_thinking, emit)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
            else:
                content_parts = []
                reasoning_parts = []
                final_chunk = {}

                def collect(chunk: dict):
                    nonlocal final_chunk
                    final_chunk = chunk
                    d = chunk["choices"][0]["delta"]
                    if "content" in d:
                        content_parts.append(d["content"])
                    if "reasoning_content" in d:
                        reasoning_parts.append(d["reasoning_content"])

                engine.stream_chat(messages, model_name, max_tokens, enable_thinking, collect)
                msg = {"role": "assistant", "content": "".join(content_parts)}
                if reasoning_parts:
                    msg["reasoning_content"] = "".join(reasoning_parts)
                self._send_json(200, {
                    "id": final_chunk.get("id", "chatcmpl"),
                    "object": "chat.completion",
                    "created": final_chunk.get("created", int(time.time())),
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": final_chunk["choices"][0]["finish_reason"]}],
                    "usage": final_chunk.get("usage", {}),
                    "timings": final_chunk.get("timings", {}),
                })

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8195)
    parser.add_argument("--model", default=None)
    parser.add_argument("--draft", default=None)
    parser.add_argument("--max-cache", type=int, default=32768)
    parser.add_argument("--num-draft-tokens", type=int, default=7)
    parser.add_argument("--hybrid-draft", type=int, default=0)
    parser.add_argument("--sparse-head", type=int, default=8192)
    parser.add_argument("--a16-min-bits", type=int, default=5)
    parser.add_argument("--draft-graph", type=int, default=1)
    parser.add_argument("--vram-sysfs", default="/sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used")
    args = parser.parse_args()

    engine = StageFEngine(args)
    srv = NoDelayHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[server] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
