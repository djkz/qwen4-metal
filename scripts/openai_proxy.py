#!/usr/bin/env python3
"""Shared OpenAI /v1/chat/completions proxy for native Rust + Metal 4 engines (`muse-metal`, `qwen4-metal`).

Reads `tokenizer.chat_template` verbatim from the target GGUF, renders prompts via Jinja2,
forwards token IDs to the Rust engine's `/tokenize`, `/detokenize`, `/generate` RPC server,
and parses model-native reasoning + tool calls (Muse `<atem:function_calls>` and Qwen4 `<tool_call>`).
"""
from __future__ import annotations

import argparse
import datetime
import html
import json
import mmap
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import jinja2


def read_gguf_chat_meta(path: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            magic, _ver, _nt, n_kv = struct.unpack_from("<4sIQQ", mm, 0)
            assert magic == b"GGUF", f"not GGUF: {path}"
            off = 24

            def rstr(o: int) -> tuple[str, int]:
                (n,) = struct.unpack_from("<Q", mm, o)
                o += 8
                return mm[o : o + n].decode("utf-8", errors="replace"), o + n

            def skip_val(t: int, o: int) -> int:
                if t in (0, 1, 7): return o + 1
                if t in (2, 3): return o + 2
                if t in (4, 5, 6): return o + 4
                if t in (10, 11, 12): return o + 8
                if t == 8:
                    _, o = rstr(o)
                    return o
                if t == 9:
                    et, cnt = struct.unpack_from("<IQ", mm, o)
                    o += 12
                    if et in (0, 1, 7): return o + cnt
                    if et in (2, 3): return o + 2 * cnt
                    if et in (4, 5, 6): return o + 4 * cnt
                    if et in (10, 11, 12): return o + 8 * cnt
                    for _ in range(cnt):
                        o = skip_val(et, o)
                    return o
                raise ValueError(f"bad gguf type {t}")

            want = {
                "tokenizer.chat_template",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.eot_token_id",
                "general.architecture",
            }
            tokens_arr_off = None
            for _ in range(n_kv):
                k, off = rstr(off)
                (t,) = struct.unpack_from("<I", mm, off)
                off += 4
                if k == "tokenizer.ggml.tokens" and t == 9:
                    tokens_arr_off = off
                    off = skip_val(t, off)
                elif k in want:
                    if t == 8:
                        v, off = rstr(off)
                        out[k] = v
                    elif t in (4, 5, 10, 11):
                        fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[t]
                        (v,) = struct.unpack_from(fmt, mm, off)
                        off += struct.calcsize(fmt)
                        out[k] = v
                    else:
                        off = skip_val(t, off)
                else:
                    off = skip_val(t, off)

            bos_id = out.get("tokenizer.ggml.bos_token_id")
            eos_id = out.get("tokenizer.ggml.eos_token_id")
            if tokens_arr_off is not None and (bos_id is not None or eos_id is not None):
                _et, cnt = struct.unpack_from("<IQ", mm, tokens_arr_off)
                o = tokens_arr_off + 12
                for idx in range(cnt):
                    s, o = rstr(o)
                    if idx == bos_id:
                        out["bos_token"] = s
                    if idx == eos_id:
                        out["eos_token"] = s
        finally:
            mm.close()
    return out


def compile_chat_template(tpl_src: str) -> jinja2.Template:
    # Strip HF-only {% generation %} / {% endgeneration %} tags
    cleaned = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_src)
    env = jinja2.Environment(
        trim_blocks=False,
        lstrip_blocks=False,
        keep_trailing_newline=True,
    )

    def _raise_exc(msg: str) -> None:
        raise ValueError(msg)

    _session_now = datetime.datetime.now()

    def _strftime_now(fmt: str) -> str:
        return _session_now.strftime(fmt)

    env.globals["raise_exception"] = _raise_exc
    env.globals["strftime_now"] = _strftime_now
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    env.filters["items"] = lambda d: d.items()
    return env.from_string(cleaned)


def normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm = []
    for m in messages:
        mc = dict(m)
        if mc.get("tool_calls"):
            tcs = []
            for tc in mc["tool_calls"]:
                tcc = dict(tc)
                fn = dict(tcc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except Exception:
                        fn["arguments"] = {"_raw": args}
                elif args is None:
                    fn["arguments"] = {}
                tcc["function"] = fn
                tcs.append(tcc)
            mc["tool_calls"] = tcs
        norm.append(mc)
    return norm


_ATEM_BLOCK_RE = re.compile(
    r"<atem:function_calls>\s*(.*?)\s*</atem:function_calls>",
    re.DOTALL,
)
_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)">\s*(.*?)\s*</atem:invoke>',
    re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>',
    re.DOTALL,
)
_Q4_TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_Q4_FN_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_Q4_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)


def _coerce_param(val: str, schema_prop: dict[str, Any] | None) -> Any:
    if not schema_prop:
        return val
    t = schema_prop.get("type")
    if t == "integer":
        try:
            return int(val.strip())
        except Exception:
            return val
    if t == "number":
        try:
            return float(val.strip())
        except Exception:
            return val
    if t == "boolean":
        s = val.strip().lower()
        if s == "true": return True
        if s == "false": return False
        return val
    if t in ("object", "array"):
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


def parse_muse_output(text: str, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    # Strip trailing stop tokens
    text = re.sub(r"(?:<\|eot\|>|<\|end_of_text\|>)\s*$", "", text)
    # Output starts after `<|start|>assistant`, so first sub-message begins with ` to=...<|message|>`
    raw = text if text.startswith("<|start|>assistant") else ("<|start|>assistant" + text)
    chunks = re.split(r"<\|eom\|>|<\|eot\|>", raw)

    tool_schemas: dict[str, dict[str, Any]] = {}
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) else None
        if fn and fn.get("name"):
            tool_schemas[fn["name"]] = (fn.get("parameters") or {}).get("properties") or {}

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for ch in chunks:
        ch = ch.strip()
        if not ch:
            continue
        m = re.match(r"^(?:<\|start\|>assistant\s*)?(?:to=([^\n<]+))?<\|message\|>(.*)$", ch, re.DOTALL)
        if not m:
            content_parts.append(ch)
            continue
        recipient = (m.group(1) or "user").strip()
        body = m.group(2)
        if recipient == "self":
            reasoning_parts.append(body)
        elif recipient not in ("user", "commentary") and tool_schemas and (bm := _ATEM_BLOCK_RE.search(body)):
            matched_any = False
            for im in _ATEM_INVOKE_RE.finditer(bm.group(1)):
                fname = html.unescape(im.group(1))
                if recipient != "tool" and recipient != fname and not recipient.endswith("." + fname):
                    continue
                inner = im.group(2)
                props = tool_schemas.get(fname, {})
                args: dict[str, Any] = {}
                for pm in _ATEM_PARAM_RE.finditer(inner):
                    pname = html.unescape(pm.group(1))
                    pval = pm.group(2)
                    args[pname] = _coerce_param(pval, props.get(pname))
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fname, "arguments": json.dumps(args, ensure_ascii=False)},
                })
                matched_any = True
            if not matched_any:
                content_parts.append(body)
        else:
            content_parts.append(body)

    msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(content_parts) if content_parts else ""}
    if reasoning_parts:
        msg["reasoning_content"] = "\n".join(reasoning_parts)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def parse_qwen4_output(text: str, tools: list[dict[str, Any]] | None, thinking_open: bool = False) -> dict[str, Any]:
    text = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", text)
    tool_schemas: dict[str, dict[str, Any]] = {}
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) else None
        if fn and fn.get("name"):
            tool_schemas[fn["name"]] = (fn.get("parameters") or {}).get("properties") or {}

    reasoning = ""
    if thinking_open:
        if "</think>" in text:
            idx = text.find("</think>")
            reasoning = text[:idx].strip()
            rest = text[idx + len("</think>"):]
        elif "<tool_call>" not in text:
            reasoning = text.strip()
            rest = ""
        else:
            rest = text
    else:
        tm = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
        if tm:
            reasoning = tm.group(1).strip()
            rest = text[tm.end():]
        elif "</think>" in text:
            idx = text.find("</think>")
            reasoning = text[:idx].strip()
            rest = text[idx + len("</think>"):]
        elif text.startswith("<think>"):
            reasoning = text[len("<think>"):].strip()
            rest = ""
        else:
            rest = text

    tool_calls: list[dict[str, Any]] = []
    if tool_schemas:
        for bm in _Q4_TOOL_RE.finditer(rest):
            inner = bm.group(1).strip()
            fm = _Q4_FN_RE.search(inner)
            if fm:
                fname = fm.group(1).strip()
                props = tool_schemas.get(fname, {})
                args: dict[str, Any] = {}
                for pm in _Q4_PARAM_RE.finditer(fm.group(2)):
                    pname = pm.group(1).strip()
                    pval = pm.group(2)
                    if pval.startswith("\n"): pval = pval[1:]
                    if pval.endswith("\n"): pval = pval[:-1]
                    args[pname] = _coerce_param(pval, props.get(pname))
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fname, "arguments": json.dumps(args, ensure_ascii=False)},
                })
            else:
                try:
                    obj = json.loads(inner)
                    fname = obj.get("name", "")
                    if fname:
                        args = obj.get("arguments") or {}
                        tool_calls.append({
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": fname, "arguments": json.dumps(args, ensure_ascii=False)},
                        })
                except Exception:
                    pass
    content = _Q4_TOOL_RE.sub("", rest).strip() if tool_calls else rest.strip()
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def rpc_post(backend_port: int, path: str, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{backend_port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="Path to native Rust engine binary")
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", default="")
    ap.add_argument("--port", type=int, default=9931)
    ap.add_argument("--backend-port", type=int, default=0)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--model-family", default="muse", choices=["muse", "qwen4"])
    ap.add_argument("--adaptive-k", action="store_true")
    ap.add_argument("--draft-k", type=int, default=None)
    ap.add_argument("--think-alpha", type=float, default=None)
    args = ap.parse_args()

    backend_port = args.backend_port or (args.port + 100)
    meta = read_gguf_chat_meta(args.model)
    tpl = compile_chat_template(meta["tokenizer.chat_template"])
    bos_token = meta.get("bos_token", "<|begin_of_text|>")
    eos_token = meta.get("eos_token", "<|end_of_text|>")
    stop_tokens = sorted({
        int(meta[k]) for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id") if k in meta
    }) or ([248046, 248044] if args.model_family == "qwen4" else [200001, 200008])

    cmd = [args.engine, "-m", args.model, "--serve", "--port", str(backend_port)]
    if args.draft:
        cmd += ["-md", args.draft]
    if args.adaptive_k:
        cmd += ["--adaptive-k"]
    if args.draft_k is not None:
        cmd += ["--draft-k", str(args.draft_k)]
    if args.think_alpha is not None:
        cmd += ["--think-alpha", str(args.think_alpha)]
    proc = subprocess.Popen(cmd, stdout=sys.stderr, stderr=sys.stderr, start_new_session=True)

    def _cleanup(*_a: Any) -> None:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass

    signal.signal(signal.SIGTERM, lambda s, f: (_cleanup(), sys.exit(0)))
    signal.signal(signal.SIGINT, lambda s, f: (_cleanup(), sys.exit(0)))

    # Wait for Rust backend health
    t0 = time.monotonic()
    while time.monotonic() - t0 < 120.0:
        if proc.poll() is not None:
            raise RuntimeError(f"Rust engine exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{backend_port}/health", timeout=2.0) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.2)
    else:
        _cleanup()
        raise RuntimeError("Rust engine did not become healthy")

    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": os.path.basename(args.model), "object": "model"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            messages = normalize_messages_for_template(req.get("messages") or [])
            tools = req.get("tools")
            effort = req.get("reasoning_effort") or args.reasoning_effort
            prompt_text = tpl.render(
                messages=messages,
                tools=tools,
                add_generation_prompt=True,
                bos_token=bos_token,
                eos_token=eos_token,
                reasoning_effort=effort,
            )
            with lock:
                tok_res = rpc_post(backend_port, "/tokenize", {"text": prompt_text})
                prompt_ids = tok_res["tokens"]
                gen_req = {
                    "tokens": prompt_ids,
                    "temperature": float(req.get("temperature", 0.0)),
                    "top_p": float(req.get("top_p", 0.95)),
                    "top_k": int(req.get("top_k", 64)),
                    "min_p": float(req.get("min_p", 0.05)),
                    "seed": int(req.get("seed", 42)),
                    "stop_tokens": stop_tokens,
                }
                if req.get("max_tokens") is not None:
                    gen_req["max_tokens"] = int(req["max_tokens"])
                gen_res = rpc_post(backend_port, "/generate", gen_req)
                if "error" in gen_res:
                    self._send_json(400, gen_res)
                    return
                detok_res = rpc_post(backend_port, "/detokenize", {"tokens": gen_res["tokens"]})
                out_text = detok_res["text"]

            thinking_open = prompt_text.rstrip().endswith("<think>")
            msg = parse_qwen4_output(out_text, tools, thinking_open=thinking_open) if args.model_family == "qwen4" else parse_muse_output(out_text, tools)
            finish_reason = "tool_calls" if msg.get("tool_calls") else gen_res.get("finish_reason", "stop")
            dec_ms = float(gen_res.get("decode_ms") or 0.0)
            comp_toks = int(gen_res.get("completion_tokens") or 0)
            tps = (comp_toks / (dec_ms / 1000.0)) if dec_ms > 0 else 0.0
            self._send_json(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.get("model", os.path.basename(args.model)),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": int(gen_res.get("prompt_tokens") or len(prompt_ids)),
                    "completion_tokens": comp_toks,
                    "total_tokens": int(gen_res.get("prompt_tokens") or len(prompt_ids)) + comp_toks,
                },
                "timings": {
                    "prompt_ms": float(gen_res.get("prefill_ms") or 0.0),
                    "predicted_ms": dec_ms,
                    "predicted_per_second": round(tps, 2),
                    "cached_tokens": int(gen_res.get("cached_tokens") or 0),
                    "mean_acc": float(gen_res.get("mean_acc") or 0.0),
                },
            })

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[openai-proxy] listening on http://127.0.0.1:{args.port} -> backend :{backend_port}", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    finally:
        _cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
