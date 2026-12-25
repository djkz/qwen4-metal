# qwen4-metal · Qwen4-35B-A3B (Rust + Metal 4)

**`87.4 t/s` live avg · `106 t/s` peak (`+1.19 ms` flat `0→160K`) · `-7 GiB` RAM vs. `llama.cpp` · 1M KV**

| Engine | DeepSWE (9 repos) | Score | C1 Clock | Avg / Peak Speed | RAM |
|---|---|---:|---:|---:|---:|
| **`qwen4-metal` v4** *(this repo)* | 🟩 🟨 🟩 · · · · · · | **2/3** *(C2–C3 running)* | **49m 22s** | **87 / 106 t/s** (flat 210K) | **27 GiB** |
| [`muse-metal` v4](https://github.com/djkz/muse-metal) | 🟩 🟨 🟩 🟩 🟩 🟨 🟩 🟩 🟩 | **7/9** | 53m 00s | 70 / 78 t/s (1.92×) | 25 GiB |
| [`erisinky` 4L](https://github.com/djkz/erisinky) *(bare)* | 🟩 🟥 🟥 · · · 🟨 🟨 · | 1/5 | — | 66 / 117 t/s | 25 GiB |

`🟩` Pass · `🟨` >=80% near-miss · `🟥` <80%/abort · `·` unrun · *ofetch, fastapi, obsidian, textual, prom, dynamo, bandit, happydom, httpx*

> **Wall-clock note:** On Cohort 1, `qwen4-metal` (**`49m 22s`**, `87.4 t/s`, `208.8K` gen tok) and 30B dense `muse-metal` (**`53m 00s`**, `69.3 t/s`, `133.8K` gen tok) finish within `3m 38s` of each other because Muse burns `36%` fewer tokens.

> **Metal 4 Engines:** [`djkz/muse-metal`](https://github.com/djkz/muse-metal) (`7/9` DeepSWE, `70–78 t/s`) · [`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal) (`87–106 t/s`) · [`djkz/erisinky`](https://github.com/djkz/erisinky) (`90.2%` LongMemEval-S, `53–117 t/s`) · [`djkz/inkarus`](https://github.com/djkz/inkarus) (harness)

### Same-Machine M5 Max Speed Ladder vs. `llama.cpp-head` (`UD-Q4_K_XL` + DFlash-2 `K=3`)

| Engine Version | `M=4` Verify | C1 Wall Clock | Live Decode Avg | Key Win |
|---|---:|---:|---:|---|
| **`llama.cpp-head` (frozen ref)** | `20.82 ms/rnd` | `39m 35s` *(2/3, 4,398/4,403)* | `95.1 t/s` | Reference (`34 GiB` split) |
| **`qwen4-metal` v1** *(Pure Rust port)* | `34.7 ms/rnd` | — | `59–67 t/s` | `-10.73 GiB` GPU RAM (CPU-mmap PLE) |
| **`qwen4-metal` v2** *(Metal 4 NA Grouped MoE + GQA-8 QSA)* | `26.10 ms/rnd` | `60m 07s` *(**3/3**, 4,403/4,403)* | `76.1 t/s` | `3.8×` prefill (`1,630 t/s`), `2.55×` turn-2 cache |
| **`qwen4-metal` v3** *(Causal `b_eff=4` + `M=2..8` Dedup MoE)* | `19.05 ms` target | — *(133K A/B: `75.3 t/s`)* | `~80–86 t/s` | `-3.23 ms/round`, zero-spill `dot_exp_dev_c<1..4>` |
| **`qwen4-metal` v4** *(`-356` barriers + `4×` `Q6_K` + fused HC/GDN/MoE)* | **`16.32 ms` target** (`11.03 ms` `M=1`) | **`49m 22s`** *(2/3, 4,398/4,403)* | **`87.4 t/s`** (`83–91 t/s`, `106` pk) | **`-10m 45s` vs v2**, `0` cache flushes, `47/47` exact vs `llama-server` @ `33.7K` |

> **Parity & Memory:** Verified `47/47` consecutive greedy tokens bit-identical to `llama-server` on a frozen `33.7K`-token `fastapi` turn (`90.0 t/s` vs. `83.6 t/s`) and exact `4,398/4,403` (`99.89%`) Cohort 1 parity (`ofetch` `60/60` @ `91.2 t/s`, `fastapi` `38/43 + 3,134/3,134` @ `88.0 t/s`, `obsidian` `1,166/1,166` @ `82.9 t/s`) with **`0` cold KV flushes** and **`-7 GiB` lower RAM** (`27 GiB` vs. `34 GiB`). Clean Cohort 2 & Cohort 3 holdouts are running now.

---

## 2. Engine Changes vs. `llama.cpp`

| # | Lever | Measured Effect |
|---:|---|---|
| **1** | **Pure CPU-mmap Shard-2 PLE (`per_layer_token_embd.weight`)** | Saves **`10.73 GiB` GPU RAM** (`~3 us/tok` XOR n-gram IQ4_NL lookup directly into GPU staging) — keeps entire 35B model + 1M lazy KV inside `~27 GiB` |
| **2** | **`-356` GPU Barriers Cut per Forward Pass (`984 → 628`)** | Fused `k_q4_hc_combine_norm` (`-40`), `k_q4_moe_reduce_hc_combine_norm` (`-79`), concurrent `k_q4_hc_tap` (`-5`), fused GDN L2-norm + `float4` SSM (`-30`), fused `hc_post` SiLU/inject (`-81`), fused `k_q4_hc_up_mix_t<1..8>` (`-81`), fused `k_q4_moe_router_topk_group` (`-40`) |
| **3** | **`4×` Vectorized `Q6_K` (`dot_q6_k_m` / `dev` / `dev_c`)** | `packed_uchar4`/`float4` 32-lane bijective partition cuts weight & activation loads `4×` across the `248K` LM head & MoE `ffn_down_exps` (`M=1: 11.03 ms`, `M=4: 16.32 ms`, `max_diff=0.000000`) |
| **4** | **Compacted `M=2..8` Dedup MoE + `M>8` Metal 4 NA Grouped MoE** | Zero-spill `dot_exp_dev_c<1..4>` for `M=4` verify (reading each shared expert once) + `NRB=32`, `sa=8 KiB` `FP16×FP16` `matmul2d` grouped MoE for `MAX_BATCH=512` prefill (`1,630 t/s`) |
| **5** | **9-Slot Circular-Ring Rollback + 1-Slot Turn-Start Checkpoint (`~75 MiB`)** | Instant `O(1)` rollback across 30 GDN SSM states & PLE (`max_diff=0.000000`) + `~0.2 ms` turn-start restore eliminating cold KV flushes (`0` flushes across all C1 turns) |
| **6** | **GQA-8 Shared-KV QSA Top-512 + 4-Pass MSB Radix Top-K** | `8×` less KV DRAM traffic on QSA sparse attention + `8`-token `pk`-reuse indexer scoring (flat `+1.2 ms` from `0K → 160K`) |
| **7** | **Causal `b_eff = K+1 = 4` DFlash-2 + GQA Split-K + SWA `skip_prefill`** | Cuts draft latency `7.01 → 2.58 ms` with exact `K`-elem rejection sampling + clean TCP peer-disconnect abort |

---

## 3. Quick Start (Apple Silicon + Metal 4)

```sh
# 1. Build release binary
cargo build --release

# 2. Run 4/4 bit-exact parity, rollback & speed self-tests
./target/release/qwen4-metal \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -md /path/to/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --selftest

# 3. Serve native RPC backend (full 1M lazy KV, fixed K=3 DFlash-2)
./target/release/qwen4-metal \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -md /path/to/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --draft-k 3 --serve --port 10032
```

### Engine File Map (`src/`)

```text
src/engine.rs       40-layer Qwen4 engine (30 GDN + 10 QSA + 4-stream HC + CPU-mmap PLE + 256x8 MoE), 1M lazy KV
src/qwen4.metal     Metal 4 FP16xFP16 grouped MoE, 4x Q6_K, fused HC/GDN/router kernels, GQA-8 QSA radix top-512
src/dflash2.rs      5-layer causal DFlash-2 drafter (b_eff=K+1, SWA-tail skip_prefill)
src/dflash2.metal   Zero-pad Multi-M GEMV + GQA Split-K SDPA kernels for DFlash-2
src/server.rs       HTTP RPC server (/tokenize, /detokenize, /generate), exact rejection sampling, peer-disconnect abort
src/gguf.rs         Zero-copy mmap GGUF v3 parser (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, BF16, F16/F32)
src/metal.rs        Minimal Metal 4 objc2 wrapper (concurrent encoder, barriers, zero-copy buffers)
src/tokenizer.rs    Native BPE tokenizer + unicode_tables.rs
```

---

## Companion Repos & References

- **Write-up:** [Qwen4 on Metal 4: Flat 82.1 tok/s at 133K and the M=4 to M=5 MoE Cliff](https://dj.kz/posts/qwen4-metal-hybrid-moe-cliff/)
- **[`djkz/muse-metal`](https://github.com/djkz/muse-metal)** — Pure Rust + Metal 4 engine for Muse-Glimmer-1.5-30B (`70/78 t/s`, `7/9` DeepSWE bare)
- **[`djkz/inkarus`](https://github.com/djkz/inkarus)** — Shared Rust harness, `onto-oracle`, and Black-Box QA
