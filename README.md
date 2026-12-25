# qwen4-metal · Qwen4-35B-A3B (Rust + Metal 4)

**`3/3` Cohort 1 (`4,403/4,403`) · `89–96 t/s` live (`126–139 t/s` greedy, `1.61×` @ `82K` vs. `llama-server`) · `26.5 GiB` (`-7.5 GiB`) · `1M` KV**

| Engine | DeepSWE (9 repos) | Score | C1 Clock | Avg / Peak Speed | RAM |
|---|---|---:|---:|---:|---:|
| **`qwen4-metal` v5** *(this repo)* | 🟩 🟩 🟩 · · · · · · | **3/3** *(C2–C3 next)* | **57m 20s** *(180K ctx)* | **89 / 139 t/s** (1.61× @ 82K) | **26.5 GiB** |
| [`muse-metal` v4](https://github.com/djkz/muse-metal) | 🟩 🟨 🟩 🟩 🟩 🟨 🟩 🟩 🟩 | **7/9** *(10/13 C1–C4)* | 53m 00s | 72 / 78 t/s (1.92×) | 25 GiB |
| [`erisinky` 4L](https://github.com/djkz/erisinky) *(bare)* | 🟩 🟥 🟥 · · · 🟨 🟨 · | 1/5 | — | 66 / 117 t/s | 25 GiB |

`🟩` Pass · `🟨` >=80% near-miss · `🟥` <80%/abort · `·` unrun · *ofetch, fastapi, obsidian, textual, prom, dynamo, bandit, happydom, httpx*

> **Why use `qwen4-metal` instead of `llama.cpp` / Ollama (and how it fits our lineup)?**
> - **vs. `llama.cpp` / Ollama:** Runs **`1.56×–1.61×` faster** than `llama-server` on greedy parity (`126.3` vs. `78.6 t/s` @ `81.6K` with **`205/205` exact tokens**; `138.1` vs. `88.2 t/s` @ `7.1K` with **`157/157` exact tokens**), sweeps DeepSWE Cohort 1 **`3/3` (`4,403/4,403`)** vs. `llama.cpp-head`'s `2/3`, saves **`-7.5 GiB` RAM (`26.5` vs. `34 GiB`)** via CPU-mmap PLE + 1-slot GDN replay, and unlocks **native `1M` lazy KV** (`179.8K` on `obsidian-linter` with `0` flushes — whereas `llama.cpp`'s `128K`-capped ref balloons past `40+ GiB` and swaps on 36–48 GB Macs).
> - **vs. [`muse-metal`](https://github.com/djkz/muse-metal) & [`erisinky`](https://github.com/djkz/erisinky):** This is the **long-context speedster** of the trio — staying flat-fast (`85–96 t/s` live, `126+ t/s` greedy) past `180K–210K+`, making it the go-to overall win for **medium tasks and rapid iteration loops**. Reach for `muse-metal` when deep reasoning on the hardest repos matters most (fewer tokens → same wall clock), and `erisinky` for instant-KV memory & multi-day conversational recall.

> **Metal 4 Engines:** [`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal) (`3/3` C1, `89–139 t/s`, `26.5 GiB`) · [`djkz/muse-metal`](https://github.com/djkz/muse-metal) (`10/13` DeepSWE, `72–78 t/s`) · [`djkz/erisinky`](https://github.com/djkz/erisinky) (`90.2%` LongMemEval-S, instant `.zrk` KV) · [`djkz/inkarus`](https://github.com/djkz/inkarus) (harness)

### Same-Machine M5 Max Speed Ladder vs. `llama.cpp-head` (`UD-Q4_K_XL` + DFlash-2 `K=3`)

| Engine Version | `M=4` Verify | C1 Score & Clock | Decode Avg / Parity vs. `llama-server` | Key Win |
|---|---:|---:|---:|---|
| **`llama.cpp-head` (frozen ref)** | `20.82 ms/rnd` | `2/3` · `39m 35s` *(128K cap)* | `95.1 t/s` live · `78.6 t/s` @ `82K` | Reference (`34 GiB` split, `128K` cap) |
| **`qwen4-metal` v1** *(Pure Rust port)* | `34.7 ms/rnd` | — | `59–67 t/s` | `-10.73 GiB` GPU RAM (CPU-mmap PLE) |
| **`qwen4-metal` v2** *(Metal 4 NA Grouped MoE + GQA-8 QSA)* | `26.10 ms/rnd` | **`3/3`** · `60m 07s` | `76.1 t/s` | `3.8×` prefill (`1,630 t/s`), `2.55×` turn-2 cache |
| **`qwen4-metal` v3** *(Causal `b_eff=4` + `M=2..8` Dedup MoE)* | `19.05 ms` target | — *(133K A/B: `75.3 t/s`)* | `~80–86 t/s` | `-3.23 ms/round`, zero-spill `dot_exp_dev_c<1..4>` |
| **`qwen4-metal` v4** *(`-356` barriers + `4×` `Q6_K` + fused HC/GDN/MoE)* | `16.32 ms` target | `2/3` · `49m 22s` | `87.4 t/s` live | `-10m 45s` vs v2, `0` cache flushes |
| **`qwen4-metal` v5** *(1-slot GDN replay + single-CB DFlash-2 + `Q_GRP=4` QSA + `MTLResidencySet`)* | **`15.87 ms` target** (`10.76 ms` `M=1` = `92.9 t/s`!) | **`3/3`** (`4,403/4,403`) · `57m 20s` *(180K ctx)* | **`89.3 t/s` live** (`96.3` ofetch / `90.5` fastapi / `85.3` @ `180K`) · **`126.3 t/s` @ `82K` (`1.61×`!)** | **`-7.5 GiB` RAM (`26.5 GiB`)**, **`205/205` exact @ `82K`**, `0` flushes, **`3/3` clean sweep!** |

> **Verified Parity & Clean Cohort 1 Sweep:** `6/6` `--selftest` (`max_diff = 0.000000` on scalar/batched, rollback, 3-round ping-pong GDN replay, and determinism), **`157/157` exact @ `7.1K` (`138.1 vs. 88.2 t/s`, `1.56×`)**, **`205/205` exact @ `81.6K` (`126.3 vs. 78.6 t/s`, `1.61×`)**, and **`3/3` (`4,403/4,403` = `100.00%`)** on DeepSWE Cohort 1 (`ofetch` `60/60` in `9m 10s` @ `96.3 t/s`, `fastapi` `3,177/3,177` in `18m 34s` @ `90.5 t/s`, `obsidian-linter` `1,166/1,166` up to `179.8K` ctx @ `85.3 t/s`, `0` cold flushes). Clean Cohort 2 & Cohort 3 holdouts are up next.

---

## 2. Engine Changes vs. `llama.cpp`

| # | Lever | Measured Effect |
|---:|---|---|
| **1** | **Pure CPU-mmap Shard-2 PLE (`per_layer_token_embd.weight`)** | Saves **`10.73 GiB` GPU RAM** (`~3 us/tok` XOR n-gram IQ4_NL lookup directly into GPU staging) — keeps entire 35B model + 1M lazy KV inside `~27 GiB` |
| **2** | **`-356` GPU Barriers Cut per Forward Pass (`984 → 628`)** | Fused `k_q4_hc_combine_norm` (`-40`), `k_q4_moe_reduce_hc_combine_norm` (`-79`), concurrent `k_q4_hc_tap` (`-5`), fused GDN L2-norm + `float4` SSM (`-30`), fused `hc_post` SiLU/inject (`-81`), fused `k_q4_hc_up_mix_t<1..8>` (`-81`), fused `k_q4_moe_router_topk_group` (`-40`) |
| **3** | **`4×` Vectorized `Q6_K` (`dot_q6_k_m` / `dev` / `dev_c`)** | `packed_uchar4`/`float4` 32-lane bijective partition cuts weight & activation loads `4×` across the `248K` LM head & MoE `ffn_down_exps` (`M=1: 11.03 ms`, `M=4: 16.32 ms`, `max_diff=0.000000`) |
| **4** | **Compacted `M=2..8` Dedup MoE + `M>8` Metal 4 NA Grouped MoE** | Zero-spill `dot_exp_dev_c<1..4>` for `M=4` verify (reading each shared expert once) + `NRB=32`, `sa=8 KiB` `FP16×FP16` `matmul2d` grouped MoE for `MAX_BATCH=512` prefill (`1,630 t/s`) |
| **5** | **1-Slot Ping-Pong GDN `rs_replay` + GPU Blit Checkpoint + `MTLResidencySet`** | Replaces `9`-slot `540 MiB` GDN ring with `1` committed `60 MiB` slot + `15 MiB` ping-pong replay (`-472 MiB` RAM, `-251.7 MB/rnd` DRAM writes, `max_diff=0.000000`) + `0.18 ms` GPU blit checkpoints + `5 ms` `MTLResidencySet` keep-alive |
| **6** | **GQA-8 QSA (`Q_GRP=4` Shared-KV Prefill + Zero-Skip Radix Top-512) + Tiled FP32 Router** | `4×` less QSA prefill KV DRAM, `16×` less router prefill DRAM (`40 GiB → 2.5 GiB/512 tok`), zero-skip ReLU Top-K (`flat +1.2 ms` `0K → 160K`) |
| **7** | **Single-CB Fused DFlash-2 `inject+draft` + Vectorized `NR=2` `Q6_K` LM Head + 8-Wide `target_dist`** | Cuts draft+inject+sample `3.23 → 2.39 ms/rnd` (`3 → 2` CBs/round, `i = 0.00 ms`, `s = 0.09 ms`) with exact rejection sampling & TCP peer-disconnect abort |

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
