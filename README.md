# qwen4-metal · Qwen4-35B-A3B (Rust + Metal 4)

**`3/3` Cohort 1 (`4,403/4,403`) · `89–96 t/s` live (`126–139 t/s` greedy, `1.61×` @ `82K` vs. bare `llama-server`) · `26.5 GiB` (`-7.5 GiB`) · `1M` KV**

| Engine | DeepSWE (9 repos) | Score | C1 Clock | Avg / Peak Speed | RAM |
|---|---|---:|---:|---:|---:|
| **`qwen4-metal` v5** *(this repo)* | 🟩 🟩 🟩 · · · · · · | **3/3** *(C2–C3 next)* | **57m 20s** *(265t / 219K, 180K ctx)* | **89–96 t/s** live *(139 greedy, 1.61× vs. no-draft)* | **26.5 GiB** |
| [`muse-metal` v4](https://github.com/djkz/muse-metal) | 🟩 🟨 🟩 🟩 🟩 🟨 🟩 🟩 🟩 | **7/9** *(10/13 C1–C4)* | 53m 00s | 73 / 79 t/s *(1.92× C1 wall)* | 25 GiB |
| [`erisinky` 4L](https://github.com/djkz/erisinky) *(bare)* | 🟩 🟥 🟥 · · · 🟨 🟨 · | 1/5 | — | 66 / 117 t/s | 25 GiB |

`🟩` Pass · `🟨` >=80% near-miss · `🟥` <80%/abort · `·` unrun · *ofetch, fastapi, obsidian, textual, prom, dynamo, bandit, happydom, httpx*

> **Why use `qwen4-metal` instead of `llama.cpp` / Ollama (and how it fits our lineup)?**
> - **vs. stock Ollama / bare `llama-server` (no draft):** Runs **`1.56×–1.61×` faster** on exact greedy parity (`126.3` vs. `78.6 t/s` @ `81.6K` with **`205/205` exact tokens**; `138.1` vs. `88.2 t/s` @ `7.1K` with **`157/157` exact tokens**), saves **`-7.5 GiB` RAM** by default, and unlocks **zero-prealloc `1M` lazy KV**.
> - **vs. `llama.cpp-head` *with* DFlash-2 (`-md`, `-c 128K` static KV):** Honest trade-off today — `llama.cpp-head + DFlash-2` is still **`~6%` faster on `M=4` live decode** (`95.1` vs. `89.3 t/s`) and **`1.79×` faster on prefill** (`1,407` vs. `785 t/s`), while `qwen4-metal` v5 gives zero-flag CPU-mmap PLE + 1-slot GDN replay (**`26.5` vs. `34.0 GiB`** default full-GPU mmap; `llama.cpp` requires manual `-ot` PLE offload and static `-c` KV sizing) and native **`1M` lazy KV** (`179.8K` on `obsidian-linter` with `0` flushes). *(v6 targets beating `llama.cpp + DFlash-2` outright on raw speed too via `8×8` `simdgroup_matrix` few-row MMA for `M=4` + zero-barrier fused `FP16` prefill.)*
> - **vs. [`muse-metal`](https://github.com/djkz/muse-metal) & [`erisinky`](https://github.com/djkz/erisinky):** This is the **long-context speedster** of the trio — staying flat-fast (`85–96 t/s` live, `126+ t/s` greedy) past `180K`, making it a fast engine for medium tasks and rapid iteration loops. Reach for `muse-metal` when deep reasoning on the hardest repos matters most (fewer tokens → same wall clock), and `erisinky` for instant-KV memory & multi-day conversational recall.

> **Metal 4 Engines:** [`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal) (`3/3` C1, `89–96 t/s` live, `26.5 GiB`) · [`djkz/muse-metal`](https://github.com/djkz/muse-metal) (`10/13` DeepSWE, `73–79 t/s`) · [`djkz/erisinky`](https://github.com/djkz/erisinky) (`90.2%` LongMemEval-S, instant `.zrk` KV) · [`djkz/inkarus`](https://github.com/djkz/inkarus) (harness)

### Same-Machine M5 Max Speed Ladder (`UD-Q4_K_XL` + DFlash-2 `K=3`)

| Engine Version | Round Latency (`M=4` / full) | Live Decode | C1 Score & Clock *(turns / gen tok)* | RAM / KV Mode |
|---|---:|---:|---:|---:|
| **`llama-server` bare (no draft)** | `11.2–12.7 ms/tok` | `89.2 → 78.6 t/s` *(greedy @ 82K)* | — | `34 GiB` · `-c 128K` static |
| **`llama.cpp-head` + DFlash-2** *(ref)* | `20.82 ms/rnd` | **`95.1 t/s`** *(prefill `1,407 t/s`)* | `2/3` · `39m 35s` *(177t / 184K)* | `34.0 GiB` · `-c 128K` static |
| **`qwen4-metal` v1** *(Pure Rust port)* | `34.7 ms/rnd` | `59–67 t/s` | — | `~27 GiB` · `1M` lazy |
| **`qwen4-metal` v2** *(NA Grouped MoE + GQA-8 QSA)* | `26.10 ms/rnd` | `76.1 t/s` | **`3/3`** · `60m 07s` *(196t / 227K)* | `~27 GiB` · `1M` lazy |
| **`qwen4-metal` v3** *(Causal `b_eff=4` + Dedup MoE)* | `22.87 ms/rnd` | `~80–86 t/s` | — *(133K A/B: `75.3 t/s`)* | `~27 GiB` · `1M` lazy |
| **`qwen4-metal` v4** *(`-356` barriers + `4×` `Q6_K`)* | `~22.5 ms/rnd` (`16.32` warm bench) | `87.4 t/s` | `2/3` · `49m 22s` *(238t / 209K)* | `~27 GiB` · `1M` lazy |
| **`qwen4-metal` v5** *(1-slot GDN + 1-CB DFlash + `Q_GRP=4` + ResidencySet)* | **`22.11 ms/rnd`** (`19.72` live target; `15.87` warm bench / `10.76` `M=1`) | **`89.3 t/s`** (`126.3 t/s` greedy @ `82K` = **`1.61×` vs. no-draft**) | **`3/3`** (`4,403/4,403`) · **`57m 20s`** *(265t / 219K, 180K ctx)* | **`26.5 GiB` · `1M` lazy** |

> **Why C1 clock varies across rows:** Wall clock is dominated by `temp=0.6` agent trajectory length & Docker test turns (`v5` ran **265 turns / 219K gen tok** up to **`179.8K` ctx** including a 21-turn self-initiated MDAST micro-benchmark detour on `obsidian-linter`, vs. `v4`'s `238t / 209K` and `llama.cpp`'s `177t / 184K`; `v4` actually spent *longer* on `fastapi` than `v5`, `20m 01s` vs. `18m 34s`). Comparing clean `3/3` solves, `v5` cut `v2` from `60m 07s → 57m 20s` (`76.1 → 89.3 t/s`, `+17.3%`) even with `+69` extra tool turns. Every version from `v1 → v5` strictly lowered `ms/rnd` (`34.7 → 26.10 → 22.87 → 22.5 → 22.11 ms/rnd`).
> **Verified Parity:** `6/6` `--selftest` (`max_diff = 0.000000` on scalar/batched, rollback, 3-round ping-pong GDN replay, and determinism), **`157/157` exact @ `7.1K` (`138.1 vs. 88.2 t/s`, `1.56×` vs. no-draft)**, and **`205/205` exact @ `81.6K` (`126.3 vs. 78.6 t/s`, `1.61×` vs. no-draft)**. Clean Cohort 2 & Cohort 3 holdouts are running now.

---

## 2. Engine Changes vs. `llama.cpp`

| # | Lever | Measured Effect |
|---:|---|---|
| **1** | **Pure CPU-mmap Shard-2 PLE (`per_layer_token_embd.weight`)** | Saves **`10.73 GiB` GPU RAM** (`~3 us/tok` XOR n-gram IQ4_NL lookup directly into GPU staging) — keeps entire 35B model + 1M lazy KV inside `~27 GiB` |
| **2** | **`-356` GPU Barriers Cut per Forward Pass (`984 → 628`)** | Fused `k_q4_hc_combine_norm` (`-40`), `k_q4_moe_reduce_hc_combine_norm` (`-79`), concurrent `k_q4_hc_tap` (`-5`), fused GDN L2-norm + `float4` SSM (`-30`), fused `hc_post` SiLU/inject (`-81`), fused `k_q4_hc_up_mix_t<1..8>` (`-81`), fused `k_q4_moe_router_topk_group` (`-40`) |
| **3** | **`4×` Vectorized `Q6_K` (`dot_q6_k_m` / `dev` / `dev_c`)** | `packed_uchar4`/`float4` 32-lane bijective partition cuts weight & activation loads `4×` across the `248K` LM head & MoE `ffn_down_exps` (`M=1: 11.03 ms`, `M=4: 16.32 ms`, `max_diff=0.000000`) |
| **4** | **Compacted `M=2..32` Dedup MoE + `M>32` Metal 4 NA Grouped MoE** | Zero-spill `dot_exp_dev_c<1..4>` for `M=4` verify (reading each shared expert once) + `NRB=16`, `sa=8 KiB` `FP16×FP16` `matmul2d` grouped MoE for `MAX_BATCH=512` prefill (`785 t/s` C1 live avg, `1,630 t/s` short-ctx peak) |
| **5** | **1-Slot Ping-Pong GDN `rs_replay` + GPU Blit Checkpoint + `MTLResidencySet`** | Replaces `9`-slot `540 MiB` GDN ring with `1` committed `60 MiB` slot + `15 MiB` ping-pong replay (`-472 MiB` RAM, `-251.7 MB/rnd` DRAM writes, `max_diff=0.000000`) + `0.18 ms` GPU blit checkpoints + `5 ms` `MTLResidencySet` keep-alive |
| **6** | **GQA-8 QSA (`Q_GRP=4` Shared-KV Prefill + Zero-Skip Radix Top-512) + Tiled FP32 Router** | `4×` less QSA prefill KV DRAM, `16×` less router prefill DRAM (`40 GiB → 2.5 GiB/512 tok`), zero-skip ReLU Top-K (`flat +1.2 ms` `0K → 160K`) |
| **7** | **Single-CB Fused DFlash-2 `inject+draft` + Vectorized `NR=2` `Q6_K` LM Head + 8-Wide `target_dist`** | Cuts draft+inject+sample `3.23 → 2.39 ms/rnd` (`3 → 2` CBs/round, `i = 0.00 ms`, `s = 0.09 ms`) with exact rejection sampling & TCP peer-disconnect abort |

---

## 3. Quick Start (Apple Silicon + Metal 4)

```sh
# 1. Build release binary
cargo build --release

# 2. Run 6/6 bit-exact parity, rollback & speed self-tests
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
- **[`djkz/muse-metal`](https://github.com/djkz/muse-metal)** — Pure Rust + Metal 4 engine for Muse-Glimmer-1.5-30B (`73/79 t/s`, `10/13` DeepSWE bare)
- **[`djkz/inkarus`](https://github.com/djkz/inkarus)** — Shared Rust harness, `onto-oracle`, and Black-Box QA
