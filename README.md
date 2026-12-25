# qwen4-metal · Pure Rust + Metal 4 Engine for Qwen4-35B-A3B (`v4`)

> **Apple Silicon Metal 4 Local Engine Family:**
> **[`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal)** *(Qwen4-35B-A3B Hybrid GDN+QSA — this repo)* ·
> **[`djkz/muse-metal`](https://github.com/djkz/muse-metal)** *(Muse-Glimmer-1.5 30B Dense — `7/9` DeepSWE @ `70–78 t/s`)* ·
> **[`djkz/erisinky`](https://github.com/djkz/erisinky)** *(Inkling-2-Mini 26.4B/3.4B VarLoop — `95→53 t/s`, `<95K` reasoning)* ·
> **[`djkz/inkarus`](https://github.com/djkz/inkarus)** *(Shared Harness, Ontology Oracle & Black-Box Sheriff/QA)*

Hand-fused **Rust + Metal 4 (`mpp::tensor_ops::matmul2d`)** inference engine for **Qwen4-35B-A3B** (35B total / 3.8B active 256×8 MoE + shared expert, 40 layers: 30 Gated DeltaNet SSM + 10 QSA Sparse Top-512 Attention, 4-stream Hyper-Connections, CPU-only mmap Shard-2 PLE saving **`10.73 GiB` GPU RAM**, + `0.40 GiB` DFlash-2 drafter) on Apple M5 Max (`48–64 GB`) at full native **`1M` lazy KV** (`1,048,576`, zero `--ctx` caps).

---

## 1. Cross-Engine Visual Scorecard & Performance (Apple M5 Max)

> **Legend:** `🟩` Official Docker Binary Pass (`BIN=1`) · `🟨` Near-miss (`>=80%` `min(F2P%, P2P%)`; `w` = working-tree solved, missed commit) · `🟥` `<80%` or abort · `·` pending.
> **DeepSWE (9 = Cohort 1 | Cohort 2 | Cohort 3):** `ofetch, fastapi, obsidian | textual, prom, dynamo | bandit, happydom, httpx` · **LiveBench-2 (4):** `coldchain, residue, spatial, table` · **TermBench (3):** `cython, fibsqrt, sched` · **ARC-3 (2):** `vc33, ls20`

| Model / Engine | DeepSWE Cohorts 1 \| 2 \| 3 (9) | LiveBench-2 (4) | TermBench (3) | ARC-3 (2) | Speed (Live Avg) | RAM |
|---|---|---|---|---|---:|---:|
| **Inkling 3L (bare ref)** | `[🟨100%w][ · ][ · ]\|[ · ][ · ][ · ]\|[🟨99%w][🟨93%w][ · ]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 48→26 t/s | 19 GiB |
| **[`erisinky` 4L](https://github.com/djkz/erisinky) (bare)** | `[🟩100%][🟥0%][🟥0%]\|[ · ][ · ][ · ]\|[🟨100%w][🟨100%w][ · ]` | `[🟥0%][🟥63%][ · ][ · ]` | `[ · ][ · ][ · ]` | `[🟥14%][🟥0%]` | 95→53 t/s | 25 GiB |
| **  + [Sheriff / Black-Box QA](https://github.com/djkz/inkarus)** | `[ · ][ · ][ · ]\|[ · ][ · ][ · ]\|[ · ][ · ][ · ]` | `[🟩86%][🟨83%][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 95→53 t/s | 25 GiB |
| **[`muse-metal` v4](https://github.com/djkz/muse-metal) (`Q8_HYBRID`, Tree-16)** | `[🟩100%][🟨95%][🟩100%]\|[🟩100%][🟩100%][🟨92%]\|[🟩100%][🟩100%][🟩100%]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 70→78 t/s (1.92× wall) | 25 GiB |
| **[`qwen4-metal` v4](https://github.com/djkz/qwen4-metal) (`K=3`, 1M, this repo)** | `[🟩100%][🟥0%][🟥48%]\|[🟥0%][🟨94%][🟩100%]\|[ · ][ · ][ · ]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 86→90 t/s (flat 210K) | 27 GiB |
| **Frontier (`claude -p`)** | `[ · ][ · ][ · ]\|[ · ][ · ][ · ]\|[ · ][ · ][ · ]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | cloud API | — |

### Same-Machine M5 Max Speed Ladder vs. `llama.cpp-head` (`UD-Q4_K_XL` + DFlash-2 `K=3`)

| Engine Version | `M=4` Verify | Real `133K` A/B | Live Decode Avg | Key Win |
|---|---:|---:|---:|---|
| **`llama.cpp-head` (frozen ref)** | `20.82 ms/rnd` | — | `95.1 t/s` *(C1 `2/3`)* | Reference (`34 GiB` split) |
| **`qwen4-metal` v1** *(Pure Rust port)* | `34.7 ms/rnd` | — | `59–67 t/s` | `-10.73 GiB` GPU RAM (CPU-mmap PLE) |
| **`qwen4-metal` v2** *(Metal 4 NA Grouped MoE + GQA-8 QSA)* | `26.10 ms/rnd` | — | `76.1 t/s` *(C1 **`3/3`**)* | `3.8×` prefill (`1,630 t/s`), `2.55×` turn-2 cache |
| **`qwen4-metal` v3** *(Causal `b_eff=4` + `M=2..8` Dedup MoE)* | `19.05 ms` target (`22.87 ms/rnd`) | `75.3 t/s` (`27.51 ms/rnd`) | `~80–86 t/s` | `-3.23 ms/round`, zero-spill `dot_exp_dev_c<1..4>` |
| **`qwen4-metal` v4** *(`-356` barriers + `4×` `Q6_K` + fused HC/GDN/MoE)* | **`16.32 ms` target** (`11.03 ms` bare `M=1` = `90.6 t/s`!) | **`82.1 t/s` (`24.98 ms/rnd`)** | **`86.4–90.1 t/s`** (`102.5 t/s` short!) | **`-2.73 ms` M=4 verify**, solved `210K` `dynamodb-toolbox` `37/37` @ `83.4 t/s`! |

> **Where `qwen4-metal` shines:** Ultra-flat **`83–90 tok/s` speed past `200K+` context** (`1,304/1,304` PASS on the `209.8K`-token `dynamodb-toolbox` holdout where 30B dense `muse-metal` missed 3 tests) at **`-10.73 GiB` less GPU RAM** via CPU-mmap PLE.

---

## 2. Engine Changes vs. `llama.cpp`

| # | Lever | Measured Effect |
|---:|---|---|
| **1** | **Pure CPU-mmap Shard-2 PLE (`per_layer_token_embd.weight`)** | Saves **`10.73 GiB` GPU RAM** (`~3 us/tok` XOR n-gram IQ4_NL lookup directly into GPU staging) — keeps entire 35B model + 1M lazy KV inside `~27 GiB` |
| **2** | **`-356` GPU Barriers Cut per Forward Pass (`984 → 628`)** | Fused `k_q4_hc_combine_norm` (`-40`), `k_q4_moe_reduce_hc_combine_norm` (`-79`), concurrent `k_q4_hc_tap` (`-5`), fused GDN L2-norm + `float4` SSM (`-30`), fused `hc_post` SiLU/inject (`-81`), fused `k_q4_hc_up_mix_t<1..8>` (`-81`), fused `k_q4_moe_router_topk_group` (`-40`) |
| **3** | **`4×` Vectorized `Q6_K` (`dot_q6_k_m` / `dev` / `dev_c`)** | `packed_uchar4`/`float4` 32-lane bijective partition cuts weight & activation loads `4×` across the `248K` LM head & MoE `ffn_down_exps` (`M=1: 11.03 ms`, `M=4: 16.32 ms`, `max_diff=0.000000`) |
| **4** | **Compacted `M=2..8` Dedup MoE + `M>8` Metal 4 NA Grouped MoE** | Zero-spill `dot_exp_dev_c<1..4>` for `M=4` verify (reading each shared expert once) + `NRB=32`, `sa=8 KiB` `FP16×FP16` `matmul2d` grouped MoE for `MAX_BATCH=512` prefill (`1,630 t/s`) |
| **5** | **9-Slot Circular-Ring O(1) Speculative Rollback (30 GDN + PLE)** | Instant zero-copy rollback across all 30 Gated DeltaNet SSM states & Layer-1 dilated conv ring (`max_diff=0.000000`) |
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

- **[`djkz/muse-metal`](https://github.com/djkz/muse-metal)** — Pure Rust + Metal 4 engine for **Muse-Glimmer-1.5-30B** (`Q8_HYBRID`, `Tree N=16`, `70–78 t/s`, `7/9` DeepSWE)
- **[`djkz/erisinky`](https://github.com/djkz/erisinky)** — Pure Rust + Metal 4 engine for **Inkling-2-Mini** (`4L` VarLoop, `95→53 t/s`, `<95K` reasoning/math)
- **[`djkz/inkarus`](https://github.com/djkz/inkarus)** — Shared Rust harness + optional Brain Plugins (`onto-oracle`, 7-Skeptic Sheriff / Black-Box QA)
- Extended write-ups: [dj.kz](https://dj.kz)
