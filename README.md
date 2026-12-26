# qwen4-metal · Qwen4-35B-A3B (Rust + Metal 4)

**`7/13` DeepSWE bare (`6/9` C1–C3, `8,384/8,393` tests, `0` P2P regressions) · `92.1 t/s` live avg (`100.8 t/s` peak, parity vs. `llama.cpp-head + DFlash-2`) · flat `80–85 t/s` to `314K` ctx (`0` cold flushes) · `1M` lazy KV**

| Engine | DeepSWE (13 · C1–C4) | Score | LB2 (8) | TB2.1 (3) | ARC-3 (2) | 13-Repo Clock *(C1)* | Avg / Peak Live Decode | RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`qwen4-metal` v5/v6** *(this repo)* | 🟩🟩🟩 \| 🟩🟨🟩 \| 🟨🟩🟨 \| 🟨🟩🟨🟨 | **7/13** *(6/9 C1–C3)* | **`6/8` (`84.9%`)** | **`2/3`** | `1/14` | 293m 33s *(57m 20s)* | **92.1 / 100.8 t/s** *(flat to 314K)* | **26.5 GiB** |
| [`muse-metal` v4/v5](https://github.com/djkz/muse-metal) | 🟩🟨🟩 \| 🟩🟩🟨 \| 🟩🟩🟩 \| 🟩🟩🟩🟨 | **10/13** *(7/9 C1–C3)* | `6/8` (`82.8%`) | **`2/3`** | **`2/14`** | **222m 34s** *(53m 00s)* | 73.0 / 79.2 t/s *(1.92× C1 wall)* | 25 GiB |
| [`erisinky` 4L](https://github.com/djkz/erisinky) *(bare)* | 🟩🟥🟥 \| ··· \| 🟨🟨· \| 🟥··· | 1/6 | `0/2`* | — | `1/14` | — | 66 / 117 t/s | 25 GiB |

`🟩` Pass · `🟨` >=80% near-miss · `🟥` <80%/abort · `·` unrun · *DeepSWE C1–C4: ofetch, fastapi, obsidian · textual, prom, dynamo · bandit, happydom, httpx · ipython, etree, mnamer, superjson · Cohort 5 (`qwen4-metal` v6 vs. `muse-metal` v5): 8 native LiveBench-2 tasks (`*erisinky` ran `coldchain` & `residue_limit_v3` only), 3 TerminalBench-2.1 Docker tasks (`cython`, `fibsqrt`, `sched`), 2 ARC-AGI-3 games (`vc33`, `ls20`, 14 lvls).*

> **Honest comparison vs. `llama.cpp-head + DFlash-2` (and how it fits our lineup):**
> - **vs. `llama.cpp-head + DFlash-2` (`38eff13`, Release Metal + `-fa on -md`):** On short/medium context, `qwen4-metal` v6 is **at parity on decode** (`89.4 t/s` on same-cohort C1 / `92.1 t/s` 13-repo avg / `21.8 ms/rnd` vs. `llama.cpp-head`'s C1 `95.1 t/s` / `20.82 ms/rnd`, `~3–6%` slower; `98.4 t/s` on C4) and **`~17.5%` slower on 32K prefill** (`1,554 t/s` @ `32K` [`1,758 t/s` @ `4K`] vs. `llama.cpp-head`'s `1,884 t/s` @ `32K`). Where `qwen4-metal` v6 wins is **long-context serving & zero-flush KV management**: native **`1M` lazy KV** with `0.2 ms` GPU-blitted Turn-Start Checkpoints (held **`80–85 t/s` all the way to `314,175` tokens** on `dynamodb-toolbox`, `+11.2%` latency across `315K`, with **`0` cold flushes across `1,237` turns** across all 13 repos — whereas `llama.cpp-head` requires static `-c` preallocation and disables FlashAttention on QSA sparse layers) plus zero-flag CPU-mmap PLE (`26.5 GiB` vs. `34.0 GiB` default full-GPU mmap).
> - **vs. [`muse-metal`](https://github.com/djkz/muse-metal) & [`erisinky`](https://github.com/djkz/erisinky):** Across 13 hard DeepSWE repos, **`muse-metal` is the clear reasoning & wall-clock winner** (`10/13` = `76.9%` in `222m 34s` vs. `qwen4-metal`'s `7/13` = `53.8%` in `293m 33s`, union **`12/13` = `92.3%`**). Where **`qwen4-metal` pulls ahead** is **fast medium/systems/data tasks and flat `314K+` long-context scaling**: it edged `muse-metal` v5 on **LiveBench-2** (`84.9%` vs. `82.8%` mean, faster on `7/8` tasks, `+20pp` on `residue_limit_v3` `77%` vs. `57%`, `90.0%` vs. `58.8%` raw `coldchain`), tied **TerminalBench-2.1 `2/3`** (flipping `build-cython-ext` `11/11` in `6m 44s` and running `constraints-scheduling` `2.4×` faster in `34.2s`, union **`3/3`**), beat Muse wall clock on DeepSWE C4 (`42m 36s` vs. `48m 30s`), and passed `dynamodb` `37/37` at `314.2K` ctx. Reach for `muse-metal` on the hardest multi-file specs and `erisinky` for instant `.zrk` KV memory recall.

> **Metal 4 Engines:** [`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal) (`7/13` DeepSWE, `92–101 t/s`, flat to `314K`) · [`djkz/muse-metal`](https://github.com/djkz/muse-metal) (`10/13` DeepSWE, `73–79 t/s`) · [`djkz/erisinky`](https://github.com/djkz/erisinky) (`90.2%` LongMemEval-S, instant `.zrk` KV) · [`djkz/inkarus`](https://github.com/djkz/inkarus) (harness)

### Same-Machine M5 Max Speed Ladder vs. `llama.cpp-head + DFlash-2` (`UD-Q4_K_XL`, `K=3`)

| Engine Version | Round Latency (`M=4` live / warm) | Live Decode | Prefill (`4K` / `32K`) | DeepSWE Score & Clock | RAM / KV Mode |
|---|---:|---:|---:|---:|---:|
| **`llama.cpp-head` + DFlash-2** *(ref, `38eff13`)* | **`20.82 ms/rnd`** | **`95.1 t/s`** | `1,407` C1 / **`1,884 t/s`** @ 32K | C1 `2/3` · `39m 35s` *(177t / 184K)* | `34.0 GiB` · `-c 128K` static |
| **`qwen4-metal` v1** *(Pure Rust port)* | `34.7 ms/rnd` | `59–67 t/s` | — | — | `~27 GiB` · `1M` lazy |
| **`qwen4-metal` v2** *(NA Grouped MoE + GQA-8 QSA)* | `26.10 ms/rnd` | `76.1 t/s` | — | C1 **`3/3`** · `60m 07s` *(196t / 227K)* | `~27 GiB` · `1M` lazy |
| **`qwen4-metal` v3** *(Causal `b_eff=4` + Dedup MoE)* | `22.87 ms/rnd` | `~80–86 t/s` | — | — *(133K A/B: `75.3 t/s`)* | `~27 GiB` · `1M` lazy |
| **`qwen4-metal` v4** *(`-356` barriers + `4×` `Q6_K`)* | `~22.5` / `16.32 ms` | `87.4 t/s` | — | C1 `2/3` · `49m 22s` *(238t / 209K)* | `~27 GiB` · `1M` lazy |
| **`qwen4-metal` v5** *(1-slot GDN + 1-CB DFlash + `Q_GRP=4` + ResidencySet)* | `22.11` / `15.87 ms` | `89.4 t/s` | `661` / `~785 t/s` | C1 **`3/3`** (`57m 20s`) + `textual` PASS | **`26.5 GiB` · `1M` lazy** |
| **`qwen4-metal` v6** *(Zero-barrier fused `FP16` prefill + 2D GDN conv + shared queue, `-66` LOC)* | **`21.8`** / **`15.85 ms`** (`10.73` `M=1`) | **`92.1 t/s`** *(13-repo avg; `98.4` C4, `100.8` pk)* | **`1,758` / `1,554 t/s`** (`2.66×` vs v5) | **C1–C4 `7/13`** (`8,384/8,393`, `0` P2P reg, `0` flushes to `314.2K`) | **`26.5 GiB` · `1M` lazy** |

> **Holdout Generalization & Audit Receipts (13 DeepSWE repos C1–C4 + Cohort 5):**
> - **v5 (`ofetch`, `fastapi`, `obsidian`, `textual`):** `4/4` PASS (`179.8K` ctx on `obsidian`, `143.7K` on `textual`).
> - **v6 (`prometheus`, `dynamodb`, `bandit`, `happy-dom`, `httpx`, `ipython`, `etree`, `mnamer`, `superjson`):** `3/9` binary (`dynamodb` **`37/37` + `1,267/1,267` @ `314.2K` ctx / `85.6 t/s`**, `happy-dom` `14/14`, `etree` `52/52`) + `6` razor-thin near-misses (**`4` missed by literally 1 test**: `prometheus` `16/17`, `bandit` `87/88`, `httpx` `121/122`, `mnamer` `50/51`; plus `ipython` `14/17` and `superjson` `78/80` — exact same 2 `superjson` tests `muse-metal` missed).
> - **Cohort 5 (`qwen4-metal` v6, `0` cold flushes across `280` reqs up to `100.5K` pos):** **LiveBench-2 `6/8` (`84.9%` mean)** — faster than `muse-metal` v5 on `7/8` tasks (`fix_interval_merge` `22.3s` vs. `78.0s`, `residue_limit_v3` `77.0%` vs. `57.0%`, `coldchain` `90.0%` vs. `58.8%` raw [`H=3` → `2.2%`]); **TerminalBench-2.1 `2/3`** (`build-cython-ext` `11/11` in `403.9s`, `constraints-scheduling` `3/3` in `34.2s` @ `116.8 t/s`, `circuit-fibsqrt` `2/3` after a `905s` proxy timeout fixed in `scripts/openai_proxy.py`); **ARC-AGI-3 bare `1/14`** (`vc33` `1/7` @ `114.0 t/s`, `ls20` `0/7`).
> - **Independent post-cohort audits confirmed `0` engine smells across all `1,517` turns (`C1–C5`):** **`0` mid-task cold KV flushes**, `0` errors, `0` malformed tool calls, and **`0` DeepSWE P2P regressions (`7,772/7,772`)**. Live `0K → 314.2K` scaling on `dynamodb`: `87.0 t/s` (`21.79 ms/rnd`) @ `0–50K` (`90.2 t/s` @ `50–100K`) → `89.2 t/s` (`21.82 ms/rnd`) @ `100–150K` → **`80.3 t/s` (`24.24 ms/rnd`, `+11.2%` round latency across `315K`)** @ `250–315K`.
> - **Verified Parity:** `6/6` `--selftest` (`max_diff = 0.000000` on scalar/batched `M=8`, rollback, 3-round ping-pong GDN replay, and determinism), `EXACT PASS` `--spec-parity`. *(Falsified & deleted on `M=4`: `8×8` `simdgroup_multiply_accumulate` regressed `+7.30 ms`, `NRB=8` `FP16×FP16` `matmul2d` regressed `+3.05 ms` — `M=4` verify is DRAM/MoE-bound, whereas `M>8` prefill is compute-bound.)*

---

## 2. Engine Changes vs. `llama.cpp`

| # | Lever | Measured Effect |
|---:|---|---|
| **1** | **Pure CPU-mmap Shard-2 PLE (`per_layer_token_embd.weight`)** | Saves **`10.73 GiB` GPU RAM** (`~3 us/tok` XOR n-gram IQ4_NL lookup directly into GPU staging) — keeps entire 35B model + 1M lazy KV inside **`26.5 GiB`** |
| **2** | **`-356` GPU Barriers Cut per Forward Pass (`984 → 628`)** | Fused `k_q4_hc_combine_norm` (`-40`), `k_q4_moe_reduce_hc_combine_norm` (`-79`), concurrent `k_q4_hc_tap` (`-5`), fused GDN L2-norm + `float4` SSM (`-30`), fused `hc_post` SiLU/inject (`-81`), fused `k_q4_hc_up_mix_t<1..8>` (`-81`), fused `k_q4_moe_router_topk_group` (`-40`) |
| **3** | **`4×` Vectorized `Q6_K` (`dot_q6_k_m` / `dev` / `dev_c`)** | `packed_uchar4`/`float4` 32-lane bijective partition cuts weight & activation loads `4×` across the `248K` LM head & MoE `ffn_down_exps` (`M=1: 10.73 ms`, `M=4: 15.85 ms`, `max_diff=0.000000`) |
| **4** | **Zero-Barrier Fused `FP16×FP16` Dense Prefill + Compacted `M=2..32` Dedup MoE + NA Grouped MoE** | Norm/mix/SwiGLU/SDPA/PLE epilogues write FP16 activation copies directly (`0` extra kernels/barriers) feeding NA `matmul2d` (`NRB=16`, `sa=8 KiB`) + 2D-parallel `k_q4_gdn_conv_prefill` → **`2.66×` faster 4K prefill (`661 → 1,758 t/s`, `1,554 t/s` @ `32K`)**; compacted `dot_exp_dev_c<1..4>` reads each shared MoE expert once at `M=4` |
| **5** | **1-Slot Ping-Pong GDN `rs_replay` + `0.2 ms` GPU Blit Checkpoint + `MTLResidencySet`** | Replaces `9`-slot `540 MiB` GDN ring with `1` committed `60 MiB` slot + `15 MiB` ping-pong replay (`-472 MiB` RAM, `-251.7 MB/rnd` DRAM writes, `max_diff=0.000000`) + `0.2 ms` Turn-Start Checkpoint (`0` cold flushes across `1,237` turns up to `314.2K` ctx) + `5 ms` `MTLResidencySet` keep-alive |
| **6** | **GQA-8 QSA (`Q_GRP=4` Shared-KV Prefill + Zero-Skip Radix Top-512) + Tiled FP32 Router** | `4×` less QSA prefill KV DRAM, `16×` less router prefill DRAM (`40 GiB → 2.5 GiB/512 tok`), zero-skip ReLU Top-K (`+11.2%` latency from `0K → 315K`) |
| **7** | **Single-CB Fused DFlash-2 `inject+draft` + Shared `MTLCommandQueue` + `NR=2` `Q6_K` LM Head** | Cuts draft+inject+sample to `2.28 ms/rnd` (`i=0.00 ms`, `s=0.09 ms`) with shared target/draft GPU queue (`-0.60 to -0.78 ms/rnd` @ `100K–200K`), exact rejection sampling & TCP peer-disconnect abort |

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
src/qwen4.metal     Metal 4 FP16xFP16 dense prefill & grouped MoE, 4x Q6_K, fused HC/GDN/router kernels, GQA-8 QSA radix top-512
src/dflash2.rs      5-layer causal DFlash-2 drafter (b_eff=K+1, SWA-tail skip_prefill, shared MTLCommandQueue)
src/dflash2.metal   Zero-pad Multi-M GEMV + GQA Split-K SDPA kernels for DFlash-2
src/server.rs       HTTP RPC server (/tokenize, /detokenize, /generate), Turn-Start Checkpoints, exact rejection sampling
src/gguf.rs         Zero-copy mmap GGUF v3 parser (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, BF16, F16/F32)
src/metal.rs        Minimal Metal 4 objc2 wrapper (concurrent encoder, barriers, MTLResidencySet, zero-copy buffers)
src/tokenizer.rs    Native BPE tokenizer + unicode_tables.rs
```

---

## Companion Repos & References

- **Write-up:** [Qwen4 on Metal 4: Flat 82.1 tok/s at 133K and the M=4 to M=5 MoE Cliff](https://dj.kz/posts/qwen4-metal-hybrid-moe-cliff/)
- **[`djkz/muse-metal`](https://github.com/djkz/muse-metal)** — Pure Rust + Metal 4 engine for Muse-Glimmer-1.5-30B (`10/13` DeepSWE bare, `73–79 t/s`, `1.92×` C1 wall vs. `llama.cpp + DFlash-2`)
- **[`djkz/erisinky`](https://github.com/djkz/erisinky)** — Pure Rust + Metal 4 engine for Inkling-2-Mini 4L (`90.2%` LongMemEval-S, instant `.zrk` KV)
- **[`djkz/inkarus`](https://github.com/djkz/inkarus)** — Shared Rust harness, `onto-oracle`, and Black-Box QA
