#![allow(dead_code)]
//! Shared metadata-driven DFlash-2 Metal 4 drafter (supports BOTH Muse-Glimmer-1.5 and Qwen4-35B-A3B).
//!
//! Architecture (verified against llama.cpp `dflash.cpp` & `dflash2.cpp`):
//! - Inject: `fc.weight @ tap_buf` -> `enc.output_norm` -> per-layer `wk/wv` -> `k_norm` -> NeoX RoPE -> SWA ring KV.
//! - Draft: `[anchor, MASK, ..., MASK]` (`B = block_size`) -> shared target `token_embd` (raw, no RMSNorm) ->
//!   `L` layers of `[RMSNorm -> conv_in -> QKV -> QK-Norm + NeoX RoPE -> SDPA(injected KV + block KV) -> wo -> conv_out + res ->
//!   RMSNorm -> conv_in -> SwiGLU -> conv_out + res]` -> `output_norm` (slots `1..B`) -> shared target `output.weight` +
//!   `selector_hidden` -> GPU top-K -> 20us CPU rank-256 Markov lattice walk -> `B - 1` draft tokens.

use crate::engine::WRef;
use crate::gguf::{type_block, type_name, Gguf, Tensor, Value, T_BF16, T_F32, T_Q4_K, T_Q6_K, T_Q8_0};
use crate::metal::{wait_ok, Buf, Enc, Gpu, Pso};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::time::Instant;

const DF_KERNEL_SRC: &str = include_str!("dflash2.metal");
const DF_KERNELS: &[&str] = &[
    "k_df_embed",
    "k_df_rmsnorm",
    "k_df_gemm_q8_0",
    "k_df_gemm_q4k",
    "k_df_gemm_bf16",
    "k_df_gemm_tap_q8_0",
    "k_df_gemm_tap_q4k",
    "k_df_gemm_tap_bf16",
    "k_df_gemv_m1", "k_df_gemv_m2", "k_df_gemv_m3", "k_df_gemv_m4",
    "k_df_gemv_m5", "k_df_gemv_m6", "k_df_gemv_m7", "k_df_gemv_m8",
    "k_df_gemv_tap_m1", "k_df_gemv_tap_m2", "k_df_gemv_tap_m3", "k_df_gemv_tap_m4",
    "k_df_gemv_tap_m5", "k_df_gemv_tap_m6", "k_df_gemv_tap_m7", "k_df_gemv_tap_m8",
    "k_df_conv",
    "k_df_inject_kv",
    "k_df_qk_rope",
    "k_df_sdpa_splitk",
    "k_df_sdpa_reduce",
    "k_df_swiglu",
    "k_df_lm_head_q8_0",
    "k_df_lm_head_q4k",
    "k_df_lm_head_q6k",
    "k_df_lm_head_bf16",
    "k_df_lm_q6k_m1", "k_df_lm_q6k_m2", "k_df_lm_q6k_m3", "k_df_lm_q6k_m4",
    "k_df_lm_q6k_m5", "k_df_lm_q6k_m6", "k_df_lm_q6k_m7",
    "k_df_softcap",
    "k_df_topk",
];

#[repr(C)] struct DfEmbedArgs { emb_lo: u32, emb_hi: u32, row_bytes: u32, ty: u32, out_off: u32, e: u32 }
#[repr(C)] struct DfNormArgs { in_off: u32, out_off: u32, w_off: u32, n: u32, eps: f32 }
#[repr(C)] struct DfGemmArgs { w_lo: u32, w_hi: u32, row_bytes: u32, ty: u32, in_off: u32, out_off: u32, rows: u32, cols: u32, m_total: u32 }
#[repr(C)] struct DfConvArgs { in_off: u32, dyn_off: u32, out_off: u32, res_off: u32, base_off: u32, e: u32, m_tokens: u32, group_size: u32, kernel_sz: u32, side: u32, add_res: u32 }
#[repr(C)] struct DfInjectKvArgs { k_off: u32, v_off: u32, kn_off: u32, kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, pos0: u32, nkv: u32, hd: u32, rope_theta: f32, eps: f32 }
#[repr(C)] struct DfQkRopeArgs { q_off: u32, k_off: u32, qn_off: u32, kn_off: u32, pos0: u32, nh: u32, nkv: u32, hd: u32, rope_theta: f32, eps: f32 }
#[repr(C)] struct DfSdpaArgs { q_off: u32, k_off: u32, v_off: u32, out_off: u32, scratch_off: u32, kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, swa: u32, pos0: u32, b_len: u32, nh: u32, nkv: u32, hd: u32, causal: u32, scale: f32 }
#[repr(C)] struct DfSwigluArgs { gate_off: u32, up_off: u32, out_off: u32, n: u32 }
#[repr(C)] struct DfLmHeadArgs { w_lo: u32, w_hi: u32, row_bytes: u32, ty: u32, in_off: u32, rows: u32, cols: u32, m_out: u32, logit_scale: f32, softcap: f32 }
#[repr(C)] struct DfSoftcapArgs { n: u32, logit_scale: f32, softcap: f32 }
#[repr(C)] struct TopKArgs { n_vocab: u32, k: u32 }

fn wref_checked(t: &Tensor, role: &str, allowed: &[u32], exp_cols: usize, exp_rows: usize) -> WRef {
    assert!(
        allowed.contains(&t.ty),
        "DFlash2 unsupported type {} ({}) for {role} ({})",
        type_name(t.ty), t.ty, t.name
    );
    assert!(t.ne.len() >= 2, "DFlash2 tensor {} ({role}) dims {:?}", t.name, t.ne);
    let cols = t.ne[0] as usize;
    let rows = t.ne[1] as usize;
    assert_eq!((cols, rows), (exp_cols, exp_rows), "DFlash2 tensor {} ({role}) shape [{cols},{rows}] != [{exp_cols},{exp_rows}]", t.name);
    let (_bs, be) = type_block(t.ty);
    assert_eq!(cols % be, 0, "DFlash2 tensor {} cols {cols} not divisible by block {be}", t.name);
    WRef { off: t.file_off, row_bytes: t.row_bytes() as u32, ty: t.ty, rows: rows as u32, cols: cols as u32 }
}

struct DfLayer {
    kv_off_halves: u64,
    attn_norm_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    ffn_norm_off: u32,
    attn_conv_base_off: u32,
    ffn_conv_base_off: u32,
    attn_conv_proj: WRef,
    ffn_conv_proj: WRef,
    wq: WRef,
    wk: WRef,
    wv: WRef,
    wo: WRef,
    ffn_gate: WRef,
    ffn_up: WRef,
    ffn_down: WRef,
}

struct Arena {
    h: u32,
    norm: u32,
    dyn_c: u32,
    conv: u32,
    q: u32,
    k: u32,
    v: u32,
    sdpa: u32,
    tmp: u32,
    ffg: u32,
    ffu: u32,
    gate: u32,
    sdpa_scr: u32,
    total_floats: usize,
}

#[derive(Default)]
pub struct DraftCheckpoint {
    pub injected_pos: usize,
    pub max_written_pos: usize,
    pub min_valid_pos: usize,
    kv_buf: Option<Buf>,
}

pub struct DFlash2 {
    // Drop safety: Metal buffers referencing `gguf` mmap MUST drop before `gguf`!
    w_buf: Buf,
    pb_buf: Buf,
    a_buf: Buf,
    kv_buf: Buf,
    logits_buf: Buf,
    toks_buf: Buf,
    topk_ids_buf: Buf,
    topk_vals_buf: Buf,
    gpu: Gpu,
    gguf: Gguf,

    p_embed: Pso,
    p_rmsnorm: Pso,
    p_gemm_q8: Pso,
    p_gemm_q4k: Pso,
    p_gemm_bf16: Pso,
    p_tap_q8: Pso,
    p_tap_q4k: Pso,
    p_tap_bf16: Pso,
    p_gemv: [Pso; 8],
    p_gemv_tap: [Pso; 8],
    p_conv: Pso,
    p_inject_kv: Pso,
    p_qk_rope: Pso,
    p_sdpa_splitk: Pso,
    p_sdpa_reduce: Pso,
    p_swiglu: Pso,
    p_lm_q8: Pso,
    p_lm_q4k: Pso,
    p_lm_q6k: Pso,
    p_lm_bf16: Pso,
    p_lm_q6k_gemv: [Pso; 7],
    p_softcap: Pso,
    p_topk: Pso,

    arena: Arena,
    layers: Vec<DfLayer>,
    fc: WRef,
    enc_norm_off: u32,
    out_norm_off: u32,
    sel_hidden: WRef,
    sel_prev: WRef,
    sel_next: WRef,

    pub n_layer: usize,
    pub e: usize,
    pub ff: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub swa: usize,
    pub swa_cap: usize,
    pub block_size: usize,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub causal: bool,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub logit_scale: f32,
    pub softcap: f32,
    pub softcap_post: bool,
    pub mask_token_id: u32,
    pub n_vocab: usize,
    pub target_layers: Vec<usize>,
    pub injected_pos: usize,
    max_written_pos: usize,
    min_valid_pos: usize,
}

impl DFlash2 {
    pub fn load(path: &str, target_n_vocab: usize, shared_gpu: Option<&Gpu>) -> std::io::Result<Self> {
        let t0 = Instant::now();
        let gguf = Gguf::open(path)?;
        let n_layer = gguf.u("dflash.block_count") as usize;
        let e = gguf.u("dflash.embedding_length") as usize;
        let ff = gguf.u("dflash.feed_forward_length") as usize;
        let nh = gguf.u("dflash.attention.head_count") as usize;
        let nkv = gguf.u("dflash.attention.head_count_kv") as usize;
        let hd = gguf.u("dflash.attention.key_length") as usize;
        let swa = gguf.u("dflash.attention.sliding_window") as usize;
        let block_size = gguf.u("dflash.block_size") as usize;
        let conv_kernel = gguf.u("dflash.conv_kernel_size") as usize;
        let conv_group = gguf.u("dflash.conv_group_size") as usize;
        let selector_rank = gguf.u("dflash.selector_rank") as usize;
        let selector_top_k = gguf.u("dflash.selector_top_k") as usize;
        let mask_token_id = gguf.u("tokenizer.ggml.mask_token_id") as u32;
        let causal = match gguf.kv.get("dflash.attention.causal") {
            Some(Value::B(b)) => *b,
            _ => false,
        };
        let rope_theta = gguf.f("dflash.rope.freq_base") as f32;
        let rms_eps = gguf.f("dflash.attention.layer_norm_rms_epsilon") as f32;
        let logit_scale = gguf.kv.get("dflash.logit_scale")
            .and_then(|v| match v { Value::F(f) => Some(*f as f32), _ => None })
            .unwrap_or(0.0);
        let softcap = gguf.kv.get("dflash.final_logit_softcapping")
            .and_then(|v| match v { Value::F(f) => Some(*f as f32), _ => None })
            .unwrap_or(0.0);
        let softcap_post = match gguf.kv.get("dflash.selector_softcap_after_correction") {
            Some(Value::B(b)) => *b,
            _ => false,
        };
        let target_layers: Vec<usize> = match gguf.kv.get("dflash.target_layers") {
            Some(Value::AI(v)) => v.iter().map(|&x| x as usize).collect(),
            other => panic!("missing dflash.target_layers: {other:?}"),
        };
        assert_eq!(hd, 128, "DFlash2 kernel assumes HD=128");
        assert!(nkv > 0 && nh % nkv == 0, "DFlash2 GQA requires nh ({nh}) divisible by nkv ({nkv})");
        assert!(block_size >= 2 && block_size <= crate::engine::MAX_VERIFY, "unsupported block_size {block_size}");
        assert!(selector_top_k >= 1 && selector_top_k <= 16, "unsupported selector_top_k {selector_top_k}");
        assert_eq!(e % conv_group, 0);

        let swa_cap = swa + 512; // protects SWA ring across 512-tok prefill batches & rewinds
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let n_groups = e / conv_group;
        let dyn_dim = 2 * conv_kernel * n_groups;
        let n_embd_inp = target_layers.len() * e;

        const W_TYPES: &[u32] = &[T_Q8_0, T_Q4_K, T_BF16];
        const SEL_TYPES: &[u32] = &[T_Q8_0, T_BF16];

        let fc = wref_checked(gguf.tensor("fc.weight"), "fc", W_TYPES, n_embd_inp, e);
        let sel_hidden = wref_checked(gguf.tensor("selector_hidden.weight"), "selector_hidden", W_TYPES, e, selector_rank);
        let sel_prev = wref_checked(gguf.tensor("selector_predecessor.weight"), "selector_predecessor", SEL_TYPES, selector_rank, target_n_vocab);
        let sel_next = wref_checked(gguf.tensor("selector_successor.weight"), "selector_successor", SEL_TYPES, selector_rank, target_n_vocab);

        let mut pb: Vec<u8> = Vec::new();
        let mut push_f32 = |name: &str, exp_elems: usize| -> u32 {
            let off = pb.len() as u32;
            let t = gguf.tensor(name);
            assert_eq!(t.ty, T_F32, "DFlash2 tensor {name} must be F32");
            let n: u64 = t.ne.iter().product();
            assert_eq!(n as usize, exp_elems, "DFlash2 tensor {name} elems {n} != {exp_elems}");
            pb.extend_from_slice(gguf.bytes(t));
            off
        };

        let enc_norm_off = push_f32("enc.output_norm.weight", e);
        let out_norm_off = push_f32("output_norm.weight", e);

        let mut layers = Vec::with_capacity(n_layer);
        let mut kv_off_halves: u64 = 0;
        for il in 0..n_layer {
            let layer = DfLayer {
                kv_off_halves,
                attn_norm_off: push_f32(&format!("blk.{il}.attn_norm.weight"), e),
                q_norm_off: push_f32(&format!("blk.{il}.attn_q_norm.weight"), hd),
                k_norm_off: push_f32(&format!("blk.{il}.attn_k_norm.weight"), hd),
                ffn_norm_off: push_f32(&format!("blk.{il}.ffn_norm.weight"), e),
                attn_conv_base_off: push_f32(&format!("blk.{il}.attn_conv_base"), e * conv_kernel * 2),
                ffn_conv_base_off: push_f32(&format!("blk.{il}.ffn_conv_base"), e * conv_kernel * 2),
                attn_conv_proj: wref_checked(gguf.tensor(&format!("blk.{il}.attn_conv_proj.weight")), "attn_conv_proj", W_TYPES, e, dyn_dim),
                ffn_conv_proj: wref_checked(gguf.tensor(&format!("blk.{il}.ffn_conv_proj.weight")), "ffn_conv_proj", W_TYPES, e, dyn_dim),
                wq: wref_checked(gguf.tensor(&format!("blk.{il}.attn_q.weight")), "wq", W_TYPES, e, q_dim),
                wk: wref_checked(gguf.tensor(&format!("blk.{il}.attn_k.weight")), "wk", W_TYPES, e, kv_dim),
                wv: wref_checked(gguf.tensor(&format!("blk.{il}.attn_v.weight")), "wv", W_TYPES, e, kv_dim),
                wo: wref_checked(gguf.tensor(&format!("blk.{il}.attn_output.weight")), "wo", W_TYPES, q_dim, e),
                ffn_gate: wref_checked(gguf.tensor(&format!("blk.{il}.ffn_gate.weight")), "ffn_gate", W_TYPES, e, ff),
                ffn_up: wref_checked(gguf.tensor(&format!("blk.{il}.ffn_up.weight")), "ffn_up", W_TYPES, e, ff),
                ffn_down: wref_checked(gguf.tensor(&format!("blk.{il}.ffn_down.weight")), "ffn_down", W_TYPES, ff, e),
            };
            kv_off_halves += 2u64 * (swa_cap as u64) * (kv_dim as u64);
            layers.push(layer);
        }

        // Dynamic arena sized for max(block_size, 512) tokens
        let mb = block_size.max(512);
        let h = 0u32;
        let norm = h + (mb * e) as u32;
        let dyn_c = norm + (mb * e) as u32;
        let conv = dyn_c + (mb * dyn_dim) as u32;
        let q = conv + (mb * e) as u32;
        let k = q + (mb * q_dim) as u32;
        let v = k + (mb * kv_dim) as u32;
        let sdpa = v + (mb * kv_dim) as u32;
        let tmp = sdpa + (mb * q_dim) as u32;
        let ffg = tmp + (mb * e) as u32;
        let ffu = ffg + (mb * ff) as u32;
        let gate = ffu + (mb * ff) as u32;
        let sdpa_scr = gate + (mb * selector_rank) as u32;
        let total_floats = (sdpa_scr + (block_size * nh * 8 * 132) as u32) as usize;
        let arena = Arena { h, norm, dyn_c, conv, q, k, v, sdpa, tmp, ffg, ffu, gate, sdpa_scr, total_floats };

        let gpu = match shared_gpu {
            Some(parent) => Gpu::with_shared_queue(parent, DF_KERNEL_SRC, DF_KERNELS),
            None => Gpu::new(DF_KERNEL_SRC, DF_KERNELS),
        };
        let w_buf = gpu.buffer_nocopy(gguf.map, gguf.map_len);
        let pb_buf = gpu.buffer_with(&pb);
        let a_buf = gpu.buffer(arena.total_floats * 4);
        let kv_bytes = (kv_off_halves as usize) * 2;
        let kv_buf = gpu.buffer(kv_bytes);
        let n_draft = block_size - 1;
        let logits_buf = gpu.buffer(n_draft * target_n_vocab * 4);
        let toks_buf = gpu.buffer(block_size * 4);
        let topk_ids_buf = gpu.buffer(n_draft * selector_top_k * 4);
        let topk_vals_buf = gpu.buffer(n_draft * selector_top_k * 4);
        gpu.set_resident(&[&w_buf, &pb_buf, &a_buf, &kv_buf, &logits_buf, &toks_buf, &topk_ids_buf, &topk_vals_buf]);

        let p_embed = gpu.pso("k_df_embed");
        let p_rmsnorm = gpu.pso("k_df_rmsnorm");
        let p_gemm_q8 = gpu.pso("k_df_gemm_q8_0");
        let p_gemm_q4k = gpu.pso("k_df_gemm_q4k");
        let p_gemm_bf16 = gpu.pso("k_df_gemm_bf16");
        let p_tap_q8 = gpu.pso("k_df_gemm_tap_q8_0");
        let p_tap_q4k = gpu.pso("k_df_gemm_tap_q4k");
        let p_tap_bf16 = gpu.pso("k_df_gemm_tap_bf16");
        let p_gemv = std::array::from_fn(|k| gpu.pso(&format!("k_df_gemv_m{}", k + 1)));
        let p_gemv_tap = std::array::from_fn(|k| gpu.pso(&format!("k_df_gemv_tap_m{}", k + 1)));
        let p_conv = gpu.pso("k_df_conv");
        let p_inject_kv = gpu.pso("k_df_inject_kv");
        let p_qk_rope = gpu.pso("k_df_qk_rope");
        let p_sdpa_splitk = gpu.pso("k_df_sdpa_splitk");
        let p_sdpa_reduce = gpu.pso("k_df_sdpa_reduce");
        let p_swiglu = gpu.pso("k_df_swiglu");
        let p_lm_q8 = gpu.pso("k_df_lm_head_q8_0");
        let p_lm_q4k = gpu.pso("k_df_lm_head_q4k");
        let p_lm_q6k = gpu.pso("k_df_lm_head_q6k");
        let p_lm_bf16 = gpu.pso("k_df_lm_head_bf16");
        let p_lm_q6k_gemv = std::array::from_fn(|k| gpu.pso(&format!("k_df_lm_q6k_m{}", k + 1)));
        let p_softcap = gpu.pso("k_df_softcap");
        let p_topk = gpu.pso("k_df_topk");

        eprintln!(
            "[dflash2] loaded {} ({:.2} GiB mmap, {}L E={} NH={} NKV={} B={} causal={} mask={} KV {:.1} MiB) in {:.1}ms",
            path,
            gguf.file_len as f64 / (1024.0 * 1024.0 * 1024.0),
            n_layer, e, nh, nkv, block_size, causal, mask_token_id,
            kv_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0
        );

        Ok(Self {
            w_buf, pb_buf, a_buf, kv_buf, logits_buf, toks_buf, topk_ids_buf, topk_vals_buf, gpu, gguf,
            p_embed, p_rmsnorm, p_gemm_q8, p_gemm_q4k, p_gemm_bf16, p_tap_q8, p_tap_q4k, p_tap_bf16, p_gemv, p_gemv_tap,
            p_conv, p_inject_kv, p_qk_rope, p_sdpa_splitk, p_sdpa_reduce, p_swiglu, p_lm_q8, p_lm_q4k, p_lm_q6k, p_lm_bf16, p_lm_q6k_gemv, p_softcap, p_topk,
            arena, layers, fc, enc_norm_off, out_norm_off, sel_hidden, sel_prev, sel_next,
            n_layer, e, ff, nh, nkv, hd, swa, swa_cap, block_size, conv_kernel, conv_group,
            selector_rank, selector_top_k, causal, rope_theta, rms_eps, logit_scale, softcap, softcap_post,
            mask_token_id, n_vocab: target_n_vocab, target_layers, injected_pos: 0, max_written_pos: 0, min_valid_pos: 0,
        })
    }

    pub fn reset(&mut self) {
        self.injected_pos = 0;
        self.max_written_pos = 0;
        self.min_valid_pos = 0;
    }

    /// Skip draft KV injection for prompt prefix tokens strictly outside the final `swa` sliding window!
    /// Bit-exact for all positions `>= injected_pos + swa` since SDPA only attends `[pos - swa + 1 .. pos]`.
    pub fn skip_prefill(&mut self, n_tokens: usize) {
        self.injected_pos += n_tokens;
        self.max_written_pos = self.max_written_pos.max(self.injected_pos);
        self.min_valid_pos = self.injected_pos;
    }

    pub fn can_rewind(&self, new_pos: usize) -> bool {
        if new_pos > self.injected_pos { return false; }
        let oldest_req = new_pos.saturating_sub(self.swa - 1);
        let oldest_kept = self.max_written_pos.saturating_sub(self.swa_cap).max(self.min_valid_pos);
        oldest_req >= oldest_kept
    }

    pub fn rewind(&mut self, new_pos: usize) {
        assert!(self.can_rewind(new_pos), "unsafe DFlash2 rewind to {new_pos} (pos={}, max_written={})", self.injected_pos, self.max_written_pos);
        self.injected_pos = new_pos;
    }

    pub fn save_checkpoint(&self, ckpt: &mut DraftCheckpoint) {
        let len = self.kv_buf.length();
        let dst = ckpt.kv_buf.get_or_insert_with(|| self.gpu.buffer(len));
        self.gpu.blit_copies(&[(&self.kv_buf, 0, dst, 0, len)], "dflash2_save_ckpt");
        ckpt.injected_pos = self.injected_pos;
        ckpt.max_written_pos = self.max_written_pos;
        ckpt.min_valid_pos = self.min_valid_pos;
    }

    pub fn restore_checkpoint(&mut self, ckpt: &DraftCheckpoint) {
        let len = self.kv_buf.length();
        let src = ckpt.kv_buf.as_ref().expect("empty draft checkpoint");
        self.gpu.blit_copies(&[(src, 0, &self.kv_buf, 0, len)], "dflash2_restore_ckpt");
        self.injected_pos = ckpt.injected_pos;
        self.max_written_pos = ckpt.max_written_pos;
        self.min_valid_pos = ckpt.min_valid_pos;
    }

    #[inline]
    fn dispatch_gemm(&self, enc: &Enc, from_tap: bool, w: WRef, in_off: u32, out_off: u32, m: usize) {
        enc.bytes(&DfGemmArgs {
            w_lo: w.lo(), w_hi: w.hi(), row_bytes: w.row_bytes, ty: w.ty,
            in_off, out_off, rows: w.rows, cols: w.cols, m_total: m as u32,
        }, 5);
        if m <= 8 && (w.ty == T_Q8_0 || (w.ty == T_BF16 && (w.cols & 3) == 0)) {
            enc.pso(if from_tap { &self.p_gemv_tap[m - 1] } else { &self.p_gemv[m - 1] });
            enc.dispatch(((w.rows as usize).div_ceil(4), 1, 1), 128);
            return;
        }
        let pso = if from_tap {
            match w.ty { T_Q8_0 => &self.p_tap_q8, T_Q4_K => &self.p_tap_q4k, _ => &self.p_tap_bf16 }
        } else {
            match w.ty { T_Q8_0 => &self.p_gemm_q8, T_Q4_K => &self.p_gemm_q4k, _ => &self.p_gemm_bf16 }
        };
        enc.pso(pso);
        enc.dispatch(((w.rows as usize).div_ceil(32), m.div_ceil(16), 1), 128);
    }

    #[inline]
    fn encode_inject(&self, enc: &Enc, tap_buf: &Buf, pos0: usize, n_tokens: usize) {
        enc.buf(tap_buf, 0, 8);
        // 1. fc.weight @ tap_buf -> A.tmp, then enc.output_norm -> A.norm (inp_g)
        self.dispatch_gemm(enc, true, self.fc, 0, self.arena.tmp, n_tokens);
        enc.barrier();

        enc.pso(&self.p_rmsnorm);
        enc.bytes(&DfNormArgs {
            in_off: self.arena.tmp, out_off: self.arena.norm, w_off: self.enc_norm_off,
            n: self.e as u32, eps: self.rms_eps,
        }, 5);
        enc.dispatch((n_tokens, 1, 1), 256);
        enc.barrier();

        // 2. Per-layer wk, wv -> k_norm + NeoX RoPE -> store to draft SWA KV ring
        for l in &self.layers {
            self.dispatch_gemm(enc, false, l.wk, self.arena.norm, self.arena.k, n_tokens);
            self.dispatch_gemm(enc, false, l.wv, self.arena.norm, self.arena.v, n_tokens);
            enc.barrier();

            enc.pso(&self.p_inject_kv);
            enc.bytes(&DfInjectKvArgs {
                k_off: self.arena.k, v_off: self.arena.v, kn_off: l.k_norm_off,
                kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                kv_cap: self.swa_cap as u32, pos0: pos0 as u32,
                nkv: self.nkv as u32, hd: self.hd as u32,
                rope_theta: self.rope_theta, eps: self.rms_eps,
            }, 5);
            enc.dispatch((self.nkv, n_tokens, 1), self.hd);
            enc.barrier();
        }
    }

    /// Inject `n_tokens` (`1..=512`) committed target features from `tap_buf` at logical positions `pos0 .. pos0 + n_tokens`.
    pub fn inject(&mut self, tap_buf: &Buf, pos0: usize, n_tokens: usize) {
        assert!(n_tokens >= 1 && n_tokens <= 512);
        assert_eq!(pos0, self.injected_pos, "DFlash2 inject pos0={pos0} != expected {}", self.injected_pos);

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&self.kv_buf, 0, 3);
        self.encode_inject(&enc, tap_buf, pos0, n_tokens);
        enc.end();
        cb.commit();
        wait_ok(&cb, "dflash2_inject");
        self.injected_pos += n_tokens;
        self.max_written_pos = self.max_written_pos.max(self.injected_pos);
    }

    /// Draft `block_size - 1` tokens starting at `pos0 + 1` given anchor `id_last` at `pos0`.
    /// Does NOT mutate draft KV cache (block K/V lives only in scratch arena `a_buf`).
    pub fn draft(&mut self, target_w_buf: &Buf, target_emb: WRef, target_out_w: WRef, id_last: u32, pos0: usize) -> Vec<u32> {
        self.draft_sampled(target_w_buf, target_emb, target_out_w, id_last, pos0, 0.0, &mut 0u64)
            .into_iter()
            .map(|(t, _)| t)
            .collect()
    }

    pub fn draft_sampled(
        &mut self,
        target_w_buf: &Buf,
        target_emb: WRef,
        target_out_w: WRef,
        id_last: u32,
        pos0: usize,
        temp: f32,
        rng: &mut u64,
    ) -> Vec<(u32, Vec<(u32, f32)>)> {
        self.draft_with_probs(target_w_buf, target_emb, target_out_w, id_last, pos0, temp, rng).0
    }

    pub fn draft_with_probs(
        &mut self,
        target_w_buf: &Buf,
        target_emb: WRef,
        target_out_w: WRef,
        id_last: u32,
        pos0: usize,
        temp: f32,
        rng: &mut u64,
    ) -> (Vec<(u32, Vec<(u32, f32)>)>, Vec<f32>) {
        self.draft_with_probs_k(target_w_buf, target_emb, target_out_w, id_last, pos0, temp, rng, self.block_size - 1)
    }

    pub fn draft_with_probs_k(
        &mut self,
        target_w_buf: &Buf,
        target_emb: WRef,
        target_out_w: WRef,
        id_last: u32,
        pos0: usize,
        temp: f32,
        rng: &mut u64,
        max_draft: usize,
    ) -> (Vec<(u32, Vec<(u32, f32)>)>, Vec<f32>) {
        self.draft_with_probs_k_ex(target_w_buf, target_emb, target_out_w, id_last, pos0, temp, rng, max_draft, None)
    }

    /// Draft up to `max_draft` tokens, optionally fusing pending `inject(tap_buf, ip0, in_n)` into the
    /// exact same Metal command buffer (cuts 3 -> 2 CBs/round!).
    pub fn draft_with_probs_k_ex(
        &mut self,
        target_w_buf: &Buf,
        target_emb: WRef,
        target_out_w: WRef,
        id_last: u32,
        pos0: usize,
        temp: f32,
        rng: &mut u64,
        max_draft: usize,
        pending_inject: Option<(&Buf, usize, usize)>,
    ) -> (Vec<(u32, Vec<(u32, f32)>)>, Vec<f32>) {
        if let Some((_, ip0, in_n)) = pending_inject {
            assert!(in_n >= 1 && in_n <= 512);
            assert_eq!(ip0, self.injected_pos, "DFlash2 fused inject ip0={ip0} != {}", self.injected_pos);
            assert_eq!(ip0 + in_n, pos0, "DFlash2 fused inject end != draft pos0");
        } else {
            assert_eq!(pos0, self.injected_pos, "DFlash2 draft pos0={pos0} != injected_pos {}", self.injected_pos);
        }
        assert!((id_last as usize) < self.n_vocab);
        let n_draft = if self.causal {
            max_draft.clamp(1, self.block_size - 1)
        } else {
            self.block_size - 1
        };
        let b = n_draft + 1;

        unsafe {
            let dst = self.toks_buf.contents().as_ptr() as *mut u32;
            *dst = id_last;
            for i in 1..b {
                *dst.add(i) = self.mask_token_id;
            }
        }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&self.kv_buf, 0, 3);
        enc.buf(&self.logits_buf, 0, 4);
        enc.buf(&self.toks_buf, 0, 6);
        enc.buf(target_w_buf, 0, 7);
        enc.buf(&self.topk_ids_buf, 0, 9);
        enc.buf(&self.topk_vals_buf, 0, 10);

        if let Some((tap_buf, ip0, in_n)) = pending_inject {
            self.encode_inject(&enc, tap_buf, ip0, in_n);
            self.injected_pos += in_n;
            self.max_written_pos = self.max_written_pos.max(self.injected_pos);
        }

        // 1. Raw target embeddings for [id_last, MASK, ..., MASK] (NO RMSNorm!)
        enc.pso(&self.p_embed);
        enc.bytes(&DfEmbedArgs {
            emb_lo: target_emb.lo(), emb_hi: target_emb.hi(), row_bytes: target_emb.row_bytes,
            ty: target_emb.ty, out_off: self.arena.h, e: self.e as u32,
        }, 5);
        enc.dispatch((b, 1, 1), 256);
        enc.barrier();

        let scale = 1.0f32 / (self.hd as f32).sqrt();
        let n_be = b * self.e;
        let n_bff = b * self.ff;

        // 2. Draft transformer blocks
        for l in &self.layers {
            // Pre-attn norm
            enc.pso(&self.p_rmsnorm);
            enc.bytes(&DfNormArgs {
                in_off: self.arena.h, out_off: self.arena.norm, w_off: l.attn_norm_off,
                n: self.e as u32, eps: self.rms_eps,
            }, 5);
            enc.dispatch((b, 1, 1), 256);
            enc.barrier();

            // attn_conv_proj -> dynamic conv side=0
            self.dispatch_gemm(&enc, false, l.attn_conv_proj, self.arena.norm, self.arena.dyn_c, b);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.norm, dyn_off: self.arena.dyn_c, out_off: self.arena.conv, res_off: 0,
                base_off: l.attn_conv_base_off, e: self.e as u32, m_tokens: b as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 0, add_res: 0,
            }, 5);
            enc.dispatch((n_be.div_ceil(256), 1, 1), 256);
            enc.barrier();

            // Q, K, V concurrently
            self.dispatch_gemm(&enc, false, l.wq, self.arena.conv, self.arena.q, b);
            self.dispatch_gemm(&enc, false, l.wk, self.arena.conv, self.arena.k, b);
            self.dispatch_gemm(&enc, false, l.wv, self.arena.conv, self.arena.v, b);
            enc.barrier();

            // QK-Norm + NeoX RoPE in-place
            enc.pso(&self.p_qk_rope);
            enc.bytes(&DfQkRopeArgs {
                q_off: self.arena.q, k_off: self.arena.k, qn_off: l.q_norm_off, kn_off: l.k_norm_off,
                pos0: pos0 as u32, nh: self.nh as u32, nkv: self.nkv as u32, hd: self.hd as u32,
                rope_theta: self.rope_theta, eps: self.rms_eps,
            }, 5);
            enc.dispatch((self.nh + self.nkv, b, 1), self.hd);
            enc.barrier();

            // GQA-Shared Split-K SDPA over injected KV + scratch block KV
            let sa = DfSdpaArgs {
                q_off: self.arena.q, k_off: self.arena.k, v_off: self.arena.v,
                out_off: self.arena.sdpa, scratch_off: self.arena.sdpa_scr,
                kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                kv_cap: self.swa_cap as u32, swa: self.swa as u32, pos0: pos0 as u32,
                b_len: b as u32, nh: self.nh as u32, nkv: self.nkv as u32, hd: self.hd as u32,
                causal: u32::from(self.causal), scale,
            };
            enc.pso(&self.p_sdpa_splitk);
            enc.bytes(&sa, 5);
            enc.dispatch((self.nkv, b, 8), (self.nh / self.nkv) * 32);
            enc.barrier();

            enc.pso(&self.p_sdpa_reduce);
            enc.bytes(&sa, 5);
            enc.dispatch((self.nh, b, 1), 32);
            enc.barrier();

            // o_proj -> attn_conv side=1 + residual add into A.h
            self.dispatch_gemm(&enc, false, l.wo, self.arena.sdpa, self.arena.tmp, b);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.tmp, dyn_off: self.arena.dyn_c, out_off: self.arena.h, res_off: self.arena.h,
                base_off: l.attn_conv_base_off, e: self.e as u32, m_tokens: b as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 1, add_res: 1,
            }, 5);
            enc.dispatch((n_be.div_ceil(256), 1, 1), 256);
            enc.barrier();

            // Pre-FFN norm -> ffn_conv_proj -> ffn_conv side=0
            enc.pso(&self.p_rmsnorm);
            enc.bytes(&DfNormArgs {
                in_off: self.arena.h, out_off: self.arena.norm, w_off: l.ffn_norm_off,
                n: self.e as u32, eps: self.rms_eps,
            }, 5);
            enc.dispatch((b, 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.ffn_conv_proj, self.arena.norm, self.arena.dyn_c, b);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.norm, dyn_off: self.arena.dyn_c, out_off: self.arena.conv, res_off: 0,
                base_off: l.ffn_conv_base_off, e: self.e as u32, m_tokens: b as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 0, add_res: 0,
            }, 5);
            enc.dispatch((n_be.div_ceil(256), 1, 1), 256);
            enc.barrier();

            // SwiGLU FFN -> ffn_conv side=1 + residual add into A.h
            self.dispatch_gemm(&enc, false, l.ffn_gate, self.arena.conv, self.arena.ffg, b);
            self.dispatch_gemm(&enc, false, l.ffn_up, self.arena.conv, self.arena.ffu, b);
            enc.barrier();

            enc.pso(&self.p_swiglu);
            enc.bytes(&DfSwigluArgs { gate_off: self.arena.ffg, up_off: self.arena.ffu, out_off: self.arena.ffg, n: n_bff as u32 }, 5);
            enc.dispatch((n_bff.div_ceil(256), 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.ffn_down, self.arena.ffg, self.arena.tmp, b);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.tmp, dyn_off: self.arena.dyn_c, out_off: self.arena.h, res_off: self.arena.h,
                base_off: l.ffn_conv_base_off, e: self.e as u32, m_tokens: b as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 1, add_res: 1,
            }, 5);
            enc.dispatch((n_be.div_ceil(256), 1, 1), 256);
            enc.barrier();
        }

        // 3. Final output_norm on draft slots 1..B (n_draft tokens!)
        enc.pso(&self.p_rmsnorm);
        enc.bytes(&DfNormArgs {
            in_off: self.arena.h + self.e as u32, out_off: self.arena.norm, w_off: self.out_norm_off,
            n: self.e as u32, eps: self.rms_eps,
        }, 5);
        enc.dispatch((n_draft, 1, 1), 256);
        enc.barrier();

        // 4. Shared target LM head + selector_hidden concurrently!
        let pre_softcap = if self.softcap_post { 0.0 } else { self.softcap };
        enc.bytes(&DfLmHeadArgs {
            w_lo: target_out_w.lo(), w_hi: target_out_w.hi(), row_bytes: target_out_w.row_bytes,
            ty: target_out_w.ty, in_off: self.arena.norm, rows: target_out_w.rows, cols: target_out_w.cols,
            m_out: n_draft as u32, logit_scale: self.logit_scale, softcap: pre_softcap,
        }, 5);
        if target_out_w.ty == T_Q6_K && n_draft <= 7 {
            let rows_per_tg = if n_draft <= 4 { 8 } else { 4 };
            enc.pso(&self.p_lm_q6k_gemv[n_draft - 1]);
            enc.dispatch(((target_out_w.rows as usize).div_ceil(rows_per_tg), 1, 1), 128);
        } else {
            let lm_pso = match target_out_w.ty {
                T_Q8_0 => &self.p_lm_q8,
                T_Q4_K => &self.p_lm_q4k,
                T_Q6_K => &self.p_lm_q6k,
                _ => &self.p_lm_bf16,
            };
            enc.pso(lm_pso);
            enc.dispatch(((target_out_w.rows as usize).div_ceil(32), n_draft.div_ceil(16), 1), 128);
        }

        self.dispatch_gemm(&enc, false, self.sel_hidden, self.arena.norm, self.arena.gate, n_draft);
        enc.barrier();

        if self.logit_scale != 0.0 || pre_softcap > 0.0 {
            let n_log = n_draft * self.n_vocab;
            enc.pso(&self.p_softcap);
            enc.bytes(&DfSoftcapArgs { n: n_log as u32, logit_scale: self.logit_scale, softcap: pre_softcap }, 5);
            enc.dispatch((n_log.div_ceil(256), 1, 1), 256);
            enc.barrier();
        }

        // 5. Exact on-GPU Top-K (K = selector_top_k <= 16)
        enc.pso(&self.p_topk);
        enc.bytes(&TopKArgs { n_vocab: self.n_vocab as u32, k: self.selector_top_k as u32 }, 5);
        enc.dispatch((n_draft, 1, 1), 256);

        enc.end();
        cb.commit();
        wait_ok(&cb, "dflash2_draft");

        // 6. 20us CPU greedy selector lattice walk (reads ONLY 1 prev row + K next rows per position!)
        let k = self.selector_top_k;
        let rank = self.selector_rank;
        let (cand_ids, cand_vals, gates) = unsafe {
            let ids = std::slice::from_raw_parts(self.topk_ids_buf.contents().as_ptr() as *const u32, n_draft * k);
            let vals = std::slice::from_raw_parts(self.topk_vals_buf.contents().as_ptr() as *const f32, n_draft * k);
            let gs = std::slice::from_raw_parts((self.a_buf.contents().as_ptr() as *const f32).add(self.arena.gate as usize), n_draft * rank);
            (ids, vals, gs)
        };

        let mut prev_vec = vec![0.0f32; rank];
        let mut next_vec = vec![0.0f32; rank];
        let mut cond = vec![0.0f32; rank];
        let mut out: Vec<(u32, Vec<(u32, f32)>)> = Vec::with_capacity(n_draft);
        let mut step_p: Vec<f32> = Vec::with_capacity(n_draft);
        let mut scores = vec![0.0f32; k];
        let mut prev_tok = id_last;
        let sample = temp > 0.0;
        let eff_t = if sample { temp } else { 1.0f32 };

        for t in 0..n_draft {
            self.dequant_row(self.sel_prev, prev_tok as usize, &mut prev_vec);
            let g = &gates[t * rank..(t + 1) * rank];
            for r in 0..rank {
                cond[r] = prev_vec[r] * g[r];
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = 0usize;
            for c in 0..k {
                let cid = cand_ids[t * k + c];
                self.dequant_row(self.sel_next, cid as usize, &mut next_vec);
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += cond[r] * next_vec[r];
                }
                let mut sc = dot + cand_vals[t * k + c];
                if self.softcap_post && self.softcap > 0.0 {
                    sc = self.softcap * (sc / self.softcap).tanh();
                }
                scores[c] = sc;
                if sc > best_score {
                    best_score = sc;
                    best_idx = c;
                }
            }
            let mut probs = vec![0.0f32; k];
            let mut sum = 0.0f32;
            for c in 0..k {
                let p = ((scores[c] - best_score) / eff_t).exp();
                probs[c] = p;
                sum += p;
            }
            let inv = 1.0 / sum.max(1e-20);
            for p in &mut probs { *p *= inv; }

            if !sample {
                let best_tok = cand_ids[t * k + best_idx];
                step_p.push(probs[best_idx]);
                out.push((best_tok, Vec::new()));
                prev_tok = best_tok;
            } else {
                let mut order: Vec<usize> = (0..k).collect();
                order.sort_by_key(|&c| cand_ids[t * k + c]);
                let mut u = next_f64(rng);
                let mut chosen = best_idx;
                for &c in &order {
                    u -= probs[c] as f64;
                    if u < 0.0 {
                        chosen = c;
                        break;
                    }
                }
                let q_dist: Vec<(u32, f32)> = (0..k).map(|c| (cand_ids[t * k + c], probs[c])).collect();
                let chosen_tok = cand_ids[t * k + chosen];
                // CRITICAL (lossless AdaptiveK): use `probs[best_idx]` (max_c q_t(c)), which depends ONLY on
                // previously committed tokens x_{<t} and NEVER on the random draw `chosen` at step t!
                step_p.push(probs[best_idx]);
                out.push((chosen_tok, q_dist));
                prev_tok = chosen_tok;
            }
        }
        (out, step_p)
    }

    /// Dinkelbach AdaptiveK controller for 256-expert MoE:
    /// picks K* in 0..=step_p.len() maximizing expected accepted tokens / total round time!
    pub fn choose_adaptive_k(step_p: &[f32], overhead_ms: f64, verify_ms: &[f64; 8]) -> usize {
        let mut best_k = 0usize;
        let mut best_rate = 1.0 / (overhead_ms + verify_ms[0]);
        let mut surv = 1.0f64;
        let mut exp_acc = 1.0f64;
        for (i, &pi) in step_p.iter().enumerate() {
            let k = i + 1;
            if k >= verify_ms.len() { break; }
            surv *= pi as f64;
            exp_acc += surv;
            let rate = exp_acc / (overhead_ms + verify_ms[k]);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        best_k
    }

    fn dequant_row(&self, w: WRef, row: usize, dst: &mut [f32]) {
        assert!(row < w.rows as usize && dst.len() == w.cols as usize);
        let off = w.off as usize + row * (w.row_bytes as usize);
        let bytes = unsafe { std::slice::from_raw_parts(self.gguf.map.add(off), w.row_bytes as usize) };
        match w.ty {
            T_Q8_0 => {
                let nb = dst.len() / 32;
                for ib in 0..nb {
                    let b = &bytes[ib * 34..(ib + 1) * 34];
                    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for j in 0..32 {
                        dst[ib * 32 + j] = d * (b[2 + j] as i8 as f32);
                    }
                }
            }
            T_BF16 => {
                for i in 0..dst.len() {
                    let u = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                    dst[i] = f32::from_bits((u as u32) << 16);
                }
            }
            other => panic!("unsupported selector tensor type {other}"),
        }
    }
}

#[inline]
fn next_f64(state: &mut u64) -> f64 {
    let mut x = *state;
    if x == 0 { x = 0x9E37_79B9_7F4A_7C15; }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }
}
