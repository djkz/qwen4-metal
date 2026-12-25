#![allow(dead_code)]
//! Qwen4-35B-A3B Hand-Fused Metal 4 Engine:
//!   - Shard 1 (23.02 GiB) zero-copy Metal GPU mmap
//!   - Shard 2 (10.73 GiB `per_layer_token_embd.weight`) pure CPU mmap (-10.73 GiB GPU RAM!)
//!   - 4-stream Hyper-Connections + Layer-1 PLE + 30 Gated DeltaNet SSM (9-slot O(1) rollback ring)
//!     + 10 QSA Sparse-Indexed Full Attention (top-512 blocks = 2048 KV tokens @ any ctx!)
//!     + 256-expert Top-8 MoE + sigmoid-gated Shared Expert
//!   - DFlash-2 `hc_stream_mean` taps at layers [20, 24, 28, 32, 36]

use crate::gguf::{type_block, type_name, Gguf, Tensor, Value, T_BF16, T_F16, T_F32, T_IQ4_NL, T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0};
use crate::metal::{wait_ok, Buf, Enc, Gpu, Pso};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::time::Instant;

pub const E: usize = 2048;
pub const HC: usize = 4;
pub const HC_DIM: usize = HC * E; // 8192
pub const HC_LR: usize = 256;
pub const N_LAYERS: usize = 40;
pub const N_GDN: usize = 30;
pub const N_QSA: usize = 10;
pub const GDN_CH: usize = 8192;
pub const GDN_Z: usize = 4096;
pub const GDN_HV: usize = 32;
pub const GDN_HD: usize = 128;
pub const GDN_SNAP: usize = 9;
pub const QSA_NH: usize = 16;
pub const QSA_NKV: usize = 2;
pub const QSA_HD: usize = 256;
pub const IDX_NH: usize = 4;
pub const IDX_HD: usize = 128;
pub const KPOOL: usize = 4;
pub const TOP_BLK: usize = 512;
pub const N_EXP: usize = 256;
pub const TOP_EXP: usize = 8;
pub const FF_EXP: usize = 512;
pub const SPLITS: usize = 16;
pub const MAX_BATCH: usize = 512;
pub const MAX_VERIFY: usize = 8;
pub const DFLASH_TAPS: [usize; 5] = [20, 24, 28, 32, 36];

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

const KERNEL_SRC: &str = include_str!("qwen4.metal");
const KERNELS: &[&str] = &[
    "k_q4_gemv_m1", "k_q4_gemv_m2", "k_q4_gemv_m3", "k_q4_gemv_m4",
    "k_q4_gemv_m5", "k_q4_gemv_m6", "k_q4_gemv_m7", "k_q4_gemv_m8",
    "k_q4_hc_up_mix_m1", "k_q4_hc_up_mix_m2", "k_q4_hc_up_mix_m3", "k_q4_hc_up_mix_m4",
    "k_q4_hc_up_mix_m5", "k_q4_hc_up_mix_m6", "k_q4_hc_up_mix_m7", "k_q4_hc_up_mix_m8",
    "k_q4_gemm_mt_q8_0",
    "k_q4_gemm_mt_bf16",
    "k_q4_gemm_mt64_q8_0",
    "k_q4_gemm_mt64_bf16",
    "k_q4_lm_mt_q6k",
    "k_q4_lm_q6k_m1", "k_q4_lm_q6k_m2", "k_q4_lm_q6k_m3", "k_q4_lm_q6k_m4",
    "k_q4_lm_q6k_m5", "k_q4_lm_q6k_m6", "k_q4_lm_q6k_m7", "k_q4_lm_q6k_m8",
    "k_q4_embed_hc",
    "k_q4_hc_tap",
    "k_q4_hc_norm",
    "k_q4_hc_lo_silu",
    "k_q4_hc_mix_out",
    "k_q4_hc_combine_norm",
    "k_q4_moe_reduce_hc_combine_norm",
    "k_q4_ple_gate",
    "k_q4_ple_conv_add",
    "k_q4_gdn_conv",
    "k_q4_gdn_conv_prefill",
    "k_q4_gdn_recurrence",
    "k_q4_gdn_out_norm",
    "k_q4_qsa_qk_rope_kv",
    "k_q4_qsa_idx_qk",
    "k_q4_qsa_idx_pool",
    "k_q4_qsa_idx_score",
    "k_q4_qsa_topk_blocks",
    "k_q4_qsa_sdpa_splitk",
    "k_q4_qsa_sdpa_reduce",
    "k_q4_qsa_union4",
    "k_q4_qsa_sdpa_prefill4",
    "k_q4_moe_router_dot_m1", "k_q4_moe_router_dot_m2", "k_q4_moe_router_dot_m3", "k_q4_moe_router_dot_m4",
    "k_q4_moe_router_dot_m5", "k_q4_moe_router_dot_m6", "k_q4_moe_router_dot_m7", "k_q4_moe_router_dot_m8",
    "k_q4_moe_router_gemm",
    "k_q4_moe_router_topk",
    "k_q4_moe_router_topk_group",
    "k_q4_moe_gate_up",
    "k_q4_moe_down_reduce",
    "k_q4_moe_group",
    "k_q4_moe_gather_in",
    "k_q4_moe_swiglu_h",
    "k_q4_moe_mt_q4k",
    "k_q4_moe_mt_q5k",
    "k_q4_moe_mt_q6k",
    "k_q4_moe_gate_up_dedup",
    "k_q4_moe_down_dedup",
    "k_q4_swiglu",
];

#[repr(C)] struct GemmArgs { w_lo: u32, w_hi: u32, row_bytes: u32, ty: u32, in_off: u32, out_off: u32, rows: u32, cols: u32, m_total: u32, inj_off: u32, hc_post: u32 }
#[repr(C)] struct HcUpMixArgs { w_lo: u32, w_hi: u32, row_bytes: u32, in_lo_off: u32, xn_off: u32, out_off: u32 }
#[repr(C)] struct EmbedArgs { emb_lo: u32, emb_hi: u32, row_bytes: u32, out_off: u32 }
#[repr(C)] struct TapArgs { src_off: u32, tap_idx: u32, n_taps: u32 }
#[repr(C)] struct HcNormArgs { in_off: u32, out_off: u32, out_h_off: u32, w_off: u32, eps: f32 }
#[repr(C)] struct HcLoArgs { src_off: u32, lo_off: u32, lo_h_off: u32, inj_off: u32, has_inj: u32 }
#[repr(C)] struct HcMixOutArgs { xn_off: u32, gate_off: u32, out_off: u32, out_h_off: u32 }
#[repr(C)] struct HcCombNormArgs { res_off: u32, blk_off: u32, inj_off: u32, norm_out_off: u32, norm_out_h_off: u32, w_off: u32, do_norm: u32, eps: f32 }
#[repr(C)] struct MoeReduceHcArgs { exp_out_off: u32, exp_inv_off: u32, exp_w_off: u32, shexp_out_off: u32, sh_val_off: u32, res_off: u32, inj_off: u32, norm_out_off: u32, norm_out_h_off: u32, w_off: u32, do_norm: u32, eps: f32 }
#[repr(C)] struct PleGateArgs { res_off: u32, key_off: u32, val_off: u32, gated_off: u32, norm_off: u32, nk_off: u32, nq_off: u32, nc_off: u32, eps: f32 }
#[repr(C)] struct PleConvArgs { res_off: u32, gated_off: u32, norm_off: u32, conv_w_off: u32, m_tokens: u32, read_slot: u32, save_snaps: u32 }
#[repr(C)] struct GdnConvArgs { qkvz_off: u32, conv_out_off: u32, ba_off: u32, g_off: u32, b_off: u32, conv_w_off: u32, dt_off: u32, a_off: u32, layer_idx: u32, m_tokens: u32, read_slot: u32, save_snaps: u32, write_bank: u32 }
#[repr(C)] struct GdnRecArgs { conv_out_off: u32, g_off: u32, b_off: u32, out_off: u32, layer_idx: u32, m_tokens: u32, replay_n: u32, save_snaps: u32, read_bank: u32, eps: f32 }
#[repr(C)] struct GdnOutNormArgs { y_off: u32, y_h_off: u32, qkvz_off: u32, w_off: u32, layer_idx: u32, m_tokens: u32, read_slot: u32, save_conv: u32, eps: f32 }
#[repr(C)] struct QsaQkArgs { qg_off: u32, k_off: u32, v_off: u32, q_out_off: u32, gate_out_off: u32, qn_off: u32, kn_off: u32, kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, pos0: u32, rope_theta: f32, eps: f32 }
#[repr(C)] struct QsaIdxPrepArgs { iq_off: u32, ik_off: u32, iqn_off: u32, ikn_off: u32, idx_off_lo: u32, idx_off_hi: u32, max_ctx: u32, pos0: u32, m_tokens: u32, rope_theta: f32, eps: f32 }
#[repr(C)] struct QsaPoolArgs { ikn_off: u32, idx_off_lo: u32, idx_off_hi: u32, max_ctx: u32, b_start: u32, rope_theta: f32, eps: f32 }
#[repr(C)] struct QsaScoreArgs { iq_off: u32, scores_off: u32, idx_off_lo: u32, idx_off_hi: u32, max_ctx: u32, pos0: u32, n_pool: u32, m_tokens: u32 }
#[repr(C)] struct QsaTopkArgs { scores_off: u32, n_pool: u32 }
#[repr(C)] struct QsaSdpaArgs { q_off: u32, gate_off: u32, out_off: u32, out_h_off: u32, scratch_off: u32, kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, pos0: u32, use_sparse: u32, n_sel_blks: u32, m_tokens: u32, union_off: u32, n_splits: u32, scale: f32 }
#[repr(C)] struct RouterArgs { in_off: u32, router_off: u32, shgate_off: u32, sh_val_off: u32, exp_ids_off: u32, exp_w_off: u32, router_logits_off: u32, m_tokens: u32 }
#[repr(C)] struct RouterGroupArgs { router_logits_off: u32, exp_ids_off: u32, exp_w_off: u32, exp_off_off: u32, exp_assign_off: u32, exp_inv_off: u32, m_tokens: u32 }
#[repr(C)] struct MoeGateUpArgs { wg_lo: u32, wg_hi: u32, wg_row_bytes: u32, wg_ty: u32, wu_lo: u32, wu_hi: u32, wu_row_bytes: u32, wu_ty: u32, in_off: u32, exp_ids_off: u32, mid_off: u32 }
#[repr(C)] struct MoeDownArgs { wd_lo: u32, wd_hi: u32, wd_row_bytes: u32, wd_ty: u32, mid_off: u32, exp_ids_off: u32, exp_w_off: u32, shexp_out_off: u32, sh_val_off: u32, out_off: u32 }
#[repr(C)] struct MoeGroupArgs { exp_ids_off: u32, exp_off_off: u32, exp_assign_off: u32, exp_inv_off: u32, m_tokens: u32 }
#[repr(C)] struct MoeGatherArgs { in_off: u32, exp_assign_off: u32, out_h_off: u32 }
#[repr(C)] struct MoeSwigluHArgs { g_off: u32, u_off: u32, out_h_off: u32, n: u32 }
#[repr(C)] struct MoeMtArgs { w_lo: u32, w_hi: u32, row_bytes: u32, rows: u32, cols: u32, in_h_off: u32, exp_off_off: u32, out_off: u32 }
#[repr(C)] struct MoeDedupGateUpArgs { wg_lo: u32, wg_hi: u32, wg_row_bytes: u32, wg_ty: u32, wu_lo: u32, wu_hi: u32, wu_row_bytes: u32, wu_ty: u32, in_off: u32, exp_off_off: u32, exp_assign_off: u32, mid_off: u32 }
#[repr(C)] struct MoeDedupDownArgs { wd_lo: u32, wd_hi: u32, wd_row_bytes: u32, wd_ty: u32, mid_off: u32, exp_off_off: u32, exp_out_off: u32 }
#[repr(C)] struct SwigluArgs { gate_off: u32, up_off: u32, out_off: u32, out_h_off: u32, n: u32 }

#[derive(Clone, Copy)]
pub struct WRef { pub off: u64, pub row_bytes: u32, pub ty: u32, pub rows: u32, pub cols: u32 }
impl WRef {
    fn from_2d(t: &Tensor, role: &str, allowed: &[u32], exp_cols: usize, exp_rows: usize) -> Self {
        assert!(allowed.contains(&t.ty), "unsupported type {} for {role} ({})", type_name(t.ty), t.name);
        assert_eq!((t.ne[0] as usize, t.ne[1] as usize), (exp_cols, exp_rows), "shape mismatch for {}", t.name);
        let (_bs, be) = type_block(t.ty);
        assert_eq!(exp_cols % be, 0);
        Self { off: t.file_off, row_bytes: t.row_bytes() as u32, ty: t.ty, rows: exp_rows as u32, cols: exp_cols as u32 }
    }
    fn from_3d_exp(t: &Tensor, role: &str, allowed: &[u32], exp_cols: usize, exp_rows: usize, exp_n: usize) -> Self {
        assert!(allowed.contains(&t.ty), "unsupported type {} for {role} ({})", type_name(t.ty), t.name);
        assert_eq!(t.ne.len(), 3, "expected 3D expert tensor {}", t.name);
        assert_eq!((t.ne[0] as usize, t.ne[1] as usize, t.ne[2] as usize), (exp_cols, exp_rows, exp_n), "shape mismatch for {}", t.name);
        Self { off: t.file_off, row_bytes: t.row_bytes() as u32, ty: t.ty, rows: exp_rows as u32, cols: exp_cols as u32 }
    }
    pub fn lo(self) -> u32 { self.off as u32 }
    pub fn hi(self) -> u32 { (self.off >> 32) as u32 }
}

struct PleWeights {
    key: WRef,
    val: WRef,
    norm_key_off: u32,
    norm_qry_off: u32,
    norm_conv_off: u32,
    conv1d_off: u32,
}

enum Mixer {
    Gdn {
        gdn_idx: u32,
        wqkv_z: WRef,
        w_ba: WRef,
        w_out: WRef,
        conv_w_off: u32,
        dt_off: u32,
        a_off: u32,
        norm_off: u32,
    },
    Qsa {
        kv_off_halves: u64,
        idx_off_halves: u64,
        wq: WRef,
        wk: WRef,
        wv: WRef,
        wo: WRef,
        qn_off: u32,
        kn_off: u32,
        idx_q: WRef,
        idx_k: WRef,
        idx_qn_off: u32,
        idx_kn_off: u32,
    },
}

struct Layer {
    hc_attn_norm_off: u32,
    hc_attn_down_inj: WRef,
    hc_attn_up: WRef,
    hc_ffn_norm_off: u32,
    hc_ffn_down_inj: WRef,
    hc_ffn_up: WRef,
    ple: Option<PleWeights>,
    mixer: Mixer,
    router_off: u32,
    shgate_off: u32,
    ffn_gate_exps: WRef,
    ffn_up_exps: WRef,
    ffn_down_exps: WRef,
    ffn_gate_sh: WRef,
    ffn_up_sh: WRef,
    ffn_down_sh: WRef,
}

struct PleConfig {
    ngram_size: usize,
    heads_per_ngram: usize,
    n_heads: usize,
    head_dim: usize,
    eos_tok: u32,
    multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    table_off: u64,
    table_row_bytes: usize,
}

// Batched activation arena offsets (f32 elements, sized for MAX_BATCH = 64)
const A_RES_HC: u32     = 0;                                             // [64 * 8192]
const A_HC_NORM: u32    = A_RES_HC + (MAX_BATCH * HC_DIM) as u32;        // [64 * 8192]
const A_HC_LOINJ: u32   = A_HC_NORM + (MAX_BATCH * HC_DIM) as u32;       // [64 * 260]
const A_HC_LO: u32      = A_HC_LOINJ + (MAX_BATCH * (HC_LR + HC)) as u32;// [64 * 256]
const A_HC_INJ: u32     = A_HC_LO + (MAX_BATCH * HC_LR) as u32;          // [64 * 4]
const A_HC_GATE: u32    = A_HC_INJ + (MAX_BATCH * HC) as u32;            // [64 * 8192]
const A_CUR: u32        = A_HC_GATE + (MAX_BATCH * HC_DIM) as u32;       // [64 * 2048]
const A_PLE_EMB: u32    = A_CUR + (MAX_BATCH * E) as u32;                // [64 * 2048] (written by CPU from Shard 2!)
const A_PLE_KEY: u32    = A_PLE_EMB + (MAX_BATCH * E) as u32;            // [64 * 8192]
const A_PLE_VAL: u32    = A_PLE_KEY + (MAX_BATCH * HC_DIM) as u32;       // [64 * 2048]
const A_PLE_GATED: u32  = A_PLE_VAL + (MAX_BATCH * E) as u32;            // [64 * 8192]
const A_PLE_NORM: u32   = A_PLE_GATED + (MAX_BATCH * HC_DIM) as u32;     // [64 * 8192]
// Mixer scratch (reused between GDN and QSA)
const A_QKVZ: u32       = A_PLE_NORM + (MAX_BATCH * HC_DIM) as u32;      // [64 * 12288] (GDN qkvz / QSA qg)
const A_CONV_OUT: u32   = A_QKVZ + (MAX_BATCH * (GDN_CH + GDN_Z)) as u32;// [64 * 8192]  (GDN conv / QSA q+gate)
const A_BA: u32         = A_CONV_OUT + (MAX_BATCH * GDN_CH) as u32;      // [64 * 64]
const A_GDN_G: u32      = A_BA + (MAX_BATCH * 64) as u32;                // [64 * 32]
const A_GDN_B: u32      = A_GDN_G + (MAX_BATCH * GDN_HV) as u32;         // [64 * 32]
const A_MIX_OUT: u32    = A_GDN_B + (MAX_BATCH * GDN_HV) as u32;         // [64 * 4096] (GDN y / QSA sdpa)
const A_QSA_K: u32      = A_MIX_OUT + (MAX_BATCH * GDN_Z) as u32;        // [64 * 512]
const A_QSA_V: u32      = A_QSA_K + (MAX_BATCH * QSA_NKV * QSA_HD) as u32;// [64 * 512]
const A_IDX_Q: u32      = A_QSA_V + (MAX_BATCH * QSA_NKV * QSA_HD) as u32;// [64 * 512]
const A_IDX_K: u32      = A_IDX_Q + (MAX_BATCH * IDX_NH * IDX_HD) as u32; // [64 * 128]
const A_BLK_OUT: u32    = A_IDX_K + (MAX_BATCH * IDX_HD) as u32;         // [64 * 2048]
// MoE scratch
const A_SH_VAL: u32     = A_BLK_OUT + (MAX_BATCH * E) as u32;            // [64]
const A_EXP_IDS: u32    = A_SH_VAL + MAX_BATCH as u32;                   // [64 * 8]
const A_EXP_W: u32      = A_EXP_IDS + (MAX_BATCH * TOP_EXP) as u32;      // [64 * 8]
const A_R_LOGITS: u32   = A_EXP_W + (MAX_BATCH * TOP_EXP) as u32;        // [64 * 256]
const A_MOE_MID: u32    = A_R_LOGITS + (MAX_BATCH * N_EXP) as u32;       // [64 * 8 * 512]
const A_SH_G: u32       = A_MOE_MID + (MAX_BATCH * TOP_EXP * FF_EXP) as u32; // [64 * 512]
const A_SH_U: u32       = A_SH_G + (MAX_BATCH * FF_EXP) as u32;          // [64 * 512]
const A_SH_OUT: u32     = A_SH_U + (MAX_BATCH * FF_EXP) as u32;          // [64 * 2048]
const A_EXP_OFF: u32    = A_SH_OUT + (MAX_BATCH * E) as u32;             // [516] u32 (0..257 offsets, 257 n_act, 260..516 active_eids; 16B aligned!)
const A_EXP_ASG: u32    = A_EXP_OFF + 516u32;                            // [MAX_BATCH * 8] u32 packed (m*8+slot)
const A_EXP_INV: u32    = A_EXP_ASG + (MAX_BATCH * TOP_EXP) as u32;      // [MAX_BATCH * 8] u32 inverse map pair -> grp_idx
const A_MOE_XH: u32     = A_EXP_INV + (MAX_BATCH * TOP_EXP) as u32;      // [MAX_BATCH * 8 * E] half (half-size in f32 words!)
const A_MOE_G: u32      = A_MOE_XH + (MAX_BATCH * TOP_EXP * E / 2) as u32; // [MAX_BATCH * 8 * FF_EXP] f32
const A_MOE_U: u32      = A_MOE_G + (MAX_BATCH * TOP_EXP * FF_EXP) as u32; // [MAX_BATCH * 8 * FF_EXP] f32
const A_MOE_MIDH: u32   = A_MOE_U + (MAX_BATCH * TOP_EXP * FF_EXP) as u32; // [MAX_BATCH * 8 * FF_EXP] half
const A_EXP_OUT: u32    = A_MOE_MIDH + (MAX_BATCH * TOP_EXP * FF_EXP / 2) as u32; // [MAX_BATCH * 8 * E] f32
// Dedicated FP16 shadow slabs written inside existing norm/mix epilogues (0 extra barriers, ~15 MiB total!)
const A_HC_NORM_H: u32  = A_EXP_OUT + (MAX_BATCH * TOP_EXP * E) as u32;    // [MAX_BATCH * HC_DIM] half
const A_HC_LO_H: u32    = A_HC_NORM_H + (MAX_BATCH * HC_DIM / 2) as u32;   // [MAX_BATCH * HC_LR] half
const A_CUR_H: u32      = A_HC_LO_H + (MAX_BATCH * HC_LR / 2) as u32;      // [MAX_BATCH * E] half
const A_MIX_OUT_H: u32  = A_CUR_H + (MAX_BATCH * E / 2) as u32;            // [MAX_BATCH * GDN_Z] half
const A_SH_G_H: u32     = A_MIX_OUT_H + (MAX_BATCH * GDN_Z / 2) as u32;    // [MAX_BATCH * FF_EXP] half
const A_PLE_EMB_H: u32  = A_SH_G_H + (MAX_BATCH * FF_EXP / 2) as u32;      // [MAX_BATCH * E] half
// QSA Split-K scratch + Indexer score buffer (sized dynamically at end of arena!)
const A_SDPA_SCR: u32   = A_PLE_EMB_H + (MAX_BATCH * E / 2) as u32;        // [MAX_BATCH * 16 * 16 * 260]
const A_IDX_SCORES: u32 = A_SDPA_SCR + (MAX_BATCH * QSA_NH * SPLITS * (QSA_HD + 4)) as u32;

const A_QSA_UNION: u32  = A_EXP_OUT; // Aliased 32 MiB scratch for Q_GRP=4 QSA union table (6 MiB needed; dead during QSA!)
const GDN_PEND_STRIDE: usize = GDN_CH + 2 * GDN_HV;

#[derive(Default)]
pub struct PromptCheckpoint {
    pub pos: usize,
    pub token_history: Vec<u32>,
    ple_hist: Option<Buf>,
    gdn_conv: Option<Buf>,
    gdn_ssm: Option<Buf>,
}

pub struct Qwen4Engine {
    // Drop safety: Metal buffers referencing `shard1` mmap MUST drop before `shard1`!
    pub w_buf: Buf,
    pb_buf: Buf,
    a_buf: Buf,
    kv_buf: Buf,
    idx_kv_buf: Buf,
    sel_buf: Buf,
    ple_hist_buf: Buf,
    gdn_conv_buf: Buf,
    gdn_ssm_buf: Buf,
    gdn_pend_buf: Buf,
    logits_buf: Buf,
    toks_buf: Buf,
    pub tap_buf: Buf,
    pub gpu: Gpu,
    pub shard1: Gguf,
    shard2: Gguf,

    p_gemv: [Pso; 8],
    p_hc_up_mix: [Pso; 8],
    p_gemm_q8: Pso,
    p_gemm_bf16: Pso,
    p_gemm64_q8: Pso,
    p_gemm64_bf16: Pso,
    p_lm_mt_q6k: Pso,
    p_lm_gemv_q6k: [Pso; 8],
    p_embed_hc: Pso,
    p_hc_tap: Pso,
    p_hc_norm: Pso,
    p_hc_lo_silu: Pso,
    p_hc_mix_out: Pso,
    p_hc_combine_norm: Pso,
    p_moe_reduce_hc_norm: Pso,
    p_ple_gate: Pso,
    p_ple_conv_add: Pso,
    p_gdn_conv: Pso,
    p_gdn_conv_prefill: Pso,
    p_gdn_rec: Pso,
    p_gdn_out_norm: Pso,
    p_qsa_qk: Pso,
    p_qsa_idx_qk: Pso,
    p_qsa_idx_pool: Pso,
    p_qsa_idx_score: Pso,
    p_qsa_topk: Pso,
    p_qsa_sdpa_splitk: Pso,
    p_qsa_sdpa_reduce: Pso,
    p_qsa_union4: Pso,
    p_qsa_sdpa_prefill4: Pso,
    p_moe_router_dot: [Pso; 8],
    p_moe_router_gemm: Pso,
    p_moe_router_topk: Pso,
    p_moe_router_topk_group: Pso,
    p_moe_gate_up: Pso,
    p_moe_down: Pso,
    p_moe_group: Pso,
    p_moe_gather_in: Pso,
    p_moe_swiglu_h: Pso,
    p_moe_mt_q4k: Pso,
    p_moe_mt_q5k: Pso,
    p_moe_mt_q6k: Pso,
    p_moe_gate_up_dedup: Pso,
    p_moe_down_dedup: Pso,
    p_swiglu: Pso,

    layers: Vec<Layer>,
    ple_cfg: PleConfig,
    pub emb: WRef,
    pub out_w: WRef,
    hc_head_norm_off: u32,
    hc_head_down: WRef,
    hc_head_up: WRef,

    pub n_vocab: usize,
    pub max_ctx: usize,
    pub pos: usize,
    active_slot: usize,
    pending_gdn_replay: usize,
    pend_bank: u32,
    valid_logits: usize,
    valid_taps: usize,
    token_history: Vec<u32>,
    rms_eps: f32,
    rope_theta: f32,
}

impl Qwen4Engine {
    /// Load Qwen4-35B-A3B at its full native GGUF `context_length` (lazy shared KV, zero artificial cap!).
    pub fn load(shard1_path: &str, shard2_path: &str) -> std::io::Result<Self> {
        let t0 = Instant::now();
        let shard1 = Gguf::open(shard1_path)?;
        let shard2 = Gguf::open(shard2_path)?;
        shard2.advise_random();
        let max_ctx = shard1.u("qwen4exp.context_length") as usize;

        let n_layer_all = shard1.u("qwen4exp.block_count") as usize;
        let nextn = shard1.kv.get("qwen4exp.nextn_predict_layers").and_then(|v| match v { Value::U(u) => Some(*u as usize), _ => None }).unwrap_or(0);
        let n_layer = n_layer_all - nextn;
        assert_eq!(n_layer, N_LAYERS, "expected 40 trunk layers, got {n_layer}");
        assert_eq!(shard1.u("qwen4exp.embedding_length") as usize, E);
        let rms_eps = shard1.f("qwen4exp.attention.layer_norm_rms_epsilon") as f32;
        let rope_theta = shard1.f("qwen4exp.rope.freq_base") as f32;

        let emb_t = shard1.tensor("token_embd.weight");
        let out_t = shard1.tensor("output.weight");
        let n_vocab = out_t.ne[1] as usize;
        let emb = WRef::from_2d(emb_t, "token_embd", &[T_IQ4_NL], E, n_vocab);
        let out_w = WRef::from_2d(out_t, "output", &[T_Q6_K], E, n_vocab);

        // PLE CPU-mmap config from Shard 2
        let ple_t = shard2.tensor("per_layer_token_embd.weight");
        assert_eq!(ple_t.ty, T_IQ4_NL, "PLE table must be IQ4_NL");
        let ple_ngram = shard1.u("qwen4exp.ple.ngram_size") as usize;
        let ple_hpn = shard1.u("qwen4exp.ple.heads_per_ngram") as usize;
        let ple_cfg = PleConfig {
            ngram_size: ple_ngram,
            heads_per_ngram: ple_hpn,
            n_heads: (ple_ngram - 1) * ple_hpn,
            head_dim: ple_t.ne[0] as usize,
            eos_tok: shard1.u("qwen4exp.ple.eos_token_id") as u32,
            multipliers: shard1.u64_arr("qwen4exp.ple.layer_multipliers"),
            head_offsets: shard1.u64_arr("qwen4exp.ple.head_offsets"),
            head_vocab_sizes: shard1.u64_arr("qwen4exp.ple.head_vocab_sizes"),
            table_off: ple_t.file_off,
            table_row_bytes: ple_t.row_bytes() as usize,
        };
        assert_eq!(ple_cfg.n_heads * ple_cfg.head_dim, E);

        // Pack all small F32/F16 norms, biases, conv weights, and F32 MoE routers into pb_buf
        let mut pb: Vec<u8> = Vec::new();
        let mut push_f32 = |name: &str, exp_elems: usize| -> u32 {
            // 16-byte align for float4 router loads
            while pb.len() % 16 != 0 { pb.push(0); }
            let off = pb.len() as u32;
            let t = shard1.tensor(name);
            let n: u64 = t.ne.iter().product();
            assert_eq!(n as usize, exp_elems, "tensor {name} elems {n} != {exp_elems}");
            match t.ty {
                T_F32 => pb.extend_from_slice(shard1.bytes(t)),
                T_F16 => {
                    let raw = shard1.bytes(t);
                    for i in 0..exp_elems {
                        let h = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                        pb.extend_from_slice(&f16_to_f32(h).to_le_bytes());
                    }
                }
                other => panic!("expected F32/F16 for {name}, got {}", type_name(other)),
            }
            off
        };

        let hc_head_norm_off = push_f32("output_hc_norm.weight", HC_DIM);
        let hc_head_down = WRef::from_2d(shard1.tensor("output_hc_down.weight"), "output_hc_down", &[T_Q8_0], HC_DIM, HC_LR);
        let hc_head_up = WRef::from_2d(shard1.tensor("output_hc_up.weight"), "output_hc_up", &[T_Q8_0], HC_LR, HC_DIM);

        let mut layers = Vec::with_capacity(N_LAYERS);
        let mut gdn_idx = 0u32;
        let mut kv_off_halves = 0u64;
        let mut idx_off_halves = 0u64;
        let max_pools = max_ctx.div_ceil(KPOOL);

        for il in 0..N_LAYERS {
            let is_recr = (il + 1) % 4 != 0;
            let ple = if il == 1 {
                Some(PleWeights {
                    key: WRef::from_2d(shard1.tensor(&format!("blk.{il}.ple_key.weight")), "ple_key", &[T_BF16], E, HC_DIM),
                    val: WRef::from_2d(shard1.tensor(&format!("blk.{il}.ple_value.weight")), "ple_val", &[T_BF16], E, E),
                    norm_key_off: push_f32(&format!("blk.{il}.ple_norm_key.weight"), HC_DIM),
                    norm_qry_off: push_f32(&format!("blk.{il}.ple_norm_query.weight"), HC_DIM),
                    norm_conv_off: push_f32(&format!("blk.{il}.ple_norm_conv.weight"), HC_DIM),
                    conv1d_off: push_f32(&format!("blk.{il}.ple_conv1d.weight"), 4 * HC_DIM),
                })
            } else {
                None
            };

            let mixer = if is_recr {
                let m = Mixer::Gdn {
                    gdn_idx,
                    wqkv_z: WRef::from_2d(shard1.tensor(&format!("blk.{il}.attn_qkv_gate.weight")), "wqkv_z", &[T_Q8_0], E, GDN_CH + GDN_Z),
                    w_ba: WRef::from_2d(shard1.tensor(&format!("blk.{il}.ssm_beta_alpha.weight")), "w_ba", &[T_Q8_0], E, 2 * GDN_HV),
                    w_out: WRef::from_2d(shard1.tensor(&format!("blk.{il}.ssm_out.weight")), "ssm_out", &[T_Q8_0], GDN_Z, E),
                    conv_w_off: push_f32(&format!("blk.{il}.ssm_conv1d.weight"), 4 * GDN_CH),
                    dt_off: push_f32(&format!("blk.{il}.ssm_dt.bias"), GDN_HV),
                    a_off: push_f32(&format!("blk.{il}.ssm_a"), GDN_HV),
                    norm_off: push_f32(&format!("blk.{il}.ssm_norm.weight"), GDN_HD),
                };
                gdn_idx += 1;
                m
            } else {
                let m = Mixer::Qsa {
                    kv_off_halves,
                    idx_off_halves,
                    wq: WRef::from_2d(shard1.tensor(&format!("blk.{il}.attn_q.weight")), "wq", &[T_Q8_0], E, QSA_NH * QSA_HD * 2),
                    wk: WRef::from_2d(shard1.tensor(&format!("blk.{il}.attn_k.weight")), "wk", &[T_Q8_0], E, QSA_NKV * QSA_HD),
                    wv: WRef::from_2d(shard1.tensor(&format!("blk.{il}.attn_v.weight")), "wv", &[T_Q8_0], E, QSA_NKV * QSA_HD),
                    wo: WRef::from_2d(shard1.tensor(&format!("blk.{il}.attn_output.weight")), "wo", &[T_Q8_0], QSA_NH * QSA_HD, E),
                    qn_off: push_f32(&format!("blk.{il}.attn_q_norm.weight"), QSA_HD),
                    kn_off: push_f32(&format!("blk.{il}.attn_k_norm.weight"), QSA_HD),
                    idx_q: WRef::from_2d(shard1.tensor(&format!("blk.{il}.indexer.q_proj.weight")), "idx_q", &[T_BF16], E, IDX_NH * IDX_HD),
                    idx_k: WRef::from_2d(shard1.tensor(&format!("blk.{il}.indexer.k_proj.weight")), "idx_k", &[T_BF16], E, IDX_HD),
                    idx_qn_off: push_f32(&format!("blk.{il}.indexer.q_norm.weight"), IDX_HD),
                    idx_kn_off: push_f32(&format!("blk.{il}.indexer.k_norm.weight"), IDX_HD),
                };
                kv_off_halves += 2u64 * (max_ctx as u64) * ((QSA_NKV * QSA_HD) as u64);
                idx_off_halves += ((max_ctx + max_pools) as u64) * (IDX_HD as u64);
                m
            };

            layers.push(Layer {
                hc_attn_norm_off: push_f32(&format!("blk.{il}.hc_attn_norm.weight"), HC_DIM),
                hc_attn_down_inj: WRef::from_2d(shard1.tensor(&format!("blk.{il}.hc_attn_down_inject.weight")), "hc_attn_di", &[T_Q8_0], HC_DIM, HC_LR + HC),
                hc_attn_up: WRef::from_2d(shard1.tensor(&format!("blk.{il}.hc_attn_up.weight")), "hc_attn_up", &[T_Q8_0], HC_LR, HC_DIM),
                hc_ffn_norm_off: push_f32(&format!("blk.{il}.hc_ffn_norm.weight"), HC_DIM),
                hc_ffn_down_inj: WRef::from_2d(shard1.tensor(&format!("blk.{il}.hc_ffn_down_inject.weight")), "hc_ffn_di", &[T_Q8_0], HC_DIM, HC_LR + HC),
                hc_ffn_up: WRef::from_2d(shard1.tensor(&format!("blk.{il}.hc_ffn_up.weight")), "hc_ffn_up", &[T_Q8_0], HC_LR, HC_DIM),
                ple,
                mixer,
                router_off: push_f32(&format!("blk.{il}.ffn_gate_inp.weight"), E * N_EXP),
                shgate_off: push_f32(&format!("blk.{il}.ffn_gate_inp_shexp.weight"), E),
                ffn_gate_exps: WRef::from_3d_exp(shard1.tensor(&format!("blk.{il}.ffn_gate_exps.weight")), "ffn_gate_exps", &[T_Q4_K, T_Q5_K], E, FF_EXP, N_EXP),
                ffn_up_exps: WRef::from_3d_exp(shard1.tensor(&format!("blk.{il}.ffn_up_exps.weight")), "ffn_up_exps", &[T_Q4_K, T_Q5_K], E, FF_EXP, N_EXP),
                ffn_down_exps: WRef::from_3d_exp(shard1.tensor(&format!("blk.{il}.ffn_down_exps.weight")), "ffn_down_exps", &[T_Q5_K, T_Q6_K], FF_EXP, E, N_EXP),
                ffn_gate_sh: WRef::from_2d(shard1.tensor(&format!("blk.{il}.ffn_gate_shexp.weight")), "ffn_gate_sh", &[T_Q8_0], E, FF_EXP),
                ffn_up_sh: WRef::from_2d(shard1.tensor(&format!("blk.{il}.ffn_up_shexp.weight")), "ffn_up_sh", &[T_Q8_0], E, FF_EXP),
                ffn_down_sh: WRef::from_2d(shard1.tensor(&format!("blk.{il}.ffn_down_shexp.weight")), "ffn_down_sh", &[T_Q8_0], FF_EXP, E),
            });
        }
        assert_eq!(gdn_idx as usize, N_GDN);

        let gpu = Gpu::new(KERNEL_SRC, KERNELS);
        let w_buf = gpu.buffer_nocopy(shard1.map, shard1.map_len);
        let pb_buf = gpu.buffer_with(&pb);
        let a_total = (A_IDX_SCORES as usize) + MAX_BATCH * max_pools.max(1);
        let a_buf = gpu.buffer(a_total * 4);
        let kv_bytes = (kv_off_halves as usize) * 2;
        let kv_buf = gpu.buffer(kv_bytes);
        let idx_bytes = (idx_off_halves as usize) * 2;
        let idx_kv_buf = gpu.buffer(idx_bytes);
        let sel_buf = gpu.buffer(MAX_BATCH * TOP_BLK * 4);
        let ple_hist_bytes = GDN_SNAP * 9 * HC_DIM * 4;
        let ple_hist_buf = gpu.buffer(ple_hist_bytes);
        let gdn_conv_bytes = N_GDN * GDN_SNAP * 3 * GDN_CH * 4;
        let gdn_conv_buf = gpu.buffer(gdn_conv_bytes);
        // 1-Slot GDN SSM (60 MiB vs 540 MiB -> -472 MiB net!) + 2-bank ping-pong pending replay buffer (15.12 MiB)
        let gdn_ssm_bytes = N_GDN * GDN_HV * GDN_HD * GDN_HD * 4;
        let gdn_ssm_buf = gpu.buffer(gdn_ssm_bytes);
        let gdn_pend_bytes = 2 * N_GDN * MAX_VERIFY * GDN_PEND_STRIDE * 4;
        let gdn_pend_buf = gpu.buffer(gdn_pend_bytes);
        let logits_buf = gpu.buffer(MAX_VERIFY * n_vocab * 4);
        let toks_buf = gpu.buffer(MAX_BATCH * 4);
        let tap_buf = gpu.buffer(DFLASH_TAPS.len() * MAX_BATCH * E * 4);

        // Pin ONLY fixed resident buffers into MTLResidencySet (NEVER lazy 23.1 GiB kv_buf / idx_kv_buf!)
        gpu.set_resident(&[
            &w_buf, &pb_buf, &a_buf, &sel_buf, &ple_hist_buf,
            &gdn_conv_buf, &gdn_ssm_buf, &gdn_pend_buf, &logits_buf, &toks_buf, &tap_buf,
        ]);

        let p_gemv = std::array::from_fn(|k| gpu.pso(&format!("k_q4_gemv_m{}", k + 1)));
        let p_hc_up_mix = std::array::from_fn(|k| gpu.pso(&format!("k_q4_hc_up_mix_m{}", k + 1)));
        let p_gemm_q8 = gpu.pso("k_q4_gemm_mt_q8_0");
        let p_gemm_bf16 = gpu.pso("k_q4_gemm_mt_bf16");
        let p_gemm64_q8 = gpu.pso("k_q4_gemm_mt64_q8_0");
        let p_gemm64_bf16 = gpu.pso("k_q4_gemm_mt64_bf16");
        let p_lm_mt_q6k = gpu.pso("k_q4_lm_mt_q6k");
        let p_lm_gemv_q6k = std::array::from_fn(|k| gpu.pso(&format!("k_q4_lm_q6k_m{}", k + 1)));
        let p_embed_hc = gpu.pso("k_q4_embed_hc");
        let p_hc_tap = gpu.pso("k_q4_hc_tap");
        let p_hc_norm = gpu.pso("k_q4_hc_norm");
        let p_hc_lo_silu = gpu.pso("k_q4_hc_lo_silu");
        let p_hc_mix_out = gpu.pso("k_q4_hc_mix_out");
        let p_hc_combine_norm = gpu.pso("k_q4_hc_combine_norm");
        let p_moe_reduce_hc_norm = gpu.pso("k_q4_moe_reduce_hc_combine_norm");
        let p_ple_gate = gpu.pso("k_q4_ple_gate");
        let p_ple_conv_add = gpu.pso("k_q4_ple_conv_add");
        let p_gdn_conv = gpu.pso("k_q4_gdn_conv");
        let p_gdn_conv_prefill = gpu.pso("k_q4_gdn_conv_prefill");
        let p_gdn_rec = gpu.pso("k_q4_gdn_recurrence");
        let p_gdn_out_norm = gpu.pso("k_q4_gdn_out_norm");
        let p_qsa_qk = gpu.pso("k_q4_qsa_qk_rope_kv");
        let p_qsa_idx_qk = gpu.pso("k_q4_qsa_idx_qk");
        let p_qsa_idx_pool = gpu.pso("k_q4_qsa_idx_pool");
        let p_qsa_idx_score = gpu.pso("k_q4_qsa_idx_score");
        let p_qsa_topk = gpu.pso("k_q4_qsa_topk_blocks");
        let p_qsa_sdpa_splitk = gpu.pso("k_q4_qsa_sdpa_splitk");
        let p_qsa_sdpa_reduce = gpu.pso("k_q4_qsa_sdpa_reduce");
        let p_qsa_union4 = gpu.pso("k_q4_qsa_union4");
        let p_qsa_sdpa_prefill4 = gpu.pso("k_q4_qsa_sdpa_prefill4");
        let p_moe_router_dot = std::array::from_fn(|k| gpu.pso(&format!("k_q4_moe_router_dot_m{}", k + 1)));
        let p_moe_router_gemm = gpu.pso("k_q4_moe_router_gemm");
        let p_moe_router_topk = gpu.pso("k_q4_moe_router_topk");
        let p_moe_router_topk_group = gpu.pso("k_q4_moe_router_topk_group");
        let p_moe_gate_up = gpu.pso("k_q4_moe_gate_up");
        let p_moe_down = gpu.pso("k_q4_moe_down_reduce");
        let p_moe_group = gpu.pso("k_q4_moe_group");
        let p_moe_gather_in = gpu.pso("k_q4_moe_gather_in");
        let p_moe_swiglu_h = gpu.pso("k_q4_moe_swiglu_h");
        let p_moe_mt_q4k = gpu.pso("k_q4_moe_mt_q4k");
        let p_moe_mt_q5k = gpu.pso("k_q4_moe_mt_q5k");
        let p_moe_mt_q6k = gpu.pso("k_q4_moe_mt_q6k");
        let p_moe_gate_up_dedup = gpu.pso("k_q4_moe_gate_up_dedup");
        let p_moe_down_dedup = gpu.pso("k_q4_moe_down_dedup");
        let p_swiglu = gpu.pso("k_q4_swiglu");

        let gpu_state_mb = (kv_bytes + idx_bytes + ple_hist_bytes + gdn_conv_bytes + gdn_ssm_bytes + gdn_pend_bytes + pb.len()) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[qwen4-metal] loaded Shard1={:.2}GiB (GPU mmap+ResidencySet) + Shard2={:.2}GiB (CPU PLE!) | 40L (30 GDN 1-slot + 10 QSA) | state+KV={:.1}MiB @ ctx={} in {:.1}ms",
            shard1.file_len as f64 / (1024.0 * 1024.0 * 1024.0),
            shard2.file_len as f64 / (1024.0 * 1024.0 * 1024.0),
            gpu_state_mb,
            max_ctx,
            t0.elapsed().as_secs_f64() * 1000.0
        );

        let mut eng = Self {
            w_buf, pb_buf, a_buf, kv_buf, idx_kv_buf, sel_buf, ple_hist_buf, gdn_conv_buf, gdn_ssm_buf, gdn_pend_buf,
            logits_buf, toks_buf, tap_buf, gpu, shard1, shard2,
            p_gemv, p_hc_up_mix,
            p_gemm_q8, p_gemm_bf16, p_gemm64_q8, p_gemm64_bf16, p_lm_mt_q6k, p_lm_gemv_q6k,
            p_embed_hc, p_hc_tap, p_hc_norm, p_hc_lo_silu, p_hc_mix_out, p_hc_combine_norm, p_moe_reduce_hc_norm,
            p_ple_gate, p_ple_conv_add, p_gdn_conv, p_gdn_conv_prefill, p_gdn_rec, p_gdn_out_norm,
            p_qsa_qk, p_qsa_idx_qk, p_qsa_idx_pool, p_qsa_idx_score, p_qsa_topk, p_qsa_sdpa_splitk, p_qsa_sdpa_reduce,
            p_qsa_union4, p_qsa_sdpa_prefill4,
            p_moe_router_dot, p_moe_router_gemm, p_moe_router_topk, p_moe_router_topk_group, p_moe_gate_up, p_moe_down,
            p_moe_group, p_moe_gather_in, p_moe_swiglu_h, p_moe_mt_q4k, p_moe_mt_q5k, p_moe_mt_q6k, p_moe_gate_up_dedup, p_moe_down_dedup, p_swiglu,
            layers, ple_cfg, emb, out_w, hc_head_norm_off, hc_head_down, hc_head_up,
            n_vocab, max_ctx, pos: 0, active_slot: 0, pending_gdn_replay: 0, pend_bank: 0, valid_logits: 0, valid_taps: 0,
            token_history: Vec::new(), rms_eps, rope_theta,
        };
        eng.reset();
        Ok(eng)
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.active_slot = 0;
        self.pending_gdn_replay = 0;
        self.pend_bank = 0;
        self.valid_logits = 0;
        self.valid_taps = 0;
        self.token_history.clear();
        unsafe {
            std::ptr::write_bytes(self.ple_hist_buf.contents().as_ptr() as *mut u8, 0, self.ple_hist_buf.length());
            std::ptr::write_bytes(self.gdn_conv_buf.contents().as_ptr() as *mut u8, 0, self.gdn_conv_buf.length());
            std::ptr::write_bytes(self.gdn_ssm_buf.contents().as_ptr() as *mut u8, 0, self.gdn_ssm_buf.length());
            std::ptr::write_bytes(self.gdn_pend_buf.contents().as_ptr() as *mut u8, 0, self.gdn_pend_buf.length());
        }
    }

    /// Instant O(1) speculative commit after `forward_batch_opts(tokens, ..., spec_verify=true)`:
    /// selects PLE/conv ring slot `acc_k` and schedules `rs_replay` of `acc_k` GDN tokens into the next step!
    pub fn commit_spec(&mut self, p0: usize, acc_k: usize, committed: &[u32]) {
        assert_eq!(committed.len(), acc_k);
        assert!(acc_k <= MAX_VERIFY);
        self.active_slot = (self.active_slot + acc_k) % GDN_SNAP;
        self.pending_gdn_replay = acc_k;
        self.pos = p0 + acc_k;
        self.token_history.truncate(p0);
        self.token_history.extend_from_slice(committed);
        self.valid_logits = 0;
    }

    /// Flush any deferred GDN `rs_replay` tokens into `gdn_ssm_buf` (only needed if checkpointing right after verify).
    pub fn flush_gdn_replay(&mut self) {
        if self.pending_gdn_replay == 0 {
            return;
        }
        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&self.gdn_ssm_buf, 0, 10);
        enc.buf(&self.gdn_pend_buf, 0, 13);
        enc.pso(&self.p_gdn_rec);
        for l in 0..N_GDN {
            enc.bytes(&GdnRecArgs {
                conv_out_off: A_CONV_OUT, g_off: A_GDN_G, b_off: A_GDN_B, out_off: A_MIX_OUT,
                layer_idx: l as u32, m_tokens: 0, replay_n: self.pending_gdn_replay as u32,
                save_snaps: 0, read_bank: self.pend_bank, eps: self.rms_eps,
            }, 5);
            enc.dispatch_2d((GDN_HD / 4, GDN_HV, 1), (32, 4, 1));
        }
        enc.end();
        cb.commit();
        wait_ok(&cb, "qwen4_flush_gdn_replay");
        self.pending_gdn_replay = 0;
    }

    /// GPU-blitted Turn-Start Prompt Checkpoint (~0.18ms via MTLBlitCommandEncoder vs ~11ms CPU memcpy!).
    pub fn save_prompt_checkpoint(&mut self, ckpt: &mut PromptCheckpoint) {
        self.flush_gdn_replay();
        let slot = self.active_slot;
        let ple_bytes = 9 * HC_DIM * 4;
        let conv_snap_bytes = 3 * GDN_CH * 4;
        let ssm_bytes = self.gdn_ssm_buf.length();
        let ple_dst = ckpt.ple_hist.get_or_insert_with(|| self.gpu.buffer(ple_bytes));
        let conv_dst = ckpt.gdn_conv.get_or_insert_with(|| self.gpu.buffer(N_GDN * conv_snap_bytes));
        let ssm_dst = ckpt.gdn_ssm.get_or_insert_with(|| self.gpu.buffer(ssm_bytes));

        let mut copies: Vec<(&Buf, usize, &Buf, usize, usize)> = Vec::with_capacity(N_GDN + 2);
        copies.push((&self.ple_hist_buf, slot * ple_bytes, ple_dst, 0, ple_bytes));
        for l in 0..N_GDN {
            copies.push((&self.gdn_conv_buf, (l * GDN_SNAP + slot) * conv_snap_bytes, conv_dst, l * conv_snap_bytes, conv_snap_bytes));
        }
        copies.push((&self.gdn_ssm_buf, 0, ssm_dst, 0, ssm_bytes));
        self.gpu.blit_copies(&copies, "save_prompt_checkpoint");

        ckpt.pos = self.pos;
        ckpt.token_history.clear();
        ckpt.token_history.extend_from_slice(&self.token_history);
    }

    /// Restore active recurrent slot from GPU-blitted `ckpt` (~0.18ms).
    pub fn restore_prompt_checkpoint(&mut self, ckpt: &PromptCheckpoint) {
        let ple_src = ckpt.ple_hist.as_ref().expect("empty prompt checkpoint");
        let conv_src = ckpt.gdn_conv.as_ref().expect("empty prompt checkpoint");
        let ssm_src = ckpt.gdn_ssm.as_ref().expect("empty prompt checkpoint");
        let slot = 0usize;
        let ple_bytes = 9 * HC_DIM * 4;
        let conv_snap_bytes = 3 * GDN_CH * 4;
        let ssm_bytes = self.gdn_ssm_buf.length();

        let mut copies: Vec<(&Buf, usize, &Buf, usize, usize)> = Vec::with_capacity(N_GDN + 2);
        copies.push((ple_src, 0, &self.ple_hist_buf, slot * ple_bytes, ple_bytes));
        for l in 0..N_GDN {
            copies.push((conv_src, l * conv_snap_bytes, &self.gdn_conv_buf, (l * GDN_SNAP + slot) * conv_snap_bytes, conv_snap_bytes));
        }
        copies.push((ssm_src, 0, &self.gdn_ssm_buf, 0, ssm_bytes));
        self.gpu.blit_copies(&copies, "restore_prompt_checkpoint");

        self.active_slot = slot;
        self.pending_gdn_replay = 0;
        self.pend_bank = 0;
        self.pos = ckpt.pos;
        self.token_history.clear();
        self.token_history.extend_from_slice(&ckpt.token_history);
        self.valid_logits = 0;
        self.valid_taps = 0;
    }

    /// Compute CPU-side PLE n-gram XOR-hash IQ4_NL embeddings directly into `A_PLE_EMB` (`~3us`/tok, ZERO GPU RAM!).
    fn fill_ple_emb(&self, tokens: &[u32]) {
        let cfg = &self.ple_cfg;
        let ng = cfg.ngram_size;
        let n_prev = ng - 1;
        let eos = cfg.eos_tok;
        let hist_len = self.token_history.len();
        let dst = unsafe { (self.a_buf.contents().as_ptr() as *mut f32).add(A_PLE_EMB as usize) };
        let tbl_base = unsafe { self.shard2.map.add(cfg.table_off as usize) };

        let mut ctx = [0u64; 8];
        for (i, &tok) in tokens.iter().enumerate() {
            ctx[0] = tok as u64;
            let mut cut = false;
            for s in 1..ng {
                let prev_tok: Option<u32> = if cut {
                    None
                } else if i >= s {
                    Some(tokens[i - s])
                } else {
                    let back = s - i;
                    if hist_len >= back { Some(self.token_history[hist_len - back]) } else { None }
                };
                match prev_tok {
                    Some(t) if t != eos => ctx[s] = t as u64,
                    _ => { cut = true; ctx[s] = eos as u64; }
                }
            }
            let _ = n_prev;
            for n in 2..=ng {
                let mut mixed = ctx[0].wrapping_mul(cfg.multipliers[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(cfg.multipliers[j]);
                }
                let base_h = (n - 2) * cfg.heads_per_ngram;
                for g in 0..cfg.heads_per_ngram {
                    let hi = base_h + g;
                    let row = (mixed % cfg.head_vocab_sizes[hi]) + cfg.head_offsets[hi];
                    let row_ptr = unsafe { tbl_base.add((row as usize) * cfg.table_row_bytes) };
                    let out_ptr = unsafe { dst.add(i * E + hi * cfg.head_dim) };
                    dequant_iq4nl_row(row_ptr, out_ptr, cfg.head_dim);
                }
            }
        }
        // For prefill (m > 8), write FP16 copy for zero-barrier native FP16xFP16 PLE matmul2d!
        if tokens.len() > 8 {
            let dst_h = unsafe { (self.a_buf.contents().as_ptr() as *mut u16).add((A_PLE_EMB_H as usize) * 2) };
            let n_el = tokens.len() * E;
            for k in 0..n_el {
                unsafe { *dst_h.add(k) = f32_to_f16_bits(*dst.add(k)); }
            }
        }
    }

    #[inline]
    fn dispatch_gemm_h(&self, enc: &Enc, w: WRef, in_off: u32, in_h_off: u32, out_off: u32, m: usize) {
        if m <= 8 {
            enc.bytes(&GemmArgs {
                w_lo: w.lo(), w_hi: w.hi(), row_bytes: w.row_bytes, ty: w.ty,
                in_off, out_off, rows: w.rows, cols: w.cols, m_total: m as u32,
                inj_off: 0, hc_post: 0,
            }, 5);
            enc.pso(&self.p_gemv[m - 1]);
            enc.dispatch(((w.rows as usize).div_ceil(4), 1, 1), 128);
        } else {
            enc.bytes(&GemmArgs {
                w_lo: w.lo(), w_hi: w.hi(), row_bytes: w.row_bytes, ty: w.ty,
                in_off: in_h_off, out_off, rows: w.rows, cols: w.cols, m_total: m as u32,
                inj_off: 0, hc_post: 0,
            }, 5);
            if m > 16 {
                let pso = match w.ty {
                    T_Q8_0 => &self.p_gemm64_q8,
                    T_BF16 => &self.p_gemm64_bf16,
                    _ => panic!("unexpected dense gemm type {}", type_name(w.ty)),
                };
                enc.pso(pso);
                enc.dispatch(((w.rows as usize).div_ceil(32), m.div_ceil(64), 1), 128);
            } else {
                let pso = match w.ty {
                    T_Q8_0 => &self.p_gemm_q8,
                    T_BF16 => &self.p_gemm_bf16,
                    _ => panic!("unexpected dense gemm type {}", type_name(w.ty)),
                };
                enc.pso(pso);
                enc.dispatch(((w.rows as usize).div_ceil(32), m.div_ceil(16), 1), 128);
            }
        }
    }

    #[inline]
    fn dispatch_moe_mt(&self, enc: &Enc, w: WRef, in_h_off: u32, out_off: u32, max_act: usize) {
        let pso = match w.ty {
            T_Q4_K => &self.p_moe_mt_q4k,
            T_Q5_K => &self.p_moe_mt_q5k,
            T_Q6_K => &self.p_moe_mt_q6k,
            _ => panic!("unexpected moe expert type {}", type_name(w.ty)),
        };
        enc.pso(pso);
        enc.bytes(&MoeMtArgs {
            w_lo: w.lo(), w_hi: w.hi(), row_bytes: w.row_bytes,
            rows: w.rows, cols: w.cols,
            in_h_off, exp_off_off: A_EXP_OFF, out_off,
        }, 5);
        enc.dispatch(((w.rows as usize).div_ceil(32), max_act, 1), 128);
    }

    fn encode_hc_mix(&self, enc: &Enc, norm_off: u32, down: WRef, up: WRef, has_inj: bool, skip_norm: bool, tap_idx: Option<u32>, m: usize) {
        let write_h = m > 8;
        if !skip_norm {
            enc.pso(&self.p_hc_norm);
            enc.bytes(&HcNormArgs {
                in_off: A_RES_HC, out_off: A_HC_NORM,
                out_h_off: if write_h { A_HC_NORM_H } else { 0 },
                w_off: norm_off, eps: self.rms_eps,
            }, 5);
            enc.dispatch((HC, m, 1), 256);
            if let Some(ti) = tap_idx {
                enc.pso(&self.p_hc_tap);
                enc.bytes(&TapArgs { src_off: A_RES_HC, tap_idx: ti, n_taps: DFLASH_TAPS.len() as u32 }, 5);
                enc.dispatch((m, 1, 1), 256);
            }
            enc.barrier();
        }

        if m <= 8 {
            // Fused HC down GEMV + 0.25*SiLU + inject split (and concurrent DFlash-2 tap if norm was pre-fused!)
            enc.pso(&self.p_gemv[m - 1]);
            enc.bytes(&GemmArgs {
                w_lo: down.lo(), w_hi: down.hi(), row_bytes: down.row_bytes, ty: down.ty,
                in_off: A_HC_NORM, out_off: A_HC_LO, rows: down.rows, cols: down.cols, m_total: m as u32,
                inj_off: A_HC_INJ, hc_post: if has_inj { 2 } else { 1 },
            }, 5);
            enc.dispatch(((down.rows as usize).div_ceil(4), 1, 1), 128);
            if skip_norm {
                if let Some(ti) = tap_idx {
                    enc.pso(&self.p_hc_tap);
                    enc.bytes(&TapArgs { src_off: A_RES_HC, tap_idx: ti, n_taps: DFLASH_TAPS.len() as u32 }, 5);
                    enc.dispatch((m, 1, 1), 256);
                }
            }
            enc.barrier();

            // Fused HC up GEMV (cols=256) + 4-stream sigmoid collapse -> A_CUR!
            enc.pso(&self.p_hc_up_mix[m - 1]);
            enc.bytes(&HcUpMixArgs {
                w_lo: up.lo(), w_hi: up.hi(), row_bytes: up.row_bytes,
                in_lo_off: A_HC_LO, xn_off: A_HC_NORM, out_off: A_CUR,
            }, 5);
            enc.dispatch((E / 4, 1, 1), 128);
            enc.barrier();
        } else {
            self.dispatch_gemm_h(enc, down, A_HC_NORM, A_HC_NORM_H, A_HC_LOINJ, m);
            if skip_norm {
                if let Some(ti) = tap_idx {
                    enc.pso(&self.p_hc_tap);
                    enc.bytes(&TapArgs { src_off: A_RES_HC, tap_idx: ti, n_taps: DFLASH_TAPS.len() as u32 }, 5);
                    enc.dispatch((m, 1, 1), 256);
                }
            }
            enc.barrier();

            enc.pso(&self.p_hc_lo_silu);
            enc.bytes(&HcLoArgs {
                src_off: A_HC_LOINJ, lo_off: A_HC_LO, lo_h_off: A_HC_LO_H,
                inj_off: A_HC_INJ, has_inj: u32::from(has_inj),
            }, 5);
            enc.dispatch((m, 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm_h(enc, up, A_HC_LO, A_HC_LO_H, A_HC_GATE, m);
            enc.barrier();

            enc.pso(&self.p_hc_mix_out);
            enc.bytes(&HcMixOutArgs { xn_off: A_HC_NORM, gate_off: A_HC_GATE, out_off: A_CUR, out_h_off: A_CUR_H }, 5);
            enc.dispatch((m, 1, 1), 256);
            enc.barrier();
        }
    }

    /// Execute `tokens` (`1 <= len <= MAX_BATCH`) in ONE Metal 4 command buffer.
    /// If `spec_verify == true`, saves per-token snapshots in the 9-slot circular ring and does NOT advance `self.pos`/`self.active_slot`
    /// (caller MUST call `commit_spec(p0, acc_k, ...)` afterward!).
    pub fn forward_batch_opts(&mut self, tokens: &[u32], logits_mode: u8, capture_taps: bool, spec_verify: bool) {
        let m = tokens.len();
        assert!(m >= 1 && m <= MAX_BATCH);
        assert!(logits_mode <= 2);
        assert!(logits_mode != 2 || m <= MAX_VERIFY);
        assert!(!spec_verify || m <= MAX_VERIFY);
        assert!(self.pos + m <= self.max_ctx, "context full ({} + {} > {})", self.pos, m, self.max_ctx);
        for &tok in tokens {
            assert!((tok as usize) < self.n_vocab, "token id {tok} >= vocab {}", self.n_vocab);
        }

        // Fill CPU-mmap PLE embeddings for Layer 1 (~3us/tok) + upload token IDs
        self.fill_ple_emb(tokens);
        unsafe {
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), self.toks_buf.contents().as_ptr() as *mut u32, m);
        }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&self.kv_buf, 0, 3);
        enc.buf(&self.logits_buf, 0, 4);
        enc.buf(&self.toks_buf, 0, 6);
        enc.buf(&self.tap_buf, 0, 7);
        enc.buf(&self.ple_hist_buf, 0, 8);
        enc.buf(&self.gdn_conv_buf, 0, 9);
        enc.buf(&self.gdn_ssm_buf, 0, 10);
        enc.buf(&self.idx_kv_buf, 0, 11);
        enc.buf(&self.sel_buf, 0, 12);
        enc.buf(&self.gdn_pend_buf, 0, 13);

        // 1. IQ4_NL embed -> 4 HC streams
        enc.pso(&self.p_embed_hc);
        enc.bytes(&EmbedArgs { emb_lo: self.emb.lo(), emb_hi: self.emb.hi(), row_bytes: self.emb.row_bytes, out_off: A_RES_HC }, 5);
        enc.dispatch((m, 1, 1), 256);
        enc.barrier();

        let qsa_scale = 1.0f32 / (QSA_HD as f32).sqrt();
        let read_slot = self.active_slot as u32;
        let replay_n = self.pending_gdn_replay as u32;
        let read_bank = self.pend_bank;
        let write_bank = if self.pending_gdn_replay > 0 { 1 - self.pend_bank } else { self.pend_bank };
        let save_snaps = u32::from(spec_verify);

        for (il, l) in self.layers.iter().enumerate() {
            // DFlash-2 tap: `hc_stream_mean(res_hc)` BEFORE PLE / attn_mix (`qwen4exp.cpp:555`)!
            // Note: DFLASH_TAPS = [20, 24, 28, 32, 36] (none have PLE), so tap runs concurrently with attn_down_inj!
            let tap_idx = if capture_taps {
                DFLASH_TAPS.iter().position(|&x| x == il).map(|ti| ti as u32)
            } else {
                None
            };
            if let Some(ti) = tap_idx {
                if l.ple.is_some() {
                    enc.pso(&self.p_hc_tap);
                    enc.bytes(&TapArgs { src_off: A_RES_HC, tap_idx: ti, n_taps: DFLASH_TAPS.len() as u32 }, 5);
                    enc.dispatch((m, 1, 1), 256);
                    enc.barrier();
                }
            }

            // Optional Layer-1 PLE
            if let Some(ple) = &l.ple {
                self.dispatch_gemm_h(&enc, ple.key, A_PLE_EMB, A_PLE_EMB_H, A_PLE_KEY, m);
                self.dispatch_gemm_h(&enc, ple.val, A_PLE_EMB, A_PLE_EMB_H, A_PLE_VAL, m);
                enc.barrier();

                enc.pso(&self.p_ple_gate);
                enc.bytes(&PleGateArgs {
                    res_off: A_RES_HC, key_off: A_PLE_KEY, val_off: A_PLE_VAL,
                    gated_off: A_PLE_GATED, norm_off: A_PLE_NORM,
                    nk_off: ple.norm_key_off, nq_off: ple.norm_qry_off, nc_off: ple.norm_conv_off,
                    eps: self.rms_eps,
                }, 5);
                enc.dispatch((HC, m, 1), 256);
                enc.barrier();

                enc.pso(&self.p_ple_conv_add);
                enc.bytes(&PleConvArgs {
                    res_off: A_RES_HC, gated_off: A_PLE_GATED, norm_off: A_PLE_NORM,
                    conv_w_off: ple.conv1d_off, m_tokens: m as u32, read_slot, save_snaps,
                }, 5);
                enc.dispatch((HC_DIM / 256, 1, 1), 256);
                enc.barrier();
            }

            // Attention / GDN Hyper-Connection pre-mix (norm already pre-fused by previous layer's MoE combine for il >= 2!)
            let skip_attn_norm = il > 0 && l.ple.is_none();
            let tap_for_hc = if l.ple.is_none() { tap_idx } else { None };
            self.encode_hc_mix(&enc, l.hc_attn_norm_off, l.hc_attn_down_inj, l.hc_attn_up, true, skip_attn_norm, tap_for_hc, m);

            let write_h = m > 8;
            // Token Mixer: Gated DeltaNet OR QSA Sparse Attention
            match &l.mixer {
                Mixer::Gdn { gdn_idx, wqkv_z, w_ba, w_out, conv_w_off, dt_off, a_off, norm_off } => {
                    self.dispatch_gemm_h(&enc, *wqkv_z, A_CUR, A_CUR_H, A_QKVZ, m);
                    self.dispatch_gemm_h(&enc, *w_ba, A_CUR, A_CUR_H, A_BA, m);
                    enc.barrier();

                    let gdn_ca = GdnConvArgs {
                        qkvz_off: A_QKVZ, conv_out_off: A_CONV_OUT, ba_off: A_BA,
                        g_off: A_GDN_G, b_off: A_GDN_B,
                        conv_w_off: *conv_w_off, dt_off: *dt_off, a_off: *a_off,
                        layer_idx: *gdn_idx, m_tokens: m as u32, read_slot, save_snaps, write_bank,
                    };
                    let par_conv = m > 8 && save_snaps == 0;
                    if par_conv {
                        enc.pso(&self.p_gdn_conv_prefill);
                        enc.bytes(&gdn_ca, 5);
                        enc.dispatch((GDN_CH / 256, m.div_ceil(16), 1), 256);
                    } else {
                        enc.pso(&self.p_gdn_conv);
                        enc.bytes(&gdn_ca, 5);
                        enc.dispatch((GDN_CH / 256, 1, 1), 256);
                    }
                    enc.barrier();

                    enc.pso(&self.p_gdn_rec);
                    enc.bytes(&GdnRecArgs {
                        conv_out_off: A_CONV_OUT, g_off: A_GDN_G, b_off: A_GDN_B, out_off: A_MIX_OUT,
                        layer_idx: *gdn_idx, m_tokens: m as u32, replay_n, save_snaps, read_bank,
                        eps: self.rms_eps,
                    }, 5);
                    enc.dispatch_2d((GDN_HD / 4, GDN_HV, 1), (32, 4, 1));
                    enc.barrier();

                    enc.pso(&self.p_gdn_out_norm);
                    enc.bytes(&GdnOutNormArgs {
                        y_off: A_MIX_OUT, y_h_off: if write_h { A_MIX_OUT_H } else { 0 },
                        qkvz_off: A_QKVZ, w_off: *norm_off,
                        layer_idx: *gdn_idx, m_tokens: m as u32, read_slot, save_conv: u32::from(par_conv),
                        eps: self.rms_eps,
                    }, 5);
                    enc.dispatch((GDN_HV, m, 1), GDN_HD);
                    enc.barrier();

                    self.dispatch_gemm_h(&enc, *w_out, A_MIX_OUT, A_MIX_OUT_H, A_BLK_OUT, m);
                    enc.barrier();
                }
                Mixer::Qsa { kv_off_halves, idx_off_halves, wq, wk, wv, wo, qn_off, kn_off, idx_q, idx_k, idx_qn_off, idx_kn_off } => {
                    self.dispatch_gemm_h(&enc, *wq, A_CUR, A_CUR_H, A_QKVZ, m);
                    self.dispatch_gemm_h(&enc, *wk, A_CUR, A_CUR_H, A_QSA_K, m);
                    self.dispatch_gemm_h(&enc, *wv, A_CUR, A_CUR_H, A_QSA_V, m);
                    self.dispatch_gemm_h(&enc, *idx_q, A_CUR, A_CUR_H, A_IDX_Q, m);
                    self.dispatch_gemm_h(&enc, *idx_k, A_CUR, A_CUR_H, A_IDX_K, m);
                    enc.barrier();

                    // QK-Norm + IMRoPE + KV store AND Indexer raw-k store + q_idx norm/IMRoPE concurrently!
                    let q_out_off = A_CONV_OUT;
                    let gate_out_off = A_CONV_OUT + (MAX_BATCH * QSA_NH * QSA_HD) as u32;
                    enc.pso(&self.p_qsa_qk);
                    enc.bytes(&QsaQkArgs {
                        qg_off: A_QKVZ, k_off: A_QSA_K, v_off: A_QSA_V,
                        q_out_off, gate_out_off, qn_off: *qn_off, kn_off: *kn_off,
                        kv_off_lo: *kv_off_halves as u32, kv_off_hi: (*kv_off_halves >> 32) as u32,
                        kv_cap: self.max_ctx as u32, pos0: self.pos as u32,
                        rope_theta: self.rope_theta, eps: self.rms_eps,
                    }, 5);
                    enc.dispatch((QSA_NH + QSA_NKV, m, 1), QSA_HD);

                    enc.pso(&self.p_qsa_idx_qk);
                    enc.bytes(&QsaIdxPrepArgs {
                        iq_off: A_IDX_Q, ik_off: A_IDX_K, iqn_off: *idx_qn_off, ikn_off: *idx_kn_off,
                        idx_off_lo: *idx_off_halves as u32, idx_off_hi: (*idx_off_halves >> 32) as u32,
                        max_ctx: self.max_ctx as u32, pos0: self.pos as u32, m_tokens: m as u32,
                        rope_theta: self.rope_theta, eps: self.rms_eps,
                    }, 5);
                    enc.dispatch((IDX_NH + 1, m, 1), IDX_HD);
                    enc.barrier();

                    // Pool any newly completed 4-token blocks in [b_start .. b_end)
                    let b_start = self.pos / KPOOL;
                    let b_end = (self.pos + m) / KPOOL;
                    if b_end > b_start {
                        enc.pso(&self.p_qsa_idx_pool);
                        enc.bytes(&QsaPoolArgs {
                            ikn_off: *idx_kn_off,
                            idx_off_lo: *idx_off_halves as u32, idx_off_hi: (*idx_off_halves >> 32) as u32,
                            max_ctx: self.max_ctx as u32, b_start: b_start as u32,
                            rope_theta: self.rope_theta, eps: self.rms_eps,
                        }, 5);
                        enc.dispatch((b_end - b_start, 1, 1), IDX_HD);
                        enc.barrier();
                    }

                    // Use sparse top-512 block selection ONLY when n_pool > TOP_BLK (pos >= 2048);
                    // below 2048, every visible block + tail is kept (exact dense causal attention!).
                    let n_pool = (self.pos + m) / KPOOL;
                    let use_sparse = n_pool > TOP_BLK;
                    if use_sparse {
                        enc.pso(&self.p_qsa_idx_score);
                        enc.bytes(&QsaScoreArgs {
                            iq_off: A_IDX_Q, scores_off: A_IDX_SCORES,
                            idx_off_lo: *idx_off_halves as u32, idx_off_hi: (*idx_off_halves >> 32) as u32,
                            max_ctx: self.max_ctx as u32, pos0: self.pos as u32,
                            n_pool: n_pool as u32, m_tokens: m as u32,
                        }, 5);
                        enc.dispatch((n_pool.div_ceil(4), m.div_ceil(8), 1), 128);
                        enc.barrier();

                        enc.pso(&self.p_qsa_topk);
                        enc.bytes(&QsaTopkArgs { scores_off: A_IDX_SCORES, n_pool: n_pool as u32 }, 5);
                        enc.dispatch((m, 1, 1), 256);
                        enc.barrier();
                    }

                    // Use Q_GRP=4 shared-KV prefill (4x less KV DRAM & 4x less scratch!) whenever M > 8
                    // and the chunk does not straddle the exact pos=2048 dense->sparse transition.
                    let uniform_dense = !use_sparse;
                    let uniform_sparse = use_sparse && ((self.pos + 1) / KPOOL > TOP_BLK);
                    let out_h_off = if write_h { A_MIX_OUT_H } else { 0 };
                    if m > 8 && (uniform_dense || uniform_sparse) {
                        let pre_splits = 4u32;
                        let n_grp = m.div_ceil(4);
                        let sa = QsaSdpaArgs {
                            q_off: q_out_off, gate_off: gate_out_off, out_off: A_MIX_OUT, out_h_off, scratch_off: A_SDPA_SCR,
                            kv_off_lo: *kv_off_halves as u32, kv_off_hi: (*kv_off_halves >> 32) as u32,
                            kv_cap: self.max_ctx as u32, pos0: self.pos as u32,
                            use_sparse: u32::from(uniform_sparse), n_sel_blks: n_pool.min(TOP_BLK) as u32,
                            m_tokens: m as u32, union_off: A_QSA_UNION, n_splits: pre_splits, scale: qsa_scale,
                        };
                        if uniform_sparse {
                            enc.pso(&self.p_qsa_union4);
                            enc.bytes(&sa, 5);
                            enc.dispatch((n_grp, 1, 1), 256);
                            enc.barrier();
                        }
                        enc.pso(&self.p_qsa_sdpa_prefill4);
                        enc.bytes(&sa, 5);
                        enc.dispatch((QSA_NKV, n_grp, pre_splits as usize), 256);
                        enc.barrier();

                        enc.pso(&self.p_qsa_sdpa_reduce);
                        enc.bytes(&sa, 5);
                        enc.dispatch((QSA_NH, m, 1), 32);
                        enc.barrier();
                    } else {
                        let sa = QsaSdpaArgs {
                            q_off: q_out_off, gate_off: gate_out_off, out_off: A_MIX_OUT, out_h_off, scratch_off: A_SDPA_SCR,
                            kv_off_lo: *kv_off_halves as u32, kv_off_hi: (*kv_off_halves >> 32) as u32,
                            kv_cap: self.max_ctx as u32, pos0: self.pos as u32,
                            use_sparse: u32::from(use_sparse), n_sel_blks: n_pool.min(TOP_BLK) as u32,
                            m_tokens: m as u32, union_off: A_QSA_UNION, n_splits: SPLITS as u32, scale: qsa_scale,
                        };
                        enc.pso(&self.p_qsa_sdpa_splitk);
                        enc.bytes(&sa, 5);
                        enc.dispatch((QSA_NKV, m, SPLITS), 256);
                        enc.barrier();

                        enc.pso(&self.p_qsa_sdpa_reduce);
                        enc.bytes(&sa, 5);
                        enc.dispatch((QSA_NH, m, 1), 32);
                        enc.barrier();
                    }

                    self.dispatch_gemm_h(&enc, *wo, A_MIX_OUT, A_MIX_OUT_H, A_BLK_OUT, m);
                    enc.barrier();
                }
            }

            // Fused Combine mixer output into 4 HC streams + FFN HC RMSNorm!
            enc.pso(&self.p_hc_combine_norm);
            enc.bytes(&HcCombNormArgs {
                res_off: A_RES_HC, blk_off: A_BLK_OUT, inj_off: A_HC_INJ,
                norm_out_off: A_HC_NORM, norm_out_h_off: if write_h { A_HC_NORM_H } else { 0 },
                w_off: l.hc_ffn_norm_off, do_norm: 1, eps: self.rms_eps,
            }, 5);
            enc.dispatch((HC, m, 1), 256);
            enc.barrier();

            // FFN Hyper-Connection pre-mix (norm already computed by k_q4_hc_combine_norm!)
            self.encode_hc_mix(&enc, l.hc_ffn_norm_off, l.hc_ffn_down_inj, l.hc_ffn_up, true, true, None, m);

            // Parallel MoE Router (shared-weight M<=8 OR 32x16 tiled FP32 M>8!) + Shared Gate/Up concurrently!
            let ra = RouterArgs {
                in_off: A_CUR, router_off: l.router_off, shgate_off: l.shgate_off,
                sh_val_off: A_SH_VAL, exp_ids_off: A_EXP_IDS, exp_w_off: A_EXP_W,
                router_logits_off: A_R_LOGITS, m_tokens: m as u32,
            };
            if m <= 8 {
                enc.pso(&self.p_moe_router_dot[m - 1]);
                enc.bytes(&ra, 5);
                enc.dispatch((N_EXP / 4, 1, 1), 128);
            } else {
                enc.pso(&self.p_moe_router_gemm);
                enc.bytes(&ra, 5);
                enc.dispatch_2d((N_EXP / 32, m.div_ceil(16), 1), (16, 8, 1));
            }
            self.dispatch_gemm_h(&enc, l.ffn_gate_sh, A_CUR, A_CUR_H, A_SH_G, m);
            self.dispatch_gemm_h(&enc, l.ffn_up_sh, A_CUR, A_CUR_H, A_SH_U, m);
            enc.barrier();

            // Pre-compute next HC RMSNorm target to fuse into MoE combine epilogue!
            let (next_do_norm, next_norm_off) = if il + 1 < N_LAYERS {
                if self.layers[il + 1].ple.is_some() {
                    (0u32, 0u32)
                } else {
                    (1u32, self.layers[il + 1].hc_attn_norm_off)
                }
            } else if logits_mode > 0 {
                (1u32, self.hc_head_norm_off)
            } else {
                (0u32, 0u32)
            };

            let n_sh = m * FF_EXP;
            let sh_h_off = if write_h { A_SH_G_H } else { 0 };
            let next_h_off = if write_h { A_HC_NORM_H } else { 0 };
            if m == 1 {
                enc.pso(&self.p_moe_router_topk);
                enc.bytes(&ra, 5);
                enc.dispatch((m, 1, 1), 32);
                enc.pso(&self.p_swiglu);
                enc.bytes(&SwigluArgs { gate_off: A_SH_G, up_off: A_SH_U, out_off: A_SH_G, out_h_off: 0, n: n_sh as u32 }, 5);
                enc.dispatch((n_sh.div_ceil(256), 1, 1), 256);
                enc.barrier();

                // Single-token decode MoE (zero grouping overhead)
                enc.pso(&self.p_moe_gate_up);
                enc.bytes(&MoeGateUpArgs {
                    wg_lo: l.ffn_gate_exps.lo(), wg_hi: l.ffn_gate_exps.hi(), wg_row_bytes: l.ffn_gate_exps.row_bytes, wg_ty: l.ffn_gate_exps.ty,
                    wu_lo: l.ffn_up_exps.lo(), wu_hi: l.ffn_up_exps.hi(), wu_row_bytes: l.ffn_up_exps.row_bytes, wu_ty: l.ffn_up_exps.ty,
                    in_off: A_CUR, exp_ids_off: A_EXP_IDS, mid_off: A_MOE_MID,
                }, 5);
                enc.dispatch((FF_EXP / 4, TOP_EXP, m), 128);
                self.dispatch_gemm_h(&enc, l.ffn_down_sh, A_SH_G, 0, A_SH_OUT, m);
                enc.barrier();

                // Vectorized MoE Down + weighted sum + shared expert add
                enc.pso(&self.p_moe_down);
                enc.bytes(&MoeDownArgs {
                    wd_lo: l.ffn_down_exps.lo(), wd_hi: l.ffn_down_exps.hi(), wd_row_bytes: l.ffn_down_exps.row_bytes, wd_ty: l.ffn_down_exps.ty,
                    mid_off: A_MOE_MID, exp_ids_off: A_EXP_IDS, exp_w_off: A_EXP_W,
                    shexp_out_off: A_SH_OUT, sh_val_off: A_SH_VAL, out_off: A_BLK_OUT,
                }, 5);
                enc.dispatch((E / 4, m, 1), 128);
                enc.barrier();

                // Fused Combine MoE output into 4 HC streams + next HC RMSNorm!
                enc.pso(&self.p_hc_combine_norm);
                enc.bytes(&HcCombNormArgs {
                    res_off: A_RES_HC, blk_off: A_BLK_OUT, inj_off: A_HC_INJ,
                    norm_out_off: A_HC_NORM, norm_out_h_off: 0, w_off: next_norm_off, do_norm: next_do_norm, eps: self.rms_eps,
                }, 5);
                enc.dispatch((HC, m, 1), 256);
                enc.barrier();
            } else if m <= 32 {
                // Deduplicated multi-row MoE (M = 2..32: avoids NRB=16 padding waste when mean cnt <= 2!)
                if m <= 8 {
                    enc.pso(&self.p_moe_router_topk_group);
                    enc.bytes(&RouterGroupArgs {
                        router_logits_off: A_R_LOGITS, exp_ids_off: A_EXP_IDS, exp_w_off: A_EXP_W,
                        exp_off_off: A_EXP_OFF, exp_assign_off: A_EXP_ASG, exp_inv_off: A_EXP_INV,
                        m_tokens: m as u32,
                    }, 5);
                    enc.dispatch((1, 1, 1), 256);
                    enc.pso(&self.p_swiglu);
                    enc.bytes(&SwigluArgs { gate_off: A_SH_G, up_off: A_SH_U, out_off: A_SH_G, out_h_off: sh_h_off, n: n_sh as u32 }, 5);
                    enc.dispatch((n_sh.div_ceil(256), 1, 1), 256);
                    enc.barrier();
                } else {
                    enc.pso(&self.p_moe_router_topk);
                    enc.bytes(&ra, 5);
                    enc.dispatch((m, 1, 1), 32);
                    enc.pso(&self.p_swiglu);
                    enc.bytes(&SwigluArgs { gate_off: A_SH_G, up_off: A_SH_U, out_off: A_SH_G, out_h_off: sh_h_off, n: n_sh as u32 }, 5);
                    enc.dispatch((n_sh.div_ceil(256), 1, 1), 256);
                    enc.barrier();

                    enc.pso(&self.p_moe_group);
                    enc.bytes(&MoeGroupArgs {
                        exp_ids_off: A_EXP_IDS, exp_off_off: A_EXP_OFF, exp_assign_off: A_EXP_ASG,
                        exp_inv_off: A_EXP_INV, m_tokens: m as u32,
                    }, 5);
                    enc.dispatch((1, 1, 1), 256);
                    enc.barrier();
                }

                // Zero-spill NR=1 Dedup Gate+Up + Shared Expert Down concurrently!
                let max_act = (m * TOP_EXP).min(N_EXP);
                enc.pso(&self.p_moe_gate_up_dedup);
                enc.bytes(&MoeDedupGateUpArgs {
                    wg_lo: l.ffn_gate_exps.lo(), wg_hi: l.ffn_gate_exps.hi(), wg_row_bytes: l.ffn_gate_exps.row_bytes, wg_ty: l.ffn_gate_exps.ty,
                    wu_lo: l.ffn_up_exps.lo(), wu_hi: l.ffn_up_exps.hi(), wu_row_bytes: l.ffn_up_exps.row_bytes, wu_ty: l.ffn_up_exps.ty,
                    in_off: A_CUR, exp_off_off: A_EXP_OFF, exp_assign_off: A_EXP_ASG, mid_off: A_MOE_MID,
                }, 5);
                enc.dispatch((FF_EXP / 4, max_act, 1), 128);
                self.dispatch_gemm_h(&enc, l.ffn_down_sh, A_SH_G, sh_h_off, A_SH_OUT, m);
                enc.barrier();

                // Zero-spill NR=1 Dedup MoE Down (full 40-core MLP!)
                enc.pso(&self.p_moe_down_dedup);
                enc.bytes(&MoeDedupDownArgs {
                    wd_lo: l.ffn_down_exps.lo(), wd_hi: l.ffn_down_exps.hi(), wd_row_bytes: l.ffn_down_exps.row_bytes, wd_ty: l.ffn_down_exps.ty,
                    mid_off: A_MOE_MID, exp_off_off: A_EXP_OFF, exp_out_off: A_EXP_OUT,
                }, 5);
                enc.dispatch((E / 4, max_act, 1), 128);
                enc.barrier();

                // Fused MoE Exact Reduce + HC Combine + Next HC RMSNorm! (-2 barriers/layer!)
                enc.pso(&self.p_moe_reduce_hc_norm);
                enc.bytes(&MoeReduceHcArgs {
                    exp_out_off: A_EXP_OUT, exp_inv_off: A_EXP_INV, exp_w_off: A_EXP_W,
                    shexp_out_off: A_SH_OUT, sh_val_off: A_SH_VAL,
                    res_off: A_RES_HC, inj_off: A_HC_INJ,
                    norm_out_off: A_HC_NORM, norm_out_h_off: next_h_off, w_off: next_norm_off, do_norm: next_do_norm, eps: self.rms_eps,
                }, 5);
                enc.dispatch((HC, m, 1), 256);
                enc.barrier();
            } else {
                // Metal 4 NA Expert-Grouped MoE (M = 33..512): compact active experts, gather FP16 inputs,
                // run native FP16xFP16 matmul2d (NRB=16, sa=8KiB), then fused exact reduce + HC combine + next norm!
                enc.pso(&self.p_moe_router_topk);
                enc.bytes(&ra, 5);
                enc.dispatch((m, 1, 1), 32);
                enc.pso(&self.p_swiglu);
                enc.bytes(&SwigluArgs { gate_off: A_SH_G, up_off: A_SH_U, out_off: A_SH_G, out_h_off: sh_h_off, n: n_sh as u32 }, 5);
                enc.dispatch((n_sh.div_ceil(256), 1, 1), 256);
                enc.barrier();

                enc.pso(&self.p_moe_group);
                enc.bytes(&MoeGroupArgs {
                    exp_ids_off: A_EXP_IDS, exp_off_off: A_EXP_OFF, exp_assign_off: A_EXP_ASG,
                    exp_inv_off: A_EXP_INV, m_tokens: m as u32,
                }, 5);
                enc.dispatch((1, 1, 1), 256);
                self.dispatch_gemm_h(&enc, l.ffn_down_sh, A_SH_G, sh_h_off, A_SH_OUT, m);
                enc.barrier();

                let total_slots = m * TOP_EXP;
                enc.pso(&self.p_moe_gather_in);
                enc.bytes(&MoeGatherArgs { in_off: A_CUR, exp_assign_off: A_EXP_ASG, out_h_off: A_MOE_XH }, 5);
                enc.dispatch((total_slots, 1, 1), 256);
                enc.barrier();

                let max_act = total_slots.min(N_EXP);
                self.dispatch_moe_mt(&enc, l.ffn_gate_exps, A_MOE_XH, A_MOE_G, max_act);
                self.dispatch_moe_mt(&enc, l.ffn_up_exps, A_MOE_XH, A_MOE_U, max_act);
                enc.barrier();

                let n_mid = total_slots * FF_EXP;
                enc.pso(&self.p_moe_swiglu_h);
                enc.bytes(&MoeSwigluHArgs { g_off: A_MOE_G, u_off: A_MOE_U, out_h_off: A_MOE_MIDH, n: n_mid as u32 }, 5);
                enc.dispatch((n_mid.div_ceil(256), 1, 1), 256);
                enc.barrier();

                self.dispatch_moe_mt(&enc, l.ffn_down_exps, A_MOE_MIDH, A_EXP_OUT, max_act);
                enc.barrier();

                enc.pso(&self.p_moe_reduce_hc_norm);
                enc.bytes(&MoeReduceHcArgs {
                    exp_out_off: A_EXP_OUT, exp_inv_off: A_EXP_INV, exp_w_off: A_EXP_W,
                    shexp_out_off: A_SH_OUT, sh_val_off: A_SH_VAL,
                    res_off: A_RES_HC, inj_off: A_HC_INJ,
                    norm_out_off: A_HC_NORM, norm_out_h_off: next_h_off, w_off: next_norm_off, do_norm: next_do_norm, eps: self.rms_eps,
                }, 5);
                enc.dispatch((HC, m, 1), 256);
                enc.barrier();
            }
        }
        // Final HC Head Mixer (= output_norm, norm already pre-fused by Layer 39!) + Q6_K LM Head
        if logits_mode > 0 {
            self.encode_hc_mix(&enc, self.hc_head_norm_off, self.hc_head_down, self.hc_head_up, false, true, None, m);
            let (in_off, in_h_off, m_out) = if logits_mode == 2 {
                (A_CUR, A_CUR_H, m)
            } else {
                (A_CUR + ((m - 1) * E) as u32, A_CUR_H + ((m - 1) * E / 2) as u32, 1)
            };
            if m_out <= 8 {
                let rows_per_tg = if m_out <= 4 { 8 } else { 4 };
                enc.bytes(&GemmArgs {
                    w_lo: self.out_w.lo(), w_hi: self.out_w.hi(), row_bytes: self.out_w.row_bytes, ty: self.out_w.ty,
                    in_off, out_off: 0, rows: self.out_w.rows, cols: self.out_w.cols, m_total: m_out as u32,
                    inj_off: 0, hc_post: 0,
                }, 5);
                enc.pso(&self.p_lm_gemv_q6k[m_out - 1]);
                enc.dispatch(((self.out_w.rows as usize).div_ceil(rows_per_tg), 1, 1), 128);
            } else {
                enc.bytes(&GemmArgs {
                    w_lo: self.out_w.lo(), w_hi: self.out_w.hi(), row_bytes: self.out_w.row_bytes, ty: self.out_w.ty,
                    in_off: in_h_off, out_off: 0, rows: self.out_w.rows, cols: self.out_w.cols, m_total: m_out as u32,
                    inj_off: 0, hc_post: 0,
                }, 5);
                enc.pso(&self.p_lm_mt_q6k);
                enc.dispatch(((self.out_w.rows as usize).div_ceil(32), m_out.div_ceil(16), 1), 128);
            }
        }

        enc.end();
        cb.commit();
        wait_ok(&cb, "qwen4_forward");

        if spec_verify {
            self.pend_bank = write_bank;
        }
        self.pending_gdn_replay = 0;
        if !spec_verify {
            self.pos += m;
            self.token_history.extend_from_slice(tokens);
        }
        self.valid_logits = match logits_mode { 0 => 0, 1 => 1, _ => m };
        self.valid_taps = if capture_taps { m } else { 0 };
    }

    pub fn forward_batch(&mut self, tokens: &[u32], logits_mode: u8, capture_taps: bool) {
        self.forward_batch_opts(tokens, logits_mode, capture_taps, false);
    }

    pub fn forward_token(&mut self, tok: u32, compute_logits: bool) {
        self.forward_batch_opts(&[tok], u8::from(compute_logits), false, false);
    }

    pub fn prefill(&mut self, tokens: &[u32], batch_size: usize) {
        let bs = batch_size.clamp(1, MAX_BATCH);
        let mut i = 0;
        while i < tokens.len() {
            let end = (i + bs).min(tokens.len());
            let is_last = end == tokens.len();
            self.forward_batch(&tokens[i..end], u8::from(is_last), false);
            i = end;
        }
    }

    pub fn logits_slot(&self, slot: usize) -> &[f32] {
        assert!(slot < self.valid_logits);
        unsafe {
            let base = (self.logits_buf.contents().as_ptr() as *const f32).add(slot * self.n_vocab);
            std::slice::from_raw_parts(base, self.n_vocab)
        }
    }

    pub fn logits(&self) -> &[f32] { self.logits_slot(0) }

    pub fn argmax_slot(&self, slot: usize) -> (u32, f32) {
        let ls = self.logits_slot(slot);
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in ls.iter().enumerate() {
            if v > bv { bv = v; bi = i; }
        }
        (bi as u32, bv)
    }

    pub fn argmax(&self) -> (u32, f32) { self.argmax_slot(0) }

    pub fn top_k(&self, k: usize) -> Vec<(u32, f32)> {
        let ls = self.logits();
        let mut idx: Vec<(u32, f32)> = ls.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        let nth = k.min(idx.len().saturating_sub(1));
        idx.select_nth_unstable_by(nth, |a, b| b.1.total_cmp(&a.1));
        idx.truncate(k);
        idx.sort_by(|a, b| b.1.total_cmp(&a.1));
        idx
    }
}

#[inline]
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7BFF; // saturate finite to max f16
    }
    if e <= 0 {
        if e < -10 { return sign; }
        let sh = (14 - e) as u32; // 14..=24
        let full = mant | 0x800000;
        let odd = (full >> sh) & 1;
        return sign | ((full + (1u32 << (sh - 1)) - 1 + odd) >> sh) as u16;
    }
    let odd = (mant >> 13) & 1;
    let rounded = (mant + 0x0FFF + odd) >> 13;
    if rounded == 0x400 {
        if e + 1 >= 31 { sign | 0x7BFF } else { sign | (((e + 1) as u16) << 10) }
    } else {
        sign | ((e as u16) << 10) | (rounded as u16)
    }
}

#[inline]
fn dequant_iq4nl_row(row_ptr: *const u8, dst: *mut f32, n: usize) {
    let nb = n / 32;
    unsafe {
        for ib in 0..nb {
            let b = row_ptr.add(ib * 18);
            let d = f16_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
            let qs = b.add(2);
            let out = dst.add(ib * 32);
            for j in 0..16 {
                let qb = *qs.add(j);
                *out.add(j) = d * (KVALUES_IQ4NL[(qb & 0xF) as usize] as f32);
                *out.add(j + 16) = d * (KVALUES_IQ4NL[(qb >> 4) as usize] as f32);
            }
        }
    }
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
            while (m & 0x0400) == 0 { m <<= 1; e -= 1; }
            f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }
}
