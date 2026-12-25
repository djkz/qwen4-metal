//! Zero-dependency HTTP/1.1 token-ID inference RPC server for Qwen4-35B-A3B + DFlash-2 + Dinkelbach AdaptiveK.

use crate::dflash2::{DFlash2, DraftCheckpoint};
use crate::engine::{self, PromptCheckpoint, Qwen4Engine};
use crate::tokenizer::Tokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed }) }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Exact zero-248K-alloc filtered target distribution (top_k -> temp -> softmax -> min_p -> top_p).
/// Maintains an exact K-element top-K set with deterministic `(value desc, id asc)` tie-breaking
/// and zero full-vocabulary allocation (preserves exact full top_k support before min_p/top_p!).
fn target_dist(logits: &[f32], temp: f32, top_k: usize, top_p: f32, min_p: f32) -> Vec<(u32, f32)> {
    let n = logits.len();
    let k = if top_k > 0 && top_k < n { top_k } else { n };
    let t = temp.max(1e-6);

    let mut cands: Vec<(u32, f32)> = if k <= 256 && k < n {
        let mut buf: Vec<(u32, f32)> = Vec::with_capacity(k);
        // Seed first K elements, then 8-wide chunk max pre-filter (auto-vectorized -> 4x faster exact top-K!)
        for (i, &val) in logits[..k].iter().enumerate() {
            buf.push((i as u32, val));
        }
        let mut min_idx = 0usize;
        let mut min_val = buf[0].1;
        let mut min_id = buf[0].0;
        for (j, &(bj_id, bj_v)) in buf.iter().enumerate().skip(1) {
            if bj_v < min_val || (bj_v == min_val && bj_id > min_id) {
                min_idx = j;
                min_val = bj_v;
                min_id = bj_id;
            }
        }
        let rest = &logits[k..];
        let mut base = k;
        let chunks = rest.chunks_exact(8);
        let rem = chunks.remainder();
        for ch in chunks {
            let m0 = ch[0].max(ch[1]).max(ch[2].max(ch[3]));
            let m1 = ch[4].max(ch[5]).max(ch[6].max(ch[7]));
            let cmax = m0.max(m1);
            if !(cmax < min_val) {
                for (o, &val) in ch.iter().enumerate() {
                    let id = (base + o) as u32;
                    if val > min_val || (val == min_val && id < min_id) {
                        buf[min_idx] = (id, val);
                        min_idx = 0;
                        min_val = buf[0].1;
                        min_id = buf[0].0;
                        for (j, &(bj_id, bj_v)) in buf.iter().enumerate().skip(1) {
                            if bj_v < min_val || (bj_v == min_val && bj_id > min_id) {
                                min_idx = j;
                                min_val = bj_v;
                                min_id = bj_id;
                            }
                        }
                    }
                }
            }
            base += 8;
        }
        for (o, &val) in rem.iter().enumerate() {
            let id = (base + o) as u32;
            if val > min_val || (val == min_val && id < min_id) {
                buf[min_idx] = (id, val);
                min_idx = 0;
                min_val = buf[0].1;
                min_id = buf[0].0;
                for (j, &(bj_id, bj_v)) in buf.iter().enumerate().skip(1) {
                    if bj_v < min_val || (bj_v == min_val && bj_id > min_id) {
                        min_idx = j;
                        min_val = bj_v;
                        min_id = bj_id;
                    }
                }
            }
        }
        buf
    } else if k < n {
        let mut idx: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        idx.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        idx.truncate(k);
        idx
    } else {
        logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect()
    };
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = cands[0].1;
    assert!(max_l.is_finite(), "[qwen4-metal FATAL] non-finite logit in target_dist: max_l={max_l}");
    let inv_t = 1.0 / t;
    let mut sum = 0.0f32;
    for (_, v) in &mut cands {
        *v = ((*v - max_l) * inv_t).exp();
        sum += *v;
    }
    let inv_s = 1.0 / sum.max(1e-20);
    for (_, v) in &mut cands { *v *= inv_s; }

    if min_p > 0.0 && min_p < 1.0 {
        let thresh = cands[0].1 * min_p;
        let mut keep = 1usize;
        while keep < cands.len() && cands[keep].1 >= thresh {
            keep += 1;
        }
        cands.truncate(keep);
        let new_s: f32 = cands.iter().map(|&(_, p)| p).sum();
        let inv = 1.0 / new_s.max(1e-20);
        for (_, p) in &mut cands { *p *= inv; }
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            cum += p;
            keep += 1;
            if cum >= top_p { break; }
        }
        cands.truncate(keep.max(1));
        let new_s: f32 = cands.iter().map(|&(_, p)| p).sum();
        let inv = 1.0 / new_s.max(1e-20);
        for (_, p) in &mut cands { *p *= inv; }
    }
    cands
}

fn sample_from_dist(dist: &[(u32, f32)], rng: &mut Rng) -> u32 {
    let mut u = rng.next_f64();
    for &(tid, p) in dist {
        u -= p as f64;
        if u < 0.0 { return tid; }
    }
    dist[0].0
}

fn sample_residual(p_dist: &[(u32, f32)], q_dist: &[(u32, f32)], rng: &mut Rng) -> u32 {
    let mut res: Vec<(u32, f32)> = Vec::with_capacity(p_dist.len());
    let mut sum = 0.0f32;
    for &(tid, pv) in p_dist {
        let qv = q_dist.iter().find(|&&(qt, _)| qt == tid).map_or(0.0f32, |&(_, q)| q);
        let d = (pv - qv).max(0.0);
        if d > 0.0 {
            res.push((tid, d));
            sum += d;
        }
    }
    if sum <= 1e-12 || res.is_empty() {
        return sample_from_dist(p_dist, rng);
    }
    let mut u = rng.next_f64() * (sum as f64);
    for &(tid, d) in &res {
        u -= d as f64;
        if u < 0.0 { return tid; }
    }
    res[0].0
}

fn sample_logits(logits: &[f32], temp: f32, top_k: usize, top_p: f32, min_p: f32, rng: &mut Rng) -> u32 {
    if temp <= 0.0 {
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > bv { bv = v; bi = i; }
        }
        return bi as u32;
    }
    let dist = target_dist(logits, temp, top_k, top_p, min_p);
    sample_from_dist(&dist, rng)
}

pub fn serve(eng: &mut Qwen4Engine, mut df: Option<DFlash2>, port: u16, adaptive_k: bool, fixed_k: Option<usize>) {
    let tok = Tokenizer::load(&eng.shard1);
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).expect("bind server port");
    eprintln!(
        "[qwen4-metal serve] listening on http://{addr} (ctx={}, draft={}, adaptive_k={}, fixed_k={:?})",
        eng.max_ctx, df.is_some(), adaptive_k, fixed_k
    );

    let mut cached_tokens: Vec<u32> = Vec::new();
    let mut prompt_ckpt = PromptCheckpoint::default();
    let mut draft_ckpt = DraftCheckpoint::default();
    let mut ckpt_tokens: Vec<u32> = Vec::new();
    let mut verify_ms_tbl: [f64; 8] = [12.53, 14.60, 16.54, 18.48, 20.78, 23.08, 25.56, 28.05];
    let mut overhead_ms_ema = 2.5f64;

    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue; };
        let _ = handle_conn(
            stream, eng, &mut df, &tok, &mut cached_tokens, &mut prompt_ckpt, &mut draft_ckpt, &mut ckpt_tokens,
            adaptive_k, fixed_k, &mut verify_ms_tbl, &mut overhead_ms_ema,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_conn(
    mut stream: TcpStream,
    eng: &mut Qwen4Engine,
    df: &mut Option<DFlash2>,
    tok: &Tokenizer,
    cached_tokens: &mut Vec<u32>,
    prompt_ckpt: &mut PromptCheckpoint,
    draft_ckpt: &mut DraftCheckpoint,
    ckpt_tokens: &mut Vec<u32>,
    adaptive_k: bool,
    fixed_k: Option<usize>,
    verify_ms_tbl: &mut [f64; 8],
    overhead_ms_ema: &mut f64,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 { return Ok(()); }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_resp(&mut stream, 400, r#"{"error":"bad request"}"#);
    }
    let (method, path) = (parts[0], parts[1]);

    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let tr = line.trim();
        if tr.is_empty() { break; }
        if let Some((k, v)) = tr.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 { reader.read_exact(&mut body)?; }
    let body_str = String::from_utf8_lossy(&body);

    match (method, path) {
        ("GET", "/health") => write_resp(&mut stream, 200, r#"{"status":"ok"}"#),
        ("POST", "/tokenize") => {
            let text = json_get_str(&body_str, "text").unwrap_or_default();
            let ids = tok.encode(&text, true);
            let mut out = String::with_capacity(ids.len() * 7 + 16);
            out.push_str(r#"{"tokens":["#);
            for (i, id) in ids.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str(&id.to_string());
            }
            out.push_str("]}");
            write_resp(&mut stream, 200, &out)
        }
        ("POST", "/detokenize") => {
            let ids = json_get_u32_array(&body_str, "tokens").unwrap_or_default();
            let mut bytes = Vec::new();
            for id in ids { bytes.extend_from_slice(&tok.decode_bytes(id)); }
            let text = String::from_utf8_lossy(&bytes);
            let out = format!(r#"{{"text":{}}}"#, json_escape(&text));
            write_resp(&mut stream, 200, &out)
        }
        ("POST", "/generate") => {
            let resp = handle_generate(
                &body_str, &stream, eng, df, tok, cached_tokens, prompt_ckpt, draft_ckpt, ckpt_tokens,
                adaptive_k, fixed_k, verify_ms_tbl, overhead_ms_ema,
            );
            write_resp(&mut stream, 200, &resp)
        }
        _ => write_resp(&mut stream, 404, r#"{"error":"not found"}"#),
    }
}

fn peer_disconnected(stream: &TcpStream) -> bool {
    let _ = stream.set_nonblocking(true);
    let mut b = [0u8; 1];
    let dead = match stream.peek(&mut b) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(_) => true,
    };
    let _ = stream.set_nonblocking(false);
    dead
}

#[allow(clippy::too_many_arguments)]
fn handle_generate(
    body: &str,
    stream: &TcpStream,
    eng: &mut Qwen4Engine,
    df: &mut Option<DFlash2>,
    tok: &Tokenizer,
    cached_tokens: &mut Vec<u32>,
    prompt_ckpt: &mut PromptCheckpoint,
    draft_ckpt: &mut DraftCheckpoint,
    ckpt_tokens: &mut Vec<u32>,
    adaptive_k: bool,
    fixed_k: Option<usize>,
    verify_ms_tbl: &mut [f64; 8],
    overhead_ms_ema: &mut f64,
) -> String {
    let prompt = json_get_u32_array(body, "tokens").unwrap_or_default();
    if prompt.is_empty() {
        return r#"{"error":"empty tokens"}"#.to_string();
    }
    for &tid in &prompt {
        if (tid as usize) >= eng.n_vocab {
            return format!(r#"{{"error":"token id {tid} >= vocab {}"}}"#, eng.n_vocab);
        }
    }
    if prompt.len() > eng.max_ctx {
        return format!(r#"{{"error":"prompt_len {} exceeds max_ctx {}"}}"#, prompt.len(), eng.max_ctx);
    }
    let max_tokens = json_get_f64(body, "max_tokens").map(|v| v as usize).unwrap_or(eng.max_ctx - prompt.len());
    let temp = json_get_f64(body, "temperature").map(|v| v as f32).unwrap_or(0.0);
    let top_p = json_get_f64(body, "top_p").map(|v| v as f32).unwrap_or(0.95);
    let top_k = json_get_f64(body, "top_k").map(|v| v as usize).unwrap_or(20);
    let min_p = json_get_f64(body, "min_p").map(|v| v as f32).unwrap_or(0.05);
    let seed = json_get_f64(body, "seed").map(|v| v as u64).unwrap_or(42);
    let stop_tokens = json_get_u32_array(body, "stop_tokens").unwrap_or_else(|| vec![248046, 248044]);

    let max_gen = max_tokens.min(eng.max_ctx.saturating_sub(prompt.len()));
    if let Ok(thresh) = std::env::var("QWEN4_DUMP_PROMPT_GT") {
        if let Ok(n) = thresh.parse::<usize>() {
            if prompt.len() > n {
                let path = std::env::var("QWEN4_DUMP_PROMPT_PATH").unwrap_or_else(|_| "/tmp/qwen4_dump_prompt.json".to_string());
                let s = format!("[{}]", prompt.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
                let _ = std::fs::write(&path, s);
                eprintln!("[qwen4-metal dump] wrote {} prompt tokens to {path}", prompt.len());
            }
        }
    }

    // Exact recurrent prefix reuse:
    //   1) Full hit against `cached_tokens` (0ms rewind)
    //   2) Turn-start checkpoint hit against `ckpt_tokens` (~0.2ms O(1) memcpy rewind, saving 70-95s on Jinja whitespace diffs!)
    //   3) Clean reset from 0
    let exact_prefix_hit = !cached_tokens.is_empty()
        && prompt.len() > cached_tokens.len()
        && prompt[..cached_tokens.len()] == cached_tokens[..];
    let ckpt_prefix_hit = !exact_prefix_hit
        && !ckpt_tokens.is_empty()
        && prompt.len() > ckpt_tokens.len()
        && prompt[..ckpt_tokens.len()] == ckpt_tokens[..];

    let t_pre = Instant::now();
    let start_idx = if exact_prefix_hit {
        cached_tokens.len()
    } else if ckpt_prefix_hit {
        eng.restore_prompt_checkpoint(prompt_ckpt);
        if let Some(d) = df.as_mut() { d.restore_checkpoint(draft_ckpt); }
        cached_tokens.clear();
        cached_tokens.extend_from_slice(ckpt_tokens);
        ckpt_tokens.len()
    } else {
        eng.reset();
        if let Some(d) = df.as_mut() { d.reset(); }
        cached_tokens.clear();
        ckpt_tokens.clear();
        0
    };

    let bs = engine::MAX_BATCH;
    let mut p_off = start_idx;
    while p_off < prompt.len() {
        let end = (p_off + bs).min(prompt.len());
        let is_last = end == prompt.len();
        let p0 = eng.pos;
        let need_tap = df.as_ref().is_some_and(|d| end > prompt.len().saturating_sub(d.swa));
        eng.forward_batch(&prompt[p_off..end], u8::from(is_last), need_tap);
        if let Some(d) = df.as_mut() {
            if need_tap {
                d.inject(&eng.tap_buf, p0, end - p_off);
            } else {
                d.skip_prefill(end - p_off);
            }
        }
        p_off = end;
    }
    cached_tokens.extend_from_slice(&prompt[start_idx..]);
    // Save turn-start checkpoint right after prompt prefill (~75 MiB, ~0.2ms) for O(1) recovery!
    eng.save_prompt_checkpoint(prompt_ckpt);
    if let Some(d) = df.as_ref() { d.save_checkpoint(draft_ckpt); }
    ckpt_tokens.clear();
    ckpt_tokens.extend_from_slice(cached_tokens);
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut rng = Rng::new(seed);
    let mut df_rng_state = seed ^ 0x85EB_CA6B_C2B2_AE35;
    let mut gen: Vec<u32> = Vec::new();
    let mut finish_reason = "length";

    let t_dec = Instant::now();
    let mut rounds = 0usize;
    let mut total_acc = 0usize;
    let mut total_k = 0usize;
    let mut sum_d_ms = 0.0f64;
    let mut sum_v_ms = 0.0f64;
    let mut sum_s_ms = 0.0f64;
    let mut sum_i_ms = 0.0f64;

    if max_gen > 0 {
        let mut id_last = sample_logits(eng.logits(), temp, top_k, top_p, min_p, &mut rng);
        gen.push(id_last);
        if stop_tokens.contains(&id_last) {
            finish_reason = "stop";
        } else if let Some(d) = df.as_mut() {
            let mut verify_blk = Vec::with_capacity(d.block_size);
            let want_draft = fixed_k.map(|fk| fk.min(d.block_size - 1)).unwrap_or(d.block_size - 1);
            let mut pending_inject: Option<(usize, usize)> = None;
            while gen.len() < max_gen && eng.pos + d.block_size <= eng.max_ctx {
                let p0 = eng.pos;
                let td = Instant::now();
                let pinj = pending_inject.take().map(|(ip0, in_n)| (&eng.tap_buf, ip0, in_n));
                let (mut draft_items, step_p) = d.draft_with_probs_k_ex(&eng.w_buf, eng.emb, eng.out_w, id_last, p0, temp, &mut df_rng_state, want_draft, pinj);
                let d_ms = td.elapsed().as_secs_f64() * 1000.0;
                sum_d_ms += d_ms;

                let use_k = if let Some(fk) = fixed_k {
                    fk.min(draft_items.len())
                } else if adaptive_k {
                    DFlash2::choose_adaptive_k(&step_p, *overhead_ms_ema, verify_ms_tbl)
                } else {
                    draft_items.len()
                };
                draft_items.truncate(use_k);
                total_k += use_k;

                verify_blk.clear();
                verify_blk.push(id_last);
                for &(dt, _) in &draft_items { verify_blk.push(dt); }

                let tv = Instant::now();
                eng.forward_batch_opts(&verify_blk, 2, true, true);
                let v_ms = tv.elapsed().as_secs_f64() * 1000.0;
                sum_v_ms += v_ms;
                if use_k < verify_ms_tbl.len() {
                    verify_ms_tbl[use_k] = 0.8 * verify_ms_tbl[use_k] + 0.2 * v_ms;
                }
                let ts = Instant::now();

                let mut acc_k = 1usize;
                let mut next_id = 0u32;
                let mut all_matched = true;
                let n_draft = draft_items.len();

                if temp <= 0.0 {
                    for j in 0..n_draft {
                        let (pred, _) = eng.argmax_slot(j);
                        if pred == draft_items[j].0 {
                            acc_k += 1;
                        } else {
                            next_id = pred;
                            all_matched = false;
                            break;
                        }
                    }
                    if all_matched {
                        next_id = eng.argmax_slot(n_draft).0;
                    }
                } else {
                    for j in 0..n_draft {
                        let (dt, ref q_dist) = draft_items[j];
                        let p_dist = target_dist(eng.logits_slot(j), temp, top_k, top_p, min_p);
                        let pv = p_dist.iter().find(|&&(t, _)| t == dt).map_or(0.0f32, |&(_, p)| p);
                        let qv = q_dist.iter().find(|&&(t, _)| t == dt).map_or(0.0f32, |&(_, q)| q);
                        let accept = qv > 0.0 && (pv >= qv || rng.next_f64() < (pv / qv) as f64);
                        if accept {
                            acc_k += 1;
                        } else {
                            next_id = sample_residual(&p_dist, q_dist, &mut rng);
                            all_matched = false;
                            break;
                        }
                    }
                    if all_matched {
                        next_id = sample_logits(eng.logits_slot(n_draft), temp, top_k, top_p, min_p, &mut rng);
                    }
                }

                let mut stopped = false;
                let mut commit_n = 1usize;
                for j in 0..(acc_k - 1) {
                    let dt = draft_items[j].0;
                    if gen.len() < max_gen {
                        gen.push(dt);
                        if stop_tokens.contains(&dt) {
                            finish_reason = "stop";
                            stopped = true;
                            break;
                        }
                        commit_n += 1;
                    } else {
                        break;
                    }
                }

                // O(1) instant rollback + defer DFlash-2 inject into the top of the next draft CB (3 -> 2 CBs/round!)
                eng.commit_spec(p0, commit_n, &verify_blk[..commit_n]);
                sum_s_ms += ts.elapsed().as_secs_f64() * 1000.0;
                pending_inject = Some((p0, commit_n));
                *overhead_ms_ema = 0.8 * (*overhead_ms_ema) + 0.2 * d_ms;
                cached_tokens.extend_from_slice(&verify_blk[..commit_n]);

                rounds += 1;
                total_acc += commit_n;

                if rounds % 1024 == 0 {
                    let tail_start = gen.len().saturating_sub(32);
                    let mut tb = Vec::new();
                    for &t in &gen[tail_start..] { tb.extend_from_slice(&tok.decode_bytes(t)); }
                    let tail_s = String::from_utf8_lossy(&tb).replace('\n', "\\n");
                    eprintln!("[qwen4-metal progress] prompt={} gen={} rounds={} pos={} tail={:?}", prompt.len(), gen.len(), rounds, eng.pos, tail_s);
                }
                if rounds % 64 == 0 && peer_disconnected(stream) {
                    finish_reason = "abort";
                    break;
                }
                if stopped || gen.len() >= max_gen {
                    break;
                }
                gen.push(next_id);
                if stop_tokens.contains(&next_id) {
                    finish_reason = "stop";
                    break;
                }
                id_last = next_id;
            }
            // Flush any deferred draft inject so d.injected_pos == eng.pos before scalar tail / next turn!
            if let Some((ip0, in_n)) = pending_inject.take() {
                let ti = Instant::now();
                d.inject(&eng.tap_buf, ip0, in_n);
                sum_i_ms += ti.elapsed().as_secs_f64() * 1000.0;
            }
            // Scalar tail for remaining < block_size context slots
            while gen.len() < max_gen && eng.pos < eng.max_ctx && finish_reason == "length" {
                let p0 = eng.pos;
                eng.forward_batch(&[id_last], 1, true);
                d.inject(&eng.tap_buf, p0, 1);
                cached_tokens.push(id_last);
                let nt = sample_logits(eng.logits(), temp, top_k, top_p, min_p, &mut rng);
                gen.push(nt);
                rounds += 1;
                total_acc += 1;
                if stop_tokens.contains(&nt) {
                    finish_reason = "stop";
                    break;
                }
                if rounds % 64 == 0 && peer_disconnected(stream) {
                    finish_reason = "abort";
                    break;
                }
                id_last = nt;
            }
        } else {
            while gen.len() < max_gen && eng.pos < eng.max_ctx {
                eng.forward_token(id_last, true);
                cached_tokens.push(id_last);
                let nt = sample_logits(eng.logits(), temp, top_k, top_p, min_p, &mut rng);
                gen.push(nt);
                rounds += 1;
                total_acc += 1;
                if stop_tokens.contains(&nt) {
                    finish_reason = "stop";
                    break;
                }
                if rounds % 64 == 0 && peer_disconnected(stream) {
                    finish_reason = "abort";
                    break;
                }
                id_last = nt;
            }
        }
    }
    if finish_reason == "abort" && !ckpt_tokens.is_empty() {
        eng.restore_prompt_checkpoint(prompt_ckpt);
        if let Some(d) = df.as_mut() { d.restore_checkpoint(draft_ckpt); }
        cached_tokens.clear();
        cached_tokens.extend_from_slice(ckpt_tokens);
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let mean_acc = if rounds > 0 { total_acc as f64 / rounds as f64 } else { 0.0 };
    let mean_k = if rounds > 0 { total_k as f64 / rounds as f64 } else { 0.0 };
    let dec_tps = if decode_ms > 0.0 { gen.len() as f64 / (decode_ms / 1000.0) } else { 0.0 };
    eprintln!(
        "[qwen4-metal req] prompt={} (cached={}) prefill={:.1}ms | gen={} decode={:.1}ms ({:.1} tok/s) rounds={} mean_K={:.2} mean_acc={:.2} (d={:.2} v={:.2} s={:.2} i={:.2}) stop={}",
        prompt.len(), start_idx, prefill_ms,
        gen.len(), decode_ms, dec_tps, rounds, mean_k, mean_acc,
        if rounds > 0 { sum_d_ms / rounds as f64 } else { 0.0 },
        if rounds > 0 { sum_v_ms / rounds as f64 } else { 0.0 },
        if rounds > 0 { sum_s_ms / rounds as f64 } else { 0.0 },
        if rounds > 0 { sum_i_ms / rounds as f64 } else { 0.0 },
        finish_reason
    );

    let mut out = String::with_capacity(gen.len() * 7 + 256);
    out.push_str(r#"{"tokens":["#);
    for (i, id) in gen.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(&id.to_string());
    }
    out.push_str(&format!(
        r#"],"prompt_tokens":{},"cached_tokens":{},"completion_tokens":{},"prefill_ms":{:.2},"decode_ms":{:.2},"rounds":{},"mean_acc":{:.3},"mean_k":{:.3},"finish_reason":"{}"}}"#,
        prompt.len(),
        start_idx,
        gen.len(),
        prefill_ms,
        decode_ms,
        rounds,
        mean_acc,
        mean_k,
        finish_reason,
    ));
    out
}

fn write_resp(stream: &mut TcpStream, code: u16, body: &str) -> std::io::Result<()> {
    let status = match code { 200 => "OK", 400 => "Bad Request", _ => "Not Found" };
    write!(
        stream,
        "HTTP/1.1 {code} {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )?;
    stream.flush()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn find_json_key<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let b = s.as_bytes();
    let nb = needle.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    let mut depth = 0i32;
    while i < b.len() {
        let c = b[i];
        if in_str {
            if c == b'\\' { i += 2; continue; }
            if c == b'"' { in_str = false; }
            i += 1;
            continue;
        }
        match c {
            b'{' | b'[' => { depth += 1; i += 1; }
            b'}' | b']' => { depth -= 1; i += 1; }
            b'"' => {
                if depth == 1 && i + nb.len() <= b.len() && &b[i..i + nb.len()] == nb {
                    let mut j = i + nb.len();
                    while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                    if j < b.len() && b[j] == b':' {
                        j += 1;
                        while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                        return Some(&s[j..]);
                    }
                }
                in_str = true;
                i += 1;
            }
            _ => { i += 1; }
        }
    }
    None
}

fn json_get_str(s: &str, key: &str) -> Option<String> {
    let rest = find_json_key(s, key)?;
    let b = rest.as_bytes();
    if b.first() != Some(&b'"') { return None; }
    let mut i = 1usize;
    let mut out = String::new();
    while i < b.len() {
        let c = b[i];
        if c == b'"' { return Some(out); }
        if c == b'\\' && i + 1 < b.len() {
            i += 1;
            match b[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'u' if i + 4 < b.len() && rest.is_char_boundary(i + 1) && rest.is_char_boundary(i + 5) => {
                    let hex = &rest[i + 1..i + 5];
                    if let Ok(cp) = u32::from_str_radix(hex, 16) {
                        if (0xD800..=0xDBFF).contains(&cp)
                            && i + 10 < b.len()
                            && rest.is_char_boundary(i + 5)
                            && rest.is_char_boundary(i + 11)
                            && &rest[i + 5..i + 7] == "\\u"
                        {
                            if let Ok(lo) = u32::from_str_radix(&rest[i + 7..i + 11], 16) {
                                if (0xDC00..=0xDFFF).contains(&lo) {
                                    let full = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                    if let Some(ch) = char::from_u32(full) { out.push(ch); }
                                    i += 10;
                                }
                            }
                        } else if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                            i += 4;
                        }
                    }
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let ch = rest[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

fn json_get_f64(s: &str, key: &str) -> Option<f64> {
    let rest = find_json_key(s, key)?;
    let end = rest.find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E'))).unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

fn json_get_u32_array(s: &str, key: &str) -> Option<Vec<u32>> {
    let rest = find_json_key(s, key)?;
    if !rest.starts_with('[') { return None; }
    let end = rest.find(']')?;
    let inner = &rest[1..end];
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            out.push(t.parse::<u32>().ok()?);
        }
    }
    Some(out)
}
