mod dflash2;
mod engine;
mod gguf;
mod metal;
mod server;
mod tokenizer;
mod unicode_tables;

use dflash2::DFlash2;
use engine::Qwen4Engine;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut shard1 = String::from("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    let mut shard2: Option<String> = None;
    let mut tokens: Vec<u32> = vec![248045, 872, 198, 9707, 248046, 198, 248045, 74455, 198];
    let mut n_gen: usize = 16;
    let mut batch: usize = 16;
    let mut selftest = false;
    let mut draft_path: Option<String> = None;
    let mut spec_parity = false;
    let mut adaptive_k = false;
    let mut fixed_k: Option<usize> = None;
    let mut serve_mode = false;
    let mut port: u16 = 9931;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => { i += 1; shard1 = args[i].clone(); }
            "-m2" | "--shard2" => { i += 1; shard2 = Some(args[i].clone()); }
            "-md" | "--draft" => { i += 1; draft_path = Some(args[i].clone()); }
            "-n" | "--gen" => { i += 1; n_gen = args[i].parse().unwrap(); }
            "-b" | "--batch" => { i += 1; batch = args[i].parse().unwrap(); }
            "--selftest" => { selftest = true; }
            "--spec-parity" => { spec_parity = true; }
            "--adaptive-k" => { adaptive_k = true; }
            "--draft-k" => { i += 1; fixed_k = Some(args[i].parse().unwrap()); }
            "--serve" => { serve_mode = true; }
            "--port" => { i += 1; port = args[i].parse().unwrap(); }
            "--tokens" => {
                i += 1;
                tokens = args[i].split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let shard2_path = shard2.unwrap_or_else(|| shard1.replace("00001-of-00002", "00002-of-00002"));
    let mut eng = Qwen4Engine::load(&shard1, &shard2_path).expect("load qwen4");
    if selftest {
        run_selftest(&mut eng);
        return;
    }
    if serve_mode {
        let df = draft_path.map(|dp| {
            let d = DFlash2::load(&dp, eng.n_vocab, Some(&eng.gpu)).expect("load dflash2");
            assert_eq!(d.target_layers.as_slice(), &engine::DFLASH_TAPS, "DFlash2 target_layers mismatch");
            d
        });
        server::serve(&mut eng, df, port, adaptive_k, fixed_k);
        return;
    }

    if let Some(dp) = draft_path {
        let mut df = DFlash2::load(&dp, eng.n_vocab, Some(&eng.gpu)).expect("load dflash2");
        assert_eq!(df.target_layers.as_slice(), &engine::DFLASH_TAPS, "DFlash2 target_layers mismatch");

        let bare_ref = if spec_parity {
            eng.reset();
            eng.prefill(&tokens, batch);
            let mut ref_gen = Vec::with_capacity(n_gen);
            for step in 0..n_gen {
                let (nt, _) = eng.argmax();
                ref_gen.push(nt);
                if step + 1 < n_gen { eng.forward_token(nt, true); }
            }
            Some(ref_gen)
        } else {
            None
        };

        eng.reset();
        df.reset();
        let t_pre = Instant::now();
        let bs = batch.clamp(1, engine::MAX_BATCH);
        let mut p_off = 0usize;
        let mut t_eng_ms = 0.0f64;
        let mut t_inj_ms = 0.0f64;
        while p_off < tokens.len() {
            let end = (p_off + bs).min(tokens.len());
            let is_last = end == tokens.len();
            let p0 = eng.pos;
            let need_tap = end > tokens.len().saturating_sub(df.swa);
            let te = Instant::now();
            eng.forward_batch(&tokens[p_off..end], u8::from(is_last), need_tap);
            t_eng_ms += te.elapsed().as_secs_f64() * 1000.0;
            if need_tap {
                let ti = Instant::now();
                df.inject(&eng.tap_buf, p0, end - p_off);
                t_inj_ms += ti.elapsed().as_secs_f64() * 1000.0;
            } else {
                df.skip_prefill(end - p_off);
            }
            p_off = end;
        }
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        println!("SPEC PREFILL {} tok in {:.1}ms ({:.1} tok/s) [eng={:.1}ms inj={:.1}ms]", tokens.len(), pre_ms, tokens.len() as f64 / (pre_ms / 1000.0), t_eng_ms, t_inj_ms);

        let mut gen = Vec::with_capacity(n_gen);
        let (mut id_last, _) = eng.argmax();
        gen.push(id_last);

        let mut verify_ms_tbl: [f64; 8] = [12.53, 14.60, 16.54, 18.48, 20.78, 23.08, 25.56, 28.05];
        let mut overhead_ms_ema = 2.5f64;
        let t_dec = Instant::now();
        let mut rounds = 0usize;
        let mut total_acc = 0usize;
        let mut total_k = 0usize;
        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;
        let mut inject_ms = 0.0f64;
        let mut verify_blk = Vec::with_capacity(df.block_size);

        let want_draft = fixed_k.map(|fk| fk.min(df.block_size - 1)).unwrap_or(df.block_size - 1);
        while gen.len() < n_gen && eng.pos + df.block_size <= eng.max_ctx {
            let p0 = eng.pos;
            let td = Instant::now();
            let (mut draft_items, step_p) = df.draft_with_probs_k(&eng.w_buf, eng.emb, eng.out_w, id_last, p0, 0.0, &mut 0u64, want_draft);
            let d_ms = td.elapsed().as_secs_f64() * 1000.0;
            draft_ms += d_ms;

            let use_k = if let Some(fk) = fixed_k {
                fk.min(draft_items.len())
            } else if adaptive_k {
                DFlash2::choose_adaptive_k(&step_p, overhead_ms_ema, &verify_ms_tbl)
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
            verify_ms += v_ms;
            if use_k < verify_ms_tbl.len() {
                verify_ms_tbl[use_k] = 0.8 * verify_ms_tbl[use_k] + 0.2 * v_ms;
            }

            let mut acc_k = 1usize;
            let mut next_id = 0u32;
            let mut all_matched = true;
            for j in 0..draft_items.len() {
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
                next_id = eng.argmax_slot(draft_items.len()).0;
            }

            for j in 0..(acc_k - 1) {
                if gen.len() < n_gen { gen.push(draft_items[j].0); }
            }
            if gen.len() < n_gen { gen.push(next_id); }

            eng.commit_spec(p0, acc_k, &verify_blk[..acc_k]);
            let ti = Instant::now();
            df.inject(&eng.tap_buf, p0, acc_k);
            let i_ms = ti.elapsed().as_secs_f64() * 1000.0;
            inject_ms += i_ms;
            overhead_ms_ema = 0.8 * overhead_ms_ema + 0.2 * (d_ms + i_ms);

            id_last = next_id;
            rounds += 1;
            total_acc += acc_k;
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let new_toks = gen.len().saturating_sub(1).max(1);
        println!(
            "QWEN4 SPEC DECODE ({}) {} tok in {:.1}ms ({:.2} tok/s) | rounds={} mean_K={:.2} mean_acc={:.2} | avg draft={:.2}ms verify={:.2}ms inject={:.2}ms",
            if adaptive_k { "AdaptiveK" } else if let Some(fk) = fixed_k { Box::leak(format!("fixed_K{fk}").into_boxed_str()) } else { "fixed_K7" },
            new_toks, dec_ms, new_toks as f64 / (dec_ms / 1000.0),
            rounds, total_k as f64 / rounds.max(1) as f64, total_acc as f64 / rounds.max(1) as f64,
            draft_ms / rounds.max(1) as f64, verify_ms / rounds.max(1) as f64, inject_ms / rounds.max(1) as f64
        );
        if let Some(ref_gen) = bare_ref {
            let ok = ref_gen == gen;
            println!("SPEC PARITY vs BARE GREEDY ({} tok): {}", n_gen, if ok { "EXACT PASS" } else { "MISMATCH" });
            if !ok {
                let first_diff = ref_gen.iter().zip(gen.iter()).position(|(a, b)| a != b).unwrap_or(0);
                println!("  first diff at idx {first_diff}: bare={} spec={}", ref_gen[first_diff], gen[first_diff]);
                std::process::exit(1);
            }
        }
        return;
    }

    let t_pre = Instant::now();
    eng.prefill(&tokens, batch);
    let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    println!("PREFILL {} tok (batch={}) in {:.1}ms ({:.1} tok/s)", tokens.len(), batch, pre_ms, tokens.len() as f64 / (pre_ms / 1000.0));
    println!("TOP-10 after prompt:");
    for (tid, lv) in eng.top_k(10) {
        println!("  tok={tid:<7} logit={lv:.6}");
    }

    let mut gen = Vec::with_capacity(n_gen);
    let t_dec = Instant::now();
    for step in 0..n_gen {
        let (nt, lv) = eng.argmax();
        gen.push(nt);
        if step + 1 < n_gen {
            eng.forward_token(nt, true);
        }
        if step < 16 {
            println!("  step={step:2} -> tok={nt:<7} logit={lv:.6}");
        }
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let steps = n_gen.saturating_sub(1).max(1);
    println!("GENERATED ({}): {:?}", gen.len(), gen);
    println!("DECODE {} steps in {:.1}ms ({:.2} tok/s)", steps, dec_ms, steps as f64 / (dec_ms / 1000.0));
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn run_selftest(eng: &mut Qwen4Engine) {
    let prompt: Vec<u32> = vec![248045, 872, 198, 9707, 11, 1239, 525, 498, 30, 248046, 198, 248045, 74455, 198, 1000, 2000];
    // 1. Scalar M=1 vs Batched M=8 parity (tests HC, PLE, GDN conv+recurrence, QSA, MoE!)
    eng.reset();
    let mut scalar_logits = Vec::new();
    for &t in &prompt {
        eng.forward_batch(&[t], 2, false);
        scalar_logits.push(eng.logits().to_vec());
    }
    eng.reset();
    let mut max_d = 0.0f32;
    let mut argmax_ok = 0usize;
    for chunk in 0..2 {
        let base = chunk * 8;
        eng.forward_batch(&prompt[base..base + 8], 2, false);
        for j in 0..8 {
            let d = max_abs_diff(&scalar_logits[base + j], eng.logits_slot(j));
            let sa = argmax_vec(&scalar_logits[base + j]);
            let ba = eng.argmax_slot(j).0;
            println!("  tok {:2}: max_diff={d:.5} scalar_top1={sa} batch_top1={ba}", base + j);
            max_d = max_d.max(d);
            if sa == ba { argmax_ok += 1; }
        }
    }
    println!("[INFO] 1. Scalar vs Batched M=8 parity: max_diff={max_d:.6} (argmax={argmax_ok}/16)");

    // 2. O(1) Circular-Ring Speculative Rollback parity across acc_k = 0, 1, 3, 5, 8!
    let draft: Vec<u32> = vec![500, 600, 700, 800, 900, 1100, 1200, 1300];
    let next_tok = 4321u32;
    let mut max_rb = 0.0f32;
    for acc_k in [0usize, 1, 3, 5, 8] {
        eng.reset();
        let mut clean = prompt.clone();
        clean.extend_from_slice(&draft[..acc_k]);
        clean.push(next_tok);
        eng.prefill(&clean, 8);
        let clean_l = eng.logits().to_vec();

        eng.reset();
        eng.prefill(&prompt, 8);
        let p0 = eng.pos;
        eng.forward_batch_opts(&draft, 2, false, true);
        eng.commit_spec(p0, acc_k, &draft[..acc_k]);
        eng.forward_token(next_tok, true);
        let spec_l = eng.logits().to_vec();

        let d = max_abs_diff(&clean_l, &spec_l);
        max_rb = max_rb.max(d);
        assert_eq!(argmax_vec(&clean_l), argmax_vec(&spec_l), "rollback mismatch for acc_k={acc_k} (max_d={d})");
    }
    println!("[PASS] 2. O(1) Circular-Ring Speculative Rollback (acc_k=0,1,3,5,8): max_diff={max_rb:.6}");

    // 2b. Back-to-back spec_verify ping-pong GDN rs_replay check (3 consecutive spec_verify rounds!)
    {
        let d1 = [1101u32, 1102, 1103, 1104];
        let d2 = [1201u32, 1202, 1203, 1204];
        let d3 = [1301u32, 1302, 1303, 1304];
        let mut clean = prompt.clone();
        clean.extend_from_slice(&d1[..2]);
        clean.extend_from_slice(&d2[..3]);
        clean.extend_from_slice(&d3[..1]);
        clean.push(next_tok);
        eng.reset();
        eng.prefill(&clean, 8);
        let clean_l = eng.logits().to_vec();

        eng.reset();
        eng.prefill(&prompt, 8);
        let p0 = eng.pos;
        eng.forward_batch_opts(&d1, 2, false, true);
        eng.commit_spec(p0, 2, &d1[..2]);
        let p1 = eng.pos;
        eng.forward_batch_opts(&d2, 2, false, true);
        eng.commit_spec(p1, 3, &d2[..3]);
        let p2 = eng.pos;
        eng.forward_batch_opts(&d3, 2, false, true);
        eng.commit_spec(p2, 1, &d3[..1]);
        eng.forward_token(next_tok, true);
        let spec_l = eng.logits().to_vec();
        let d_pp = max_abs_diff(&clean_l, &spec_l);
        assert_eq!(argmax_vec(&clean_l), argmax_vec(&spec_l), "back-to-back spec_verify ping-pong mismatch (max_d={d_pp})");
        println!("[PASS] 2b. Back-to-back 3-round GDN rs_replay ping-pong parity: max_diff={d_pp:.6}");
    }

    // 3. Astra Before-GO: QSA sparse transition crossing pos=2048 (`pos0=2040, M=12` -> M>8 Metal 4 matmul2d + tail boundary!)
    //    AND repeated PLE determinism check!
    {
        let pre2040: Vec<u32> = (0..2040).map(|k| 100 + ((k * 37) % 10000) as u32).collect();
        let cross12: Vec<u32> = (0..12).map(|k| 2000 + k).collect();

        // Scalar M=1 reference across 2040..2052
        eng.reset();
        eng.prefill(&pre2040, 64);
        let mut ref_last = Vec::new();
        for (idx, &tok) in cross12.iter().enumerate() {
            eng.forward_batch(&[tok], u8::from(idx + 1 == cross12.len()), false);
            if idx + 1 == cross12.len() { ref_last = eng.logits().to_vec(); }
        }

        // Batched M=12 crossing pos=2048 (exercises BOTH Metal 4 matmul2d M>8 AND per-query QSA dense/sparse switch!)
        eng.reset();
        eng.prefill(&pre2040, 64);
        eng.forward_batch(&cross12, 1, false);
        let batch_last = eng.logits().to_vec();
        let d_cross = max_abs_diff(&ref_last, &batch_last);
        assert_eq!(argmax_vec(&ref_last), argmax_vec(&batch_last), "QSA 2040+12 crossing argmax mismatch (max_d={d_cross})");
        println!("[PASS] 3. QSA pos=2040+M=12 boundary crossing + M=64 Metal 4 prefill parity: max_diff={d_cross:.5} (argmax exact!)");

        // 3b. Post-2048 uniform sparse Q_GRP=4 union + prefill4 parity (`pos=2052, M=16` vs scalar M=1!)
        let sparse16: Vec<u32> = (0..16).map(|k| 3000 + k * 7).collect();
        let mut ref_sp = Vec::new();
        eng.reset();
        eng.prefill(&pre2040, 64);
        eng.forward_batch(&cross12, 0, false);
        for (idx, &tok) in sparse16.iter().enumerate() {
            eng.forward_batch(&[tok], u8::from(idx + 1 == sparse16.len()), false);
            if idx + 1 == sparse16.len() { ref_sp = eng.logits().to_vec(); }
        }
        eng.reset();
        eng.prefill(&pre2040, 64);
        eng.forward_batch(&cross12, 0, false);
        eng.forward_batch(&sparse16, 1, false);
        let batch_sp = eng.logits().to_vec();
        let d_sp = max_abs_diff(&ref_sp, &batch_sp);
        assert_eq!(argmax_vec(&ref_sp), argmax_vec(&batch_sp), "QSA sparse Q_GRP=4 mismatch (max_d={d_sp})");
        println!("[PASS] 3b. Post-2048 sparse Q_GRP=4 union+prefill4 parity (M=16 vs M=1): max_diff={d_sp:.5} (argmax exact!)");

        // Repeated PLE determinism (run 2x identically -> 0.000000 diff!)
        eng.reset();
        eng.prefill(&prompt, 8);
        let r1 = eng.logits().to_vec();
        eng.reset();
        eng.prefill(&prompt, 8);
        let r2 = eng.logits().to_vec();
        let d_det = max_abs_diff(&r1, &r2);
        assert!(d_det < 1e-5, "PLE/GDN non-determinism detected: {d_det}");
        println!("[PASS] 4. Repeated PLE/GDN determinism: max_diff={d_det:.6}");
    }

    // 5. Measure verify latency across M = 1, 2, 4, 6, 8!
    eng.reset();
    eng.prefill(&prompt, 8);
    let p0 = eng.pos;
    for vm in [1usize, 2, 4, 6, 8] {
        let blk: Vec<u32> = (0..vm).map(|k| 1000 + k as u32).collect();
        eng.forward_batch_opts(&blk, 2, true, true);
        eng.commit_spec(p0, 0, &[]);
        let t0 = Instant::now();
        let iters = 5;
        for _ in 0..iters {
            eng.forward_batch_opts(&blk, 2, true, true);
            eng.commit_spec(p0, 0, &[]);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        println!("  VERIFY M={vm}: {ms:6.2} ms/step ({:.1} tok/s)", vm as f64 / (ms / 1000.0));
    }
    println!("ALL QWEN4 SELFTESTS PASSED!");
}

fn argmax_vec(v: &[f32]) -> u32 {
    let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() { if x > bv { bv = x; bi = i; } }
    bi as u32
}
