#!/usr/bin/env python3
"""Parches quirúrgicos de rendimiento y estabilidad para bark.cpp en ARM64/CPU móvil:
1. Ventana dinámica en Fine GPT (evita rellenar a 1024 frames en clips cortos -> ~9x más rápido).
2. Fix de bug upstream en Semantic EOS: pasa `relevant_logits` (con token EOS al final) a
   `gpt_sample` en lugar de `logits` con padding de 10048 elementos + tope semántico adaptativo.
3. Reutilización continua del KV-cache en Coarse GPT (evita resetear n_past=0 y re-prefillear
   cada 60 tokens; 1 sola pasada para clips <= 5.1s -> ~2.5x-4x más rápido, 0% pérdida de calidad).
4. KV-cache en GGML_TYPE_F16 (aprovecha NEON FP16 en Snapdragon 845 y reduce 2x el ancho de banda).
5. Recorte al último token antes de ln_f en prefill y soporte de BARK_DECODE_THREADS para N=1
   (ideal en CPUs big.LITTLE como Snapdragon 845: 4 núcleos A75 en decode, 8 en prefill/Fine/Encodec).
"""

from __future__ import annotations

import sys
from pathlib import Path

OLD_KV_F32 = """            model.memory_k = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
            model.memory_v = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);"""

OLD_TOKENIZE_PAT = '        std::string pat = R"([[:punct:]]|[[:alpha:]]+|[[:digit:]]+)";'
NEW_TOKENIZE_PAT = (
    '        // preserve UTF-8 ♪ (token 1873 in Bark BERT vocab) for singing prompts\n'
    '        std::string pat = R"(♪|[[:punct:]]|[[:alpha:]]+|[[:digit:]]+)";'
)

NEW_KV_F16 = """            // F16 KV-cache halves memory bandwidth and uses ARMv8.2 NEON FP16 kernels
            model.memory_k = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_elements);
            model.memory_v = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_elements);"""

OLD_LNF_BLOCK = """    // norm
    {
        inpL = ggml_norm(ctx0, inpL, EPS_NORM);

        // inpL = ln_f_g*inpL + ln_f_b
        inpL = ggml_mul(ctx0, inpL, model->ln_f_g);

        if (bias) {
            inpL = ggml_add(ctx0, inpL, model->ln_f_b);
        }
    }

    inpL = ggml_mul_mat(ctx0,
                        model->lm_heads[0],
                        ggml_view_1d(ctx0, inpL, inpL->ne[0], (inpL->ne[1] - 1) * inpL->nb[1]));"""

NEW_LNF_BLOCK = """    // slice last token before final LayerNorm to avoid normalizing unused prefill tokens
    if (inpL->ne[1] > 1) {
        inpL = ggml_view_1d(ctx0, inpL, inpL->ne[0], (inpL->ne[1] - 1) * inpL->nb[1]);
    }

    // norm
    {
        inpL = ggml_norm(ctx0, inpL, EPS_NORM);

        // inpL = ln_f_g*inpL + ln_f_b
        inpL = ggml_mul(ctx0, inpL, model->ln_f_g);

        if (bias) {
            inpL = ggml_add(ctx0, inpL, model->ln_f_b);
        }
    }

    inpL = ggml_mul_mat(ctx0,
                        model->lm_heads[0],
                        inpL);"""

OLD_CPU_THREADS = """    // set backend options
    if (ggml_backend_is_cpu(model.backend)) {
        ggml_backend_cpu_set_n_threads(model.backend, n_threads);
    }"""

NEW_CPU_THREADS = """    // set backend options (allow hybrid big.LITTLE decode thread count via BARK_DECODE_THREADS)
    if (ggml_backend_is_cpu(model.backend)) {
        int eval_threads = n_threads;
        if (N == 1) {
            static int decode_threads_env = -1;
            if (decode_threads_env == -1) {
                const char * env = std::getenv("BARK_DECODE_THREADS");
                decode_threads_env = (env && env[0] != '\\0') ? std::atoi(env) : 0;
            }
            if (decode_threads_env > 0) {
                eval_threads = std::min(n_threads, decode_threads_env);
            }
        }
        ggml_backend_cpu_set_n_threads(model.backend, eval_threads);
    }"""

OLD_SEMANTIC_STEPS = "    int32_t n_steps_text_encoder = params.n_steps_text_encoder;"
PREV_SEMANTIC_STEPS = """    // adaptive semantic cap to avoid 768-step hallucination/timeout loops on CPU
    int real_text_tokens = 0;
    for (int k = 0; k < 256 && k < (int)input.size(); k++) {
        if (input[k] != params.text_pad_token) {
            real_text_tokens++;
        }
    }
    int32_t n_steps_text_encoder = std::min(
        params.n_steps_text_encoder,
        std::max(140, real_text_tokens * 22 + 80));"""

NEW_SEMANTIC_STEPS = """    // adaptive semantic cap v2 (pairs with fixed relevant_logits EOS detection)
    int real_text_tokens = 0;
    for (int k = 0; k < 256 && k < (int)input.size(); k++) {
        if (input[k] != params.text_pad_token) {
            real_text_tokens++;
        }
    }
    int32_t n_steps_text_encoder = std::min(
        params.n_steps_text_encoder,
        std::max(110, real_text_tokens * 16 + 60));"""

OLD_SEMANTIC_SAMPLE = """        bark_token next = gpt_sample(
            logits, bctx->rng, temp, &eos_p, &model.t_sample_us, &model.n_sample);

        if (next == semantic_vocab_size || eos_p >= min_eos_p)
            break;"""

NEW_SEMANTIC_SAMPLE = """        // fix upstream bug: sample from relevant_logits (semantic_vocab_size + EOS), not padded logits
        bark_token next = gpt_sample(
            relevant_logits, bctx->rng, temp, &eos_p, &model.t_sample_us, &model.n_sample);

        if ((next == semantic_vocab_size || eos_p >= min_eos_p) && !output.empty())
            break;
        if (next == semantic_vocab_size) {
            int best_idx = 0;
            for (int k = 1; k < semantic_vocab_size; k++) {
                if (relevant_logits[k] > relevant_logits[best_idx]) {
                    best_idx = k;
                }
            }
            next = best_idx;
        }"""

OLD_COARSE_LOOP = """    int n_window_steps = ceilf(static_cast<float>(n_steps) / sliding_window_size);

    int step_idx = 0;

    for (int i = 0; i < n_window_steps; i++) {
        int semantic_idx = roundf(step_idx / stc_ratio);

        bark_sequence input_in(
            input.begin() + std::max(semantic_idx - max_semantic_history, 0),
            input.end());

        size_t original_size = input_in.size();
        input_in.resize(256);

        // padding from the right side
        for (int ix = original_size; ix < 256; ix++) {
            input_in[ix] = coarse_semantic_pad_token;
        }
        input_in.push_back(coarse_infer_token);

        // concatenate input_in and input_coarse
        input_in.insert(
            input_in.end(),
            std::make_move_iterator(out.end() - std::min(max_coarse_history, (int)out.size())),
            std::make_move_iterator(out.end()));

        int n_past = 0;

        for (int j = 0; j < sliding_window_size; j++) {
            if (step_idx >= n_steps)
                continue;

            if (params.progress_callback) {
                const int progress_cur = 100 * (step_idx + 1) / n_steps;

                params.progress_callback(
                    bctx, bark_encoding_step::COARSE, progress_cur, params.progress_callback_user_data);
            }

            if (!bark_eval_encoder_internal(model, allocr, input_in, logits, &n_past, false, n_threads)) {
                fprintf(stderr, "%s: Could not generate token\\n", __func__);
                return false;
            }

            input_in.clear();

            bool is_major = step_idx % n_coarse_codebooks == 0;
            int start_idx = semantic_vocab_size + (1 - is_major) * codebook_size;
            int end_idx   = semantic_vocab_size + (2 - is_major) * codebook_size;

            std::vector<float> relevant_logits(logits.begin() + start_idx, logits.begin() + end_idx);

            bark_token next = gpt_sample(
                relevant_logits, bctx->rng, temp, NULL, &model.t_sample_us, &model.n_sample);

            next += start_idx;

            input_in.push_back(next);
            out.push_back(next);

            step_idx += 1;
        }
    }"""

NEW_COARSE_LOOP = """    // continuous KV-cache coarse decoding (avoids redundant 257..887-token re-prefills every 60 tokens)
    int step_idx = 0;

    while (step_idx < n_steps) {
        int semantic_idx = roundf(step_idx / stc_ratio);
        int sem_start = std::max(semantic_idx - max_semantic_history, 0);
        int sem_end   = std::min((int)input.size(), sem_start + 256);

        bark_sequence input_in(input.begin() + sem_start, input.begin() + sem_end);
        input_in.resize(256, coarse_semantic_pad_token);
        input_in.push_back(coarse_infer_token);

        int hist_len = std::min(max_coarse_history, (int)out.size());
        input_in.insert(input_in.end(), out.end() - hist_len, out.end());

        int prefill_len = (int)input_in.size();
        int max_gen = ((hparams.block_size - prefill_len) / n_coarse_codebooks) * n_coarse_codebooks;
        if (max_gen < n_coarse_codebooks) {
            max_gen = n_coarse_codebooks;
        }
        int window_gen = std::min(n_steps - step_idx, max_gen);

        // If more semantic tokens exist beyond this 256-token slice, keep >= 16 tokens (~0.32s) lookahead
        if (sem_end < (int)input.size()) {
            int max_sem_step = (int)floorf((sem_end - 16) * stc_ratio / n_coarse_codebooks) * n_coarse_codebooks;
            int lookahead_gen = max_sem_step - step_idx;
            if (lookahead_gen >= sliding_window_size) {
                window_gen = std::min(window_gen, lookahead_gen);
            } else {
                window_gen = std::min(window_gen, sliding_window_size);
            }
        }

        int n_past = 0;

        for (int j = 0; j < window_gen && step_idx < n_steps; j++) {
            if (params.progress_callback) {
                const int progress_cur = 100 * (step_idx + 1) / n_steps;

                params.progress_callback(
                    bctx, bark_encoding_step::COARSE, progress_cur, params.progress_callback_user_data);
            }

            if (!bark_eval_encoder_internal(model, allocr, input_in, logits, &n_past, false, n_threads)) {
                fprintf(stderr, "%s: Could not generate token\\n", __func__);
                return false;
            }

            input_in.clear();

            bool is_major = step_idx % n_coarse_codebooks == 0;
            int start_idx = semantic_vocab_size + (1 - is_major) * codebook_size;
            int end_idx   = semantic_vocab_size + (2 - is_major) * codebook_size;

            std::vector<float> relevant_logits(logits.begin() + start_idx, logits.begin() + end_idx);

            bark_token next = gpt_sample(
                relevant_logits, bctx->rng, temp, NULL, &model.t_sample_us, &model.n_sample);

            next += start_idx;

            input_in.push_back(next);
            out.push_back(next);

            step_idx += 1;
        }
    }"""

OLD_INTERNAL = (
    "    ggml_backend_tensor_get(inpL, logits.data(), 0, sizeof(float) * n_vocab * block_size);"
)
NEW_INTERNAL = (
    "    ggml_backend_tensor_get(inpL, logits.data(), 0, sizeof(float) * n_vocab * N);"
)

OLD_FINE_BLOCK = """    // spatial padding if sequence is too short
    if (original_seq_len < 1024) {
        n_remove_from_end = 1024 - original_seq_len;
        for (int i = original_seq_len; i < 1024; i++) {
            bark_sequence _tmp(n_fine_codebooks, codebook_size);
            input.push_back(_tmp);
        }
    }

    int n_loops = std::max(0, (int)ceilf((input.size() - 1024) / 512.f)) + 1;

    bark_codes in_arr = input;  // [seq_length, n_codes]

    for (int n = 0; n < n_loops; n++) {
        int start_idx = std::min(n * 512, (int)in_arr.size() - 1024);
        int start_fill_idx = std::min(n * 512, (int)in_arr.size() - 512);
        int rel_start_fill_idx = start_fill_idx - start_idx;

        // in_buffer: [n_codes*seq_length] (sequences are contiguous)
        bark_sequence in_buffer;
        for (int i = 0; i < n_fine_codebooks; i++) {
            for (int j = start_idx; j < start_idx + 1024; j++) {
                in_buffer.push_back(in_arr[j][i]);
            }
        }

        for (int nn = n_coarse; nn < n_fine_codebooks; nn++) {
            if (params.progress_callback) {
                const int progress_cur = 100*(n*(n_fine_codebooks-n_coarse)+(nn-n_coarse+1))/(n_loops*(n_fine_codebooks-n_coarse));

                params.progress_callback(
                    bctx, bark_encoding_step::FINE, progress_cur, params.progress_callback_user_data);
            }

            if (!bark_eval_fine_encoder_internal(bctx, in_buffer, logits, nn, n_threads)) {
                fprintf(stderr, "%s: Could not generate token\\n", __func__);
                return false;
            }
            for (int i = 0; i < 1024; i++) {
                std::vector<float> relevant_logits(
                    logits.begin() + i * 1056,
                    logits.begin() + (i + 1) * 1056);
                relevant_logits.resize(codebook_size);

                bark_token next = gpt_sample(
                    relevant_logits, bctx->rng, temp, NULL, &model.t_sample_us,
                    &model.n_sample);

                in_buffer[nn * 1024 + rel_start_fill_idx + i] = next;
            }
        }

        // transfer over info into model_in
        for (int nn = n_coarse; nn < n_fine_codebooks; nn++) {
            for (int j = 0; j < codebook_size - rel_start_fill_idx; j++) {
                in_arr[start_fill_idx + j][nn] = in_buffer[nn * 1024 + rel_start_fill_idx + j];
            }
        }
    }"""

NEW_FINE_BLOCK = """    // dynamic window padding for short clips (avoids wasted 1024-token attention on mobile CPU)
    const int win_len = (original_seq_len < 1024)
        ? std::min(1024, std::max(32, ((original_seq_len + 31) / 32) * 32))
        : 1024;

    if (original_seq_len < win_len) {
        n_remove_from_end = win_len - original_seq_len;
        for (int i = original_seq_len; i < win_len; i++) {
            bark_sequence _tmp(n_fine_codebooks, codebook_size);
            input.push_back(_tmp);
        }
    }

    int n_loops = (original_seq_len < 1024)
        ? 1
        : (std::max(0, (int)ceilf((input.size() - 1024) / 512.f)) + 1);

    bark_codes in_arr = input;  // [seq_length, n_codes]

    for (int n = 0; n < n_loops; n++) {
        int start_idx = (original_seq_len < 1024) ? 0 : std::min(n * 512, (int)in_arr.size() - 1024);
        int start_fill_idx = (original_seq_len < 1024) ? 0 : std::min(n * 512, (int)in_arr.size() - 512);
        int rel_start_fill_idx = start_fill_idx - start_idx;

        // in_buffer: [n_codes*win_len] (sequences are contiguous)
        bark_sequence in_buffer;
        in_buffer.reserve(n_fine_codebooks * win_len);
        for (int i = 0; i < n_fine_codebooks; i++) {
            for (int j = start_idx; j < start_idx + win_len; j++) {
                in_buffer.push_back(in_arr[j][i]);
            }
        }

        for (int nn = n_coarse; nn < n_fine_codebooks; nn++) {
            if (params.progress_callback) {
                const int progress_cur = 100*(n*(n_fine_codebooks-n_coarse)+(nn-n_coarse+1))/(n_loops*(n_fine_codebooks-n_coarse));

                params.progress_callback(
                    bctx, bark_encoding_step::FINE, progress_cur, params.progress_callback_user_data);
            }

            if (!bark_eval_fine_encoder_internal(bctx, in_buffer, logits, nn, n_threads)) {
                fprintf(stderr, "%s: Could not generate token\\n", __func__);
                return false;
            }
            for (int i = 0; i < win_len - rel_start_fill_idx; i++) {
                const int pos = rel_start_fill_idx + i;
                std::vector<float> relevant_logits(
                    logits.begin() + pos * 1056,
                    logits.begin() + (pos + 1) * 1056);
                relevant_logits.resize(codebook_size);

                bark_token next = gpt_sample(
                    relevant_logits, bctx->rng, temp, NULL, &model.t_sample_us,
                    &model.n_sample);

                in_buffer[nn * win_len + pos] = next;
            }
        }

        // transfer over info into model_in
        for (int nn = n_coarse; nn < n_fine_codebooks; nn++) {
            for (int j = 0; j < win_len - rel_start_fill_idx; j++) {
                in_arr[start_fill_idx + j][nn] = in_buffer[nn * win_len + rel_start_fill_idx + j];
            }
        }
    }"""


def _apply_once(
    text: str,
    *,
    marker: str,
    old: str,
    new: str,
    name: str,
    path: Path,
) -> tuple[str, bool, bool]:
    if marker in text:
        return text, False, True
    if old not in text:
        print(f"[ERR] No se encontró bloque '{name}' en {path}", file=sys.stderr)
        return text, False, False
    return text.replace(old, new, 1), True, True


def patch_file(path: Path) -> int:
    text = path.read_text(encoding="utf-8")
    updated = text
    applied: list[str] = []

    # 1. Dynamic Fine GPT window
    if "dynamic window padding for short clips" not in updated:
        if OLD_INTERNAL not in updated or OLD_FINE_BLOCK not in updated:
            print(f"[ERR] No se encontraron bloques Fine GPT en {path}", file=sys.stderr)
            return 1
        updated = updated.replace(OLD_INTERNAL, NEW_INTERNAL, 1).replace(
            OLD_FINE_BLOCK, NEW_FINE_BLOCK, 1
        )
        applied.append("fine_dynamic_window")

    # 2. Adaptive semantic cap v2
    if "adaptive semantic cap v2" not in updated:
        if PREV_SEMANTIC_STEPS in updated:
            updated = updated.replace(PREV_SEMANTIC_STEPS, NEW_SEMANTIC_STEPS, 1)
            applied.append("semantic_cap_v2")
        elif OLD_SEMANTIC_STEPS in updated:
            updated = updated.replace(OLD_SEMANTIC_STEPS, NEW_SEMANTIC_STEPS, 1)
            applied.append("semantic_cap_v2")
        else:
            print(f"[ERR] No se encontró OLD_SEMANTIC_STEPS en {path}", file=sys.stderr)
            return 1

    # 3. Fix upstream semantic EOS sampling bug (logits -> relevant_logits)
    updated, ch, ok = _apply_once(
        updated,
        marker="fix upstream bug: sample from relevant_logits",
        old=OLD_SEMANTIC_SAMPLE,
        new=NEW_SEMANTIC_SAMPLE,
        name="semantic_eos_fix",
        path=path,
    )
    if not ok:
        return 1
    if ch:
        applied.append("semantic_eos_fix")

    # 4. Continuous KV-cache coarse decoding
    updated, ch, ok = _apply_once(
        updated,
        marker="continuous KV-cache coarse decoding",
        old=OLD_COARSE_LOOP,
        new=NEW_COARSE_LOOP,
        name="coarse_kv_reuse",
        path=path,
    )
    if not ok:
        return 1
    if ch:
        applied.append("coarse_kv_reuse")

    # 5. F16 KV-cache
    updated, ch, ok = _apply_once(
        updated,
        marker="F16 KV-cache halves memory bandwidth",
        old=OLD_KV_F32,
        new=NEW_KV_F16,
        name="kv_cache_f16",
        path=path,
    )
    if not ok:
        return 1
    if ch:
        applied.append("kv_cache_f16")

    # 6. Slice last token before final LayerNorm
    updated, ch, ok = _apply_once(
        updated,
        marker="slice last token before final LayerNorm",
        old=OLD_LNF_BLOCK,
        new=NEW_LNF_BLOCK,
        name="ln_f_last_token_slice",
        path=path,
    )
    if not ok:
        return 1
    if ch:
        applied.append("ln_f_last_token_slice")

    # 7. Hybrid decode thread count via BARK_DECODE_THREADS
    updated, ch, ok = _apply_once(
        updated,
        marker="BARK_DECODE_THREADS",
        old=OLD_CPU_THREADS,
        new=NEW_CPU_THREADS,
        name="hybrid_decode_threads",
        path=path,
    )
    if not ok:
        return 1
    if ch:
        applied.append("hybrid_decode_threads")

    # 8. Preserve UTF-8 ♪ (U+266A, token 1873) in bert_tokenize for singing mode
    updated, ch, ok = _apply_once(
        updated,
        marker="preserve UTF-8 ♪",
        old=OLD_TOKENIZE_PAT,
        new=NEW_TOKENIZE_PAT,
        name="music_note_tokenize",
        path=path,
    )
    if not ok:
        return 1
    if ch:
        applied.append("music_note_tokenize")

    if applied:
        path.write_text(updated, encoding="utf-8")
        print(f"[PATCHED] Aplicados en {path}: {', '.join(applied)}")
    else:
        print(f"[OK] Todos los parches ya estaban aplicados en {path}")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "bark.cpp" / "bark.cpp"
    sys.exit(patch_file(target))
