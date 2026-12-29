# Duration Control for YuE2 (`Guard-v9` & `R10-C` LoRA)

`src/yue2/duration_control.py` provides self-contained, production-ready duration control for `m-a-p/YuE2-3B` without modifying any existing core `src/yue2/*.py` module and without requiring `peft` at inference time.

## Two Recommended Modes

1. **Zero-Training Guard-v9 + Aesthetic/Structure Bo4 (`mode="base_guard_v9"`, default & Track-1 leader)**
   - Uses **only frozen `m-a-p/YuE2-3B`** with **`Guard-v9`**, `±5%` integer BPM polish, two-tier duration-feasible **`aesthetic_bo_score_v11`** (`num_candidates=4` default; pass `1` for `N=1`), and **product-anchored Stage-2 T4** (with 1.5s half-cosine fadeout only on `forced_music_end`).
   - Requires zero extra adapter weights and leads all Track-1 arms on `effective_pass_rate` (**66.7%**), `natural_end_rate` (**83.3%**), `lyric_complete_rate` (**83.3%**), `CER` (**29.8%**), and `WER` (**15.3%**).

2. **LoRA + Guard-v9 + Conditional Bo2 (`mode="lora_guard_v9"`)**
   - Uses the bundled 3.6 MB **`R10-C` Top-16 Attention LoRA (`epoch1`)** (or any `--adapter` directory / HF repo) temporarily merged into Stage-1 AR layers `L12–L27` `self_attn.{q,k,v,o}_proj`, plus **`Guard-v9`**, `±5%` integer BPM polish, automatic **conditional Bo2 retry** when the first draw trips structural checks (`needs_bo2_retry`), and **product-anchored Stage-2 T4**.
   - Restores the exact original BF16 base weights before Stage-2 semantic AR, NAR, and VAE run — zero 3B model reload, 100% pure frozen Base audio synthesis.

Legacy `*_guard_v8` mode strings and `GuardV8` / `aesthetic_bo_score_v10` aliases remain supported for backwards compatibility.

## What Changed in `Guard-v9` (Fixing All 12-Case Product Audit Issues)

- **Terminal `% outro` lock (persisting in 128-token tail)**: once `% outro` is emitted (naturally or by guard), all `%`-starting tokens are banned even inside the final safety-valve tail — eliminating post-outro restarts (`sec_after_outro = 0` across all 4 Track-1 arms).
- **Clean paired barline EOS guard (`_eos_eligible`)**: every sampled `ABC_END` requires a complete, untied paired `(Vocal, Ins)` barline boundary.
- **Wide soft-landing window & guaranteed outro entry**: `soft_margin_q = min(24, max(8, round(0.06 * Q_total)))` and `earliest_end_q = min(36, max(12, round(0.10 * Q_total)))` with atomic `_commit_outro()` (no jump-window skip even if a 4-bar block crosses `R <= 8q` or `R < 0q`) and a delayed `force_end()` safety floor — lifting `sampled_abc_end` from `4%–8%` to `50%–75%`.
- **Lyric-pressure dynamic gating**: detects tight lyric density (`>1.25 syl/s` or remaining `>1.45 syl/s`) to tighten intro caps and suppress unnecessary interludes; caps interludes at `<=2`, tracks a monotonic lyric section cursor, and trips a repeat-block circuit breaker (`consec_repeat_blocks >= 2`).
- **Header `M:` meter lock & persistent mid-song `K:` ban**: injects `M:<meter>` right after `X:1\nT:\n` when style specifies a standard meter (`4/4`, `3/4`, `6/8`, `2/4`, `5/4`, `12/8`) and bans mid-song `K:` key changes even in the final 128-token tail.
- **Two-tier structure-first Bo selector (`aesthetic_bo_score_v11`)**: enforces a duration-feasibility tier (`|T_abc - target_s| <= max(5s, 5%)`) before ranking by ending cleanliness, zero post-outro restarts, lyric completeness, `1x` BPM, meter, and Base NLL.
- **Product-anchored Stage-2 T4 + fadeout**: clamps semantic AR `MUSIC_END` to `[t - min(6s, 5%), t + min(8s, 6%)]` anchored against `target_s ± max(6s, 6%)` at 25 Hz (`1920 / 48000` s/frame, 64-sample offset), applying a smooth 1.5s half-cosine fadeout ONLY when `forced_music_end` fires.

## Verified Track-1 `Guard-v9` Benchmark

Evaluated on 24 prompts with **independent per-song deterministic seeds** (12 rendered to 48 kHz stereo FLAC via real Stage-2 T4 + Whisper ASR).

### Symbolic & Audio Metrics

| Arm | Draws (Mean) | Valid | Sym <=5s | Sym MAE | Sampled EOS | No Outro | Sec After Outro | Last Bar Vocal | Interludes >=3 | FLAC | Audio <=10% | Audio MAE | MAPE | Forced T4 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base-Guard-v9-Bo4-T4`** | **4.00** | **24/24** | **95.8%** | **1.76s** | **17/24 (70.8%)** | **0** | **0** | **0** | **0** | **12/12** | **100%** | **2.09s** | **1.37%** | **0.0%** |
| `Base-Guard-v9-N1-T4` | 1.00 | 23/24 | 70.8% | 3.66s | 12/24 (50.0%) | 0 | 0 | 2 | 0 | 12/12 | 100% | 3.53s | 2.60% | 0.0% |
| `R9-A-v9-CBo2-T4` | 1.79 | 24/24 | 91.7% | 1.81s | 18/24 (75.0%) | 0 | 0 | 1 | 0 | 12/12 | 100% | 2.65s | 1.99% | 0.0% |
| `R10-C-v9-CBo2-T4` | 1.92 | 24/24 | 100% | 1.01s | 14/24 (58.3%) | 0 | 0 | 1 | 0 | 12/12 | 100% | 2.38s | 1.87% | 8.3% |

All 4 arms achieved `meter_match_rate = 100%`, `bad_24_count = 0`, `key_change_error_count = 0`, `midsong_intro_count = 0`, and `consec_interlude_count = 0`.

### Product KPIs & Separated ASR (12 Rendered Songs)

| Arm | Effective Pass | Natural End | Lyric Complete | No Excess Repeat | Lyric Recall | Last Line Hit | zh CER (Clean) | en WER (Clean) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base-Guard-v9-Bo4-T4`** | **66.7% (8/12)** | **83.3% (10/12)** | **83.3% (10/12)** | **75.0% (9/12)** | **87.6%** | **91.7%** | **29.8%** | **15.3%** |
| `Base-Guard-v9-N1-T4` | 41.7% (5/12) | 58.3% (7/12) | 83.3% (10/12) | 75.0% (9/12) | 86.0% | 91.7% | 45.5% | 31.5% |
| `R9-A-v9-CBo2-T4` | 33.3% (4/12) | 75.0% (9/12) | 83.3% (10/12) | 75.0% (9/12) | 82.2% | 83.3% | 51.3% | 31.2% |
| `R10-C-v9-CBo2-T4` | 25.0% (3/12) | 66.7% (8/12) | 75.0% (9/12) | 41.7% (5/12) | 83.8% | 83.3% | 33.8% | 16.8% |

*(Legacy reference — `Guard-v8` `R10-C-N1-T4` scored `MAE = 1.73s`, `CER = 36.8%`, `WER = 17.0%`, `5:2` vs `Base-Guard-v8-N1-T4` and `4:2` vs `Base-Guard-v8-Bo4-T4` in dual-order AB+BA blind audits before product-level structural metrics were introduced.)*

## Bundled Checkpoint

- **Path**: `experiments/duration_control/checkpoints/r10c_top16_attn_ep1/`
- **Weights**: `adapter_model.safetensors` (`3,687,000` bytes / `3.6 MB`, `128` BF16 tensors)
- **SHA256**: `d00651693bd86784260a444665f501dc24ef4113d134ed9c7bb0445e7287599b`
- **Config**: `adapter_config.json` (`base_model_name_or_path = "m-a-p/YuE2-3B"`, `r=8`, `lora_alpha=16`, `L12–L27` `self_attn.{q,k,v,o}_proj`, `1.84M` params, `0` MLP / `0` NAR edits)
- **Zero-`peft` loading**: `lora_stage1_context()` loads `adapter_model.safetensors` directly via `safetensors`, merges `scale * (B @ A)` in-place for Stage-1 CUDA Graph decoding, and restores the saved CPU BF16 weights bit-for-bit in `finally:`. It also accepts a local directory or Hugging Face repo ID via `adapter_path=...`.

## Python API

```python
from yue2.pipeline import YuE2Pipeline
from yue2.duration_control import generate_song_with_duration

pipe = YuE2Pipeline.from_pretrained("m-a-p/YuE2-3B", backend="torch")

# 1. Recommended: Zero-training Guard-v9 + structure-first Bo4 + T4 (no adapter needed)
song_zt, plan_zt, t4_zt = generate_song_with_duration(
    pipe,
    style="Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4",
    lyrics="[Verse]\n...\n[Chorus]\n...",
    target_s=75,
    mode="base_guard_v9",
    num_candidates=4,  # default; set to 1 for single-draw N=1
)
song_zt.save("base_v9_bo4_75s.flac")

# 2. LoRA option: bundled R10-C LoRA + Guard-v9 + conditional Bo2 + T4
song, plan_res, t4_meta = generate_song_with_duration(
    pipe,
    style="Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4",
    lyrics="[Verse]\n...\n[Chorus]\n...",
    target_s=75,
    mode="lora_guard_v9",
)
song.save("r10c_v9_75s.flac")
```

## CLI Quickstart

```bash
# Recommended: Zero-training Guard-v9 + Bo4 + T4
python3 experiments/duration_control/run_duration_control.py \
  --mode base_guard_v9 \
  --candidates 4 \
  --target-s 75 \
  --style "Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4" \
  --lyrics-file lyrics.txt \
  --output base_v9_bo4_75s.flac

# LoRA option: R10-C LoRA + Guard-v9 + conditional Bo2 + T4
python3 experiments/duration_control/run_duration_control.py \
  --mode lora_guard_v9 \
  --target-s 75 \
  --style "Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4" \
  --lyrics-file lyrics.txt \
  --output r10c_v9_75s.flac

# Stage-1 symbolic planning only
python3 experiments/duration_control/run_duration_control.py \
  --mode base_guard_v9 \
  --target-s 75 \
  --style "English, synth-pop, crisp drums, 110 BPM, 4/4" \
  --lyrics-file lyrics.txt \
  --plan-only \
  --output plan_out/
```

## Running Unit Tests

The pure-Python unit test suite runs without `torch`, `safetensors`, `numpy`, or a GPU:

```bash
PYTHONPATH=src pytest -v tests/test_duration_control.py
```
