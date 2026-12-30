# Duration Control for YuE2 (`Guard-v9-Flex`, `Guard-v12` & Bundled `R12` / `R10-C` LoRAs)

`src/yue2/duration_control.py` provides self-contained, production-ready duration control for `m-a-p/YuE2-3B` without modifying any other core `src/yue2/*.py` module and without requiring `peft` at inference time.

## Recommended Modes

1. **Zero-Training `Guard-v9-Flex` (`mode="base_guard_v9_flex"`, default)**
   - Uses **only frozen `m-a-p/YuE2-3B`** with flexible `±5%` (capped at `10s`) seconds-based budgets, lyric-first outro delay up to `-0.5 * tol_s`, deadband `±5%` integer BPM polish, chord-stripped vocal-melody loop penalties (`aesthetic_bo_score_v12`), and product-anchored Stage-2 T4 (+ 1.5s half-cosine fadeout only on `forced_music_end`).
   - Leads both fair `N=1` (`eff=54.5%`) and `Bo4` (`eff=66.7%`) benchmarks with zero extra weights. Set `num_candidates=1` for single-draw `N=1` or leave at default `4` for `Bo4`.

2. **Zero-Training Strict `Guard-v9` (`mode="base_guard_v9"`)**
   - Tighter duration target matching with `Guard-v9`, `aesthetic_bo_score_v11`, and product-anchored Stage-2 T4 (`Bo4` default).

3. **Clocked `R12` (`mode="r12_guard_v12_flex"` / `mode="r12_guard_v12"`, strict `N=1` default)**
   - Uses unambiguous inline `% [left=XXs] <section>` and standalone `% [end=XXs]` closing cues trained on 100% strict natural-end data (`clean_natural_v11`, 0 hard cuts, 0 post-outro restarts).
   - Default adapter is **`r12d`** (`L8–27 full, r=8, β=0.30`, `val_kl_music=0.0243`, **`vloop=0`**); pass `adapter_path="r12c"` for the lighter **`L12–27 Attn-only`** adapter (`r=16, 3.67M` params, `0` MLP edits, lowest `N=1` `AL_CER=21.1%`).
   - Temporarily merges LoRA weights into Stage-1 AR and restores exact original BF16 base weights bit-for-bit before Stage-2 semantic AR, NAR, and VAE.

4. **Legacy `lora_guard_v9` & `*_guard_v8` aliases**
   - Retained for backwards compatibility using the bundled `R10-C` Top-16 Attention checkpoint (`r10c_top16_attn_ep1`).

## Key Upgrades in `Guard-v9-Flex` & `R12 Guard-v12`

- **Unambiguous `% [end=XXs]` closing syntax (`R12`)**: separates closing cues from inline `% [left=XXs] <section>` headers, raising unguarded `T1` syntax validity from `11/24` to **`22–23/24`** with `P(ABC_END | 0s) = 94%–96%`.
- **Flexible `±5%` (cap `10s`) contract**: seconds-based budgets avoid choking high-BPM tracks; lyric-first outro delay protects trailing lyrics before injecting `% outro`; deadband BPM polish avoids unnecessary tempo warps inside `±max(0.75, 0.65 * tol_s)`.
- **Chord-stripped vocal-melody loop detection (`vocal_motif_loops`) & `aesthetic_bo_score_v12`**: detects robotic transposed-chord loops (e.g. `"C"c4d4e4g4|"Am"c4d4e4g4`) and penalizes surplus vocal notes (`note_syl_ratio > 1.35`).
- **Four structural safety fixes**: terminal `% outro` lock persisting in the final 128-token tail (`sec_after_outro = 0`), `[Verse]`-only auto-tagged lyrics keep `chorus` allowed, `earliest_end_q` capped in seconds on slow BPMs, and `consec_repeat_blocks >= 3` outro circuit breaker.
- **Persistent mid-song `K:` ban & header `M:` meter lock**: eliminates mid-song voice key-change errors and meter drift.
- **Product-anchored Stage-2 T4 + fadeout**: smooth 1.5s half-cosine fadeout applied **only** when `forced_music_end` fires.

## Verified Benchmarks

### Fair Strict `N=1` Comparison (R12 Full vs Attn-only vs Double-KL, Anti-Loop Whisper)

| Arm (`N=1`, zero CBo2) | Scope / Params | `β` | `val_kl_music` ↓ | `P(EOS@0s)` | `T1` Valid / MAE / Slope | `sao` / `vloop` ↓ | Audio MAE | `eff` / `nat` / `lyr` / `rep` | `AL_CER / AL_WER` ↓ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base-Guard-v9Flex-N1`** | Frozen Base | — | `0.000` | — | — | `0` / `1` | `5.62s` | **`54.5%`** / `63.6%` / `81.8%` / **`81.8%`** | `26.1% / 15.8%` |
| `R12-A` (ep3) | `L0–27 full` (17.4M) | `0.15` | `0.0384` | `94.0%` | `22/24` / `41.4s` / `+0.35` | `0` / `3` | `2.94s` | `18.2%` / `36.4%` / `90.9%` / `45.5%` | `40.7% / 31.5%` |
| `R12-B` (ep3) | `L0–27 attn` (6.4M) | `0.15` | `0.0357` | `93.6%` | `23/24` / `33.7s` / `+0.28` | `0` / `3` | `3.44s` | `8.3%` / `25.0%` / `91.7%` / `75.0%` | `30.3% / 17.5%` |
| **`R12-C` (ep2)** | `L12–27 attn` (3.7M) | `0.15` | `0.0331` | **`95.7%`** | `23/24` / `35.2s` / `+0.14` | `0` / **`1`** | **`2.45s`** | `18.2%` / `36.4%` / `90.9%` / `45.5%` | **`25.1% / 15.3%`** |
| **`R12-D` (ep5)** | `L8–27 full` (6.2M) | **`0.30`** | **`0.0243`** | `95.1%` | `22/24` / **`31.9s`** / **`+0.36`** | `0` / **`0`** | `2.89s` | `36.4%` / **`72.7%`** / `90.9%` / `54.5%` | `28.2% / 17.2%` |
| `R12-C-v12Flex-N1` | `L12–27 attn` (3.7M) | `0.15` | `0.0331` | `95.7%` | — | `0` / `1` | `3.38s` | `36.4%` / `54.5%` / `90.9%` / `54.5%` | **`21.1%`** / `27.1%` |
| `R12-D-v12Flex-N1` | `L8–27 full` (6.2M) | `0.30` | `0.0243` | `95.1%` | — | `0` / **`0`** | `6.35s` | `27.3%` / `54.5%` / `90.9%` / `54.5%` | `30.4%` / **`11.3%`** |

### Fair `Bo4 vs Bo4` Comparison (Flex `±5% / 10s`)

| Arm (`Bo4`, 4 draws) | FLAC | `nat_eos` / `lbv` / `vloop` | Audio MAE | `eff` / `nat` / `lyr` / `rep` | `AL_CER / AL_WER` ↓ |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`Base-Guard-v9Flex-Bo4`** | `12/12` | — | `3.88s` | **`66.7%`** / **`83.3%`** / `83.3%` / — | `28.6% / 14.1%` *(std ASR)* |
| **`R12-D-v12Flex-Bo4`** | `12/12` | `15/24` / **`0`** / **`0`** | **`3.59s`** | `50.0%` / `58.3%` / **`91.7%`** / **`75.0%`** | **`21.3%`** / `27.2%` |
| `R11-E-ep2-v9Flex-Bo4` | `12/12` | **`18/24`** / **`0`** / `2` | `4.38s` | `33.3%` / **`83.3%`** / `83.3%` / `66.7%` | `46.9%` / **`6.4%`** |

*(Strict `Guard-v9` reference: `Base-Guard-v9-Bo4-T4` achieved `24/24` valid, `12/12` FLAC, `MAE=2.09s`, `eff=66.7%`, `nat=83.3%`, `lyr=83.3%`, `rep=75.0%`, `CER=29.8%`, `WER=15.3%`, `forced_t4=0.0%`.)*

## Bundled Sanitized Checkpoints

All bundled configs set `base_model_name_or_path = "m-a-p/YuE2-3B"` with zero local `/workspace` paths and zero `peft` runtime dependency:

| Shorthand | Path | Scope | Rank / Alpha | Tensors (BF16) | Bytes | SHA256 |
| --- | --- | --- | :---: | :---: | :---: | --- |
| **`r12d`** *(default for `r12_*`)* | `experiments/duration_control/checkpoints/r12d_l8_full_kl030_ep5/` | `L8–27 self_attn+mlp` (`β=0.30`) | `8 / 16` | `280` | `12,488,720` | `642620b86ac9bdda267bc9c4b439fd4a302960adc0f5c65f8ce78ab1f6fb3768` |
| **`r12c`** | `experiments/duration_control/checkpoints/r12c_top16_attn_ep2/` | `L12–27 self_attn` (`0` MLP edits) | `16 / 32` | `128` | `7,357,184` | `d12873402ba05e47d5950a0065aa1b583d27b39c20e79584e168f2780b9cb8b5` |
| **`r10c`** *(legacy default for `lora_guard_v9`)* | `experiments/duration_control/checkpoints/r10c_top16_attn_ep1/` | `L12–27 self_attn` (`0` MLP edits) | `8 / 16` | `128` | `3,687,000` | `d00651693bd86784260a444665f501dc24ef4113d134ed9c7bb0445e7287599b` |

## Python API

```python
from yue2.pipeline import YuE2Pipeline
from yue2.duration_control import generate_song_with_duration

pipe = YuE2Pipeline.from_pretrained("m-a-p/YuE2-3B", backend="torch")

# 1. Recommended: Zero-training Guard-v9-Flex (±5%/10s) + Bo4 + T4
song, plan_res, t4_meta = generate_song_with_duration(
    pipe,
    style="Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4",
    lyrics="[Verse]\n...\n[Chorus]\n...",
    target_s=75,
    mode="base_guard_v9_flex",
    num_candidates=4,  # set to 1 for single-draw N=1
)
song.save("base_v9flex_bo4_75s.flac")

# 2. Clocked R12-D (L8-27, beta=0.30, vloop=0) or R12-C (L12-27 Attn-only)
song_r12, plan_r12, t4_r12 = generate_song_with_duration(
    pipe,
    style="Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4",
    lyrics="[Verse]\n...\n[Chorus]\n...",
    target_s=75,
    mode="r12_guard_v12_flex",
    adapter_path="r12d",  # or "r12c"
)
song_r12.save("r12d_v12flex_75s.flac")
```

## CLI Quickstart

```bash
# Recommended: Zero-training Guard-v9-Flex + Bo4 + T4
python3 experiments/duration_control/run_duration_control.py \
  --mode base_guard_v9_flex \
  --candidates 4 \
  --target-s 75 \
  --style "Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4" \
  --lyrics-file lyrics.txt \
  --output base_v9flex_bo4_75s.flac

# Clocked R12-C (L12-27 Attn-only) or R12-D (L8-27, beta=0.30) strict N=1
python3 experiments/duration_control/run_duration_control.py \
  --mode r12_guard_v12_flex \
  --adapter r12c \
  --target-s 75 \
  --style "Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4" \
  --lyrics-file lyrics.txt \
  --output r12c_v12flex_75s.flac
```

## Running Unit Tests

```bash
PYTHONPATH=src pytest -v tests/test_duration_control.py experiments/duration_control/r11/test_r11.py experiments/duration_control/r12/test_r12.py
```
