# Duration Control for YuE2 (`Guard-v8` & `R10-C` LoRA)

`src/yue2/duration_control.py` provides self-contained, production-ready duration control for `m-a-p/YuE2-3B` without modifying any existing core `src/yue2/*.py` module and without requiring `peft` at inference time.

## Two Recommended Modes

1. **LoRA + Guard (`mode="lora_guard_v8"`, default & recommended)**
   - Uses the bundled 3.6 MB **`R10-C` Top-16 Attention LoRA (`epoch1`)** temporarily merged into Stage-1 AR layers `L12–L27` `self_attn.{q,k,v,o}_proj`, plus **`Guard-v8`**, `±5%` integer BPM polish, `N=1` draw, and **Stage-2 T4** bounding.
   - Restores the exact original BF16 base weights before Stage-2 semantic AR, NAR, and VAE run — zero 3B model reload, 100% pure frozen Base audio synthesis.
   - **4× faster Stage-1 than Bo4**, while beating both zero-training `N=1` (`5:2`) and `Bo4` (`4:2`) in dual-order AB+BA blind audits.

2. **Zero-Training (`mode="base_guard_v8"`)**
   - Uses **only frozen `m-a-p/YuE2-3B`** with **`Guard-v8`**, `±5%` integer BPM polish, aesthetic + lyric-completeness **`Bo4`** (`num_candidates=4` default; pass `1` for `N=1`), and **Stage-2 T4** bounding.
   - Requires zero extra adapter weights.

## How `Guard-v8` & Stage-2 T4 Work

- **Header `M:` meter lock**: injects `M:<meter>` right after `X:1\nT:\n` when the style prompt specifies a standard meter (`4/4`, `3/4`, `6/8`, `2/4`, `5/4`, `12/8`), eliminating correlated meter drift.
- **Mid-song `K:` / `M:` ban**: bans mid-song `K:` key changes in all modes (eliminating `'Voice key-change timelines differ'`), and bans mid-song `M:` changes in duration-control modes.
- **Lyric-aware `% outro` delay**: delays premature `% outro` injection while emitted pitched vocal noteheads `< 0.88 * est_syllables_multi(lyrics)` until `R <= 8q`, keeping choruses and endings intact.
- **Section & pacing guards**: bans mid-song `% intro`, consecutive/excess/late `% interlude`, and non-lyric sung sections; caps intro bars on short songs (`<=55s: 2`, `<=90s: 4`); redirects `>=3` consecutive vocal rest bars inside sung sections; protects barline ties around transitions and closing boundaries.
- **Native Stage-2 prompt**: Stage-2 always receives the unmodified native prompt (without `[Duration]`), plus stripped ABC.
- **Stage-2 T4 window**: clamps semantic AR `MUSIC_END` to `[T_abc - min(6s, 5%), T_abc + min(6s, 5%)]` at 25 Hz (`1920 / 48000` s per frame with 64-sample framing offset).

## Verified R10 Benchmark

Evaluated on 24 songs with **independent per-song deterministic seeds** (12 rendered to 48 kHz stereo FLAC via real Stage-2 T4 + Whisper ASR).

| Arm | Draws | Valid | Sym <=5s | Meter | 2/4 Err | K: Err | 1x / Any BPM | FLAC | Audio <=5s | Audio <=10% | Audio MAE | MAPE | Drift | Forced T4 | CER | WER |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base-Guard-v8-N1-T4` | 1 | 20/24 | 83.3% | 100% | 0 | 0 | 70.0% / 85.0% | 11/12 | 91.7% | 91.7% | 2.08s | 1.85% | 2.13s | 0.0% | 44.8% | 17.6% |
| `Base-Guard-v8-Bo4-T4` | 4 | 24/24 | 100% | 100% | 0 | 0 | 87.5% / 95.8% | 12/12 | 91.7% | 100% | 1.89s | 1.93% | 1.98s | 8.3% | 46.1% | 21.5% |
| **`R10-C-N1-T4`** | **1** | **24/24** | **100%** | **100%** | **0** | **0** | **62.5% / 91.7%** | **12/12** | **91.7%** | **100%** | **1.73s** | **1.39%** | **1.66s** | **8.3%** | **36.8%** | **17.0%** |

Additional `R10-C-N1-T4` highlights: symbolic `MAE_s = 0.68s`, `natural_outro = 33.3%`, `rich_ood CER = 23.1%`, `lyric_recall = 83.6%`. Additional `Base-Guard-v8-Bo4-T4` highlight: `median_bpm_1x_err = 3.8%`, `rich_ood WER = 4.0%`, `mrep = 0.403`.

### Dual-Order AB+BA Blind Audit (`gpt-6.3-astra`)

56/56 calls succeeded (7 songs × 4 pairs × 2 orders; global `later_win_rate = 48.2%`, `mean(B-A) = +0.054`):

| Comparison | Consistent Wins | Position Ties | Order-Averaged Overall | Structure |
| --- | :---: | :---: | :---: | :---: |
| `R10-C-N1-T4` vs `Base-Guard-v8-N1-T4` | **5 : 2** | 0 | **4.036** vs 3.714 | **3.929** vs 3.429 |
| `R10-C-N1-T4` vs `Base-Guard-v8-Bo4-T4` | **4 : 2** | 1 | **4.071** vs 3.786 | **4.036** vs 3.393 |
| `R10-C-N1-T4` vs `R10-B-N1-T4` | **4 : 2** | 1 | **4.071** vs 4.000 | **4.000** vs 3.821 |
| `R10-C-N1-T4` vs `T0` (unconditioned) | 2 : 4 | 1 | 3.929 vs 4.179 | 3.857 vs 4.000 (arrangement tied 4.071) |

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

# 1. Recommended: bundled R10-C LoRA + Guard-v8 + T4 (N=1)
song, plan_res, t4_meta = generate_song_with_duration(
    pipe,
    style="Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4",
    lyrics="[Verse]\n...\n[Chorus]\n...",
    target_s=75,
    mode="lora_guard_v8",
)
song.save("r10c_75s.flac")

# 2. Zero-training: Guard-v8 + aesthetic/lyric Bo4 + T4 (no adapter needed)
song_zt, plan_zt, t4_zt = generate_song_with_duration(
    pipe,
    style="Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4",
    lyrics="[Verse]\n...\n[Chorus]\n...",
    target_s=75,
    mode="base_guard_v8",
    num_candidates=4,  # default; set to 1 for single-draw N=1
)
song_zt.save("base_bo4_75s.flac")
```

## CLI Quickstart

```bash
# Recommended: R10-C LoRA + Guard-v8 + T4 (N=1)
python3 experiments/duration_control/run_duration_control.py \
  --mode lora_guard_v8 \
  --target-s 75 \
  --style "Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4" \
  --lyrics-file lyrics.txt \
  --output r10c_75s.flac

# Zero-training: Guard-v8 + Bo4 + T4
python3 experiments/duration_control/run_duration_control.py \
  --mode base_guard_v8 \
  --candidates 4 \
  --target-s 75 \
  --style "Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4" \
  --lyrics-file lyrics.txt \
  --output base_bo4_75s.flac

# Stage-1 symbolic planning only
python3 experiments/duration_control/run_duration_control.py \
  --mode lora_guard_v8 \
  --target-s 75 \
  --style "English, synth-pop, crisp drums, 110 BPM, 4/4" \
  --lyrics-file lyrics.txt \
  --plan-only \
  --output plan_out/
```

## Running Unit Tests

The pure-Python unit test suite runs without `torch`, `safetensors`, or a GPU:

```bash
PYTHONPATH=src pytest -v tests/test_duration_control.py
```
