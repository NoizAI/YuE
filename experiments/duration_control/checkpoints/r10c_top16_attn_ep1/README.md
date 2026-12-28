# R10-C Top-16 Attention LoRA (`epoch1`)

Stage-1 symbolic ABC duration-control LoRA adapter for `m-a-p/YuE2-3B`, trained and verified in the R10 campaign. Stage-2 semantic AR, NAR flow matching, and `m-a-p/YuE2-Vae` remain 100% frozen.

## Checkpoint Identity

- **Base model**: `m-a-p/YuE2-3B`
- **Adapter weights**: `adapter_model.safetensors` (`3,687,000` bytes / `3.6 MB`, `128` BF16 tensors)
- **SHA256**: `d00651693bd86784260a444665f501dc24ef4113d134ed9c7bb0445e7287599b`
- **Config**: `adapter_config.json` (sanitized `base_model_name_or_path`: `"m-a-p/YuE2-3B"`)
- **Step / Epoch**: `epoch1`, step `102` (`val_kl_music = 0.0088`, `val_loss_duration_weighted = 0.1932`)

## Architecture

- **Target modules**: `model.layers.{12..27}.self_attn.{q_proj,k_proj,v_proj,o_proj}` (`64` AR linear layers)
- **Untouched modules**: layers `0..11`, all `28` MLPs, all NAR layers, all VAE layers (`0` edits)
- **LoRA config**: `r = 8`, `lora_alpha = 16` (`scale = 2.0`), `lora_dropout = 0.05`, `1,835,008` trainable parameters (`1.84M`)

## Training Recipe (`clean_modern_v10`)

- **Dataset**: `1,956` train rows (`1,369` unclocked `[Duration]\n{target_s}s` + `587` vanilla replay at `30%`, `val = 320`), `modern_share = 65.0%`, `275` counterfactual multi-duration sources, `1,062` unique sources
- **Quality gates**: `mean_mrep = 0.309`, `mean_note_syl_ratio = 1.12`, `bpm_1x_match_rate = 92.9%`, `bpm_match_rate = 100%`, `replay_natural_end_rate = 100%`, `0` mid-song intros, `0` consecutive interludes, `0` missing sung sections, `0` meter mismatches
- **Optimizer / regularization**: `lr = 3.5e-5`, forward Reference-KL `beta = 0.18`, `replay_ce_weight = 0.0`, weight decay `0.01`, grad clip `1.0`, `seed = 20261225`

## Verified R10 Benchmark (`Guard-v8` + Stage-2 T4, Independent Seeds)

24-song symbolic evaluation + 12-song 48 kHz stereo T4 FLAC rendering + Whisper ASR:

| Arm | Draws | Valid | Sym <=5s | Meter | 1x / Any BPM | FLAC | Audio <=5s | Audio <=10% | Audio MAE | MAPE | Drift | Forced T4 | CER | WER |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base-Guard-v8-N1-T4` | 1 | 20/24 | 83.3% | 100% | 70.0% / 85.0% | 11/12 | 91.7% | 91.7% | 2.08s | 1.85% | 2.13s | 0.0% | 44.8% | 17.6% |
| `Base-Guard-v8-Bo4-T4` | 4 | 24/24 | 100% | 100% | 87.5% / 95.8% | 12/12 | 91.7% | 100% | 1.89s | 1.93% | 1.98s | 8.3% | 46.1% | 21.5% |
| **`R10-C-N1-T4`** | **1** | **24/24** | **100%** | **100%** | **62.5% / 91.7%** | **12/12** | **91.7%** | **100%** | **1.73s** | **1.39%** | **1.66s** | **8.3%** | **36.8%** | **17.0%** |

Symbolic `R10-C-N1-T4` highlights: `MAE_s = 0.68s`, `bad_24 = 0`, `key_change_err = 0`, `natural_outro = 33.3%`, `mean_note_syl_ratio = 0.917`, `rich_ood CER = 23.1%`.

### AB+BA Dual-Order Blind Audit (`gpt-6.3-astra`, 7 songs / 56 calls, `later_win_rate = 48.2%`)

| Comparison | Consistent Wins | Ties | Order-Averaged Overall |
| --- | :---: | :---: | :---: |
| `R10-C-N1-T4` vs `Base-Guard-v8-N1-T4` | **5 : 2** | 0 | **4.036** vs 3.714 |
| `R10-C-N1-T4` vs `Base-Guard-v8-Bo4-T4` | **4 : 2** | 1 | **4.071** vs 3.786 |
| `R10-C-N1-T4` vs `R10-B-N1-T4` | **4 : 2** | 1 | **4.071** vs 4.000 |
| `R10-C-N1-T4` vs `T0` (unconditioned) | 2 : 4 | 1 | 3.929 vs 4.179 (arrangement tied 4.071 vs 4.071) |

## Quick Usage

### Python API (zero `peft` dependency)

```python
from yue2.pipeline import YuE2Pipeline
from yue2.duration_control import generate_song_with_duration

pipe = YuE2Pipeline.from_pretrained("m-a-p/YuE2-3B", backend="torch")
song, plan_res, t4_meta = generate_song_with_duration(
    pipe,
    style="Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4",
    lyrics="[Verse]\n...\n[Chorus]\n...",
    target_s=75,
    mode="lora_guard_v8",  # auto-loads this bundled checkpoint with N=1
)
song.save("output.flac")
```

### CLI

```bash
python3 experiments/duration_control/run_duration_control.py \
  --mode lora_guard_v8 \
  --target-s 75 \
  --style "Mandarin, modern R&B pop, warm Rhodes, tight drums, 92 BPM, 4/4" \
  --lyrics-file lyrics.txt \
  --output output.flac
```

See [docs/duration-control.md](../../../docs/duration-control.md) for full documentation, including the zero-training `base_guard_v8` mode.
