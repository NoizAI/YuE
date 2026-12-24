"""Transcribe exactly the paired set with Whisper native long-form decoding."""
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean

from r4_common import OUT, PROMPTS, R2, Progress, read, save, utc
from r4_eval import BASE, T3, audit, markdown

ARMS = {"T0": R2, "Base-Guard-v2": R2, "R3-LoRA-T3": R2.parent/"r3", BASE: OUT, T3: OUT}
MODEL = "openai/whisper-large-v3-turbo"


def units(text, lang):
    s = unicodedata.normalize("NFKC", text).casefold()
    s = re.sub(r"\[[^\]]+\]|\([^)]*\)", "", s)
    s = re.sub(r"(?m)^\s*[男女](?:\s+|[:：])", "", s)
    if lang == "zh":
        return [c for c in s if unicodedata.name(c, "").startswith(("CJK UNIFIED", "CJK COMPATIBILITY"))]
    return re.findall("[a-z0-9]+", re.sub("['’]", "", s))


def distance(a, b):
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]


def load(path):
    import subprocess
    import numpy as np
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
                                   "-ar", "16000", "-ac", "1", "-f", "f32le", "-"], timeout=90)
    wave = np.frombuffer(raw, dtype="<f4").copy()
    assert wave.size and np.isfinite(wave).all()
    return {"array": wave, "sampling_rate": 16000}


def run():
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    panel = {p["id"]: p for p in read(PROMPTS) if p["render_audio"] and not p["is_pair"]}
    assert len(panel) == 12
    progress = Progress("lyric_eval", 60)
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL, dtype=torch.float16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    gen_kwargs_base = dict(
        task="transcribe",
        return_timestamps=True,
        condition_on_prev_tokens=False,
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        no_speech_threshold=0.6,
        temperature=(0.0, 0.2, 0.4, 0.6),
    )
    path = OUT/"lyric_partial_v2.json"
    scores = read(path) if path.exists() else {}
    # Seed baseline & R3 entries from precomputed clean v2 evaluation if present
    seed_path = OUT/"baseline_r3_lyric_eval_v2.json"
    if seed_path.exists():
        baseline = read(seed_path)
        assert baseline["model"] == MODEL and baseline["decoder"] == "whisper_native_longform_v1"
        seeded = baseline["per_song"]
        assert set(seeded) == {"T0", "Base-Guard-v2", "R3-LoRA-T3"}
        assert all(set(entries) == set(panel) for entries in seeded.values())
        for arm, entries in seeded.items():
            if arm in ARMS and arm not in scores:
                scores[arm] = dict(entries)
    with ThreadPoolExecutor(3) as decode:
        for arm, folder in ARMS.items():
            scores.setdefault(arm, {})
            abc = {r["id"]: r for r in read(folder/(arm+".json"))}
            for language, lang, metric in (("Mandarin", "zh", "cer"), ("English", "en", "wer")):
                ids = [i for i, p in panel.items() if p["language"] == language and i not in scores[arm]]
                if not ids:
                    continue
                waves = list(decode.map(load, [folder/"audio"/arm/(i+".flac") for i in ids]))
                for i, w in zip(ids, waves, strict=True):
                    inp = processor(
                        w["array"], sampling_rate=16000, return_tensors="pt",
                        return_attention_mask=True, truncation=False, padding="longest",
                    )
                    extra = {"language": lang}
                    if lang == "zh":
                        extra["prompt_ids"] = processor.get_prompt_ids(
                            "以下是普通话的句子。", return_tensors="pt").to("cuda")
                    with torch.inference_mode():
                        pred = model.generate(
                            inp.input_features.to("cuda", dtype=torch.float16),
                            attention_mask=inp.attention_mask.to("cuda"),
                            **gen_kwargs_base, **extra,
                        )
                    text = processor.batch_decode(pred, skip_special_tokens=True)[0]
                    ref, hyp = units(panel[i]["lyrics"], lang), units(text, lang)
                    assert ref
                    errors = distance(ref, hyp)
                    scores[arm][i] = dict(language=lang, metric=metric, errors=errors, reference=len(ref),
                                          rate=errors/len(ref), transcript=text, **audit(panel[i], abc[i]))
                    progress.update(sum(map(len, scores.values())), operation="transcribe", arm=arm)
                save(path, scores)
                progress.update(sum(map(len, scores.values())), operation="transcribe", arm=arm)
    assert all(set(entries) == set(panel) for entries in scores.values())
    means = {a: {k: fmean(x["rate"] for x in entries.values() if x["metric"] == k)
                 for k in ("cer", "wer")} for a, entries in scores.items()}
    special = {i: {a: scores[a][i] for a in ARMS} for i in ("149073-45", "77758-75")}
    result = dict(model=MODEL, decoder="whisper_native_longform_v1", utc=utc(), n=60,
                  per_song=scores, means=means, comparisons=special)
    save(OUT/"lyric_eval.json", result)
    summary = read(OUT/"eval_results.json")
    summary["lyric_eval"] = result
    summary["comparison"]["lyric_means"] = means
    save(OUT/"eval_results.json", summary)
    markdown(summary["comparison"])


if __name__ == "__main__":
    run()
