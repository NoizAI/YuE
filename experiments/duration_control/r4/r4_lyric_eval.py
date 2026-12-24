"""Transcribe exactly the paired set. Error rates use per-song reference lengths."""
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean

from r4_common import DATA, OUT, PROMPTS, R2, Progress, read, save, utc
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
    return {"array": wave, "sampling_rate":16000}


def run():
    import torch
    from transformers import pipeline
    panel = {p["id"]:p for p in read(PROMPTS) if p["render_audio"]}
    assert len(panel) == 12
    progress = Progress("lyric_eval", 60)
    asr = pipeline("automatic-speech-recognition", model=MODEL, device=0, dtype=torch.float16,
                   chunk_length_s=30, batch_size=8)
    path = DATA/"lyric_partial.json"
    scores = read(path) if path.exists() else {}
    with ThreadPoolExecutor(3) as decode:
        for arm, folder in ARMS.items():
            scores.setdefault(arm, {})
            abc = {r["id"]:r for r in read(folder/(arm+".json"))}
            for language, lang, metric in (("Mandarin", "zh", "cer"), ("English", "en", "wer")):
                ids = [i for i,p in panel.items() if p["language"] == language and i not in scores[arm]]
                if not ids:
                    continue
                waves = list(decode.map(load, [folder/"audio"/arm/(i+".flac") for i in ids]))
                outputs = asr(waves, return_timestamps=True, generate_kwargs=dict(language=lang, task="transcribe"))
                for i, output in zip(ids, outputs, strict=True):
                    ref, hyp = units(panel[i]["lyrics"], lang), units(output["text"], lang)
                    assert ref
                    errors = distance(ref, hyp)
                    scores[arm][i] = dict(language=lang, metric=metric, errors=errors, reference=len(ref),
                                          rate=errors/len(ref), transcript=output["text"], **audit(panel[i], abc[i]))
                save(path, scores)
                progress.update(sum(map(len, scores.values())), operation="transcribe", arm=arm)
    assert all(set(rows) == set(panel) for rows in scores.values())
    means = {a:{k:fmean(x["rate"] for x in entries.values() if x["metric"] == k)
                for k in ("cer", "wer")} for a,entries in scores.items()}
    special = {i:{a:scores[a][i] for a in ARMS} for i in ("149073-45", "77758-75")}
    result = dict(model=MODEL, utc=utc(), n=60, per_song=scores, means=means, comparisons=special)
    save(OUT/"lyric_eval.json", result)
    summary = read(OUT/"eval_results.json")
    summary["lyric_eval"] = result
    summary["comparison"]["lyric_means"] = means
    save(OUT/"eval_results.json", summary)
    markdown(summary["comparison"])


if __name__ == "__main__":
    run()
