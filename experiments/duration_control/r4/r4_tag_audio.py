"""Batched Qwen2-Audio descriptors with ordered, bounded FLAC prefetch."""
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from r4_common import (CHECKS, DATA, HARVEST, ROOT, Progress, append, clip_bounds, exclusions,
                       leaked, read, rows, save, utc)
from r2_prompts import QQ

MODEL = "Qwen/Qwen2-Audio-7B-Instruct"
BATCH = 8
FIELDS = ("vocal_character", "genre_subgenre", "mood", "instruments", "arrangement")
QUESTION = ("Listen to this song. Describe the actual audible music with short, specific English "
            "tags. Give the lead vocal gender and timbre, genre and subgenre, mood, main instruments "
            "and arrangement. Estimate the tempo in beats per minute and time signature. No names, "
            "titles or explanations. Output only a compact JSON object with keys "
            + ", ".join(FIELDS) + ", bpm_est (integer), meter_est (fraction).")


def eligible(folder, missing=None):
    blocked = exclusions()
    for path in sorted(folder.glob("*.meta.json")):
        m = read(path)
        if not leaked(dict(id=m["id"], artists=m["singer_ids"],
                           lyrics="\n".join(x["text"] for x in m["lrc_lines"])), blocked):
            audio_path = Path(m.get("clip_path", folder/(m["id"]+".flac")))
            if audio_path.is_file():
                yield m
            elif missing is not None:
                missing.append(m)


def waveform(meta):
    import numpy as np
    import soundfile as sf
    import torchaudio
    import torch
    start, seconds = clip_bounds(meta["seconds"])
    path = meta.get("clip_path", ROOT/"data_prep/audio"/(meta["id"]+".flac"))
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        if "clip_path" not in meta:
            f.seek(round(start*sr))
        x = f.read(round(seconds*sr), dtype="float32", always_2d=True).mean(1)
    assert abs(len(x)-seconds*sr) <= 2 and np.isfinite(x).all(), meta["id"]
    if sr != 16000:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
    return np.array_split(x, math.ceil(len(x)/480000))


class Tagger:
    def __init__(self):
        import torch
        import xgrammar as xgr
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(MODEL)
        tok = self.proc.tokenizer
        tok.padding_side = "left"
        self.net = Qwen2AudioForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval()
        info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=self.net.config.text_config.vocab_size,
                                                  stop_token_ids=tok.eos_token_id)
        # Bound the number of terms rather than cutting off a generated word.
        word = r"[A-Za-z][A-Za-z&+/-]{0,20}"
        tags = [f'"{field}":"{word}([, ]{word}){{0,{n}}}"'
                for field, n in zip(FIELDS, (4, 3, 3, 6, 5))]
        pattern = (r'\{' + ",".join(tags) + r',"bpm_est":([3-9][0-9]|1[0-9][0-9]|2[0-9][0-9])'
                   r',"meter_est":"([1-9]|1[0-9])/(2|4|8|16)"\}')
        self.grammar = xgr.GrammarCompiler(info).compile_regex(pattern)

    def infer(self, segments):
        import torch
        from xgrammar.contrib.hf import LogitsProcessor
        prompts = []
        for seq in segments:
            content = [{"type": "audio", "audio": "clip"} for _ in seq]
            content.append({"type": "text", "text": QUESTION})
            prompts.append(self.proc.apply_chat_template([dict(role="user", content=content)],
                                                         tokenize=False, add_generation_prompt=True))
        inputs = self.proc(text=prompts, audio=[x for seq in segments for x in seq],
                           sampling_rate=16000, padding=True, return_tensors="pt").to("cuda")
        inputs["input_features"] = inputs["input_features"].bfloat16()
        with torch.inference_mode():
            out = self.net.generate(**inputs, do_sample=False, max_new_tokens=160,
                                    eos_token_id=self.proc.tokenizer.eos_token_id,
                                    pad_token_id=self.proc.tokenizer.pad_token_id,
                                    logits_processor=[LogitsProcessor(self.grammar)])
        batch = self.proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        result = [json.loads(s) for s in batch]
        assert all(all(r[k].strip() for k in FIELDS) and r["bpm_est"] and r["meter_est"] for r in result)
        return result


def smoke():
    import torch
    import transformers
    assert transformers.__version__ == "4.57.6"
    from itertools import islice
    folder = ROOT/"data_prep/audio"
    songs = list(islice((m for m in eligible(folder) if (folder/(m["id"]+".flac")).is_file()), 2))
    tagger = Tagger()
    start = time.monotonic()
    answers = tagger.infer([waveform(x) for x in songs])
    assert len(answers) == 2
    return dict(valid=2, ids=[x["id"] for x in songs], outputs=answers, model=MODEL,
                seconds=time.monotonic()-start, version=transformers.__version__, precision="bf16",
                peak_gib=torch.cuda.max_memory_allocated()/2**30, utc=utc())


def run():
    DATA.mkdir(exist_ok=True)
    path = DATA/"audio_tags.jsonl"
    known = {str(x["id"]): x for x in rows(QQ/"train_unique.jsonl")}
    seen = {x["id"] for x in rows(path)} if path.exists() else set()
    missing = []
    local = list(eligible(ROOT/"data_prep/audio", missing))
    assert len(local)+len(missing) == 2318 and len(local) >= 1000
    progress = Progress("tag_audio", 2318, initial=len(seen))
    save(DATA/"phase_a_inputs.json", dict(available=len(local), expected=2318,
                                         missing_ids=[m["id"] for m in missing]))
    progress.update(phase="A", done=len(seen), operation="load_qwen_audio",
                    local_available=len(local), pending_recovery=len(missing))
    tagger = Tagger()
    with ThreadPoolExecutor(4) as cpu, path.open("a") as log:
        def process(songs, phase):
            todo = [m for m in songs if m["id"] not in seen]
            progress.start = time.time()
            progress.initial = len(seen)
            def prefetch(offset):
                return [(m, cpu.submit(waveform, m)) for m in todo[offset:offset+BATCH]]
            pending = prefetch(0)
            for i in range(0, len(todo), BATCH):
                batch, pending = pending, prefetch(i+BATCH)
                answers = tagger.infer([job.result() for _, job in batch])
                for (m, _), result in zip(batch, answers, strict=True):
                    sid = m["id"]
                    assert sid not in seen
                    hint = known.get(sid, {})
                    bpm = hint.get("bpm") or result["bpm_est"]
                    meter = hint.get("meter") or result["meter_est"]
                    assert int(bpm) > 0 and re.fullmatch(r"\d+/\d+", meter)
                    append(log, dict(**m, tags_audio=result, bpm=bpm, meter=meter, phase=phase,
                                     language_hint=hint.get("tags", "").split(",")[0]))
                    seen.add(sid)
                elapsed = time.time()-progress.start
                progress.update(len(seen), phase=phase, done=len(seen), operation="tagging",
                                songs_per_min=60*(len(seen)-progress.initial)/elapsed)
                if i % 80 == 0:
                    print(utc(), phase, len(seen), "songs", round(elapsed, 2), "s", flush=True)
        process(local, "A")
        # Pruned Phase A audio retains its original metadata and identity.
        # Keep the roster fixed. Never substitute extra Phase B candidates.
        if missing:
            recovery = ROOT/"r4/phase_a"
            recovered, unavailable = [], []
            for m in missing:
                full = ROOT/"data_prep/audio"/(m["id"]+".flac")
                clip = recovery/(m["id"]+".flac")
                if full.is_file():
                    recovered.append(m)
                elif (recovery/"DONE.json").exists() and clip.is_file():
                    recovered.append(dict(m, clip_path=str(clip)))
                else:
                    unavailable.append(m["id"])
            progress.update(pending_recovery=len(unavailable))
            process(recovered, "A")
            if unavailable:
                progress.update(len(seen), phase="A", operation="blocked_missing_audio",
                                pending_recovery=len(unavailable))
                print(utc(), "Phase A missing", len(unavailable), "recordings, preserving tags", flush=True)
                raise SystemExit(75)
            local.extend(recovered)
        assert len(local) == 2318
        deadline = time.monotonic()+1800
        while not (HARVEST/"DONE.json").exists():
            progress.update(operation="waiting_for_harvest", phase="B", done=len(seen))
            if time.monotonic() >= deadline:
                raise TimeoutError("harvest not ready in 30 minutes")
            time.sleep(15)
        clips = list(eligible(HARVEST))
        assert len(clips) == read(HARVEST/"DONE.json")["clips"]
        progress.total += len(clips)
        process(clips, "B")
    assert len(seen) == progress.total
    save(DATA/"audio_summary.json", dict(total=len(seen), local=len(local), harvest=len(clips), utc=utc()))


if __name__ == "__main__":
    run()
