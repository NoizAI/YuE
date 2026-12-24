"""Ask for boundaries, never for lyric transcriptions. Preserve original line bytes."""
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

from r4_common import DATA, SEED, Progress, append, exclusions, leaked, rows, save, utc, write_rows
from r2_prompts import key
from align_lrc_abc import CREDIT, HEADER, LANGUAGES, STAMP
from r4_tag_audio import FIELDS

MODEL = "Qwen/Qwen2.5-7B-Instruct"
NAMES = ("Intro", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Outro")
LANG = {**LANGUAGES, "葡萄牙语": "Portuguese", "瑞典语": "Swedish", "挪威语": "Norwegian",
        "芬兰语": "Finnish", "土耳其语": "Turkish", "希腊语": "Greek", "波兰语": "Polish",
        "马来语": "Malay", "印尼语": "Indonesian", "印度语": "Hindi", "阿拉伯语": "Arabic"}
META = re.compile(r"^(?:(?:作词|作曲|编曲|混音|制作人?|演唱|OP|SP|Ti|Ar|Feat(?:uring)?)[\s.：:/-]|"
                  r"(?:lyrics|music|produced|mixed|written|arranged) by\b)", re.I)
COMMENT = re.compile(r"\b(?:artist|title|lyrics|unknown|unsure|unidentified|not sure|N/A|I think|this song|the song)\b", re.I)


def clean(m):
    result = []
    for line in m["lrc_lines"]:
        s = HEADER.sub("", STAMP.sub("", line["text"])).strip()
        if s and not (CREDIT.match(s) or META.match(s) or re.fullmatch(r"\[[^]]+\]", s)):
            result.append((line["t"], s))
    return result


def question(song, lines):
    seen, cues = {}, []
    for i, (t, line) in enumerate(lines, 1):
        same = seen.setdefault(key(line), i)
        cues.append(f"{i} {t:.1f}s" + (f" repeat={same}" if same < i else "") + " " + line)
    return ("Identify the sung language in English and the genuine song section boundaries. "
            "Use LRC times, long gaps and repeated lines. Repeated refrains are choruses. "
            "A verse-only or chorus-only song is valid. Never invent sections or echo lyrics. "
            "Return only a JSON object with language and sections, an array of [first line number, "
            "section name] pairs, ascending starting at 1. Allowed names: "+", ".join(NAMES)+
            ". Language hints "+str(song["lan"])+". Lines follow.\n"+"\n".join(cues))


def assemble(m, lines, result):
    lang = m["language_hint"] or next((LANG[k] for k in m["lan"] if k in LANG), result["language"])
    if not re.fullmatch(r"[A-Za-z][A-Za-z -]*", lang) or lang.lower() in ("unknown", "other"):
        raise ValueError("language")
    cuts = result["sections"]
    starts = [x[0] for x in cuts]
    if not (starts and starts[0] == 1 and starts == sorted(set(starts)) and starts[-1] <= len(lines)):
        raise ValueError("boundaries")
    blocks = []
    for (a, name), b in zip(cuts, starts[1:]+[len(lines)+1]):
        if name not in NAMES:
            raise ValueError("header")
        blocks.append([name, [x[1] for x in lines[a-1:b-1]]])
    tags = [" ".join(m["tags_audio"][k].replace(",", " ").split()) for k in FIELDS]
    end = [f'{int(m["bpm"])} BPM', m["meter"]]
    style = ", ".join([lang, *tags, *end])
    if not (all(re.search("[A-Za-z]", t) for t in tags) and style.isascii()
            and re.search(r", [1-9]\d* BPM, [1-9]\d*/[1-9]\d*$", style) and not COMMENT.search(style)):
        raise ValueError("tags")
    for token in [m["title"], *m["singer_names"]]:
        name = unicodedata.normalize("NFKC", token or "").casefold().strip()
        if name and re.search(r"(?<!\w)"+re.escape(name)+r"(?!\w)", style.casefold()):
            raise ValueError("name_leak")
    pop = any(re.search(r"(?<![a-z])pop(?![a-z])|流行", t, re.I) for t in [tags[1], *m["genre"]])
    return dict(id="qq-"+m["id"], source_id=m["id"], artists=m["singer_ids"], group="qq",
                language=lang, genre=tags[1], pop=pop, style=style, vocal=tags[0], bpm=m["bpm"],
                meter=m["meter"], seconds=m["seconds"], blocks=blocks, cleaned_lines=len(lines))


def short_candidate(blocks):
    for wanted in (["Chorus", "Chorus", "Outro"], ["Verse", "Chorus"]):
        for i in range(len(blocks)-len(wanted)+1):
            seq = blocks[i:i+len(wanted)]
            if [x[0] for x in seq] == wanted and 6 <= sum(len(x[1]) for x in seq) <= 12:
                return seq


def curate(songs):
    accepted, rejected, blocked = [], Counter(), exclusions()
    for m, lines, result in songs:
        try:
            if len(lines) < 4:
                raise ValueError("few_lines")
            x = assemble(m, lines, result)
        except (TypeError, ValueError, KeyError, IndexError) as e:
            rejected[str(e)[:80]] += 1
            continue
        accepted.append(x)
    freq = Counter(a for x in accepted for a in x["artists"])
    catalog, reserved, shorts = [], set(), 0
    for x in accepted:
        blocks = x.pop("blocks")
        seq = short_candidate(blocks)
        if (seq and shorts < 150 and all(freq[a] == 1 for a in x["artists"])
                and sum(len(b[1]) for b in seq) >= .75*x["cleaned_lines"]):
            blocks = seq
            x["form"] = "short"
        else:
            x["form"] = "full"
        lyrics = "\n\n".join("["+name+"]\n"+"\n".join(lines) for name, lines in blocks)
        n = sum(len(b[1]) for b in blocks)
        x.update(lyrics=lyrics, n_lines=n, retention=n/x["cleaned_lines"],
                 structure=" / ".join(b[0] for b in blocks))
        if leaked(x, blocked) or not key(lyrics):
            rejected["leak_or_empty"] += 1
            continue
        assert x["retention"] >= .75 and x["artists"]
        if x["form"] == "short":
            shorts += 1
            reserved.update(x["artists"])
        catalog.append(x)
    assert not reserved.intersection(a for x in catalog if x["form"] == "full" for a in x["artists"])
    assert len(catalog) == len({x["source_id"] for x in catalog}) >= 1000
    write_rows(DATA/"curated_catalog.jsonl", catalog)
    inspect = sorted(catalog, key=lambda x: (x["form"] != "short", x["n_lines"]))
    sample = [inspect[i*len(inspect)//20] for i in range(20)]
    (DATA/"tag_samples.md").write_text("# R4 lyric inspection\n\n"+"\n\n".join(
        f'## {x["id"]} ({x["form"]})\n\n[Tags]\n{x["style"]}\n\n[Lyrics]\n{x["lyrics"]}' for x in sample))
    save(DATA/"catalog_summary.json", dict(accepted=len(catalog), rejected=rejected, short=shorts,
                                           zero_leakage=True, min_retention=min(x["retention"] for x in catalog)))


def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    audio = list(rows(DATA/"audio_tags.jsonl"))
    path = DATA/"sections.jsonl"
    results = {x["id"]: x["result"] for x in rows(path)} if path.exists() else {}
    tasks = [(m, clean(m)) for m in audio]
    pending = [(m, lines) for m, lines in tasks if m["id"] not in results]
    progress = Progress("tag_text", len(tasks), initial=len(results))
    if pending:
        llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=16384, max_num_seqs=32,
                  gpu_memory_utilization=.84, seed=SEED)
        token = llm.get_tokenizer()
        grammar = (r'\{"language":"[A-Za-z -]{2,32}","sections":\[\[1,"('+"|".join(NAMES)+
                   r')"\](,\[[1-9][0-9]{0,3},"('+"|".join(NAMES)+r')"\]){0,24}\]\}')
        params = SamplingParams(temperature=0, max_tokens=512,
                                structured_outputs=StructuredOutputsParams(regex=grammar))
        try:
            with path.open("a") as log:
                for i in range(0, len(pending), 64):
                    chunk = pending[i:i+64]
                    prompts = [token.apply_chat_template([dict(role="user", content=question(m, lines))],
                                                         tokenize=False, add_generation_prompt=True)
                               for m, lines in chunk]
                    for (m, _), reply in zip(chunk, llm.generate(prompts, params, use_tqdm=False), strict=True):
                        try:
                            obj = json.loads(reply.outputs[0].text)
                        except json.JSONDecodeError:
                            obj = {"language": "", "sections": [], "error": "truncated_json"}
                        append(log, dict(id=m["id"], result=obj))
                        results[m["id"]] = obj
                    progress.update(len(results), operation="sectioning")
        finally:
            llm.llm_engine.engine_core.shutdown()
            del llm
    curate((m, lines, results[m["id"]]) for m, lines in tasks)
    progress.update(len(tasks), operation="complete")


if __name__ == "__main__":
    run()
