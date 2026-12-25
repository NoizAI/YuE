"""Generate 1,200 diverse modern tasteful original prompts via parallel gpt-6.3-astra."""
import argparse
import concurrent.futures
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from r9_common import (
    BUCKETS,
    CLEAN_MIX_SRC,
    DATA,
    MODERN_PROMPTS,
    PROMPTS,
    PROMPT_BATCHES,
    norm_lyrics_key,
    parse_prompt_bpm,
    parse_prompt_meter,
    read,
    rows,
    save,
    script_consistent,
    utc,
    write_rows,
)
from r4_guard import SUNG

CODEX = "/usr/local/bin/codex"
LINE_BOUNDS = {
    45: (4, 14),
    75: (7, 22),
    105: (12, 30),
    150: (18, 42),
    210: (26, 56),
    270: (34, 72),
}
LYR_HINT = {
    45: "6-10",
    75: "10-16",
    105: "16-24",
    150: "24-34",
    210: "32-46",
    270: "42-60",
}
_SEC_HDR = re.compile(r"^\[\s*([A-Za-z-]+)\s*\]$", re.M)

GENRE_PACKS = {
    "mandarin_a": (
        "50 Mandarin original songs",
        "modern Mandopop R&B, neo-soul, city pop, dream pop, bedroom pop, lo-fi indie pop, alt-R&B, urban ballad",
    ),
    "english_a": (
        "50 English original songs",
        "indie pop, dream pop, neo-soul, contemporary R&B, garage soul, synth-pop, UK garage, modern pop-rock, alt-rock, house-pop, bossa-pop, melodic hip-hop/R&B",
    ),
    "zh_en_mix": (
        "30 Mandarin + 20 English original songs",
        "Mandarin: contemporary folk-pop, alternative rock, jazz-funk, post-rock ballad, synth-pop, acoustic indie; English: indie rock, funk-pop, acoustic soul, bedroom R&B, chamber folk-pop",
    ),
    "multilingual": (
        "20 Japanese + 16 Korean + 5 Cantonese + 5 Spanish + 4 French original songs",
        "Japanese: Tokyo city pop, modern J-Pop, J-Rock, Shibuya-kei, J-Indie; Korean: modern K-Pop, K-R&B, K-Indie, K-Neo-Soul; Cantonese: modern Cantopop R&B/indie; Spanish: Latin indie/bossa-pop; French: French electro-pop/chanson-indie",
    ),
}


GENRE_PACKS_HALF = {
    "mandarin_a": ("25 Mandarin original songs", "25 Mandarin original songs"),
    "english_a": ("25 English original songs", "25 English original songs"),
    "zh_en_mix": ("15 Mandarin + 10 English original songs", "15 Mandarin + 10 English original songs"),
    "multilingual": (
        "10 Japanese + 8 Korean + 3 Cantonese + 2 Spanish + 2 French original songs",
        "10 Japanese + 8 Korean + 2 Cantonese + 3 Spanish + 2 French original songs",
    ),
}


def build_schema(path, count=50):
    item = {
        "type": "object",
        "additionalProperties": False,
        "required": ["title", "language", "genre", "bucket", "style", "lyrics"],
        "properties": {
            "title": {"type": "string"},
            "language": {
                "type": "string",
                "enum": ["Mandarin", "English", "Japanese", "Korean", "Cantonese", "Spanish", "French"],
            },
            "genre": {"type": "string"},
            "bucket": {"type": "integer", "enum": list(BUCKETS)},
            "style": {"type": "string"},
            "lyrics": {"type": "string"},
        },
    }
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["songs"],
        "properties": {
            "songs": {
                "type": "array",
                "minItems": count,
                "maxItems": count,
                "items": item,
            }
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2) + "\n")
    return path


def make_prompt(bucket, pack_name, batch_idx, count=50, lang_spec_override=None, sub_tag=""):
    lang_spec, genres = GENRE_PACKS[pack_name]
    if lang_spec_override:
        lang_spec = lang_spec_override
    lines_hint = LYR_HINT[bucket]
    part_note = ""
    if sub_tag:
        part_note = (
            f"\nSub-batch diversity directive ({sub_tag}): focus on "
            + ("daylight/sunset/upbeat/warm-groove scenes and imagery." if sub_tag.endswith("p0") else "late-night/rainy/intimate/cinematic scenes and imagery.")
        )
    return f"""You are a tasteful contemporary music producer & lyricist authoring training prompts for a modern music generation model.
Generate EXACTLY {count} UNIQUE, ORIGINAL, high-taste songs for target duration **{bucket} seconds**.
Batch ID: b{bucket}_{pack_name}_{batch_idx}{sub_tag} (keep themes, melodies/grooves, vocal timbres, and imagery diverse and fresh!).{part_note}

Language mix required: {lang_spec}.
Genre palette (rotate evenly across all listed genres): {genres}.

STRICT QUALITY & TASTE RULES:
1. NO opera, NO classical, NO nursery rhymes, NO military marches, NO cheesy 80s karaoke clichés, NO broken glued words, NO gibberish, NO real copyrighted song lyrics.
2. Each `style` MUST be a vivid, tasteful English production description (15-35 words) specifying:
   - language, vocal timbre & gender/delivery (e.g., airy female alto, warm husky baritone, crisp duet)
   - modern genre & specific contemporary instruments (e.g., Rhodes, muted strat guitar, tight dry drums, Juno synth, warm sub bass, nylon guitar, live percussion, felt piano)
   - mood/groove nuance & arrangement arc
   - EXPLICIT tempo in `[66, 165]` BPM written like `118 BPM`
   - EXPLICIT meter written as `4/4` (~88% of songs) or `3/4` / `6/8` (~12% ONLY for true waltz/6/8 ballads; NEVER `2/4`)
3. Each `lyrics` MUST be completely original, poetic, natural in its stated `language` (do NOT mix Korean into Japanese or CJK into English/Spanish/French!), and formatted with explicit section headers like `[Verse]`, `[Pre-Chorus]`, `[Chorus]`, `[Bridge]`, `[Outro]` matching the **{bucket}s** duration:
   - Non-header sung lyric line count MUST be **{lines_hint} lines**.
   - Short 45s songs: compact hooky structure (e.g. `[Verse]` + `[Chorus]` or `[Chorus]` + `[Outro]`).
   - Longer 150-270s songs: full arc with `[Verse]`, `[Pre-Chorus]`, `[Chorus]`, `[Bridge]`, `[Outro]`.
4. Set `bucket` to `{bucket}` for every song. Set `title` concisely."""


def run_sub_batch(bucket, pack_name, batch_idx, part, schema25_path):
    sub_name = f".sub_b{bucket}_{pack_name}_p{part}.json"
    out_file = PROMPT_BATCHES / sub_name
    if out_file.is_file() and out_file.stat().st_size > 1000:
        try:
            doc = json.loads(out_file.read_text())
            if isinstance(doc.get("songs"), list) and len(doc["songs"]) >= 22:
                print(f"[SUB CACHE] {sub_name}: {len(doc['songs'])} songs", flush=True)
                return out_file
        except Exception:
            pass

    lang_override = GENRE_PACKS_HALF[pack_name][part]
    prompt = make_prompt(bucket, pack_name, batch_idx, count=25, lang_spec_override=lang_override, sub_tag=f"_p{part}")
    last_err = None
    for attempt in range(1, 3):
        t0 = time.monotonic()
        tmp = PROMPT_BATCHES / f".sub_b{bucket}_{pack_name}_p{part}.a{attempt}.json"
        err_f = PROMPT_BATCHES / f".sub_b{bucket}_{pack_name}_p{part}.a{attempt}.err"
        try:
            cmd = [
                CODEX, "exec", "--ephemeral", "--skip-git-repo-check",
                "-s", "read-only",
                "-m", "gpt-6.3-astra",
                "-c", "model_reasoning_effort=medium",
                "--output-schema", str(schema25_path),
                "-o", str(tmp),
                prompt,
            ]
            with err_f.open("wb") as ferr:
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=ferr, check=True, timeout=720)
            doc = json.loads(tmp.read_text())
            if not isinstance(doc.get("songs"), list) or len(doc["songs"]) < 22:
                raise ValueError(f"bad sub count: {len(doc.get('songs', []))}")
            tmp.replace(out_file)
            err_f.unlink(missing_ok=True)
            print(f"[SUB OK] {sub_name} ({len(doc['songs'])} songs, {time.monotonic()-t0:.1f}s)", flush=True)
            return out_file
        except Exception as exc:
            last_err = repr(exc)
            print(f"[SUB RETRY] {sub_name} attempt={attempt} err={last_err}", flush=True)
    raise RuntimeError(f"sub-batch failed: {sub_name}: {last_err}")


def run_batch(bucket, pack_name, batch_idx, schema_path):
    out_file = PROMPT_BATCHES / f"b{bucket}_{pack_name}.json"
    if out_file.is_file() and out_file.stat().st_size > 1000:
        try:
            doc = json.loads(out_file.read_text())
            if isinstance(doc.get("songs"), list) and len(doc["songs"]) >= 45:
                print(f"[CACHE] {out_file.name}: {len(doc['songs'])} songs", flush=True)
                return out_file
        except Exception:
            pass

    prompt = make_prompt(bucket, pack_name, batch_idx)
    last_err = None
    for attempt in range(1, 3):
        t0 = time.monotonic()
        tmp = PROMPT_BATCHES / f".{out_file.stem}.a{attempt}.json"
        err_f = PROMPT_BATCHES / f".{out_file.stem}.a{attempt}.err"
        try:
            cmd = [
                CODEX, "exec", "--ephemeral", "--skip-git-repo-check",
                "-s", "read-only",
                "-m", "gpt-6.3-astra",
                "-c", "model_reasoning_effort=medium",
                "--output-schema", str(schema_path),
                "-o", str(tmp),
                prompt,
            ]
            with err_f.open("wb") as ferr:
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=ferr, check=True, timeout=600)
            doc = json.loads(tmp.read_text())
            if not isinstance(doc.get("songs"), list) or len(doc["songs"]) < 40:
                raise ValueError(f"bad count: {len(doc.get('songs', []))}")
            tmp.replace(out_file)
            err_f.unlink(missing_ok=True)
            print(f"[GEN OK] {out_file.name} ({len(doc['songs'])} songs, {time.monotonic()-t0:.1f}s)", flush=True)
            return out_file
        except Exception as exc:
            last_err = repr(exc)
            print(f"[GEN RETRY] {out_file.name} attempt={attempt} err={last_err}", flush=True)
    raise RuntimeError(f"batch failed: {out_file.name}: {last_err}")


def validate_and_merge(out_path=MODERN_PROMPTS):
    blocked_lyrics = set()
    for p in read(PROMPTS):
        blocked_lyrics.add(norm_lyrics_key(p["lyrics"]))
    val_p = CLEAN_MIX_SRC / "val.jsonl"
    if val_p.exists():
        for r in rows(val_p):
            blocked_lyrics.add(norm_lyrics_key(r["lyrics"]))

    seen_lyrics = set()
    kept = []
    rejected = Counter()
    for bf in sorted(PROMPT_BATCHES.glob("b*.json")):
        doc = json.loads(bf.read_text())
        for s in doc.get("songs", []):
            b = int(s.get("bucket", 0))
            if b not in BUCKETS:
                rejected["bad_bucket"] += 1
                continue
            style = (s.get("style") or "").strip()
            lyrics = (s.get("lyrics") or "").strip()
            lang = (s.get("language") or "").strip()
            genre = (s.get("genre") or "").strip()
            bpm = parse_prompt_bpm(style)
            meter = parse_prompt_meter(style)
            if not bpm or not (55 <= bpm <= 185) or not meter or meter == "2/4":
                rejected["bad_bpm_meter"] += 1
                continue
            if any(bad in (style + " " + genre).lower() for bad in ("opera", "classical", "march", "nursery")):
                rejected["bad_genre"] += 1
                continue
            hdrs = {h.lower().replace("prechorus", "pre-chorus") for h in _SEC_HDR.findall(lyrics)}
            if not (hdrs & SUNG):
                rejected["no_sung_header"] += 1
                continue
            lines = [ln.strip() for ln in lyrics.splitlines() if ln.strip() and not ln.strip().startswith("[")]
            lo, hi = LINE_BOUNDS[b]
            if not (lo <= len(lines) <= hi):
                rejected["bad_line_count"] += 1
                continue
            if not script_consistent(lang, lyrics):
                rejected["bad_script"] += 1
                continue
            lk = norm_lyrics_key(lyrics)
            if not lk or lk in blocked_lyrics:
                rejected["heldout_leak"] += 1
                continue
            if lk in seen_lyrics:
                rejected["dup_lyrics"] += 1
                continue
            seen_lyrics.add(lk)
            idx = len(kept)
            kept.append(
                {
                    "id": f"mod-{b}-{idx:04d}",
                    "source_id": f"mod-{b}-{idx:04d}",
                    "title": (s.get("title") or "").strip(),
                    "language": lang,
                    "genre": genre,
                    "bucket": b,
                    "natural_bucket": b,
                    "target_s": b,
                    "style": style,
                    "lyrics": lyrics,
                    "n_lines": len(lines),
                    "bpm": bpm,
                    "meter": meter,
                    "group": "modern_astra",
                }
            )
    summary = {
        "utc": utc(),
        "total_valid": len(kept),
        "rejected": dict(rejected),
        "buckets": dict(sorted(Counter(r["bucket"] for r in kept).items())),
        "languages": dict(Counter(r["language"] for r in kept).most_common()),
        "meters": dict(Counter(r["meter"] for r in kept).most_common()),
        "top_genres": dict(Counter(r["genre"] for r in kept).most_common(20)),
        "zero_leakage": True,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    write_rows(out_path, kept)
    save(DATA / "modern_prompts_summary.json", summary)
    print(utc(), "MODERN_PROMPTS_SAVED", out_path, json.dumps(summary, ensure_ascii=False), flush=True)
    assert len(kept) >= 1000, f"expected >=1000 valid modern prompts, got {len(kept)}"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    PROMPT_BATCHES.mkdir(parents=True, exist_ok=True)
    if not args.merge_only:
        schema_path = build_schema(PROMPT_BATCHES / "schema.json", count=50)
        schema25_path = build_schema(PROMPT_BATCHES / "schema_25.json", count=25)
        tasks = [
            (b, pack, i)
            for i, b in enumerate(BUCKETS)
            for pack in ("mandarin_a", "english_a", "zh_en_mix", "multilingual")
        ]
        split_batches = []
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futs = []
            for b, pack, i in tasks:
                out_file = PROMPT_BATCHES / f"b{b}_{pack}.json"
                cached = False
                if out_file.is_file() and out_file.stat().st_size > 1000:
                    try:
                        doc = json.loads(out_file.read_text())
                        if isinstance(doc.get("songs"), list) and len(doc["songs"]) >= 45:
                            print(f"[CACHE] {out_file.name}: {len(doc['songs'])} songs", flush=True)
                            cached = True
                    except Exception:
                        pass
                if cached:
                    continue
                if b >= 210:
                    split_batches.append((b, pack))
                    futs.append(pool.submit(run_sub_batch, b, pack, i, 0, schema25_path))
                    futs.append(pool.submit(run_sub_batch, b, pack, i, 1, schema25_path))
                else:
                    futs.append(pool.submit(run_batch, b, pack, i, schema_path))
            for f in futs:
                f.result()
        for b, pack in split_batches:
            p0 = json.loads((PROMPT_BATCHES / f".sub_b{b}_{pack}_p0.json").read_text())
            p1 = json.loads((PROMPT_BATCHES / f".sub_b{b}_{pack}_p1.json").read_text())
            merged = {"songs": list(p0["songs"]) + list(p1["songs"])}
            out_file = PROMPT_BATCHES / f"b{b}_{pack}.json"
            tmp = PROMPT_BATCHES / f".merge_{out_file.name}.tmp"
            tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n")
            tmp.replace(out_file)
            print(f"[MERGED] {out_file.name}: {len(merged['songs'])} songs", flush=True)
    validate_and_merge()


if __name__ == "__main__":
    main()
