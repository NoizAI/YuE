#!/usr/bin/env python3
"""One-command CLI for YuE2 Guard-v9/v9-Flex & R12 Guard-v12/v12-Flex duration control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from yue2.duration_control import (  # noqa: E402
    generate_song_with_duration,
    plan_with_duration,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "base_guard_v9_flex",
            "base_guard_v9",
            "r12_guard_v12_flex",
            "r12_guard_v12",
            "lora_guard_v9",
            "nat_clean",
            "base_guard_v8",
            "lora_guard_v8",
        ),
        default="base_guard_v9_flex",
        help="base_guard_v9_flex (default, zero-training Guard-v9-Flex ±5%%/10s + Bo4), "
             "base_guard_v9 (strict Guard-v9 + Bo4), "
             "r12_guard_v12_flex / r12_guard_v12 (clocked R12 LoRA, strict N=1 default), "
             "lora_guard_v9 (legacy R10-C Top-16 Attn LoRA + conditional Bo2), "
             "nat_clean, or legacy *_guard_v8 aliases.",
    )
    parser.add_argument("--target-s", type=float, required=True, help="Target song duration in seconds.")
    parser.add_argument("--style", type=str, required=True, help="Style/tag prompt string.")
    lyrics_group = parser.add_mutually_exclusive_group(required=True)
    lyrics_group.add_argument("--lyrics", type=str, help="Inline lyrics text.")
    lyrics_group.add_argument("--lyrics-file", type=Path, help="Path to UTF-8 lyrics text file.")
    parser.add_argument(
        "--candidates",
        type=int,
        default=None,
        help="Stage-1 ABC draws (default: 4 for base_guard_v9*, 1 for r12_*/lora_guard_v9/nat_clean).",
    )
    parser.add_argument(
        "--no-conditional-bo2",
        action="store_true",
        help="Disable automatic conditional Bo2 retry when using legacy lora_guard_v9 with 1 draw.",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Shorthand ('r12d' default for r12_*, 'r12c', 'r10c' default for lora_guard_v9), "
             "local LoRA adapter directory, or Hugging Face repo ID.",
    )
    parser.add_argument("--model", type=str, default="m-a-p/YuE2-3B", help="Base YuE2 model ID or local path.")
    parser.add_argument("--vae", type=str, default="m-a-p/YuE2-Vae", help="YuE2 VAE model ID or local path.")
    parser.add_argument("--seed", type=int, default=831001, help="Base deterministic RNG seed.")
    parser.add_argument("--no-t4", action="store_true", help="Disable Stage-2 T4 semantic frame window.")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Run Stage-1 ABC planning only and write score.abc + plan_summary.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output .flac/.wav file (or directory for full artifacts / --plan-only).",
    )
    parser.add_argument("--memory-budget-gib", type=float, default=24.0, help="GPU memory budget in GiB.")
    parser.add_argument("--backend", choices=("torch", "torch-eager"), default="torch")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-verify-hashes", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from yue2.pipeline import YuE2Pipeline

    lyrics = args.lyrics if args.lyrics is not None else args.lyrics_file.read_text(encoding="utf-8")
    pipe = YuE2Pipeline.from_pretrained(
        args.model,
        vae=args.vae,
        backend=args.backend,
        memory_budget_gib=args.memory_budget_gib,
        local_files_only=args.local_files_only,
        verify_hashes=not args.no_verify_hashes,
    )
    try:
        if args.plan_only:
            plan_res = plan_with_duration(
                pipe,
                args.style,
                lyrics,
                args.target_s,
                mode=args.mode,
                adapter_path=args.adapter,
                num_candidates=args.candidates,
                conditional_bo2=False if args.no_conditional_bo2 else None,
                seed=args.seed,
            )
            out_dir = args.output
            out_dir.mkdir(parents=True, exist_ok=True)
            if plan_res.plan.abc:
                (out_dir / "score.abc").write_text(plan_res.plan.abc, encoding="utf-8")
            summary = {
                "mode": plan_res.mode,
                "target_s": plan_res.target_s,
                "t_abc_s": plan_res.t_abc_s,
                "bpm": plan_res.bpm,
                "bpm_polished": plan_res.bpm_polished,
                "abc_valid": plan_res.abc_valid,
                "score": plan_res.score,
                "end_reason": plan_res.diagnostics.get("end_reason"),
                "outro_source": plan_res.diagnostics.get("outro_source"),
                "vocal_motif_1bar_max": plan_res.diagnostics.get("vocal_motif_1bar_max"),
                "vocal_motif_2bar_max": plan_res.diagnostics.get("vocal_motif_2bar_max"),
                "bo2_retried": bool(plan_res.diagnostics.get("bo2_retried", False)),
                "num_candidates": len(plan_res.candidates),
                "output": str(out_dir),
            }
            (out_dir / "plan_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(json.dumps(summary, ensure_ascii=False))
            return 0 if plan_res.abc_valid else 1

        song, plan_res, t4_meta = generate_song_with_duration(
            pipe,
            args.style,
            lyrics,
            args.target_s,
            mode=args.mode,
            adapter_path=args.adapter,
            num_candidates=args.candidates,
            conditional_bo2=False if args.no_conditional_bo2 else None,
            seed=args.seed,
            t4=not args.no_t4,
        )
        out = args.output
        if out.suffix.lower() in {".flac", ".wav"}:
            saved = song.save(out)
        else:
            song.save_artifacts(out)
            saved = str(out / "audio.flac")
        summary = {
            "mode": plan_res.mode,
            "target_s": plan_res.target_s,
            "t_abc_s": plan_res.t_abc_s,
            "audio_s": round(len(song.audio) / song.sample_rate, 3),
            "bpm": plan_res.bpm,
            "bpm_polished": plan_res.bpm_polished,
            "end_reason": plan_res.diagnostics.get("end_reason"),
            "outro_source": plan_res.diagnostics.get("outro_source"),
            "vocal_motif_1bar_max": plan_res.diagnostics.get("vocal_motif_1bar_max"),
            "vocal_motif_2bar_max": plan_res.diagnostics.get("vocal_motif_2bar_max"),
            "bo2_retried": bool(plan_res.diagnostics.get("bo2_retried", False)),
            "t4_end_reason": t4_meta["end_reason"] if t4_meta else None,
            "fadeout_applied": bool(t4_meta.get("fadeout_applied", False)) if t4_meta else False,
            "num_candidates": len(plan_res.candidates),
            "output": saved,
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    finally:
        pipe.close()


if __name__ == "__main__":
    raise SystemExit(main())
