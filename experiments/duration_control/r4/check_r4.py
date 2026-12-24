"""Execute gates in short-lived GPU processes, measuring teardown from the parent."""
import os
import subprocess
import sys

from r4_common import CHECKS, PROMPTS, read, save, utc


def text():
    import torch
    import duration_planner as dp
    from check_r2 import HEADER, block
    from r4_guard import R4ClockGuard, budget, inline, closing, outro
    from r4_protocol import annotate_r4_for_training, prompt_ids, strip_r4_annotations, tokenizer
    from r4_decode import rms_forward
    from yue2.modeling_yue2 import RMSNorm

    tok = tokenizer()
    panel = {p["id"]: p for p in read(PROMPTS)}
    assert len(panel) == 36
    checks = {}
    for name in ("intro", "verse", "pre-chorus", "prechorus", "chorus", "outro", "bridge", "solo"):
        parts = ("%", inline(32), " "+name+"\n")
        assert tok.encode("".join(parts)) == sum(map(tok.encode, parts), [])
    for context, extra in (("K:C\n", budget(32)), ("|\n", closing(0)), ("|\n", outro(16))):
        assert tok.encode(context+extra) == tok.encode(context)+tok.encode(extra)
    for sid, allowed, absent in (("149073-45", "chorus", "verse"), ("94091-105", "verse", "chorus")):
        p = panel[sid]
        for mode in ("base_guard_v3", "r4_guard_v2"):
            g = R4ClockGuard(64, mode, p["lyrics"])
            clock = mode != "base_guard_v3"
            for t in tok.encode(HEADER):
                assert t not in g.bans()
                g.feed(tok.decode([t]))
            assert not g.error and g.feed("%") == (inline(128) if clock else "")
            for partial in ("%", "% "):
                g.partial = partial
                assert tok.encode(" ")[0] not in g.bans()
                for prefix in ("", " "):
                    for word in (absent, absent.title()):
                        t = tok.encode(prefix+word)[0]
                        assert t in g.bans(), (sid, partial, word, tok.decode([t]))
                        checks[prefix+word] = [t, tok.decode([t])]
                    for word in (allowed, "solo", "intro", "instrumental", "interlude"):
                        assert tok.encode(prefix+word)[0] not in g.bans()
            g.feed(allowed+"\nV: Vocal\n")
            assert g.voice == "Vocal"
            for t in tok.encode("M:4/4"):
                if t in g.bans():
                    break
                g.feed(tok.decode([t]))
            else:
                raise AssertionError("M: in body")
            g.partial = "M"
            assert all(tok.encode(s)[0] in g.bans() for s in (":", ":4"))
            bypass = R4ClockGuard(64, mode, p["lyrics"], False)
            bypass.feed(HEADER)
            bypass.feed("%")
            assert tok.encode(" "+absent)[0] not in bypass.bans()
    # At 128q the first name is mid-song. At 32q the next is close, at 0q the target is END.
    raw = HEADER+"% pre-chorus\n"+block(bars="Z4")*6+"% chorus\n"+block(bars="Z4")+"% outro\n"+block(bars="Z4")
    p = dict(panel["149073-45"], target_s=64)
    ids, first, weights, types, kl = annotate_r4_for_training(prompt_ids(p, tok), raw, 64)
    assert ids[-1] == dp.ABC_END and weights[-1] == 6 and types[-1] == 3
    assert set(weights) == {0., 1., 1.5, 4., 6.}
    assert types.count(1) == len(tok.encode(" pre-chorus")) and types.count(2) == len(tok.encode(" chorus"))
    assert all((w == (1.,1.5,4.,6.)[k] if w else not k) and m == (w == 1.)
               for w, k, m in zip(weights, types, kl))
    text = tok.decode(ids[first:-1])
    assert text.endswith(closing(0)) and strip_r4_annotations(text) == raw
    vanilla, j, w, k, mask = annotate_r4_for_training(prompt_ids(p, tok, False), raw, 64, vanilla=True)
    assert not any(k) and not any(w[:j]) and all(w[j:]) and w == mask and tok.decode(vanilla[j:-1]) == raw
    torch.manual_seed(831001)
    diffs = []
    with torch.inference_mode():
        for d in (128, 2048):
            norm = RMSNorm(d).cuda().bfloat16()
            norm.weight.normal_(1, .15)
            x = torch.randn((8, 32, d), device="cuda", dtype=torch.bfloat16)
            diffs.append((norm(x)-rms_forward(norm, x)).abs().max().item())
    assert max(diffs) == 0., diffs
    return dict(round_trip=True, weights=[1, 1.5, 4, 6], mask=True, guard=True, meter=True, inverse_rounding="native bf16",
                vanilla=True, bpe=checks, max_abs_diff=max(diffs), utc=utc())


def worker(name):
    if name == "text":
        return text()
    if name == "parity":
        from r4_train_lora import parity
        return parity()
    if name == "qwen_audio":
        from r4_tag_audio import smoke
    elif name == "smoke":
        from r4_native import smoke
    else:
        raise KeyError(name)
    return smoke()


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        name = sys.argv[2]
        save(CHECKS/(name+"_worker.json"), worker(name))
    else:
        from r4_native import barrier
        barrier()
        for gate in sys.argv[1:]:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="0" if gate=="qwen_audio" else "1",
                       TRANSFORMERS_OFFLINE="0" if gate=="qwen_audio" else "1")
            result = subprocess.run([sys.executable, "-u", __file__, "worker", gate], env=env)
            release = barrier()
            result.check_returncode()
            evidence = dict(read(CHECKS/(gate+"_worker.json")), release=release, exit_code=0,
                            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CHECKS.parents[1]/"YuE", text=True).strip())
            save(CHECKS/(gate+".json"), evidence)
            print(gate, evidence, flush=True)
