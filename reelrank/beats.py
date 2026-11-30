"""Sentence moods and dramatic pauses: drive cut speed and let the film breathe.

mood per sentence:  action (fast cuts) | info (medium) | tension (slow) | emotion (slowest)
pause_after:        sentences after which the narration stops for a moment so the film sound plays alone
"""
import json, re
from pathlib import Path
from . import llm

RUN = {"action": 1.7, "info": 2.4, "tension": 3.0, "emotion": 3.4}   # seconds per continuous trailer stretch (keeps its own cuts)
CUT = RUN
PAUSE = 2.4          # seconds of film-only sound when the narration stops

SYS = """You are the editor of a fast movie-ranking video. For each narration sentence decide how the picture should be cut
and where the narration should pause so the film's own sound (explosions, gunfire, music) can hit on its own.
mood: "action" (violence, chaos, numbers, punchlines -> fast cuts), "info" (setup, facts, names -> medium),
"tension" (dread, waiting, sniper duels -> slow, held shots), "emotion" (sacrifice, loss, meaning -> slowest).
pause_after: true only for 0-1 sentence per film where a beat of silence lands hardest (usually right after a punchline or
right before the payoff). Never pause after the first sentence ("Number X") or the title sentence. Return JSON only."""


def heuristic(sentences):
    moods, pauses = [], []
    for i, s in enumerate(sentences):
        w = s.lower(); n = len(s.split()) if " " in s.strip() else len(s) // 3       # Chinese: ~3 characters per English word
        if re.search(r"死|牺牲|回家|代价|兄弟|母亲|值得|\b(die|died|death|lost|sacrifice|home|cost|brother|mother|love|never came back|worth)\b", w): m = "emotion"
        elif re.search(r"等待|寂静|沉默|狙击|潜伏|\b(wait|silence|sniper|watch|alone|dark|slowly|hunt)\b", w): m = "tension"
        elif re.search(r"\d|[一二三四五六七八九十百千万]+[个名架人]|爆|炸|枪|战|杀|攻|围|冲|\b(explod|fire|fight|battle|war|kill|attack|raid|chaos|surround|storm|guns?|bomb)\w*", w) or n <= 4: m = "action"
        else: m = "info"
        moods.append(m)
    # one pause per film: after the first short punchline in the second half
    for i in range(len(sentences) // 2, len(sentences) - 1):
        n = len(sentences[i].split()) if " " in sentences[i].strip() else len(sentences[i]) // 3
        if n <= 5 and i >= 2: pauses.append(i + 1); break
    return moods, pauses


def annotate(cfg, ep, sentences_of, cache_dir):
    """Fills f['_moods'] (per sentence) and f['_pauses'] (1-based 'after sentence' indices)."""
    cache = Path(cache_dir) / "beats.json"; memo = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    for f in ep["films"]:
        sents = sentences_of(f["vo"]); key = f["vo"]
        if f.get("moods") and len(f["moods"]) == len(sents):
            moods = [m if m in CUT else "info" for m in f["moods"]]; pauses = list(f.get("pause_after") or [])
        elif key in memo:
            moods, pauses = memo[key]
        elif cfg.get("deepseek_key"):
            try:
                user = f"Film: {f['title']}\nSentences:\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sents)) + \
                       '\n\nJSON: {"beats": [{"n": int, "mood": str, "pause_after": bool}]}'
                res = llm.chat_json(cfg, SYS, user, temperature=0.2).get("beats") or []
                by = {int(b.get("n", 0)): b for b in res}
                moods = [by.get(i + 1, {}).get("mood", "info") for i in range(len(sents))]
                moods = [m if m in CUT else "info" for m in moods]
                pauses = [i + 1 for i in range(2, len(sents) - 1) if by.get(i + 1, {}).get("pause_after")][:1]
            except SystemExit: raise
            except Exception as e:
                print("  (beat tagging fell back to rules:", e, ")"); moods, pauses = heuristic(sents)
            memo[key] = [moods, pauses]
        else:
            moods, pauses = heuristic(sents)
        given = "pause_after" in f and f["pause_after"] is not None
        if given: pauses = [int(k) for k in f["pause_after"]]               # list, or {sentence: seconds}
        pauses = [p for p in pauses if 1 <= p < len(sents)]
        if given or f.get("edit"): f["_moods"], f["_pauses"] = moods, pauses; continue     # the editor decided: no automatic extras
        if not pauses and not f.get("_orig") and len(sents) >= 4:
            pauses = heuristic(sents)[1] or [len(sents) // 2 + 1]           # every film gets at least one moment of pure film sound
        if len(pauses) == 1 and len(sents) >= 7 and not f.get("_orig"):           # long narration: a second breath
            k = pauses[0]; cand = [i for i in range(2, len(sents)) if abs(i - k) >= 3]
            if cand: pauses = sorted(pauses + [min(cand, key=lambda i: abs(i - (len(sents) * 2) // 3))])
        f["_moods"], f["_pauses"] = moods, pauses
    cache.parent.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(memo, ensure_ascii=False, indent=1), encoding="utf-8")
