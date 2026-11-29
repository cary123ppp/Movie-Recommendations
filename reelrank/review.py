"""Script check (文案体检): stats + DeepSeek suggestions, written next to the script. Never edits the script."""
import re
from pathlib import Path
from . import llm, planner

WPS = 2.6      # narration speed, words per second (ElevenLabs narrator pace)

SYS = """你是一个百万粉丝级别的英文电影排行短视频（YouTube Shorts / TikTok）的文案总监。请按下面这些"爆款写法"给作者的英文文案提修改建议：
1. 开头钩子：第一句就要给出承诺或冲突（例如 "These 4 war movies feel so real, they're hard to watch."），不要铺垫。
2. 每部电影的结构：编号+片名 → 一句卖点 → 真实事件/具体数字 → 一句情绪升华收尾。
3. 句子要短：一句最好不超过 12 个词，适合一屏字幕；长句拆短。
4. 具体胜过抽象：用数字、地名、时间（"6 men vs 400 attackers"、"one hour became all night"），少用 "amazing / intense / great" 这类空词。
5. 画面感：每句话最好能对应一个镜头（"a helicopter goes down"），方便剪辑配画面。
6. 节奏递进：越靠近第 1 名越燃，第 1 名要有最强的情绪落点。
7. 结尾：一句引发评论的问题。
规则：不要重写整篇；只针对具体句子给出"原句 → 建议改法 + 原因"，建议改法要是英文；整体评价和理由用中文。
输出 JSON：{"overall": str, "score": int(0-100), "hook": str, "films": [{"title": str, "verdict": str, "suggestions": [{"original": str, "better": str, "why": str}]}], "outro": str}"""


def stats(data):
    rows = []
    for part, text in [("开场", data["hook"].get("vo", ""))] + [(f"#{f['rank']} {f['title']}", f["vo"]) for f in data["films"]] + [("结尾", data["outro"].get("vo", ""))]:
        sents = [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]
        words = len(text.split()); longest = max((len(s.split()) for s in sents), default=0)
        rows.append(dict(part=part, words=words, secs=words / WPS, longest=longest, numbers=bool(re.search(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand)\b", text, re.I))))
    return rows


def review(cfg, script_path):
    text = Path(script_path).read_text(encoding="utf-8")
    data = planner.parse_script(cfg, text)
    st = stats(data); total = sum(r["secs"] for r in st)
    res = llm.chat_json(cfg, SYS, "作者的文案：\n\n" + text, temperature=0.4)
    out = [f"# 文案体检：{Path(script_path).name}\n", f"**综合评分：{res.get('score', '-')} / 100**　　预计时长约 **{total:.0f} 秒**（按每秒 {WPS} 个词估算）\n",
           f"{res.get('overall', '')}\n", "## 数据\n", "| 段落 | 词数 | 约几秒 | 最长一句（词） | 有具体数字 |", "|---|---|---|---|---|"]
    for r in st:
        warn = " ⚠️" if r["longest"] > 16 else ""
        out.append(f"| {r['part']} | {r['words']} | {r['secs']:.0f} | {r['longest']}{warn} | {'✓' if r['numbers'] else '—'} |")
    if total > 180: out.append("\n> ⚠️ 预计超过 3 分钟，建议删减。")
    if total < 55: out.append("\n> ⚠️ 不到 1 分钟，内容可能偏少。")
    out += ["\n## 开场钩子\n", res.get("hook", "")]
    for f in res.get("films", []):
        out += [f"\n## {f.get('title', '')}\n", f.get("verdict", "")]
        for sgt in f.get("suggestions", []):
            out += [f"\n- 原句：*{sgt.get('original', '')}*", f"  - 建议：**{sgt.get('better', '')}**", f"  - 原因：{sgt.get('why', '')}"]
    out += ["\n## 结尾\n", res.get("outro", ""), "\n---\n这些只是建议，程序不会修改你的原文。想采纳哪条，自己改进 txt 里再运行 plan。"]
    dest = Path(script_path).with_suffix(".review.md")
    dest.write_text("\n".join(out), encoding="utf-8")
    return dest, res.get("score")
