#!/usr/bin/env python3
"""译文质量的两条**可量化口径**（TODO #13 术语一致性 / #14 翻译腔）。

为什么要有这个：
  人评两次都提到「同一个词前后不一样」（术语拼接感）和「翻译腔明显」，
  但这两件事一直只有人能说 → **没法当门禁、没法复现、没法进回归**。
  本脚本把它们做成**可复算的代理指标**：先出基线，不进 QA 门禁（等攒够样本再定）。

两个口径：
  ① 术语一致性（#13）：同一术语在全文出现**多个译法**。
     - 有术语表的方向（en→zh，`assets/glossary.json`）：**严格口径** ——
       术语表给了标准译法，译文没用标准译法就是不一致；
     - 没有术语表的方向（zh→en）：**启发式口径** —— 同一中文术语的各次出现，
       若对应英文里**不共享任何实词**，判为「疑似多种译法」，并把两处原文/译文列出来。
       启发式只报「疑似」，不当结论。
  ② 翻译腔代理指标（#14）：被动语态占比 / 直译连接词占比 / 机构化名词密度。
     英文与中文各有一套词表（中文用公文腔连接词 + 被字句 + 「化/性/度」抽象名词）。

⚠ **这些是代理指标，不等于人评，也不等于模型效果。**
   它们的作用是「把不可说的变成可复算的」，不是「替人眼打分」。

用法:
    python scripts/translation_quality.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "translation_quality"
SCEN_DIR = ROOT / "results" / "scenarios"
GLOSSARY = ROOT / "assets" / "glossary.json"

# —— 英文侧
BE_FORMS = {"am", "is", "are", "was", "were", "be", "been", "being"}
IRREG_PART = {"known", "shown", "made", "done", "seen", "given", "taken", "held",
              "built", "written", "spoken", "chosen", "driven", "brought", "sent",
              "kept", "left", "found", "told", "become", "born"}
EN_CONNECTIVES = [
    "in order to", "so as to", "with the aim of", "in an effort to",
    "due to the fact that", "at the same time", "in addition", "as well as",
    "it is necessary to", "there is no doubt that", "on the basis of",
    "a number of", "the level of", "the process of", "the reason why",
    "it can be said that", "plays an important role", "carry out", "put forward",
    "conduct", "implement", "enhance", "promote", "further improve",
    "means of", "the way to", "the problem of",
]
EN_NOM_SUFFIX = ("tion", "sion", "ment", "ance", "ence", "ity", "ness", "ization")
EN_STOP = {"the", "and", "that", "this", "with", "from", "have", "has", "was",
           "were", "been", "they", "their", "there", "here", "what", "when",
           "which", "about", "into", "would", "could", "should", "after",
           "before", "because", "while", "just", "also", "very", "more",
           "most", "such", "than", "then", "them", "these", "those", "some"}

# —— 中文侧
ZH_CONNECTIVES = [
    "因此", "从而", "以便", "与此同时", "在此基础上", "在此基础之上",
    "针对", "综上", "总体而言", "通过", "对于", "关于", "进行", "开展",
    "加强", "确保", "实现", "推进", "形成", "构建", "完善", "优化",
    "一方面", "另一方面", "也就是说", "换句话说", "众所周知",
]
ZH_PASSIVE = ["被", "受到", "遭到", "得以", "加以", "予以", "被授予", "被要求"]
ZH_NOM_RE = re.compile(r"[一-鿿]{1,3}(化|性|度|机制|体系|模式|机制)")
ZH_STOP_CHARS = set("的了是在和与也就都而及其之或对于把被让使得有没不很吗呢啊吧")
# 出现在词里就说明它是切碎的片段（"在表演" 里的 "在表"），不是术语
ZH_FUNC_CHARS = set("的了是在和与也就都而及其之或对于把被让使得有没不很吗呢啊吧上中下里个这那有将把从向到为以之其")


def is_cjk(text: str) -> bool:
    return bool(re.search(r"[一-鿿]", text or ""))


# ——————————————————————— ② 翻译腔代理指标 ———————————————————————

def en_translationese(text: str) -> dict:
    low = text.lower()
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", low)
    n_words = len(words)
    passive = 0
    for i, w in enumerate(words[:-1]):
        if w in BE_FORMS and words[i + 1] not in BE_FORMS:
            nxt = words[i + 1]
            if nxt.endswith("ed") or nxt in IRREG_PART:
                passive += 1
    conn = sum(low.count(c) for c in EN_CONNECTIVES)
    nom = sum(1 for w in words if w.endswith(EN_NOM_SUFFIX) and len(w) > 5)
    return {
        "words": n_words,
        "passive_hits": passive,
        "passive_ratio": round(passive / n_words, 5) if n_words else 0.0,
        "connective_hits": conn,
        "connective_per_1k_words": round(conn / n_words * 1000, 2) if n_words else 0.0,
        "nominalization_hits": nom,
        "nominalization_per_100_words": round(nom / n_words * 100, 2) if n_words else 0.0,
    }


def zh_translationese(text: str) -> dict:
    n_chars = len(re.findall(r"[一-鿿]", text))
    passive = sum(text.count(p) for p in ZH_PASSIVE)
    conn = sum(text.count(c) for c in ZH_CONNECTIVES)
    nom = len(ZH_NOM_RE.findall(text))
    return {
        "chars": n_chars,
        "passive_hits": passive,
        "passive_per_100_chars": round(passive / n_chars * 100, 2) if n_chars else 0.0,
        "connective_hits": conn,
        "connective_per_100_chars": round(conn / n_chars * 100, 2) if n_chars else 0.0,
        "nominalization_hits": nom,
        "nominalization_per_100_chars": round(nom / n_chars * 100, 2) if n_chars else 0.0,
    }


# ——————————————————————— ① 术语一致性 ———————————————————————

def zh_terms(segments: list[dict], min_len: int = 2, max_len: int = 4) -> dict:
    """从中文原文里抽「重复出现的术语」：出现 ≥2 次、长度 2~4 字、非停用词。"""
    occ: dict[str, list[int]] = {}
    for s in segments:
        src = s.get("src") or ""
        if not is_cjk(src):
            continue
        chars = re.sub(r"[^一-鿿]", "", src)
        for n in range(min_len, max_len + 1):
            for i in range(len(chars) - n + 1):
                t = chars[i:i + n]
                if t in ZH_STOP_CHARS or len(set(t)) == 1:
                    continue
                # 含虚词 → 是切碎的片段（"在表演" / "了這個"），不是术语
                if any(ch in ZH_FUNC_CHARS for ch in t):
                    continue
                occ.setdefault(t, [])
                if s.get("index") not in occ[t]:
                    occ[t].append(s.get("index"))
    return {t: idx for t, idx in occ.items() if len(idx) >= 2}


def content_words(text: str) -> set:
    if is_cjk(text):
        return set()
    # 3 字起步：术语常常是 "dad"/"CEO" 这种短词，滤掉它们会把一致判成不一致
    return {w for w in re.findall(r"[a-z]+", text.lower())
            if len(w) >= 3 and w not in EN_STOP}


def check_terminology_en2zh(segments, glossary) -> list[dict]:
    """严格口径：术语表给了标准译法，译文没用就是不一致。"""
    out = []
    for term_en, term_zh in glossary.items():
        hits = []
        for s in segments:
            src = (s.get("src") or "")
            tgt = (s.get("tgt") or "")
            if term_en.lower() in src.lower():
                variant = term_zh if term_zh in tgt else None
                hits.append({"index": s.get("index"), "src": src,
                             "tgt": tgt, "canonical": term_zh,
                             "used_canonical": variant is not None})
        if len(hits) >= 2:
            bad = [h for h in hits if not h["used_canonical"]]
            if bad:
                out.append({"term": term_en, "canonical": term_zh, "kind": "glossary",
                            "occurrences": len(hits), "inconsistent": len(bad),
                            "items": bad})
    return out


def check_terminology_zh2en(segments) -> list[dict]:
    """启发式口径：同一中文术语的各次英文译法若不共享任何实词 → 疑似多种译法。"""
    out = []
    segs = [s for s in segments if is_cjk(s.get("src") or "")]
    for term, idxs in zh_terms(segs).items():
        items = []
        sets = []
        for s in segs:
            if s.get("index") in idxs:
                tgt = s.get("tgt") or ""
                sets.append(content_words(tgt))
                items.append({"index": s.get("index"), "src": s.get("src"),
                              "tgt": tgt})
        if len(items) < 2:
            continue
        shared = set.intersection(*sets) if sets else set()
        if shared:
            continue
        out.append({"term": term, "kind": "heuristic", "occurrences": len(items),
                    "inconsistent": len(items), "items": items})
    return out


# ——————————————————————— 主流程 ———————————————————————

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    glossary = {}
    if GLOSSARY.is_file():
        glossary = json.loads(GLOSSARY.read_text(encoding="utf-8"))

    baseline_rows = []
    term_items = []
    for run_file in sorted(SCEN_DIR.glob("*/run.json")):
        sid = run_file.parent.name
        run = json.loads(run_file.read_text(encoding="utf-8"))
        segs = run.get("segments") or []
        if not segs:
            continue
        tgt_lang = run.get("tgt_lang") or ""
        joined = " ".join((s.get("tgt") or "") for s in segs)
        if is_cjk(joined):
            m = zh_translationese(joined)
        else:
            m = en_translationese(joined)
        baseline_rows.append({"scenario": sid, "src_lang": run.get("src_lang"),
                              "tgt_lang": tgt_lang, "segments": len(segs), **m})

        # 术语一致性
        if tgt_lang == "zh" and glossary:
            found = check_terminology_en2zh(segs, glossary)
        elif tgt_lang == "en":
            found = check_terminology_zh2en(segs)
        else:
            found = []
        for f in found:
            term_items.append({"scenario": sid, **f})

    (OUT_DIR / "baseline.json").write_text(
        json.dumps({"rows": baseline_rows,
                    "terminology": term_items,
                    "note": "代理指标，不等于人评，也不等于模型效果"},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT_DIR / "baseline.md").write_text(render_baseline(baseline_rows), encoding="utf-8")
    (OUT_DIR / "terminology.md").write_text(render_terms(term_items), encoding="utf-8")
    print(f"写出 {OUT_DIR}/baseline.md / terminology.md"
          f"（{len(baseline_rows)} 个场景，术语命中 {len(term_items)} 组）")


def render_baseline(rows) -> str:
    L = ["# 翻译腔代理指标基线（TODO #14）", "",
         "> ⚠ **这是代理指标，不等于人评，也不等于模型效果。**",
         "> 它只回答「这一版的译文在几个可测维度上长什么样」，不回答「翻得好不好」。",
         "> 口径：被动语态占比 / 直译连接词占比 / 机构化名词密度（中文侧换成被字句 / 公文腔连接词 / 抽象名词密度）。",
         "> 数据源：各场景 `run.json` 的 `segments`（src=原文，tgt=译文）。", ""]
    if not rows:
        L.append("（没有可分析的 run.json）")
        return "\n".join(L) + "\n"
    L.append("## 英文目标语场景")
    L.append("")
    L.append("| 场景 | 段数 | 词数 | 被动语态占比 | 直译连接词 / 千词 | 机构化名词 / 百词 |")
    L.append("|---|---|---|---|---|---|")
    for r in rows:
        if "words" not in r:
            continue
        L.append(f"| {r['scenario']} | {r['segments']} | {r['words']} | "
                 f"{r['passive_ratio']:.2%} | {r['connective_per_1k_words']} | "
                 f"{r['nominalization_per_100_words']} |")
    L.append("")
    L.append("## 中文目标语场景")
    L.append("")
    L.append("| 场景 | 段数 | 字数 | 被字句 / 百字 | 公文腔连接词 / 百字 | 抽象名词 / 百字 |")
    L.append("|---|---|---|---|---|---|")
    for r in rows:
        if "chars" not in r:
            continue
        L.append(f"| {r['scenario']} | {r['segments']} | {r['chars']} | "
                 f"{r['passive_per_100_chars']} | {r['connective_per_100_chars']} | "
                 f"{r['nominalization_per_100_chars']} |")
    L.append("")
    L.append("## 怎么用这组数")
    L.append("")
    L.append("- **基线，不是评分**：先记下这一版的数，之后每次改提示词/模型再跑一遍，"
             "看这三个维度有没有漂 —— 漂了就是回归信号。")
    L.append("- **不设阈值**：样本只有 4 个场景，阈值会把自己骗了（见 `docs/notes/18` 的同一条纪律）。")
    L.append("- 要进 QA 门禁，得先攒够样本 + 拿人评分做校准（人评里「翻译腔」这条维度的分数）。")
    return "\n".join(L) + "\n"


def render_terms(items) -> str:
    L = ["# 术语一致性检查（TODO #13）", "",
         "> 两套口径：**严格**（en→zh，有术语表 `assets/glossary.json`）与"
         "**启发式**（zh→en，无术语表）。",
         "> 启发式只报「疑似」，不当结论；严格口径是命中即不一致。", ""]
    if not items:
        L.append("## 本轮结果：未发现术语不一致")
        L.append("")
        L.append("（要么没有重复术语，要么各次译法共享实词 → 判为一致）")
        return "\n".join(L) + "\n"
    L.append("| 场景 | 术语 | 口径 | 出现次数 | 判为不一致 |")
    L.append("|---|---|---|---|---|")
    for it in items:
        L.append(f"| {it['scenario']} | {it['term']} | {it['kind']} | "
                 f"{it['occurrences']} | {it['inconsistent']} |")
    L.append("")
    for it in items:
        L.append(f"## {it['scenario']}｜{it['term']}（{it['kind']}）")
        L.append("")
        if it["kind"] == "glossary":
            L.append(f"术语表标准译法：**{it['canonical']}**")
            L.append("")
        L.append("| 段号 | 原文 | 译文 |")
        L.append("|---|---|---|")
        for h in it["items"]:
            L.append(f"| {h['index']} | {h['src'][:40]} | {h['tgt'][:60]} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
