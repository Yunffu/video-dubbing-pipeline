"""ASR 后处理：把「识别出来的字」收拾成「能直接上字幕、也能直接喂给翻译层的文本」。

为什么要有这一层 —— 都是端到端实跑里真实看见的 badcase（`docs/notes/15-技术报告.md` §5）：

1. **同音错字会传导到最终译文**（这是最要紧的一条）：
   S1_02 源音频「当晚，《都挺好》在表演奖方面收获颇丰」被识别成
   「當晚,都聽好在表演內講像方面收穫破風」→ 翻译层拿到的就是错字，
   英文成品变成 "the awards for performance and likeness swept the board"（语义全错）。
   → ASR 错字不是「识别环节的小瑕疵」，它会一路污染到成片。
2. **标点不统一**：ASR 给 ASCII `,` `.`，中文字幕该用「，」「。」
   （半角逗号 + 全角句号混排，排版上就是脏的）。
3. **汉字之间的空格**：中文不需要词间空格。

**简繁问题为什么不在这层解决**（实测结论，别重复造轮子）：
   ASR 对普通话素材输出繁体（正陽門外…）。加「请使用简体中文」提示词能改，
   但段数从 13 掉到 7/9（断句变差），beam=5 也救不回来且更慢；
   而繁体 ASR 文本对最终成片几乎无影响（翻译层照样译对，TTS 念的是译文不是 ASR 文本）。
   → **不改解码，也不引简繁转换依赖**；这一层只修真正影响成片的东西。

设计约束：
- 纠错规则用**正则 + 上下文**，不做裸短语替换 —— 「都听好」在「你们都听好了」里是对的，
  裸替换会把正确文本改坏；静默的质量倒退比错字本身更糟。
- 每条规则都带 `reason`，命中数写进 `stat.extra`，让「这行被改过」可追溯、可复查。
"""
import json
import re
from pathlib import Path

# 中文标点：ASR 给的半角 → 字幕该用的全角
_CN_PUNCT = {
    ",": "，",
    ".": "。",
    "?": "？",
    "!": "！",
    ":": "：",
    ";": "；",
    "(": "（",
    ")": "）",
}

# 英文语境：全角 → 半角
_EN_PUNCT = {
    "，": ",",
    "。": ".",
    "？": "?",
    "！": "!",
    "：": ":",
    "；": ";",
    "（": "(",
    "）": ")",
}


def normalize_punct(text: str, lang: str = "zh") -> tuple[str, int]:
    """标点归一：中文用全角，英文用半角。返回 (文本, 改动处数)。"""
    if not text:
        return text, 0
    zh = lang.lower().startswith("zh")
    table = _CN_PUNCT if zh else _EN_PUNCT
    out, n = [], 0
    for i, ch in enumerate(text):
        rep = table.get(ch)
        if rep is None:
            out.append(ch)
            continue
        if zh and ch == ".":
            prev = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if prev.isdigit() and nxt.isdigit():
                out.append(ch)          # 3.14 —— 小数点
                continue
            if prev.isascii() and prev.isalpha():
                out.append(ch)          # Mr. Smith / e.g. —— 英文缩写点
                continue
        out.append(rep)
        n += 1
    return "".join(out), n


def strip_cjk_spaces(text: str, lang: str = "zh") -> str:
    """去掉**两个汉字之间**的空格；英文/数字之间的空格保留（那里是词边界）。"""
    if not text or not lang.lower().startswith("zh"):
        return text
    out = text
    while True:
        new = re.sub(r"([一-鿿])\s+([一-鿿])", r"\1\2", out)
        if new == out:
            return new
        out = new


def compile_rules(rules) -> list:
    """把规则表编译成 (compiled_regex, replace, reason, id)。

    规则格式：{"id": ..., "pattern": ..., "replace": ..., "reason": ...}
    编译不了的规则**跳过**（不炸整条链路），并在返回里标明。
    """
    out = []
    for r in rules or []:
        if not isinstance(r, dict):
            continue
        pat = r.get("pattern")
        if not pat:
            continue
        try:
            out.append((re.compile(pat), str(r.get("replace", "")),
                        str(r.get("reason", "")), str(r.get("id", ""))))
        except re.error:
            continue
    return out


def load_corrections(path) -> list:
    """读纠错规则表；不存在或格式不对都返回空表（不炸整条链路）。"""
    if not path:
        return []
    p = Path(path)
    if not p.is_file():
        return []
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(d, dict):
        d = d.get("rules") or []
    if not isinstance(d, list):
        return []
    return [r for r in d if isinstance(r, dict) and r.get("pattern")]


def apply_corrections(text: str, rules) -> tuple[str, list]:
    """按规则表做正则替换。返回 (文本, 命中记录 [(id, 原, 新, 处数, reason)])。"""
    if not text:
        return text, []
    hits = []
    for rx, rep, reason, rid in compile_rules(rules):
        new, cnt = rx.subn(rep, text)
        if cnt:
            hits.append((rid, rx.pattern, rep, cnt, reason))
            text = new
    return text, hits


def normalize_text(text: str, lang: str = "zh", rules=None) -> tuple[str, dict]:
    """统一入口：纠错 → 标点 → 去汉字间空格。返回 (文本, 记账信息)。"""
    info = {"corrections": [], "punct_changed": 0, "spaces_removed": 0}
    out = text or ""
    if rules:
        out, hits = apply_corrections(out, rules)
        info["corrections"] = hits
    out, n = normalize_punct(out, lang)
    info["punct_changed"] = n
    stripped = strip_cjk_spaces(out, lang)
    info["spaces_removed"] = len(out) - len(stripped)
    return stripped, info
