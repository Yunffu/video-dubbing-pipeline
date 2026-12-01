"""配音时间预算：一条字幕的槽位到底能装下多少字的译文。

为什么单独一个模块：预算和「短段合并」是**同一条链上的两环** ——
槽位短到装不下任何配音时，光给模型一个字符上限是没用的（模型只能写出
「0 字」），必须先把太短的段与相邻段合并，合并出足够长的时间槽。

两者都在翻译之前决定，而且**离线降级后端也要用同一套口径**，
所以放在 provider 之外的公共层。

实测口径（Edge-TTS 默认语速，2026-12-01 实测若干条）：
    英文 en-US-AriaNeural     dur ≈ 1.1s + 字符数 / 17.4
    中文 zh-CN-XiaoxiaoNeural dur ≈ 0.4s + 字符数 / 4.8
也就是每条配音都有一秒多的**固定开销**（起手静音），
短句的实际语速远低于长句 —— 预算必须把这块开销扣掉。
"""
from ..contracts import SubtitleSegment

SPEAKING_MODEL = {
    "en": {"overhead": 1.1, "speed": 17.4},
    "zh": {"overhead": 0.4, "speed": 4.8},
    "ja": {"overhead": 0.5, "speed": 6.0},
    "ko": {"overhead": 0.5, "speed": 5.5},
}
DEFAULT_MODEL = {"overhead": 0.6, "speed": 6.0}

LENGTH_SAFETY = 0.9     # 安全余量：宁可短一点，也不要让配音塞不进原槽
MIN_CHARS = 4           # 再短的槽位也至少给几个字（模型写不出 0 字）


def speaking_model(target_language: str) -> dict:
    lang = (target_language or "").lower()
    for k, v in SPEAKING_MODEL.items():
        if lang.startswith(k):
            return v
    return DEFAULT_MODEL


def char_budget(segment, target_language: str) -> int:
    """这条字幕的译文能写多少字。

    公式：预算 = (槽位时长 - 固定开销) × 语速(字符/秒) × 安全系数。

    为什么要这个预算（人评 S1_02：「10 和 11 号序号，音频打架」）：
      中→英时英文天然更长。实测 S1_02 第 10 条原槽只有 **0.48 秒**，
      原文「就是說」译成 "That is to say" 要 1.5 秒 → 配音塞不进槽位，
      只能靠 atempo 硬拉（实测需要 4.25 倍速），拉不动就**两段声音叠在一起**。
      根因不是变速，是**译文没按槽位长度写**。
    """
    dur = max(float(getattr(segment, "end", 0) or 0)
              - float(getattr(segment, "start", 0) or 0), 0.0)
    m = speaking_model(target_language)
    usable = max(dur - m["overhead"], 0.0)
    return max(int(usable * m["speed"] * LENGTH_SAFETY), MIN_CHARS)


def min_dub_seconds(target_language: str) -> float:
    """最短能装下一条配音的槽位时长（固定开销 + 最少几个字）。"""
    m = speaking_model(target_language)
    return m["overhead"] + MIN_CHARS / m["speed"]


def _join_text(a: str, b: str) -> str:
    """合并两段原文：中文直接接上，拉丁文中间加空格。"""
    a = (a or "").strip()
    b = (b or "").strip()
    if not a:
        return b
    if not b:
        return a
    if any("\u4e00" <= ch <= "\u9fff" for ch in a[-1:] + b[:1]):
        return a + b
    return a + " " + b


def merge_short_segments(segments: list, target_language: str
                         ) -> tuple[list, list]:
    """把**装不下配音**的段与相邻段合并。

    人评 S1_02 原话：「10 和 11 号序号，'That is to say' 的 'say' 和
    'I start from this probability' 的 'I' 同时出现，音频打架」。
    段 10 的槽位只有 0.48 秒 —— 任何一条英文配音（哪怕 "I mean"）
    都要 1.6 秒，**物理上塞不进去**。这时光压缩译文没用，
    只能把两条并成一条、给出一个 2 秒出头的槽位。

    返回 (合并后的段, 合并组列表[{merged_index, sources:[原段号]}]）。
    """
    if not segments:
        return [], []
    need = min_dub_seconds(target_language)
    groups: list[list] = []
    i = 0
    n = len(segments)
    while i < n:
        g = [segments[i]]
        dur = float(getattr(segments[i], "end", 0) or 0) \
            - float(getattr(segments[i], "start", 0) or 0)
        # 太短就**向后**合并：短的往往是后一段的引子
        # （S1_02：「就是說」0.48 秒，是「我從這樣這概率開始」的引子，
        #  并到前面那句会变成语义错位的「我們家也有這種情況 就是說」）。
        while dur < need and i + 1 < n:
            i += 1
            g.append(segments[i])
            dur = float(getattr(g[-1], "end", 0) or 0) \
                - float(getattr(g[0], "start", 0) or 0)
        groups.append(g)
        i += 1
    merged, mapping = [], []
    for g in groups:
        first = g[0]
        if len(g) == 1:
            merged.append(first)
            continue
        text = first.text
        for s in g[1:]:
            text = _join_text(text, s.text)
        merged.append(SubtitleSegment(index=first.index, start=first.start,
                                       end=g[-1].end, text=text,
                                       speaker=first.speaker))
        mapping.append({"merged_index": first.index,
                        "sources": [s.index for s in g]})
    return merged, mapping
