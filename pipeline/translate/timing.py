"""配音时间预算：一条字幕的槽位到底能装下多少字的译文。

为什么单独一个模块：预算和「短段合并」是**同一条链上的两环** ——
槽位短到装不下任何配音时，光给模型一个字符上限是没用的（模型只能写出
「0 字」），必须先把太短的段与相邻段合并，合并出足够长的时间槽。

两者都在翻译之前决定，而且**离线降级后端也要用同一套口径**，
所以放在 provider 之外的公共层。

实测口径（Edge-TTS 默认语速，**2026-12-01 用真实成片的 TTS 音频重新标定**）：
    英文 en-US-AriaNeural     dur ≈ 1.4s + 字符数 / 17.0   （21 段实测拟合）
    中文 zh-CN-XiaoxiaoNeural dur ≈ 0.8s + 字符数 / 4.7    （10 段实测拟合）
也就是每条配音都有一秒多的**固定开销**（起手静音），
短句的实际语速远低于长句 —— 预算必须把这块开销扣掉。

**为什么重新标定**（人评第四轮 S1_02：「音频打架」复发）：
  旧口径（1.1s + 字符数/17.4）是「凭几条短句估的」，
  对**长句偏乐观**：实测拟合是 1.13s + 字符数/17.04，残差 p90 达 **+0.29s**
  （最坏 +0.48s，出现在 "Over 90% of people say" 这种**数字被念成单词**的句子上）。
  于是「按旧口径算出来刚好塞得进」的译文，实际需要 1.31 倍速 → 装不下 →
  串音。**误差是绝对值（秒），不是比例**，所以必须靠加大 overhead 吸收。
  现在 overhead 取「拟合截距 + 残差 p90」，speed 取拟合速度：
  英文 1.13+0.29 ≈ 1.4s、中文 0.57+0.23 ≈ 0.8s。
"""
from ..contracts import SubtitleSegment

SPEAKING_MODEL = {
    "en": {"overhead": 1.4, "speed": 17.0},
    "zh": {"overhead": 0.8, "speed": 4.7},
    "ja": {"overhead": 0.5, "speed": 6.0},   # 无实测样本，保持原值
    "ko": {"overhead": 0.5, "speed": 5.5},   # 无实测样本，保持原值
}
DEFAULT_MODEL = {"overhead": 0.6, "speed": 6.0}

LENGTH_SAFETY = 0.9     # 安全余量：宁可短一点，也不要让配音塞不进原槽
MIN_CHARS = 4           # 再短的槽位也至少给几个字（模型写不出 0 字）

# 变速余量：字符预算**直接由变速上限反推**，而不是拍一个系数。
#
# 为什么（人评第三轮 S1_03：break 4→3、style 4→3、overall 4→3）：
#   旧口径 budget = (槽位 - 起手开销) × 语速 × 0.9 —— 完全没考虑
#   compose 那边的**变速余量**。1.9s 的槽位只给 12 个英文字符，
#   模型写不下完整的句子 → 只能交出 "Ask you" 这种残句 → 断句和风格都掉分。
#   实际上 compose 允许把配音拉快到 1.25 倍（tempo_max），也就是
#   1.9s 的槽位能装下 2.375s 的配音 —— 旧口径白白浪费了这 25%。
#
# 两个数：
#   TARGET_TEMPO = 提示词里给的**目标语速**（1.15 倍，留 10% 余量，
#                  别贴着上限跑 —— 贴着 1.25 跑出来的配音是「赶」的，
#                  人评的风格分就是这么掉的）；
#   TEMPO_CEILING = **物理硬上限**（与 compose.tempo_max 一致），
#                  超过它配音就塞不进槽位，只能靠漂移兜底。
TEMPO_CEILING = 1.25
TARGET_TEMPO = 1.15


def speaking_model(target_language: str) -> dict:
    lang = (target_language or "").lower()
    for k, v in SPEAKING_MODEL.items():
        if lang.startswith(k):
            return v
    return DEFAULT_MODEL


def char_budget(segment, target_language: str) -> int:
    """这条字幕的译文**目标**字数（提示词里给模型的那个上限）。

    公式：目标字数 = (槽位 × 目标语速 - 固定开销) × 语速(字符/秒)。

    为什么要这个预算（人评 S1_02：「10 和 11 号序号，音频打架」）：
      中→英时英文天然更长。实测 S1_02 第 10 条原槽只有 **0.48 秒**，
      原文「就是說」译成 "That is to say" 要 1.5 秒 → 配音塞不进槽位，
      只能靠 atempo 硬拉（实测需要 4.25 倍速），拉不动就**两段声音叠在一起**。
      根因不是变速，是**译文没按槽位长度写**。
    """
    dur = max(float(getattr(segment, "end", 0) or 0)
              - float(getattr(segment, "start", 0) or 0), 0.0)
    m = speaking_model(target_language)
    usable = max(dur * TARGET_TEMPO - m["overhead"], 0.0)
    return max(int(usable * m["speed"]), MIN_CHARS)


def char_limit(segment, target_language: str) -> int:
    """这条字幕译文的**物理上限**字数。

    超过它，配音无论怎么变速都塞不进槽位（compose 只能让它往后漂）。
    返修判的就是这个数，不是 char_budget —— 目标与上限之间那 10%
    是给「模型不会数字符」的容差，也是变速余量。
    """
    dur = max(float(getattr(segment, "end", 0) or 0)
              - float(getattr(segment, "start", 0) or 0), 0.0)
    m = speaking_model(target_language)
    usable = max(dur * TEMPO_CEILING - m["overhead"], 0.0)
    return max(int(usable * m["speed"]), MIN_CHARS)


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
