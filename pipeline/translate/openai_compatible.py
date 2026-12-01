"""OpenAI 兼容协议的翻译后端。

DeepSeek、Kimi（Moonshot）、通义（DashScope compatible-mode）、智谱 GLM、
Kimi K2、本地 vLLM/Ollama 的 OpenAI 兼容端点都走这一个实现——差异只有
base_url + model + key。刻意只用标准库 urllib，避免为一次 HTTP 调用引入 SDK 依赖。
"""
import json
import re
import time
import urllib.error
import urllib.request

from ..config import TranslateConfig
from ..contracts import StageStat, SubtitleSegment, TranslationResult
from ..pricing import estimate_usd
from . import timing
from .timing import (SPEAKING_MODEL, DEFAULT_MODEL, char_budget,  # noqa: F401
                    char_limit)

SYSTEM_PROMPT = (
    "你是视频字幕本地化译者。把字幕逐条翻译成目标语言，要求：\n"
    "1. 一条对应一行，保留行首编号，条数必须与输入一致，不多不少；\n"
    "2. 口语化、简洁，符合说话人口吻，不要书面语、不要解释、不要引号；\n"
    "3. **每条译文的字数不得超过给它的字符上限**（字符上限 = 这条字幕在片子里占的\n"
    "   时长能说多少字）。太长就换更短的表达（用同义词、删修饰语、把长句拆成短句），\n"
    "   **不要靠「变速」解决**——观众听到的是语速，不是长度；\n"
    "4. 字符上限是**硬线**：宁可少写三五个字，也绝不能超。写得太短会让配音提前结束、\n"
    "   画面和声音对不上，但**超了会直接串音**——两句话叠在一起；\n"
    "5. 专有名词按给定术语表翻译，**同一概念全程用同一个词**（人评原话：\n"
    "   「'会晤'等词有拼接感」「同一个词前后不一样」）；\n"
    "6. 不要逐词直译。目标语言要说得像人话：把机构化表达改成口语说法。\n"
    "   例如 'military-to-military communications' 在中文里说成「两军之间的沟通」\n"
    "   而不是「军事对军事」，在英文里说成 'back-channel military talks'；\n"
    "7. 输出格式：**每行一条，形如「序号<TAB>译文」**。\n"
    "   除译文本身外，什么都不要输出 —— 不要写字符数、不要写括号、\n"
    "   不要复述上限、不要写任何前后说明。\n"
    "8. **每条译文必须是一句完整的话**：不要为了贴住字数上限把句子截断。\n"
    "   尤其不要以「和/的/在/了/是」或 'and/of/the/in/to' 这类**半个词**结尾\n"
    "   （实测 S2_03：'…我在加州旧金山，和' —— TTS 会在这半个词上停顿，\n"
    "   配音凭空多 0.5 秒，压不进原槽）。宁可少写三五个字，也要写完整。"
)

# 字符预算与「短段合并」的口径在 pipeline/translate/timing.py（实测数据在那里）。
# 这里保留同名导出，方便既有调用方。
SPEAKING_RATE = {k: v["speed"] for k, v in SPEAKING_MODEL.items()}
DEFAULT_SPEAKING_RATE = DEFAULT_MODEL["speed"]
LENGTH_SAFETY = timing.LENGTH_SAFETY


# 模型偶尔会把「字符上限」当成正文的一部分抄回来（实测 S1_02：
# 译文变成 "That is	[6]"，TTS 把 "[6]" 念了出来，配音凭空多出 1 秒）。
# 解析后统一把行尾的方括号标记剥掉 —— 这是兜底，不是主要手段。
_MARKER_RE = re.compile(r"\s*[\[（(][^\]）)]{0,12}[\]）)]\s*$")

# 模型把「字符上限」当正文抄回来的第二种形态：**裸数字**（实测 S1_03：
# 译文变成 "At the HK archive\t17"）。TTS 会把 "17" 念出来，
# 配音凭空多出近一秒 → 变速拉不动 → 串音。
# 只认 **TAB 分隔**的裸数字：输出格式是「序号<TAB>译文」，
# 译文字面里出现 TAB 本身就是异常信号，正文里的正常数字（"in 2020"）不受影响。
_ECHO_TAB_RE = re.compile(r"^(?P<body>.*\S)[ \t]*\t[ \t]*(?P<num>\d{1,3})[ \t]*$")
# 第二形态：模型用空格分隔（"At the HK archive 17"）。
# 这种情况只有在**数字恰好等于本段的目标/上限字数**时才敢剥，
# 否则正文里合法的数字会被误伤。
_ECHO_SPACE_RE = re.compile(r"^(?P<body>.*\S)[ ]{1,}(?P<num>\d{1,3})[ \t]*$")
# 第三形态：把上限连标签一起抄回来（"…\t上限：17"）。
# 要求带冒号 + 中文标签，正文里出现这种结构基本不可能是巧合。
_ECHO_COLON_RE = re.compile(
    r"^(?P<body>.*\S)[ \t]*(?:上限|字符数|字符)[：:][ \t]*(?P<num>\d{1,3})"
    r"[ \t]*(?:字符|字)?[ \t]*$")


def strip_markers(text: str) -> str:
    """去掉译文行尾可能被回抄的标记（如 "[58]"、"(预算 58)"）。"""
    return _MARKER_RE.sub("", text or "").strip()


def strip_limit_echo(text: str, segment, target_language: str) -> str:
    """去掉译文行尾被回抄的**字符上限数字**。

    为什么必须有这一步（实测 S1_03 第 8/9 段）：
      模型给出 "At the HK archive\\t17" —— 17 正是我们给它的字符上限。
      解析后这个 17 混在正文里，TTS 念成 "seventeen"，
      配音凭空多出近一秒 → 变速拉到 1.52 倍 → 串音 + 断句不自然。

    判定不靠「看起来像数字」，而是**必须等于本段自己的目标/上限字数**：
      这样正文里合法的数字（"since 2020"、"Room 17"）不会被误伤。

    空格分隔的那一形态还多一道闸（**只剥「因为这个数字才超预算」的情况**）：
      剥掉数字后正文本身要装得进槽位、而带数字时装不下 ——
      「There were 20 people」剥掉就变成残句（"There were"），不能剥；
      「At the HK archive 17」剥掉刚好 17 字装得下，才剥。

    **允许偏差**（实测 S1_02 第 1/2/5 段）：
      回抄的数字有两个来源，都不是我们给的数：
        ① 模型**自己数的字数**（正文 61 字 → 回抄 "61"；正文 36 字 → 回抄 "40"）；
        ② 我们提示里的目标字数（60），但模型会算错一两个。
      差 1 个字符没剥掉 → TTS 把 "61" 念成 "sixty one"，
      配音凭空多 **1.85 秒**（实测），变速被拉到 1.517 倍 →
      人评「音频打架」的直接原因。
      所以判定是「这个数字像是**这段正文自己的字数**」：
      与正文字数接近（±3）或与目标/上限接近（±2）才剥。
      空格形态还要求「剥掉后正文装得进槽位」，不会误伤 "There were 20 people"。
    """
    if not text:
        return text
    budget = char_budget(segment, target_language)
    limit = char_limit(segment, target_language)
    near_limit = {v for base in (budget, limit)
                   for v in (base - 2, base - 1, base, base + 1, base + 2)}

    def _is_echo(num: int, body: str, allow_selfcount: bool = True) -> bool:
        if num in near_limit:
            return True
        # 模型自报的字数：与正文字数接近就当成回抄
        return allow_selfcount and abs(num - len(body)) <= 3

    m = _ECHO_TAB_RE.match(text)
    if m and _is_echo(int(m.group("num")), m.group("body")):
        return m.group("body").strip()
    m = _ECHO_SPACE_RE.match(text)
    # 空格形态更危险（正文里可能有合法数字），只在「数字≈目标/上限」时才剥
    if m and _is_echo(int(m.group("num")), m.group("body"), allow_selfcount=False):
        body = m.group("body").strip()
        if len(body) <= budget < len(text):
            return body
        return text.strip()
    m = _ECHO_COLON_RE.match(text)
    if m and _is_echo(int(m.group("num")), m.group("body")):
        return m.group("body").strip()
    return text.strip()


# 模型贴着字数上限写，最后落在**半个词**上（实测 S2_03：
# 「来到中华人民共和国。这周我在加州旧金山，和」）。
# 这种残句有两个害处：① TTS 在半个词上停顿，配音凭空多 0.5 秒 → 压不进原槽；
# ② 人评直接听出「断句不自然」。
# 只剥**带逗号**的「，和」这种明显截断；不带逗号的（“…各层级的”）不敢动 ——
# 剥掉「的」句子照样不完整，交给提示词去解决（SYSTEM_PROMPT 第 8 条）。
_DANGLING = {
    "zh": re.compile(r"[，,]\s*(和|与|及|的|在|了|是|把|被|对|跟|为|等|并|而)$"),
    "en": re.compile(r"[,;]\s*(and|or|of|the|in|on|to|at|for|with|a|an)\s*$",
                     re.IGNORECASE),
}


def strip_dangling_tail(text: str, target_language: str) -> str:
    """剥掉行尾「，和」这种被截断的半个词（带逗号才剥）。"""
    if not text:
        return text
    lang = (target_language or "").lower()
    pat = _DANGLING.get("zh" if lang.startswith("zh") else
                         "en" if lang.startswith("en") else "")
    if not pat:
        return text
    out = pat.sub("", text).strip()
    return out if out else text


def _cjk_ratio(text: str) -> float:
    """中文字符占非空白字符的比例。"""
    chars = [c for c in (text or "") if not c.isspace()]
    if not chars:
        return 0.0
    cjk = sum(1 for c in chars if "\u4e00" <= c <= "\u9fff")
    return cjk / len(chars)


def looks_like_target(text: str, target_language: str) -> bool:
    """译文是不是用**目标语言**写的。

    为什么要有这个检查（实测 S1_02 踩过）：
      压缩返工时如果把**原文**也发给模型，它会直接把原文（中文）当成
      「更短的译文」返回 —— 13 段里 10 段变成中文，配音念的是中文原文，
      而日志里只写着「翻译成功」。这类静默的语言漂移必须当场拦下。
    """
    lang = (target_language or "").lower()
    if lang.startswith("zh"):
        return _cjk_ratio(text) > 0.3
    if lang.startswith("en"):
        # 英文译文里出现汉字几乎一定是回抄原文（人名地名除外，比例很低）
        return _cjk_ratio(text) < 0.2
    return True


class ProviderError(RuntimeError):
    """后端调用失败（超时、鉴权、返回异常等）。

    `retryable=False` 表示这是**确定性失败**（请求体不被接受、响应被截断、
    返回空内容）—— 重试同样的请求只会再烧一次钱，必须直接降级。
    """

    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class OpenAICompatibleProvider:
    """任意 OpenAI 兼容 /chat/completions 端点的翻译后端。"""

    def __init__(self, cfg: TranslateConfig, name: str, base_url: str,
                 api_key: str, model: str):
        self.cfg = cfg
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        # 返工失败的原因（每次 translate 前清空）：
        # 返工是「超预算」的兜底，静默失败会让超长的译文原样进成片 →
        # 配音塞不进槽位 → 变速硬拉 → 音频打架（人评 S1_02 原话）。
        self._repair_errors: list[str] = []
        # 返工「跑了但没采纳」：不是调用失败，只是模型没压到位 —— 只告警，不降级
        self._repair_notes: list[str] = []

    def available(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def _build_prompt(self, segments: list, source_language: str,
                      target_language: str) -> str:
        langs = f"[{source_language} → {target_language}]"
        gloss = self.cfg.glossary()
        lines = [f"目标语言：{target_language}（译文必须用这个语言写）",
                 f"源语言：{source_language}"]
        if gloss:
            terms = "\n".join(f"- {k} → {v}" for k, v in list(gloss.items())[:100])
            lines.append(f"术语表：\n{terms}")
        # 上限**单独成块**给出，不跟原文挤在同一行：
        # 挤在一行时模型会把上限当成正文抄回去（实测 S1_02 译文变成
        # "That is\t[6]"，TTS 把 "[6]" 念出来，配音凭空多一秒）。
        lines.append("输入（每行一条：序号<TAB>原文）：")
        for s in segments:
            lines.append(f"{s.index}\t{s.text}")
        lines.append("每条译文的字符上限（按序号对应，**不得超过这个数**）：")
        for s in segments:
            lines.append(f"{s.index}: {char_budget(s, target_language)}")
        lines.append("输出（每行一条：序号<TAB>译文，除此之外不要输出任何内容）：")
        return "\n".join(lines)

    def _post(self, payload: dict) -> dict:
        url = f"{self.base_url}/chat/completions"
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}",
                     "User-Agent": "video-dubbing-pipeline/0.1"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            # 4xx（除 429 限流）是请求本身有问题，重试没有意义
            retryable = e.code == 429 or e.code >= 500
            raise ProviderError(f"HTTP {e.code}: {body}", retryable=retryable) from e
        except Exception as e:
            raise ProviderError(f"{type(e).__name__}: {e}") from e

    def _post_with_thinking(self, payload: dict) -> dict:
        """发请求；端点不认 `thinking` 字段时去掉再发一次。

        为什么需要这个兼容层：`thinking` 是 DeepSeek 扩展字段，
        任意 OpenAI 兼容端点不一定接受；直接带上去会 422。
        """
        try:
            return self._post(payload)
        except ProviderError as e:
            if "thinking" in payload and "thinking" in str(e):
                return self._post({k: v for k, v in payload.items() if k != "thinking"})
            raise

    def _call(self, payload: dict) -> dict:
        """带重试的请求；不可重试的错误直接抛出。"""
        last_err = ""
        for attempt in range(self.cfg.max_retries + 1):
            try:
                return self._post_with_thinking(payload)
            except ProviderError as e:
                last_err = str(e)
                if not e.retryable:
                    break
                if attempt < self.cfg.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        raise ProviderError(last_err)

    REPAIR_BATCH = 4      # 一次只让模型改写几条
    REPAIR_ROUNDS = 2     # 最多返工几轮（每轮只处理上一轮没改短的）

    def _repair_lengths(self, over: list, source_language: str,
                        target_language: str) -> dict:
        """把超预算的译文再压短。返回 {段号: 新译文}（只含确实改短的）。

        为什么要有这一步：提示里给了字符上限，模型**照样会超**
        （实测 S1_02：上限 58 字符，模型给出 88 字符的译文）。
        超了的后果不是「难看」，是**配音塞不进原槽** → 变速硬拉 →
        两段声音叠在一起（人评原话「音频打架」）。

        为什么**分批 + 多轮**（实测 S1_02：一批 10 条只改短了 6 条）：
          一次把十几条丢给模型，它只认真改其中一部分，剩下的照抄。
          改成「一次 4 条 + 最多 2 轮」，每轮只处理上一轮没压到位的，
          合规率明显提高（没压到位的下一轮再单独问）。
        """
        fixed: dict = {}      # 压到容差内的
        best: dict = {}       # 没压到但更短的（兜底）
        pending = list(over)
        for _ in range(max(self.REPAIR_ROUNDS, 1)):
            if not pending:
                break
            got: dict = {}
            for i in range(0, len(pending), self.REPAIR_BATCH):
                fit, rough = self._repair_batch(pending[i:i + self.REPAIR_BATCH],
                                                target_language)
                got.update(fit)
                best.update(rough)
            fixed.update(got)
            # 只有压到位的才算「解决」；没压到位的下一轮继续问
            pending = [it for it in pending if it[0].index not in got]
        out = dict(best)
        out.update(fixed)
        return out

    def _repair_batch(self, over: list, target_language: str
                      ) -> tuple[dict, dict]:
        """对一小批超预算译文做定向压缩。

        返回 (压到容差内的 {段号: 新译文}, 没压到但更短的 {段号: 新译文})。
        分开返回是为了让调用方知道哪些是「真合规」、哪些只是兜底。
        """
        if not over:
            return {}, {}
        lines = [f"目标语言：{target_language}。",
                 "下面每一条译文都太长了（超出了各自的字符上限）。"
                 "请**保持原语言**改写得更短、更口语化，保留原意，"
                 "长度落在给出的上限之内（尽量贴近上限，不要远短于上限）。"
                 "**每一条都要改短**，不要原样照抄。",
                 "字符数是**硬上限**：空格、标点都算一个字符。"
                 "请在写之前先数一遍 —— 宁可短一点，也不要超。",
                 "改写要求：**至少删掉「当前字数 − 上限」个字符**，"
                 "删不动就换更短的说法（省掉修饰词、把从句压成短语）。",
                 "改写后的句子要**完整**：不要以「和/的/在/了/是」或 'and/of/the/in/to' "
                 "这类半个词结尾（TTS 会在这半个词上停顿，配音凭空多 0.3 秒）。",
                 "格式：每行一条「序号<TAB>新译文」，不要输出任何其他内容。"]
        for s, text, budget in over:
            # 只给**当前译文**，不给原文：给了原文，模型会把原文当成
            # 「更短的版本」直接抄回来（实测 S1_02：13 段里 10 段变回中文）。
            lines.append(
                f"{s.index}\t当前译文（{len(text)} 字符）：{text}\t"
                f"上限：{budget} 字符（至少删掉 {max(len(text) - budget, 1)} 个字符）")
        prompt = "\n".join(lines)
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": max(self.cfg.max_tokens, int(len(prompt) * 1.5)),
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}],
        }
        if self.cfg.thinking in ("off", "on"):
            payload["thinking"] = {"type": "disabled" if self.cfg.thinking == "off"
                                   else "enabled"}
        try:
            data = self._call(payload)
        except ProviderError as e:
            # 失败要**留痕**，不能静默：这一步失败 = 超预算的段原样进成片。
            self._repair_errors.append(f"返工调用失败：{e}")
            return {}, {}      # 返工失败就保留原译文 —— 不让这一步变成单点故障
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if not content.strip():
            self._repair_errors.append("返工返回空内容（模型未产出改写）")
            return {}, {}
        over_by_index = {s.index: s for s, _t, _b in over}
        cands: dict[int, list[str]] = {}
        for ln in content.strip().splitlines():
            m = re.match(r"^\s*\[?(\d+)\]?[\.\、:：\)\s]\s*(.+)$", ln.strip())
            if m:
                idx = int(m.group(1))
                txt = strip_markers(m.group(2))
                if idx in over_by_index:
                    txt = strip_limit_echo(txt, over_by_index[idx], target_language)
                txt = strip_dangling_tail(txt, target_language)
                cands.setdefault(idx, []).append(txt)
        fit_out: dict = {}
        rough_out: dict = {}
        # 判据是**配音装不装得进槽位**，不是「拍脑袋的字符数」：
        # 物理上限 = 槽位 × 变速天花板（1.25）− TTS 起手开销，换算成字数。
        # 目标字数（char_budget）与物理上限之间那 10% 就是变速余量，
        # 模型不会数字符，死卡目标线没有意义。
        for s, text, budget in over:
            # 只认「更短 + 仍是目标语言」的候选：
            # 返工不能把译文改得更长，也不能把语言改回原文。
            usable = [c for c in cands.get(s.index, [])
                      if c and len(c) < len(text)
                      and looks_like_target(c, target_language)]
            if not usable:
                continue
            fit = [c for c in usable if len(c) <= budget]
            if fit:
                # 合规的候选里挑**最贴近上限**的那条（既不超，也别远短）
                fit_out[s.index] = min(fit, key=lambda c: abs(len(c) - budget))
            else:
                # 模型没压到容差内：仍然采纳**最短**的那条 ——
                # 比原文短就能少拉一点变速（实测 S1_03：段 1 上限 7 字符，
                # 模型给不出 7 字，但 10~12 字也比 21 字强）。
                rough_out[s.index] = min(usable, key=len)
        # 整批都没被采纳 → 留痕，否则「返工没效果」和「返工没调用」分不清
        if not fit_out and not rough_out:
            self._repair_notes.append(
                f"返工未被采纳（段号 {[s.index for s, _t, _b in over]}）："
                f"{content.strip()[:200]!r}")
        return fit_out, rough_out

    def translate(self, segments: list, source_language: str,
                  target_language: str) -> TranslationResult:
        started = time.time()
        self._repair_errors = []
        self._repair_notes = []
        stat = StageStat(name=f"translate:{self.name}", provider=self.name,
                         model=self.model)
        prompt = self._build_prompt(segments, source_language, target_language)
        payload = {
            "model": self.model,
            "temperature": 0.2,
            # max_tokens 必须**够推理模型用**：DeepSeek flash 默认开推理，
            # 推理 token 与输出 token 共用同一个 max_tokens 配额；
            # 配额给小了 → content 全空、finish_reason=length（2026-11-25 实测踩过）。
            "max_tokens": max(self.cfg.max_tokens, int(len(prompt) * 1.5)),
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt}],
        }
        if self.cfg.thinking in ("off", "on"):
            # 关推理：省 token（实测 1078 → 150 completion token）也省延迟。
            # 开推理：模型可先推理再落笔，代价是 token 与延迟上去。
            payload["thinking"] = {"type": "disabled" if self.cfg.thinking == "off"
                                   else "enabled"}

        last_err = ""
        data = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                data = self._post_with_thinking(payload)
                break
            except ProviderError as e:
                last_err = str(e)
                if not e.retryable:
                    break
                if attempt < self.cfg.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        if data is None:
            stat.elapsed_ms = int((time.time() - started) * 1000)
            stat.error = last_err
            stat.degraded = True
            raise ProviderError(last_err)

        usage = data.get("usage") or {}
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        finish_reason = choice.get("finish_reason")
        reasoning = message.get("reasoning_content") or ""

        # ---- 失败必须响，绝不静默回退原文 ----
        # 实测过的坑：max_tokens 给小了 → 推理 token 吃满配额 → content 空字符串，
        # 旧代码把 13 段全部「回退原文」，成片里播的是中文原文，而日志只留一行
        # 「未解析到译文」。这属于静默的质量倒退，比直接报错糟得多。
        if finish_reason == "length":
            raise ProviderError(
                f"响应被截断（finish_reason=length，max_tokens={payload['max_tokens']}，"
                f"推理 token={usage.get('completion_tokens_details', {}).get('reasoning_tokens')}）"
                f"——本轮未产出译文；调大 TRANSLATE_MAX_TOKENS 或关推理",
                retryable=False)
        if not content.strip():
            raise ProviderError(
                f"模型返回空内容（finish_reason={finish_reason}，"
                f"推理 token={usage.get('completion_tokens_details', {}).get('reasoning_tokens')}）"
                f"——本轮未产出译文",
                retryable=False)

        lines = [ln.strip() for ln in content.strip().splitlines() if ln.strip()]
        parsed = {}
        by_index = {s.index: s for s in segments}
        for ln in lines:
            m = re.match(r"^\s*\[?(\d+)\]?[\.\、:：\)\s]\s*(.+)$", ln)
            if m:
                idx = int(m.group(1))
                txt = strip_markers(m.group(2))
                # 剥掉被回抄的字符上限（要本段的钱数才对得上）
                if idx in by_index:
                    txt = strip_limit_echo(txt, by_index[idx], target_language)
                txt = strip_dangling_tail(txt, target_language)
                parsed[idx] = txt

        # ---- 超预算就返工：光在提示里写上限不够，模型经常超 ----
        # 人评 S1_02 的「音频打架」根因就在这儿：译文比槽位能容纳的长，
        # 配音塞不进去 → 变速拉不动 → 两段声音叠在一起。
        # 这里对超预算的条目**再问一次**，只给这几条，让模型针对性压缩。
        over_budget = []
        for s in segments:
            t = parsed.get(s.index)
            if t is None:
                continue
            # 返工的触发线 = **提示里给模型的字符上限**（char_budget，
            # 对应 1.15 倍目标语速），不是物理上限（char_limit）。
            # 贴着物理上限写的译文，配音时长只要比模型估的多 0.1 秒，
            # 变速就会顶穿 1.25（实测 S1_02：89/90 字 → 变速 1.258）。
            b = char_budget(s, target_language)
            if len(t) > b:
                over_budget.append((s, t, b))
        repaired = 0
        if over_budget:
            fixed = self._repair_lengths(over_budget, source_language,
                                         target_language)
            parsed.update(fixed)
            # 「返工成功」只算**压进容差**的那些；压不进去只是变短的，
            # 单独计数，别拿它冒充「已解决」。
            repaired = sum(1 for s, _t, b in over_budget
                           if s.index in fixed
                           and len(fixed[s.index]) <= b)

        out = []
        warnings = []
        missed = []
        over_after = []
        over_cap = []
        wrong_lang = []
        for s in segments:
            text = parsed.get(s.index)
            if not text:
                text = s.text
                missed.append(s.index)
                warnings.append(f"segment {s.index} 未解析到译文，已回退原文")
            elif not looks_like_target(text, target_language):
                wrong_lang.append(s.index)
            b = char_limit(s, target_language)
            # 判据是「装不装得进槽位」：物理上限 = 槽位×1.25 − 起手开销。
            if len(text) > b:
                over_after.append((s.index, len(text), b))
            bb = char_budget(s, target_language)
            if len(text) > bb:
                over_cap.append((s.index, len(text), bb))
            out.append(SubtitleSegment(index=s.index, start=s.start, end=s.end,
                                       text=text, speaker=s.speaker))
        if wrong_lang:
            warnings.insert(0, f"译文语言与目标语言不符的段号：{wrong_lang}")
        if missed:
            # 摘要放最前面，避免日志被截断时只看到最后几条
            warnings.insert(0, f"仅解析到 {len(parsed)}/{len(segments)} 条译文，"
                               f"回退原文的段号：{missed}")
            stat.degraded = True
        if wrong_lang:
            stat.degraded = True
        if over_after:
            warnings.append(f"{len(over_after)}/{len(segments)} 条译文超出字符上限"
                            f"（段号/实际/上限）：{over_after}")
        if over_cap:
            warnings.append(f"{len(over_cap)}/{len(segments)} 条译文超出提示里的字符上限"
                            f"（返工后仍超，段号/实际/上限）：{over_cap}")
        if self._repair_errors:
            # 返工失败的根因要能看到，否则只能靠猜「为什么这段还是超长」
            warnings.append(f"长度返工失败 {len(self._repair_errors)} 次："
                            + "；".join(self._repair_errors))
            stat.degraded = True
        if self._repair_notes:
            # 跑了但没采纳（模型没压到位）：告警，但不降级 —— 结果只是偏长，不是失败
            warnings.append(f"长度返工未采纳 {len(self._repair_notes)} 批："
                            + "；".join(self._repair_notes))

        stat.elapsed_ms = int((time.time() - started) * 1000)
        # 成本口径：token → 美元，单价表的唯一来源是 pipeline/pricing.py
        est = estimate_usd(
            self.model,
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
            cache_hit_tokens=usage.get("prompt_cache_hit_tokens") or 0,
        )
        stat.extra = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "prompt_cache_hit_tokens": usage.get("prompt_cache_hit_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "max_tokens": payload["max_tokens"],
            "thinking": self.cfg.thinking,
            "finish_reason": finish_reason,
            "estimated_usd": est["usd"],
            "pricing": {"canonical_model": est["canonical"], "peak": est["peak"],
                        "basis": est.get("basis"), "note": est.get("note")},
            "segments_in": len(segments),
            "segments_out": len(out),
            "parsed_lines": len(parsed),
            "over_budget_in": len(over_budget),
            "over_budget_repaired": repaired,
            "over_budget_left": len(over_after),
            "repair_errors": list(self._repair_errors),
            "repair_notes": list(self._repair_notes),
        }
        return TranslationResult(segments=out, source_language=source_language,
                                 target_language=target_language, stat=stat,
                                 warnings=warnings)
