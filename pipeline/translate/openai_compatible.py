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

SYSTEM_PROMPT = (
    "你是视频字幕本地化译者。把字幕逐条翻译成目标语言，要求：\n"
    "1. 一条对应一行，保留行首编号，条数必须与输入一致，不多不少；\n"
    "2. 口语化、简洁，符合说话人口吻，不要书面语、不要解释、不要引号；\n"
    "3. 保持每行长度尽量接近原句（字幕场景对时长敏感）；\n"
    "4. 专有名词按给定术语表翻译；\n"
    "5. 只输出译文，不要任何前后说明。"
)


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

    def available(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def _build_prompt(self, segments: list, source_language: str,
                      target_language: str) -> str:
        langs = f"[{source_language} → {target_language}]"
        gloss = self.cfg.glossary()
        lines = [langs]
        if gloss:
            terms = "\n".join(f"- {k} → {v}" for k, v in list(gloss.items())[:100])
            lines.append(f"术语表：\n{terms}")
        lines.append("输入：")
        for s in segments:
            lines.append(f"{s.index}\t{s.text}")
        lines.append("输出：")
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

    def translate(self, segments: list, source_language: str,
                  target_language: str) -> TranslationResult:
        started = time.time()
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
        for ln in lines:
            m = re.match(r"^\s*\[?(\d+)\]?[\.\、:：\)\s]\s*(.+)$", ln)
            if m:
                parsed[int(m.group(1))] = m.group(2).strip()

        out = []
        warnings = []
        missed = []
        for s in segments:
            text = parsed.get(s.index)
            if not text:
                text = s.text
                missed.append(s.index)
                warnings.append(f"segment {s.index} 未解析到译文，已回退原文")
            out.append(SubtitleSegment(index=s.index, start=s.start, end=s.end,
                                       text=text, speaker=s.speaker))
        if missed:
            # 摘要放最前面，避免日志被截断时只看到最后几条
            warnings.insert(0, f"仅解析到 {len(parsed)}/{len(segments)} 条译文，"
                               f"回退原文的段号：{missed}")
            stat.degraded = True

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
        }
        return TranslationResult(segments=out, source_language=source_language,
                                 target_language=target_language, stat=stat,
                                 warnings=warnings)
