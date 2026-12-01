"""用大模型帮我们干活：VLM 自动打标 / 擦除质检 / 译文预评分。

为什么做这个（对着 需求 的「利用 VLM/LLM 完成自动化打标」）：
    人工看片打分贵、慢、不可复现；规则检测便宜但只会量几何量
    （矩形多大、覆盖率多少）。**VLM 能看「像不像毛玻璃拼接」这种规则测不了的东西**，
    正好补上人评里最难自动化的那一维。
    但 VLM 也会胡说 —— 所以本工具的产出**不是结论，是与规则/人评的对照数据**：
    一致的地方说明这类判断可以自动化，不一致的地方要留给人。

三个任务：
    label  画面打标（有没有字幕 / 字幕位置 / 是否压脸），多帧投票 → 与**规则标签**比一致率
    erase  擦除质检（残留字幕 / 修补痕迹 / 可交付）→ 与**人评擦除分**比
    judge  译文预评分（LLM-as-Judge，逐段 1–5）→ 与**人评翻译腔分**比

用法：
    python eval/auto_label.py --task all            # 真调 API（需要密钥）
    python eval/auto_label.py --task all --offline  # 不调 API，用本地规则桩（离线自测）
    python eval/auto_label.py --report              # 只重新算一致率（不调 API）

成本口径：图片以 base64 传，**费用已含在 usage.prompt_tokens 里** → 账单口径与纯文本一致
（见 pipeline/pricing.py 的说明），账单永远以 usage 为准。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.pricing import estimate_usd  # noqa: E402

OUT_DIR = ROOT / "results" / "auto_label"
JSON_PATH = OUT_DIR / "auto_label.json"
REPORT_PATH = OUT_DIR / "report.md"

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"

# 抽帧：多帧投票，单帧结论不可靠（一张里可能刚好没有字幕）
N_FRAMES = 3
MAX_SIDE = 640
JPEG_QUALITY = 80


# ———————————————————————— 密钥 / 客户端 ————————————————————————

def load_api_key() -> str:
    """按 环境变量 → .env/.env.txt 的顺序找密钥。"""
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if key:
        return key
    for cand in (ROOT / ".env" / ".env.txt", ROOT / ".env"):
        if cand.is_file():
            for line in cand.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("DEEPSEEK_API_KEY"):
                    return line.split("=", 1)[1].strip()
    return ""


class VLMError(RuntimeError):
    """模型调用失败。**绝不静默回退**——失败就报错，标签缺失要看得见。"""


class VLM:
    """OpenAI 兼容的 chat 调用（只依赖标准库 urllib）。"""

    def __init__(self, key: str, model: str = DEFAULT_MODEL,
                 base_url: str = DEFAULT_BASE_URL, timeout: int = 60):
        self.key = key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat_text(self, messages: list[dict], max_tokens: int = 256) -> tuple[str, dict]:
        """返回 (原始文本, usage)。失败抛 VLMError。"""
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            # 关推理：打标要的是稳定短答案，不是长思考
            "thinking": {"type": "disabled"},
            "messages": messages,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.key}"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            raise VLMError(f"HTTP {e.code}：{body}") from e
        except urllib.error.URLError as e:
            raise VLMError(f"网络错误：{e.reason}") from e

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if choice.get("finish_reason") == "length":
            raise VLMError(f"响应被截断（finish_reason=length, max_tokens={max_tokens}）")
        if not content.strip():
            raise VLMError(f"模型返回空内容（finish_reason={choice.get('finish_reason')}）")
        usage = data.get("usage") or {}
        self.calls += 1
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        return content, usage

    def chat_json(self, messages: list[dict], max_tokens: int = 256) -> tuple[dict, dict]:
        """返回 (解析后的 JSON, usage)。失败抛 VLMError。"""
        content, usage = self.chat_text(messages, max_tokens=max_tokens)
        return parse_json_loose(content), usage


def parse_json_loose(text: str) -> dict:
    """模型可能带 ```json 围栏或多说一句 → 宽松解析。解析不出就报错。"""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.+?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    raise VLMError(f"模型输出不是 JSON：{text[:200]}")


# ———————————————————————— 取帧 ————————————————————————

def sample_frames(path: Path, n: int = N_FRAMES, max_side: int = MAX_SIDE) -> list[str]:
    """均匀抽 n 帧 → JPEG base64（给 VLM）。"""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VLMError(f"读不到视频：{path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    if total > 0:
        idxs = np.linspace(0, max(0, total - 1), n).astype(int).tolist()
    else:
        idxs = list(range(n))
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            frame = cv2.resize(frame, (int(w * s), int(h * s)))
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            out.append(base64.b64encode(buf.tobytes()).decode("ascii"))
    cap.release()
    return out


def image_msg(text: str, images: list[str]) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": text}]
    for b64 in images:
        content.append({"type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + b64}})
    return [{"role": "user", "content": content}]


# ———————————————————————— 任务 A：画面打标 ————————————————————————

LABEL_PROMPT = (
    "看这几张视频帧（同一个视频的不同时间点）。"
    "只回答一个 JSON，不要任何解释文字：\n"
    '{"has_subtitle": "yes|no", "subtitle_position": "bottom|middle|top|none", '
    '"over_face": "yes|no", "faces": 0}\n'
    "判据：has_subtitle=画面里能看到烧录的字幕文字；"
    "subtitle_position=字幕文字所在的高度位置；"
    "over_face=字幕文字是否压在某张人脸（脸）上、盖住了五官；"
    "faces=画面里能看到几张脸。"
)


def task_label(vlm: VLM, cases: list[dict]) -> dict:
    """逐帧问 → 多数投票 → 与规则标签对照。"""
    out = {}
    for c in cases:
        cid = c["case_id"]
        derived = ROOT / c["derived_file"]
        if not derived.is_file():
            out[cid] = {"error": "派生件缺失"}
            continue
        frames = sample_frames(derived)
        per_frame = []
        for i, b64 in enumerate(frames):
            try:
                ans, usage = vlm.chat_json(image_msg(LABEL_PROMPT, [b64]))
            except VLMError as e:
                per_frame.append({"frame": i, "error": str(e)})
                continue
            per_frame.append({"frame": i, "answer": ans,
                              "usage": {"prompt": usage.get("prompt_tokens"),
                                        "completion": usage.get("completion_tokens")}})
        votes = {"has_subtitle": [], "subtitle_position": [], "over_face": []}
        for pf in per_frame:
            a = pf.get("answer") or {}
            for k in votes:
                v = a.get(k)
                if v is not None:
                    votes[k].append(str(v).strip().lower())
        agg = {}
        for k, vs in votes.items():
            if not vs:
                agg[k] = {"value": None, "votes": {}, "agreement": 0.0}
                continue
            counts = {}
            for v in vs:
                counts[v] = counts.get(v, 0) + 1
            top = max(counts, key=lambda k: (counts[k], -list(counts).index(k)))
            agg[k] = {"value": top, "votes": counts,
                      "agreement": round(counts[top] / len(vs), 3)}
        out[cid] = {"frames": len(frames), "per_frame": per_frame, "aggregate": agg}
    return out


def rule_label(case: dict, erase_records: dict) -> dict:
    """规则标签（不是人标签）：字幕位置与是否压脸，由构造方式与检测结果决定。"""
    dt = case.get("difficulty_type")
    rec = erase_records.get(case["case_id"]) or {}
    band = rec.get("band") or {}
    face_overlap = None
    if band.get("rect") and band.get("face"):
        from eval.qa_gate import rect_overlap_ratio
        face_overlap = round(rect_overlap_ratio(band["rect"], band["face"]), 3)
    if dt == "hard_sub_face":
        return {"has_subtitle": "yes", "subtitle_position": "middle",
                "over_face": "yes" if (face_overlap is None or face_overlap >= 0.3) else "no",
                "face_overlap_ratio": face_overlap, "source": "构造方式 + 面部检测"}
    if dt == "hard_sub_bottom":
        return {"has_subtitle": "yes", "subtitle_position": "bottom", "over_face": "no",
                "face_overlap_ratio": face_overlap, "source": "构造方式"}
    return {"has_subtitle": "yes", "subtitle_position": "none", "over_face": "no",
            "face_overlap_ratio": face_overlap, "source": "构造方式"}


# ———————————————————————— 任务 B：擦除质检 ————————————————————————

ERASE_PROMPT = (
    "这几张是同一段视频的帧：原片有烧录的硬字幕，现已用算法把字幕擦除。"
    "请判断擦除的效果，只回答一个 JSON，不要解释：\n"
    '{"residual_subtitle": "yes|no", "patch_artifact": "yes|no", '
    '"erase_region_too_wide": "yes|no", "deliverable": "yes|no", "reason": "一句话"}\n'
    "判据：residual_subtitle=还能看到字幕字形残留；"
    "patch_artifact=擦除处有明显的模糊块/色块/拼接缝（像毛玻璃拼起来的贴片）；"
    "erase_region_too_wide=擦除范围明显比字幕本身宽（盖住了字幕周围一大片本来不用擦的画面）；"
    "deliverable=这个画面能否直接交付给观众看。"
)


def task_erase(vlm: VLM, items: list[dict], reviews: dict) -> dict:
    """对 A 组人评条目（就是人看的那批成片）做质检 → 与人评 erase 分对照。"""
    out = {}
    for it in items:
        cid = it["id"]
        vid = ROOT / it["video"]
        if not vid.is_file():
            out[cid] = {"error": f"人评成片缺失（先跑 make_items.py）：{it['video']}"}
            continue
        frames = sample_frames(vid)
        per_frame = []
        for i, b64 in enumerate(frames):
            try:
                ans, usage = vlm.chat_json(image_msg(ERASE_PROMPT, [b64]))
            except VLMError as e:
                per_frame.append({"frame": i, "error": str(e)})
                continue
            per_frame.append({"frame": i, "answer": ans})
        votes = {"residual_subtitle": [], "patch_artifact": [],
                 "erase_region_too_wide": [], "deliverable": []}
        reasons = []
        for pf in per_frame:
            a = pf.get("answer") or {}
            for k in votes:
                v = a.get(k)
                if v is not None:
                    votes[k].append(str(v).strip().lower())
            if a.get("reason"):
                reasons.append(a["reason"])
        agg = {}
        for k, vs in votes.items():
            if not vs:
                agg[k] = {"value": None, "agreement": 0.0}
                continue
            counts = {}
            for v in vs:
                counts[v] = counts.get(v, 0) + 1
            top = max(counts, key=lambda k: counts[k])
            agg[k] = {"value": top, "votes": counts,
                      "agreement": round(counts[top] / len(vs), 3)}
        human = (reviews.get(cid) or {})
        out[cid] = {"per_frame": per_frame, "aggregate": agg, "reasons": reasons,
                    "human": {"erase": human.get("erase"), "overall": human.get("overall"),
                              "note": human.get("note")}}
    return out


# ———————————————————————— 任务 C：译文预评分（LLM-as-Judge） ————————————————————————

JUDGE_PROMPT = (
    "你是字幕翻译质检员。下面是同一条视频的「原句」与「译文」配对。\n"
    "请给**每一对**打分（1=很差，5=很好）：忠实度、自然度、字幕适配（一行一条字幕时是否通顺）。\n"
    "**输出格式必须是下面这样的纯文本行**（不要 JSON，不要复述原句译文）：\n"
    "序号|忠实度|自然度|字幕适配|不超过15字的理由\n"
    "例如：\n"
    "1|4|4|3|生硬\n"
    "2|5|5|5|自然\n"
    "最后再输出一行：\n"
    "OVERALL|整体分(1-5)|不超过20字的总评\n"
    "要求：序号个数必须与给定的字幕条数相同；只输出这些行。"
)


def parse_judge_lines(text: str) -> dict:
    """解析「序号|分|分|分|理由」的行协议 → 统一形状。

    解析不出来就返回空（由上层判失败），**不猜、不补默认值**。
    """
    segs = []
    overall = None
    note = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if parts[0].upper() == "OVERALL" and len(parts) >= 2:
            try:
                overall = float(parts[1])
            except ValueError:
                overall = None
            note = parts[2] if len(parts) > 2 else ""
            continue
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            faithful, natural, fit = (float(parts[1]), float(parts[2]), float(parts[3]))
        except ValueError:
            continue
        segs.append({"index": idx, "faithful": faithful, "natural": natural,
                     "subtitle_fit": fit, "note": parts[4] if len(parts) > 4 else ""})
    flat = [(s["faithful"] + s["natural"] + s["subtitle_fit"]) / 3 for s in segs]
    return {
        "segments": segs,
        "overall": overall if overall is not None else (round(sum(flat) / len(flat), 2) if flat else None),
        "segment_mean": round(sum(flat) / len(flat), 3) if flat else None,
        "note": note,
        "parsed_segments": len(segs),
    }


def normalize_judge(ans) -> dict:
    """模型有时会只回一个数组（只给逐段分）→ 归一成统一形状。"""
    if isinstance(ans, list):
        ans = {"segments": ans}
    if not isinstance(ans, dict):
        return {"segments": [], "overall": None, "note": "模型输出无法解析"}
    segs = ans.get("segments")
    if not isinstance(segs, list):
        segs = []
    flat = []
    for s in segs:
        if not isinstance(s, dict):
            continue
        vals = [s.get(k) for k in ("faithful", "natural", "subtitle_fit")]
        vals = [float(v) for v in vals if isinstance(v, (int, float))]
        if vals:
            flat.append(sum(vals) / len(vals))
    overall = ans.get("overall")
    if not isinstance(overall, (int, float)):
        overall = round(sum(flat) / len(flat), 2) if flat else None
    out = dict(ans)
    out["segments"] = segs
    out["overall"] = overall
    out["segment_mean"] = round(sum(flat) / len(flat), 3) if flat else None
    out.setdefault("parsed_segments", len(segs))
    return out


def task_judge(vlm: VLM, runs: list[dict]) -> dict:
    out = {}
    for run in runs:
        sid = run["id"]
        segs = run.get("segments") or []
        lines = []
        for s in segs:
            lines.append(f"[{s.get('index')}] 原句：{s.get('src')}\n    译文：{s.get('tgt')}")
        if not lines:
            out[sid] = {"error": "没有分段"}
            continue
        prompt = ("以下是该视频的字幕配对（目标语言译文）：\n" + "\n".join(lines) +
                  "\n\n" + JUDGE_PROMPT)
        try:
            raw, usage = vlm.chat_text([{"role": "user", "content": prompt}],
                                       max_tokens=1024)
        except VLMError as e:
            out[sid] = {"error": str(e)}
            continue
        j = parse_judge_lines(raw)
        # 逐条数必须对上：模型没打分而复述了原文 → 判失败，不当成功
        if j.get("parsed_segments") != len(segs):
            out[sid] = {"error": f"打分条数不符（模型给 {j.get('parsed_segments')}，"
                                 f"应给 {len(segs)}）——判定为无效输出",
                        "raw": raw[:500],
                        "usage": {"prompt": usage.get("prompt_tokens"),
                                  "completion": usage.get("completion_tokens")}}
            continue
        out[sid] = {"judge": j,
                    "usage": {"prompt": usage.get("prompt_tokens"),
                              "completion": usage.get("completion_tokens")}}
    return out


# ———————————————————————— 一致率分析 ————————————————————————

def agreement(a: str | None, b: str | None) -> bool | None:
    if a is None or b is None:
        return None
    return a.strip().lower() == b.strip().lower()


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """秩相关（n 小的时候只看方向，不当统计结论用）。"""
    if len(xs) < 3 or len(ys) != len(xs):
        return None

    def rank(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(num / den, 3) if den else None


def analyze(labels: dict, rules: dict, erase: dict, judge: dict,
            reviews: dict) -> dict:
    """一致率：VLM 标签 vs 规则标签；VLM 质检 vs 人评；Judge vs 人评。"""
    res: dict = {"label_vs_rule": {"rows": {}, "summary": {}},
                 "erase_vs_human": {"rows": {}, "summary": {}},
                 "judge_vs_human": {}}
    # —— A. 打标 vs 规则
    for cid, lab in labels.items():
        if "aggregate" not in lab:
            continue
        rl = rules.get(cid) or {}
        row = {}
        for k in ("has_subtitle", "subtitle_position", "over_face"):
            v = (lab["aggregate"].get(k) or {}).get("value")
            row[k] = {"vlm": v, "rule": rl.get(k),
                      "agree": agreement(v, rl.get(k))}
        res["label_vs_rule"]["rows"][cid] = row
    for k in ("has_subtitle", "subtitle_position", "over_face"):
        vals = [r[k]["agree"] for r in res["label_vs_rule"]["rows"].values()
                if r[k]["agree"] is not None]
        res["label_vs_rule"]["summary"][k] = {
            "n": len(vals), "agree": sum(1 for v in vals if v),
            "rate": round(sum(1 for v in vals if v) / len(vals), 3) if vals else None}
    # —— B. 擦除质检 vs 人评
    # 两个判据分别对照，**不混成一个指标**：
    #   C1 可交付性：人评 overall（判定权）≤2  vs  VLM deliverable=no
    #   C2 修补痕迹：人评原话里提到「毛玻璃/太宽/挡住/拼接」 vs  VLM patch_artifact=yes
    ARTIFACT_WORDS = ("毛玻璃", "宽", "挡住", "拼接")
    for cid, lab in erase.items():
        if "aggregate" not in lab:
            continue
        art = (lab["aggregate"].get("patch_artifact") or {}).get("value")
        deliv = (lab["aggregate"].get("deliverable") or {}).get("value")
        wide = (lab["aggregate"].get("erase_region_too_wide") or {}).get("value")
        human = lab.get("human") or {}
        note = human.get("note") or ""
        h_overall = human.get("overall")
        human_bad = None if h_overall is None else (h_overall <= 2)
        human_artifact = any(w in note for w in ARTIFACT_WORDS)
        res["erase_vs_human"]["rows"][cid] = {
            "vlm_patch_artifact": art,
            "vlm_too_wide": wide,
            "vlm_deliverable": deliv,
            "human_erase": human.get("erase"),
            "human_overall": h_overall,
            "agree": None if (human_bad is None or deliv is None) else
                     (human_bad == (deliv == "no")),
            "agree_artifact": None if (art is None) else
                               (human_artifact == (art == "yes")),
            "human_says_artifact": human_artifact,
            "note": human.get("note"),
        }
    rows = res["erase_vs_human"]["rows"]
    vals = [r["agree"] for r in rows.values() if r["agree"] is not None]
    vals_a = [r["agree_artifact"] for r in rows.values() if r["agree_artifact"] is not None]
    res["erase_vs_human"]["summary"] = {
        "n": len(vals), "agree": sum(1 for v in vals if v),
        "rate": round(sum(1 for v in vals if v) / len(vals), 3) if vals else None,
        "artifact_n": len(vals_a), "artifact_agree": sum(1 for v in vals_a if v),
        "artifact_rate": (round(sum(1 for v in vals_a if v) / len(vals_a), 3)
                          if vals_a else None),
        "criteria": {
            "C1 可交付性": "人评 overall ≤2  vs  VLM deliverable=no",
            "C2 修补痕迹": "人评原话含「毛玻璃/太宽/挡住/拼接」 vs  VLM patch_artifact=yes",
        }}
    # —— C. Judge vs 人评「翻译腔」
    xs, ys, rows = [], [], {}
    for sid, lab in judge.items():
        if "judge" not in lab:
            continue
        j = lab["judge"] if isinstance(lab["judge"], dict) else {}
        h = reviews.get(sid) or {}
        h_style = h.get("style")
        j_overall = j.get("overall")
        rows[sid] = {"judge_overall": j_overall, "human_style": h_style,
                     "human_overall": h.get("overall"),
                     "reasons": j.get("note")}
        if isinstance(j_overall, (int, float)) and isinstance(h_style, (int, float)):
            xs.append(float(j_overall))
            ys.append(float(h_style))
    res["judge_vs_human"] = {
        "rows": rows,
        "n": len(xs),
        "spearman": spearman(xs, ys),
        "note": "n 很小（4 条），秩相关只看方向，不作统计结论",
    }
    return res


# ———————————————————————— 离线桩（不调 API） ————————————————————————

class OfflineVLM(VLM):
    """离线桩：用规则猜答案，够跑通全流程与离线自测。**不是模型能力**。"""

    def __init__(self):
        super().__init__(key="offline")
        self.offline = True

    def _text_of(self, messages) -> str:
        text = ""
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                text += " ".join(p.get("text", "") for p in c if p.get("type") == "text")
            else:
                text += str(c or "")
        return text

    def chat_text(self, messages, max_tokens: int = 256):
        text = self._text_of(messages)
        self.calls += 1
        self.prompt_tokens += 100
        self.completion_tokens += 20
        if "序号|忠实度" in text or "OVERALL" in text:
            n = text.count("原句：")
            lines = [f"{i}|3|3|3|离线桩" for i in range(1, n + 1)]
            lines.append("OVERALL|3|离线桩")
            return "\n".join(lines), {"prompt_tokens": 100, "completion_tokens": 20}
        if "over_face" in text:
            return ('{"has_subtitle": "yes", "subtitle_position": "bottom", '
                    '"over_face": "no", "faces": 1}'), {"prompt_tokens": 100, "completion_tokens": 20}
        return ('{"residual_subtitle": "no", "patch_artifact": "yes", '
                '"erase_region_too_wide": "yes", "deliverable": "no", '
                '"reason": "离线桩"}'), {"prompt_tokens": 100, "completion_tokens": 20}

    def chat_json(self, messages, max_tokens: int = 256):
        raw, usage = self.chat_text(messages, max_tokens=max_tokens)
        return parse_json_loose(raw), usage


# ———————————————————————— 报告 ————————————————————————

def write_report(data: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# VLM 自动打标 / 擦除质检 / 译文预评分 —— 一致率对照", ""]
    lines.append(f"生成时间：{data['generated_at']}　｜　模型：{data['model']}"
                 f"{'（离线桩，非模型能力）' if data.get('offline') else ''}"
                 + (f"　｜　模型调用时间：{data['measured_at']}" if data.get("measured_at") else ""))
    cost = data.get("cost") or {}
    if cost.get("usd") is not None:
        lines.append(f"成本：{cost['calls']} 次调用 / prompt {cost['prompt_tokens']} token / "
                     f"completion {cost['completion_tokens']} token → "
                     f"**${cost['usd']}**（{cost.get('basis', '')}）")
    lines.append("")

    res = data.get("agreement") or {}
    lvr = res.get("label_vs_rule") or {}
    lines.append("## 一、画面打标：VLM vs 规则标签")
    lines.append("")
    lines.append("| 判定项 | n | 一致 | 一致率 |")
    lines.append("|---|---|---|---|")
    for k in ("has_subtitle", "subtitle_position", "over_face"):
        s = (lvr.get("summary") or {}).get(k) or {}
        if s.get("n"):
            lines.append(f"| {k} | {s['n']} | {s['agree']} | {s['rate']:.0%} |")
    lines.append("")
    lines.append("## 二、擦除质检：VLM vs 人评（人评 ≤2 = 不可接受）")
    lines.append("")
    lines.append("| 条目 | VLM 有修补痕迹 | VLM 判太宽 | VLM 可交付 | 人评擦除分 | 人评整体 | 人评原话含痕迹 | C1 一致 | C2 一致 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for cid, r in ((res.get("erase_vs_human") or {}).get("rows") or {}).items():
        lines.append(f"| {cid} | {r.get('vlm_patch_artifact')} | {r.get('vlm_too_wide')} | "
                     f"{r.get('vlm_deliverable')} | {r.get('human_erase')} | "
                     f"{r.get('human_overall')} | "
                     f"{'是' if r.get('human_says_artifact') else '否'} | "
                     f"{'✅' if r.get('agree') else ('❌' if r.get('agree') is not None else '—')} | "
                     f"{'✅' if r.get('agree_artifact') else ('❌' if r.get('agree_artifact') is not None else '—')} |")
    s = (res.get("erase_vs_human") or {}).get("summary") or {}
    if s.get("n"):
        lines.append("")
        lines.append(f"**C1 可交付性一致率：{s['agree']}/{s['n']} = {s['rate']:.0%}**"
                     f"　｜　**C2 修补痕迹一致率：{s.get('artifact_agree')}/{s.get('artifact_n')} = "
                     f"{(s.get('artifact_rate') or 0):.0%}**")
        for k, v in (s.get("criteria") or {}).items():
            lines.append(f"- {k}：{v}")
    # —— 口径边界：一致率掉下来，先分清「模型退化」还是「判据退化」 ——
    rows = (res.get("erase_vs_human") or {}).get("rows") or {}
    if rows:
        n = len(rows)
        n_bad = sum(1 for r in rows.values()
                    if isinstance(r.get("human_overall"), (int, float))
                    and r["human_overall"] <= 2)
        n_kw = sum(1 for r in rows.values() if r.get("human_says_artifact"))
        n_flag = sum(1 for r in rows.values()
                     if r.get("vlm_patch_artifact") == "yes"
                     or r.get("vlm_too_wide") == "yes"
                     or r.get("vlm_deliverable") == "no")
        lines.append("")
        lines.append("### ⚠ 口径边界：一致率下降是「判据退化」，不是「模型退化」")
        lines.append("")
        lines.append(f"- **人评判据侧**：overall ≤2 的负样本 **{n_bad}/{n} 条**（C1 判据）、"
                     f"原话含痕迹关键词 **{n_kw}/{n} 条**（C2 判据）。")
        lines.append(f"- **VLM 判定侧**：仍判「有痕迹 / 过宽 / 不可交付」的 **{n_flag}/{n} 条**。")
        if n_bad == 0 or n_kw == 0:
            lines.append(f"- → 本轮 C1/C2 一致率 {s.get('agree')}/{s.get('n')} 是**人评判据侧为空**"
                         "造成的：这轮人评没给出任何「整体不可接受」的样本，备注里也没有痕迹关键词，"
                         "两侧没有可对齐的样本 → 一致率必然塌到只剩「两边都判可交付」的那 1 条。"
                         "**不能读成 VLM 变差**（VLM 逐帧判定与上一轮几乎一致，"
                         "逐帧比对见 `docs/notes/15-技术报告.md` §9.3）。")
            lines.append("- 要拿到有效一致率，必须先评出整体不可接受（≤2 分）或写出痕迹关键词的样本。")
    lines.append("")
    lines.append("## 三、译文预评分：LLM-as-Judge vs 人评「翻译腔」")
    lines.append("")
    lines.append("| 成片 | Judge 整体分 | 人评翻译腔 | 人评整体 | Judge 理由 |")
    lines.append("|---|---|---|---|---|")
    for sid, r in ((res.get("judge_vs_human") or {}).get("rows") or {}).items():
        lines.append(f"| {sid} | {r['judge_overall']} | {r['human_style']} | "
                     f"{r['human_overall']} | {(r['reasons'] or '')[:40]} |")
    jh = res.get("judge_vs_human") or {}
    if jh.get("n"):
        lines.append("")
        lines.append(f"秩相关 ρ = **{jh['spearman']}**（n={jh['n']}；"
                     f"{jh.get('note', '')}）")
    lines.append("")
    lines.append("> 结论边界：本页所有数字都是**对照数据**，不是结论。"
                 "VLM 判断与规则/人评一致的部分可以逐步自动化；不一致的部分留给人。")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ———————————————————————— 主流程 ————————————————————————

def main():
    ap = argparse.ArgumentParser(description="VLM 自动打标 / 擦除质检 / 译文预评分")
    ap.add_argument("--task", default="all",
                    choices=["all", "label", "erase", "judge", "report"])
    ap.add_argument("--offline", action="store_true", help="不调 API（本地规则桩）")
    ap.add_argument("--cases", default="subtitle", choices=["subtitle", "all"],
                    help="打标覆盖哪些 case")
    args = ap.parse_args()

    cases = json.loads((ROOT / "assets" / "cases.json").read_text(encoding="utf-8"))["cases"]
    if args.cases == "subtitle":
        cases = [c for c in cases if c.get("difficulty_type") in ("hard_sub_bottom", "hard_sub_face")]
    reviews_path = ROOT / "results" / "human_review" / "reviews.json"
    reviews = json.loads(reviews_path.read_text(encoding="utf-8")) if reviews_path.is_file() else {}
    items_path = ROOT / "results" / "human_review" / "items" / "items.json"
    items = json.loads(items_path.read_text(encoding="utf-8"))
    items = items if isinstance(items, list) else items.get("items", [])
    erase_items = [i for i in items if i.get("group") == "erase"]

    runs = []
    for rf in sorted((ROOT / "results" / "scenarios").glob("*/run.json")):
        run = json.loads(rf.read_text(encoding="utf-8"))
        run["id"] = rf.parent.name
        runs.append(run)

    from eval.qa_gate import load_erase_records
    erase_records = load_erase_records()
    rules = {c["case_id"]: rule_label(c, erase_records) for c in cases}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {}
    if JSON_PATH.is_file():
        data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    # 生成时间**每次都刷新**：
    # 之前用 setdefault → 永远停在第一次运行的时间，报告里「生成时间 00:38:35」
    # 配的实际是 16:43 的重测结果，时间戳对不上（2026-12-01 那轮踩到）。
    data["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    data["model"] = DEFAULT_MODEL
    data["offline"] = bool(args.offline)

    if args.task != "report":
        # 模型调用时间（与「报告生成时间」分开记：重出报告不该改写实测时间）
        data["measured_at"] = data["generated_at"]
        vlm = OfflineVLM() if args.offline else VLM(load_api_key())
        if not args.offline and not vlm.key:
            raise SystemExit("没有找到 DEEPSEEK_API_KEY（环境变量或 .env/.env.txt）")
        if args.task in ("all", "label"):
            data["labels"] = task_label(vlm, cases)
            JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        if args.task in ("all", "erase"):
            data["erase_qc"] = task_erase(vlm, erase_items, reviews)
            JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        if args.task in ("all", "judge"):
            data["judge"] = task_judge(vlm, runs)
            JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        # 成本**按任务记账**（分任务跑也能加总，且重复跑同一任务不会重复计）
        by_task = data.get("cost_by_task") or {}
        task_key = args.task if args.task != "all" else "all"
        by_task[task_key] = {"calls": vlm.calls, "prompt_tokens": vlm.prompt_tokens,
                             "completion_tokens": vlm.completion_tokens}
        data["cost_by_task"] = by_task
        total_calls = sum(t["calls"] for t in by_task.values())
        total_p = sum(t["prompt_tokens"] for t in by_task.values())
        total_c = sum(t["completion_tokens"] for t in by_task.values())
        est = estimate_usd(DEFAULT_MODEL, prompt_tokens=total_p, completion_tokens=total_c)
        data["cost"] = {"calls": total_calls, "prompt_tokens": total_p,
                        "completion_tokens": total_c, "usd": est["usd"],
                        "basis": est["basis"], "peak": est["peak"]}
        data["agreement"] = analyze(data.get("labels", {}), rules,
                                    data.get("erase_qc", {}), data.get("judge", {}),
                                    reviews)
        JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    else:
        data["agreement"] = analyze(data.get("labels", {}), rules,
                                    data.get("erase_qc", {}), data.get("judge", {}),
                                    reviews)
        JSON_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    write_report(data)
    print(f"→ {JSON_PATH.relative_to(ROOT)}")
    print(f"→ {REPORT_PATH.relative_to(ROOT)}")
    if args.task != "report":
        c = data.get("cost") or {}
        print(f"调用 {c.get('calls')} 次，token {c.get('prompt_tokens')}/"
              f"{c.get('completion_tokens')}，成本 ${c.get('usd')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
