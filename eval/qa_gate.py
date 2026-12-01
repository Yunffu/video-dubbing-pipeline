"""QA 门禁 —— 按 spec/qa.yaml 逐条判定，把「坏数据」挑出来并给出要改什么。

为什么要有这个：
    评测系统只会告诉你「分数低」，不会告诉你「这条数据能不能进下游」。
    门禁回答的是后者：给定一条素材 / 一次运行，
    它够不够格当训练对、够不够格当评测样本、够不够格交付。

判定三档（spec/qa.yaml）：
    PASS    全部规则通过 → 允许进入下游
    HOLD    触发「需人工确认」规则 → 不自动放行，也不直接打回
    REJECT  触发硬规则 → 打回，并给出要改什么

三条设计约束：
    1. **阈值只在 spec/qa.yaml 里**，代码不写死数字（改阈值不改代码）；
    2. **spec 自己也要过检**：规则表与 verdict 表对不上 → 直接报错退出，
       免得「代码里判 PASS、规格里写 REJECT」这种口径漂移；
    3. **不静默**：任何一条规则触发都要落到报告里，带实测值、阈值、改法。

用法：
    python eval/qa_gate.py                 # 全量
    python eval/qa_gate.py --scope case     # 只判内容层
    python eval/qa_gate.py --json-only      # 机器读
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from pipeline.media import probe as media_probe  # noqa: E402

SPEC_PATH = ROOT / "spec" / "qa.yaml"
OUT_DIR = ROOT / "results" / "qa"
REPORT_PATH = OUT_DIR / "qa_report.json"
REJECTED_PATH = OUT_DIR / "rejected.md"

# 内容层规则只适用于「字幕类」难例：其余难例的判据不在这一层
SUBTITLE_CASES = {"hard_sub_bottom", "hard_sub_face"}


# ———————————————————————— 规格装载与自检 ————————————————————————

class SpecError(RuntimeError):
    """规格自身不自洽（规则表与 verdict 表对不上）。"""


class Spec:
    """spec/qa.yaml 的内存视图 + 自检。"""

    def __init__(self, doc: dict):
        self.doc = doc
        self.rules = {r["id"]: r for r in doc.get("rules", [])}
        self.hard = set(doc.get("verdict", {}).get("hard_fail_rules", []))
        self.hold = set(doc.get("verdict", {}).get("hold_rules", []))
        self._selfcheck()

    def _selfcheck(self):
        if not self.rules:
            raise SpecError("spec/qa.yaml 里一条规则都没有")
        unknown = (self.hard | self.hold) - set(self.rules)
        if unknown:
            raise SpecError(f"verdict 表引用了不存在的规则：{sorted(unknown)}")
        missing = set(self.rules) - (self.hard | self.hold)
        if missing:
            raise SpecError(f"规则没进任何判定档（会变成永远不生效的死规则）：{sorted(missing)}")
        overlap = self.hard & self.hold
        if overlap:
            raise SpecError(f"规则同时被当成硬失败和需人工确认：{sorted(overlap)}")
        for rid, r in self.rules.items():
            sev = r.get("severity")
            if sev == "reject" and rid not in self.hard:
                raise SpecError(f"{rid}: severity=reject 但不在 hard_fail_rules 里")
            if sev == "hold" and rid not in self.hold:
                raise SpecError(f"{rid}: severity=hold 但不在 hold_rules 里")
            if "threshold" in r and r.get("op") not in (">=", ">", "<=", "<"):
                raise SpecError(f"{rid}: 有 threshold 却没有合法 op")
            if "op" in r and "threshold" not in r:
                raise SpecError(f"{rid}: 有 op 却没有 threshold")

    def rule(self, rid: str) -> dict:
        return self.rules[rid]

    def threshold(self, rid: str):
        """规则的阈值。阈值的单一来源在 spec/*.yaml —— 代码里不写死数字。"""
        r = self.rule(rid)
        if "threshold" not in r:
            raise SpecError(f"{rid} 没有阈值")
        return r["threshold"]

    def passes(self, rid: str, value) -> bool:
        """按 spec 的语义判定：value op threshold 成立才算通过。"""
        r = self.rule(rid)
        if "threshold" not in r:
            return True  # 无阈值的规则是「存在性」规则，命中与否在别处判
        op = r["op"]
        th = float(r["threshold"])
        v = float(value)
        if op == ">=":
            return v >= th
        if op == ">":
            return v > th
        if op == "<=":
            return v <= th
        return v < th

    def severity(self, rid: str) -> str:
        return self.rule(rid).get("severity", "hold")


def load_spec(path: Path = SPEC_PATH) -> Spec:
    if yaml is None:
        raise SpecError("缺 PyYAML：pip install pyyaml")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Spec(doc)


# ———————————————————————— 工具 ————————————————————————

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: Path, frames: int = 3) -> int | None:
    """8x8 差分哈希（dHash）：相邻像素比较 → 64 bit。

    近重复检测用；同一素材的不同切片/不同压制会得到很小的汉明距离。
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idxs = []
    if total > 0:
        for i in range(frames):
            idxs.append(int(total * (i + 0.5) / frames))
    else:
        idxs = []
    bits = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        bits.append(small[:, 1:] > small[:, :-1])
    cap.release()
    if not bits:
        return None
    arr = np.stack(bits)          # (n, 8, 8) bool
    # 多帧取「多数一致」的那一位，避免单帧噪声
    med = arr.mean(axis=0) >= 0.5
    val = 0
    for b in med.flatten():
        val = (val << 1) | int(b)
    return val


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def rect_overlap_ratio(rect, face) -> float:
    """rect = [x0,y0,x1,y1]；face = [x,y,w,h]。返回交集面积 / 脸框面积。"""
    rx0, ry0, rx1, ry1 = rect
    fx, fy, fw, fh = face
    fx1, fy1 = fx + fw, fy + fh
    ox = max(0, min(rx1, fx1) - max(rx0, fx))
    oy = max(0, min(ry1, fy1) - max(ry0, fy))
    area_face = float(fw * fh)
    if area_face <= 0:
        return 0.0
    return (ox * oy) / area_face


# ———————————————————————— 判定结果容器 ————————————————————————

class Unit:
    """一个被判定的主体（一条素材 / 一个 case / 一次运行）。"""

    def __init__(self, scope: str, subject: str, label: str = ""):
        self.scope = scope
        self.subject = subject
        self.label = label or subject
        self.hits: list[dict] = []

    def fail(self, spec: Spec, rid: str, value, message: str):
        r = spec.rule(rid)
        self.hits.append({
            "rule": rid,
            "severity": spec.severity(rid),
            "scope": self.scope,
            "subject": self.subject,
            "value": value,
            "threshold": r.get("threshold"),
            "op": r.get("op"),
            "unit": r.get("unit"),
            "source": r.get("source"),
            "message": message,
            "fix": r.get("fix", ""),
        })

    def verdict(self, spec: Spec) -> str:
        if any(h["severity"] == "reject" for h in self.hits):
            return "REJECT"
        if self.hits:
            return "HOLD"
        return "PASS"


# ———————————————————————— 素材层 ————————————————————————

def collect_assets() -> list[dict]:
    """素材清单 = 母版（manifest）+ 派生件（cases）。

    母版被同一 case 组复用是设计如此，所以去重判定分两层：
      母版之间判重复/近重复；派生件之间判**完全重复**（那是 bug）。
    """
    cases = json.loads((ROOT / "assets" / "cases.json").read_text(encoding="utf-8"))["cases"]
    manifest = json.loads((ROOT / "assets" / "manifest.json").read_text(encoding="utf-8"))
    out: list[dict] = []
    for a in manifest.get("assets", []):
        path = ROOT / "assets" / "raw" / f"{a['id']}.mp4"
        # 母版 mp4 的哈希登记在 cases.json（gt_master_sha256）；
        # manifest.source.sha256 是**下载源文件(webm)**的哈希，两者不是同一个东西。
        mp4_sha = {c["gt_master_sha256"] for c in cases
                   if Path(c["master"]).stem == a["id"]}
        out.append({
            "kind": "master",
            "asset_id": a["id"],
            "path": path,
            "rel": str(path.relative_to(ROOT)).replace("\\", "/"),
            "license": (a.get("license") or {}).get("name", ""),
            "sha256_expected": sorted(mp4_sha)[0] if mp4_sha else "",
            "cases": [c["case_id"] for c in cases if Path(c["master"]).stem == a["id"]],
        })
    for c in cases:
        path = ROOT / c["derived_file"]
        out.append({
            "kind": "derived",
            "asset_id": c["case_id"],
            "path": path,
            "rel": c["derived_file"],
            "license": c.get("license", ""),
            "sha256_expected": c.get("gt_master_sha256", ""),
            "cases": [c["case_id"]],
        })
    return out


def check_assets(spec: Spec, assets: list[dict]) -> list[Unit]:
    units: dict[str, Unit] = {}
    for a in assets:
        units[a["asset_id"]] = Unit("asset", a["asset_id"], f"{a['kind']}:{a['rel']}")
    seen_sha: dict[str, str] = {}

    for a in assets:
        u = units[a["asset_id"]]
        p = a["path"]
        # —— 存在性
        if not p.is_file():
            u.fail(spec, "asset_missing", None, f"文件不存在：{a['rel']}")
            continue
        # —— 许可
        if not a["license"].strip():
            u.fail(spec, "license_missing", "", f"未登记许可：{a['rel']}")
        # —— 哈希（母版对 manifest，派生件对登记的母版哈希 → 见下）
        sha = sha256_of(p)
        seen_sha.setdefault(sha, a["asset_id"])
        if a["kind"] == "master" and a["sha256_expected"] and sha != a["sha256_expected"]:
            u.fail(spec, "sha256_mismatch", sha,
                   f"母版哈希与 manifest 不一致：{a['rel']}")
        # —— 规范 profile
        info = media_probe.probe(p)
        if info.get("error") or not info.get("has_video"):
            u.fail(spec, "format_not_canonical", info.get("error") or "读不到视频流",
                   f"媒体探测失败：{a['rel']}")
        else:
            fmt = (info.get("format_name") or "")
            vc = info.get("video_codec")
            ac = info.get("audio_codec")
            pf = info.get("pix_fmt")
            bad = []
            if "mp4" not in fmt.split(","):
                bad.append(f"容器={fmt}")
            if vc != "h264":
                bad.append(f"视频编码={vc}")
            if ac != "aac":
                bad.append(f"音频编码={ac}")
            if pf != "yuv420p":
                bad.append(f"像素格式={pf}")
            if bad:
                u.fail(spec, "format_not_canonical", "; ".join(bad),
                       f"非规范 profile：{a['rel']}")
            # —— 时长
            dur = info.get("duration") or 0.0
            if not spec.passes("duration_too_short", dur):
                u.fail(spec, "duration_too_short", round(dur, 2),
                       f"时长不足：{a['rel']}")

    # —— 完全重复（同哈希两个不同素材）
    for a in assets:
        p = a["path"]
        if not p.is_file():
            continue
        sha = sha256_of(p)
        other = seen_sha.get(sha)
        if other and other != a["asset_id"]:
            units[a["asset_id"]].fail(
                spec, "duplicate_exact", sha,
                f"与 {other} 的 SHA256 完全相同")
    # 母版之间判完全重复（派生件本就是母版变体，母版被多 case 引用属正常）
    masters = [a for a in assets if a["kind"] == "master" and a["path"].is_file()]
    m_sha: dict[str, str] = {}
    for a in masters:
        sha = sha256_of(a["path"])
        if sha in m_sha and m_sha[sha] != a["asset_id"]:
            units[a["asset_id"]].fail(spec, "duplicate_exact", sha,
                                     f"母版与 {m_sha[sha]} 完全相同")
        else:
            m_sha[sha] = a["asset_id"]

    # —— 近重复（只判母版；dHash 对不同场景的母版差异明显）
    hashes = {}
    for a in masters:
        h = dhash(a["path"])
        if h is not None:
            hashes[a["asset_id"]] = h
    ids = sorted(hashes)
    for i, ai in enumerate(ids):
        for aj in ids[i + 1:]:
            dist = hamming(hashes[ai], hashes[aj])
            if not spec.passes("near_duplicate", dist):
                units[ai].fail(spec, "near_duplicate", dist,
                               f"与母版 {aj} 的 dHash 汉明距离过小")
                units[aj].fail(spec, "near_duplicate", dist,
                               f"与母版 {ai} 的 dHash 汉明距离过小")
    return list(units.values())


# ———————————————————————— 内容层（case） ————————————————————————

def load_erase_records() -> dict[str, dict]:
    """从 results/*/metrics.jsonl 收集每条 case 的擦除结果。

    同一条 case 可能有多轮跑（底部带法 / 人脸法）。取**最新一轮里带检测信息**的记录，
    免得用旧算法的结果判新产物。
    """
    best: dict[str, dict] = {}
    for d in sorted((ROOT / "results").glob("*/metrics.jsonl")):
        run_id = d.parent.name
        for line in d.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = rec.get("case_id")
            if not cid:
                continue
            band = rec.get("band") or {}
            has_det = bool(band.get("hit_ratio") is not None or band.get("rect"))
            cur = best.get(cid)
            if cur is None or (has_det and not cur["_has_det"]) or (
                    has_det == cur["_has_det"] and run_id >= cur["_run"]):
                rec = dict(rec)
                rec["_run"] = run_id
                rec["_has_det"] = has_det
                best[cid] = rec
    return best


def check_cases(spec: Spec, records: dict[str, dict]) -> list[Unit]:
    cases = json.loads((ROOT / "assets" / "cases.json").read_text(encoding="utf-8"))["cases"]
    out = []
    for c in cases:
        cid = c["case_id"]
        u = Unit("case", cid, f"{cid}（{c.get('difficulty_type')}）")
        # 只有「字幕类」难例才谈字幕检出/擦除；low_bitrate / noisy / mouth_occluded
        # 的判据在别处（超分 / 识别率 / 口型），不在内容层这几条规则里。
        if c.get("difficulty_type") not in SUBTITLE_CASES:
            out.append(u)
            continue
        rec = records.get(cid)
        if rec is None:
            u.fail(spec, "subtitle_not_detected", None,
                   "没有任何一轮擦除结果 → 无法证明这条 case 代表它声称的难例")
            out.append(u)
            continue
        band = rec.get("band") or {}
        metrics = rec.get("metrics") or {}
        detected = band.get("hit_ratio") is not None or bool(band.get("rect"))
        if not detected:
            u.fail(spec, "subtitle_not_detected", rec.get("reason", "未检出"),
                   f"字幕一个都没检出：{cid}")
            out.append(u)
            continue
        # —— 命中率（只有底部带法有这个数）
        if band.get("hit_ratio") is not None:
            hit = float(band["hit_ratio"])
            if not spec.passes("subtitle_low_hit_ratio", hit):
                u.fail(spec, "subtitle_low_hit_ratio", hit,
                       f"字幕带命中率过低：{cid}")
        # —— 擦除区面积占比
        if metrics.get("mask_area_ratio") is not None:
            area = float(metrics["mask_area_ratio"])
            if not spec.passes("mask_area_too_large", area):
                u.fail(spec, "mask_area_too_large", round(area, 4),
                       f"擦除区域过大：{cid}")
        # —— 压脸：人脸被**实心掩膜**盖住的面积占比
        # 口径在 R14 改过：旧口径是「擦除矩形与人脸框的重叠」，
        # 但压脸字幕本来就压在人脸上 → 重叠必然很大，这条规则测错了东西。
        # 新口径 = 掩膜像素在人脸框里的填充率：整块矩形掩膜 ≈ 1.0（真的糊住脸），
        # 逐文字像素掩膜只占笔画那点（不糊脸）。
        if band.get("rect") and band.get("face"):
            fill = metrics.get("face_fill_ratio")
            if fill is None:
                # 老 run 没有实测填充率 → 不用旧口径硬判（那口径测错了东西），
                # 标 HOLD 并要求重跑
                u.fail(spec, "face_fill_not_measured", None,
                       f"该轮无实测人脸填充率，压脸规则无法判定，需重跑：{cid}")
            elif not spec.passes("face_fully_covered", float(fill)):
                u.fail(spec, "face_fully_covered", round(float(fill), 3),
                       f"人脸被掩膜盖住 {float(fill):.0%}（填充率）：{cid}")
        out.append(u)
    return out


# ———————————————————————— 语料层（run） ————————————————————————

def ass_text_box(ass_path: Path) -> tuple[float, float] | None:
    """从 ASS 估出烧录字幕的纵向范围 (top, bottom)。

    ASS 的 Alignment=2（底部居中）：文字底边 = PlayResY - MarginV，
    行高按 Fontsize × 1.2 估。**这是估计值**（不计自动折行），用于判断
    「烧录字幕落在不在被擦除的带子里」，精度够用。
    """
    try:
        text = ass_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    play_y = None
    style = None
    lines = 0
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("playresy:"):
            play_y = float(s.split(":", 1)[1].strip())
        elif s.lower().startswith("style:"):
            parts = [p.strip() for p in s.split(":", 1)[1].split(",")]
            if len(parts) >= 22:
                style = parts
        elif s.lower().startswith("dialogue:"):
            body = s.split(",", 9)[-1]
            lines = max(lines, body.count("\\N") + 1)
    if play_y is None or style is None:
        return None
    fontsize = float(style[2])
    alignment = int(style[18])
    margin_v = float(style[21])
    line_h = fontsize * 1.2
    if alignment in (1, 2, 3):        # 底部
        bottom = play_y - margin_v
        top = bottom - line_h * max(1, lines)
    elif alignment in (4, 5, 6):      # 顶部
        top = margin_v
        bottom = top + line_h * max(1, lines)
    else:                             # 中部
        bottom = play_y / 2 + line_h * max(1, lines) / 2
        top = bottom - line_h * max(1, lines)
    return top, bottom


def erased_band_y(run: dict) -> tuple[float, float] | None:
    """被擦除区域的纵向范围 (y0, y1)。

    优先取 erase 阶段的 mask_rect（[x0,y0,x1,y1]）；
    复用上一轮擦除结果的 run 里没有 rect，退回 detection.detail 的 y0/y1。
    """
    erase = next((s for s in run.get("stages", []) if s.get("name") == "erase"), None)
    if erase and erase.get("rect"):
        _, y0, _, y1 = erase["rect"]
        return float(y0), float(y1)
    det = (run.get("detection") or {}).get("detail") or {}
    if det.get("y0") is not None and det.get("y1") is not None:
        return float(det["y0"]), float(det["y1"])
    return None


def burned_sub_gap(run: dict) -> float | None:
    """烧录字幕与擦除带在纵向的间距（px）。重叠记 0。"""
    band = erased_band_y(run)
    if not band:
        return None
    y0, y1 = band
    ass_path = ROOT / run.get("ass", "")
    if not ass_path.is_file():
        return None
    box = ass_text_box(ass_path)
    if not box:
        return None
    top, bottom = box
    if bottom < y0:
        return y0 - bottom
    if top > y1:
        return top - y1
    return 0.0


def translation_fallback(segments) -> tuple[int, int, float]:
    """译文**静默回退原文**的段数占比（口径见 spec/qa.yaml 的 translation_fallback_ratio）。

    为什么单独一条：R7 实测过一次「13/13 段未翻译，退出码仍是 0，成片看不出异常」。
    单段判据（asr_empty_segment 里那条 `tgt == src`）只会在 run 级报 HOLD，
    **拦不住「整条片子其实没翻」** → 需要一个占比口径的硬判据。

    返回 (参与统计的段数, 回退段数, 占比)。src 为空的段不计入分母（那是另一个问题）。
    """
    tot = same = 0
    for s in segments or []:
        src = (s.get("src") or "").strip()
        tgt = (s.get("tgt") or "").strip()
        if not src:
            continue
        tot += 1
        if tgt == src:
            same += 1
    return tot, same, (same / tot if tot else 0.0)


def check_runs(spec: Spec) -> list[Unit]:
    reviews_path = ROOT / "results" / "human_review" / "reviews.json"
    reviews = {}
    if reviews_path.is_file():
        reviews = json.loads(reviews_path.read_text(encoding="utf-8"))
    # 片段换过版本 → 旧打分作废（id 不变但画面已变，不能拿旧分当新分）
    items_path = ROOT / "results" / "human_review" / "items" / "items.json"
    if items_path.is_file():
        d = json.loads(items_path.read_text(encoding="utf-8"))
        items = d.get("items") if isinstance(d, dict) else d
        if isinstance(items, list):
            from eval.human_review.build_packet import split_stale_reviews
            reviews, _stale = split_stale_reviews(items, reviews)

    scen_dir = ROOT / "results" / "scenarios"
    out = []
    for run_file in sorted(scen_dir.glob("*/run.json")):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        sid = run_file.parent.name
        u = Unit("run", sid, f"{sid}（{run.get('label', '')}）")
        segs = run.get("segments") or []
        # —— ASR 空段 / 与原文相同
        for s in segs:
            src = (s.get("src") or "").strip()
            tgt = (s.get("tgt") or "").strip()
            if not src:
                u.fail(spec, "asr_empty_segment", s.get("index"),
                       f"第 {s.get('index')} 段 ASR 原文为空")
            elif not tgt:
                u.fail(spec, "asr_empty_segment", s.get("index"),
                       f"第 {s.get('index')} 段译文为空")
            elif tgt == src:
                u.fail(spec, "asr_empty_segment", s.get("index"),
                       f"第 {s.get('index')} 段译文与原文完全相同")
        # —— 翻译保真度：静默回退原文的段占比（TODО #10）
        n_tot, n_same, fb_ratio = translation_fallback(segs)
        if n_tot and not spec.passes("translation_fallback_ratio", fb_ratio):
            u.fail(spec, "translation_fallback_ratio", round(fb_ratio, 4),
                   f"译文静默回退原文：{n_same}/{n_tot} 段（{fb_ratio:.0%}）")
        # —— 时间槽
        for s in segs:
            try:
                dur = float(s.get("end", 0)) - float(s.get("start", 0))
            except (TypeError, ValueError):
                continue
            if not spec.passes("short_time_slot", dur):
                u.fail(spec, "short_time_slot", round(dur, 2),
                       f"第 {s.get('index')} 段时间槽过短")
        # —— 变速
        comp = next((s for s in run.get("stages", []) if s.get("name") == "compose_audio"), None)
        if comp:
            stats = comp.get("stats") or {}
            n = int(stats.get("segments") or len(segs) or 0)
            over = int(stats.get("overshoot") or 0)
            if n:
                ratio = over / n
                if not spec.passes("tts_overshoot", ratio):
                    u.fail(spec, "tts_overshoot", round(ratio, 3),
                           f"{over}/{n} 段变速超限")
            mt = stats.get("max_required_tempo")
            if mt is not None and not spec.passes("max_required_tempo", float(mt)):
                u.fail(spec, "max_required_tempo", round(float(mt), 3),
                       "单段所需变速超过引擎上限")
        # —— 烧录字幕纵向错位
        gap = burned_sub_gap(run)
        if gap is not None and not spec.passes("burned_sub_position_mismatch", gap):
            u.fail(spec, "burned_sub_position_mismatch", round(gap, 1),
                   "烧录字幕没有落在被擦除的带子里")
        # —— 人评分
        rv = reviews.get(sid) or {}
        if not rv.get("overall"):
            u.fail(spec, "human_review_not_scored", None,
                   "成片没有人工整体分")
        out.append(u)
    return out


# ———————————————————————— 报告 ————————————————————————

def write_report(spec: Spec, units: list[Unit]) -> dict:
    by_rule: dict[str, dict] = {}
    for u in units:
        for h in u.hits:
            e = by_rule.setdefault(h["rule"], {
                "severity": h["severity"], "source": h["source"],
                "threshold": h["threshold"], "op": h["op"], "unit": h["unit"],
                "fix": h["fix"], "hits": [],
            })
            e["hits"].append({"subject": h["subject"], "value": h["value"],
                              "message": h["message"]})
    verdicts = [u.verdict(spec) for u in units]
    report = {
        "spec": str(SPEC_PATH.relative_to(ROOT)).replace("\\", "/"),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "units": len(units),
            "pass": verdicts.count("PASS"),
            "hold": verdicts.count("HOLD"),
            "reject": verdicts.count("REJECT"),
            "rules_triggered": len(by_rule),
        },
        "by_rule": by_rule,
        "units": [
            {"scope": u.scope, "subject": u.subject, "verdict": u.verdict(spec),
             "hits": u.hits}
            for u in units
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    write_rejected_md(report)
    return report


def write_rejected_md(report: dict):
    """打回清单：按规则分组 → 对象 / 实测 / 阈值 / 怎么改。"""
    lines = ["# QA 门禁打回清单", "",
             f"生成时间：{report['generated_at']}　｜　规格：`{report['spec']}`", "",
             f"判定主体 {report['summary']['units']} 个："
             f"**PASS {report['summary']['pass']}** / "
             f"HOLD {report['summary']['hold']} / "
             f"**REJECT {report['summary']['reject']}**", ""]
    order = ["reject", "hold"]
    sev_cn = {"reject": "打回（硬规则）", "hold": "需人工确认"}
    for sev in order:
        rows = [(rid, e) for rid, e in report["by_rule"].items() if e["severity"] == sev]
        if not rows:
            continue
        lines.append(f"## {sev_cn[sev]}")
        lines.append("")
        for rid, e in sorted(rows, key=lambda kv: -len(kv[1]["hits"])):
            thr = "—"
            if e["threshold"] is not None:
                thr = f"{e['op']} {e['threshold']}"
                if e["unit"]:
                    thr += f" {e['unit']}"
            lines.append(f"### `{rid}`　触发 {len(e['hits'])} 次　（阈值来源：{e['source']}）")
            lines.append("")
            lines.append(f"- 判定阈值：{thr}")
            lines.append(f"- 要改什么：{e['fix'] or '—'}")
            lines.append("")
            lines.append("| 对象 | 实测 | 说明 |")
            lines.append("|---|---|---|")
            for h in e["hits"]:
                lines.append(f"| {h['subject']} | {h['value']} | {h['message']} |")
            lines.append("")
    if not report["by_rule"]:
        lines.append("## 全部通过")
        lines.append("")
        lines.append("没有任何规则被触发。")
        lines.append("")
    REJECTED_PATH.write_text("\n".join(lines), encoding="utf-8")


def print_summary(report: dict):
    s = report["summary"]
    print(f"QA 门禁：{s['units']} 个主体 → "
          f"PASS {s['pass']} / HOLD {s['hold']} / REJECT {s['reject']}")
    if not report["by_rule"]:
        return
    print()
    rows = sorted(report["by_rule"].items(),
                  key=lambda kv: (0 if kv[1]["severity"] == "reject" else 1, -len(kv[1]["hits"])))
    for rid, e in rows:
        thr = f"{e['op']} {e['threshold']}" if e["threshold"] is not None else "—"
        print(f"  [{e['severity']:>6}] {rid:<30} {len(e['hits']):>2} 次   阈值 {thr}")
        for h in e["hits"][:3]:
            print(f"             - {h['subject']}: {h['message']}")
        if len(e["hits"]) > 3:
            print(f"             - …另有 {len(e['hits']) - 3} 条，见报告")


def main():
    ap = argparse.ArgumentParser(description="按 spec/qa.yaml 判定数据/产物准入门禁")
    ap.add_argument("--scope", default="all",
                    choices=["all", "asset", "case", "run"])
    ap.add_argument("--json-only", action="store_true", help="只写 JSON，不打屏")
    args = ap.parse_args()

    spec = load_spec()
    units: list[Unit] = []
    if args.scope in ("all", "asset"):
        units += check_assets(spec, collect_assets())
    if args.scope in ("all", "case"):
        units += check_cases(spec, load_erase_records())
    if args.scope in ("all", "run"):
        units += check_runs(spec)

    report = write_report(spec, units)
    if not args.json_only:
        print_summary(report)
        print()
        print(f"报告：{REPORT_PATH.relative_to(ROOT)}")
        print(f"打回清单：{REJECTED_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
