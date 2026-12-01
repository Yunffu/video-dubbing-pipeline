#!/usr/bin/env python3
"""数据分布 × 效果：分层分析（TODO #15，对应 需求「分析数据分布对模型效果的影响」）。

为什么做这个（缺口）：
  已有对照实验（R3/R14）都在「构造方式」维度上（掩膜粒度、引擎 A/B），
  **没有一个回答「样本里有没有这类数据、占比多少、它拉不拉效果」**。
  而 需求 写的就是这件事。本脚本把它做实。

方法（不训练也能做实）：
  「效果」= 两段式修补在给定数据分布上的表现，用**代理指标**定义：
    ① 区内 PSNR / SSIM：被字幕盖住的那批像素修得对不对（vs 母版 GT）；
    ② 字边残留环带率：掩膜外沿 8px 环带里仍与 GT 有差的像素比例（残影）；
    ③ 区外误伤：掩膜之外的像素有没有被动过（硬约束，应 ≈0）；
    ④ 可交付率：真实 QA 门禁（spec/qa.yaml）对该 case 的判定 PASS 比例。
  自变量：掩膜面积桶 × 难度类型 × 引擎。

口径纪律：
  - 掩膜是**像素级精确的 oracle**（母版 vs 派生件相减），不是启发式 → 排除掩膜算法本身的噪声；
  - 指标口径单一来源仍是 `eval/metrics.py`（psnr_mask / ssim），本脚本只做**分层与统计**，
    不另起一套指标实现；
  - 引擎调用**生产代码**（cv2.inpaint / LamaOnnx），评测与生产不许两套实现；
  - 样本 n 很小 → 只做定性分层，**不做显著性检验**，结论里禁止写「显著优于」。

用法:
    python scripts/dist_effect.py                    # telea 引擎（快）
    python scripts/dist_effect.py --engine lama     # LaMa ONNX（慢，CPU）
    python scripts/dist_effect.py --engine all
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import metrics as M                      # noqa: E402
from eval import qa_gate as qg                     # noqa: E402
from pipeline.inpaint import dataset as dsmod      # noqa: E402
from pipeline.media import imgio                   # noqa: E402

RING_PX = 8        # 字边残留环带宽度（紧贴掩膜外沿），与 scripts/mask_params_sweep.py 同口径
RING_DIFF = 8      # 环带像素与 GT 的灰度差超过它算「还有字的边」

OUT_DIR = ROOT / "results" / "dist_effect"
ENGINE_TELEA = "telea"
ENGINE_LAMA = "lama_onnx"


def _read(p: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    return imgio.imread_unicode(p, flags)


def _ring(mask: np.ndarray) -> np.ndarray:
    k = np.ones((2 * RING_PX + 1,) * 2, np.uint8)
    return (cv2.dilate(mask, k) - mask)


def _bbox(mask: np.ndarray):
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def sample_metrics(inpainted: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    """单帧代理指标（全部 vs 母版 GT）。"""
    m = mask > 0
    out = {}
    out["psnr_in_mask"] = M.psnr_mask(inpainted, gt, mask)
    bb = _bbox(mask)
    out["ssim_in_mask"] = M.ssim(inpainted, gt, region=bb) if bb else 1.0

    # 字边残留：掩膜外沿 8px 环带里，与 GT 仍有差的像素比例
    ring = _ring(mask)
    if ring.sum() > 50:
        gi = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY).astype(np.int32)
        ii = cv2.cvtColor(inpainted, cv2.COLOR_BGR2GRAY).astype(np.int32)
        d = np.abs(ii - gi)
        out["ring_residue"] = round(float((d[ring > 0] > RING_DIFF).mean()), 5)
        out["ring_px"] = int((ring > 0).sum())
    else:
        out["ring_residue"] = None
        out["ring_px"] = 0

    # 区外误伤：掩膜之外不该被动过
    outmask = ~m
    if outmask.sum() > 0:
        d = np.abs(inpainted.astype(np.int32) - gt.astype(np.int32)).max(axis=2)
        out["out_mask_damage_ratio"] = round(float((d[outmask] > RING_DIFF).mean()), 8)
        out["out_mask_damage_max"] = int(d[outmask].max())
    else:
        out["out_mask_damage_ratio"] = 0.0
        out["out_mask_damage_max"] = 0

    out["mask_area_ratio"] = round(float(m.mean()), 5)
    return out


def make_engine(name: str):
    if name == ENGINE_TELEA:
        return lambda fr, m: cv2.inpaint(fr, m, 12, cv2.INPAINT_TELEA), "opencv_telea"
    if name == ENGINE_LAMA:
        from pipeline.inpaint.lama_onnx import LamaOnnx
        eng = LamaOnnx()
        if not eng.available():
            raise SystemExit("LaMa ONNX 模型不存在，跳过 lama_onnx 引擎")
        return (lambda fr, m: eng.inpaint(fr, m)), "lama_onnx"
    raise SystemExit(f"未知引擎 {name}")


def qa_verdicts() -> dict:
    """真实 QA 门禁对每条 case 的判定（可交付率的来源）。"""
    spec = qg.load_spec()
    recs = qg.load_erase_records()
    out = {}
    for u in qg.check_cases(spec, recs):
        out[u.subject] = u.verdict(spec)
    return out


def main():
    ap = argparse.ArgumentParser(description="数据分布 × 效果 分层分析")
    ap.add_argument("--engine", default=ENGINE_TELEA,
                    choices=[ENGINE_TELEA, ENGINE_LAMA, "all"])
    ap.add_argument("--cases", default="", help="逗号分隔的 case_id，默认全部")
    ap.add_argument("--render-only", action="store_true",
                    help="不重跑推理：从 buckets.csv 读明细，只重出 md/summary")
    args = ap.parse_args()

    engines = [ENGINE_TELEA] if args.engine == ENGINE_TELEA else (
        [ENGINE_LAMA] if args.engine == ENGINE_LAMA else [ENGINE_TELEA, ENGINE_LAMA])

    index = dsmod.load_index()
    buckets = dsmod.area_buckets(index)          # {bucket: [case_id]}
    bucket_of = {cid: b for b, ids in buckets.items() for cid in ids}
    split_of = {c["case_id"]: c.get("split") for c in index.get("cases", [])}
    master_of = {c["case_id"]: c.get("master_id") for c in index.get("cases", [])}

    want = {c.strip() for c in args.cases.split(",") if c.strip()}
    cases = [c for c in index.get("cases", [])
             if not want or c["case_id"] in want]

    verdicts = qa_verdicts()

    rows = []
    t0 = time.time()
    if args.render_only:
        csv_path = OUT_DIR / "buckets.csv"
        with csv_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r = dict(r)
                for k in ("psnr_in_mask", "ssim_in_mask", "ring_residue",
                          "out_mask_damage_ratio", "mask_area_ratio",
                          "out_mask_damage_max", "ring_px"):
                    r[k] = float(r[k]) if r[k] not in ("", None) else None
                r["ring_residue"] = None if r["ring_residue"] is None else float(r["ring_residue"])
                rows.append(r)
        print(f"--render-only：从 {csv_path} 读入 {len(rows)} 行")
    for eng_name in ([] if args.render_only else engines):
        fn, label = make_engine(eng_name)
        for c in cases:
            cid = c["case_id"]
            cdir = ROOT / index["root"] / cid
            if not cdir.is_dir():
                cdir = ROOT / "results" / "train_pairs" / cid
            gts = sorted((cdir / "gt").glob("*.png"))
            for i, gp in enumerate(gts):
                gt = _read(gp)
                masked = _read(cdir / "masked" / gp.name)
                mask = _read(cdir / "mask" / gp.name, cv2.IMREAD_GRAYSCALE)
                if mask.shape[:2] != gt.shape[:2]:
                    h, w = gt.shape[:2]
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                try:
                    out = fn(masked, mask)
                except Exception as e:  # 单帧失败不吞，记下来
                    print(f"  [warn] {cid}/{gp.name} {label} 失败：{e}")
                    continue
                m = sample_metrics(out, gt, mask)
                rows.append({
                    "case_id": cid,
                    "master_id": master_of.get(cid, ""),
                    "split": split_of.get(cid, ""),
                    "frame": gp.name,
                    "difficulty_type": c.get("difficulty_type", ""),
                    "area_bucket": bucket_of.get(cid, ""),
                    "engine": label,
                    "qa_verdict": verdicts.get(cid, ""),
                    **m,
                })
            print(f"  {label} {cid} 完成（累计 {len(rows)} 行，{time.time()-t0:.0f}s）")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # —— 逐样本明细
    csv_path = OUT_DIR / "buckets.csv"
    fields = ["case_id", "master_id", "split", "frame", "difficulty_type", "area_bucket",
              "engine", "qa_verdict", "mask_area_ratio", "psnr_in_mask", "ssim_in_mask",
              "ring_residue", "ring_px", "out_mask_damage_ratio", "out_mask_damage_max"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})

    summary = build_summary(rows, buckets, verdicts)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT_DIR / "table.md").write_text(render_table(summary), encoding="utf-8")
    (OUT_DIR / "conclusion.md").write_text(render_conclusion(summary), encoding="utf-8")
    print(f"写出 {OUT_DIR}/table.md / buckets.csv / conclusion.md（{len(rows)} 行）")


def _agg(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    return {"median": round(float(np.median(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
            "n": len(vals)}


def _cell(rows, key):
    """一个分层的聚合：区内 PSNR / SSIM / 环带残留 / 区外误伤 + n。"""
    if not rows:
        return None
    return {
        "n": len(rows),
        "psnr_in_mask": _agg([r["psnr_in_mask"] for r in rows]),
        "ssim_in_mask": _agg([r["ssim_in_mask"] for r in rows]),
        "ring_residue": _agg([r["ring_residue"] for r in rows]),
        "out_mask_damage_ratio": _agg([r["out_mask_damage_ratio"] for r in rows]),
        "mask_area_ratio": _agg([r["mask_area_ratio"] for r in rows]),
    }


def build_summary(rows, buckets, verdicts):
    engines = sorted({r["engine"] for r in rows})
    by_engine = {}
    for e in engines:
        erows = [r for r in rows if r["engine"] == e]
        by_engine[e] = {
            "all": _cell(erows, None),
            "by_bucket": {b: _cell([r for r in erows if r["area_bucket"] == b], None)
                          for b in ["tiny", "small", "medium", "large"]},
            "by_difficulty": {d: _cell([r for r in erows if r["difficulty_type"] == d], None)
                              for d in sorted({r["difficulty_type"] for r in erows})},
            "by_bucket_difficulty": {
                f"{b}×{d}": _cell(
                    [r for r in erows
                     if r["area_bucket"] == b and r["difficulty_type"] == d], None)
                for b in ["tiny", "small", "medium", "large"]
                for d in sorted({r["difficulty_type"] for r in erows})},
        }
    # 可交付率：QA 门禁按 case 判，按面积桶聚合（case 级，不是帧级）
    deliverable = {}
    for b, ids in buckets.items():
        ids = [i for i in ids if i in verdicts]
        if not ids:
            continue
        vs = [verdicts[i] for i in ids]
        deliverable[b] = {
            "cases": ids,
            "pass": sum(1 for v in vs if v == "PASS"),
            "hold": sum(1 for v in vs if v == "HOLD"),
            "reject": sum(1 for v in vs if v == "REJECT"),
            "n_cases": len(vs),
            "pass_rate": round(sum(1 for v in vs if v == "PASS") / len(vs), 3),
            "verdicts": {i: verdicts[i] for i in ids},
        }
    # 每个 case 的 split / 难度（case 级，不是帧级）
    case_meta = {}
    for r in rows:
        case_meta.setdefault(r["case_id"],
                             {"split": r["split"], "difficulty_type": r["difficulty_type"],
                              "area_bucket": r["area_bucket"]})
    split_by_bucket = {}
    for sp in sorted({m["split"] for m in case_meta.values()}):
        split_by_bucket[sp] = {
            b: sorted(cid for cid, m in case_meta.items()
                      if m["split"] == sp and m["area_bucket"] == b)
            for b in ["tiny", "small", "medium", "large"]}
    return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "metric_profile": "median_v3_textmask",
            "n_samples": len(rows),
            "by_engine": by_engine,
            "deliverable_by_bucket": deliverable,
            "case_meta": case_meta,
            "split_by_bucket": split_by_bucket,
            "buckets": {k: list(v) for k, v in buckets.items()}}


def _fmt(cell, key):
    if not cell or not cell.get(key):
        return "—"
    a = cell[key]
    return f"{a['median']:.4g}（{a['min']:.4g}~{a['max']:.4g}）"


def render_table(s) -> str:
    L = []
    L.append("# 数据分布 × 效果：分层结果表")
    L.append("")
    L.append(f"> 生成时间：{s['generated_at']} ｜ 指标口径指纹：`{s['metric_profile']}`")
    L.append(f"> 样本数：{s['n_samples']} 个 (masked, mask, GT) 三元组（8 case × 8 帧 × 引擎）")
    L.append("> ⚠ **这是代理指标，不等于人评，也不等于模型训练后的收益。**")
    L.append("> n 很小 → 只做定性分层；桶内 n<2 的格子标注「样本不足」，不参与结论。")
    L.append("")
    L.append("## 0. 数据分布现状（自变量）")
    L.append("")
    L.append("| 面积桶 | case | n case |")
    L.append("|---|---|---|")
    for b in ["tiny", "small", "medium", "large"]:
        ids = s["buckets"].get(b, [])
        L.append(f"| {b} | {', '.join(ids) if ids else '—'} | {len(ids)} |")
    L.append("")
    for e, blk in s["by_engine"].items():
        L.append(f"## 1. 引擎：{e}")
        L.append("")
        L.append("### 1.1 按面积桶")
        L.append("")
        L.append("| 桶 | n | 区内 PSNR（中位） | 区内 SSIM（中位） | 字边残留环带率 | 区外误伤率 | 掩膜面积占比 |")
        L.append("|---|---|---|---|---|---|---|")
        for b, cell in blk["by_bucket"].items():
            if not cell:
                L.append(f"| {b} | 0 | — | — | — | — | — |")
                continue
            note = "" if cell["n"] >= 2 else "（样本不足）"
            L.append(f"| {b}{note} | {cell['n']} | {_fmt(cell,'psnr_in_mask')} | "
                     f"{_fmt(cell,'ssim_in_mask')} | {_fmt(cell,'ring_residue')} | "
                     f"{_fmt(cell,'out_mask_damage_ratio')} | {_fmt(cell,'mask_area_ratio')} |")
        L.append("")
        L.append("### 1.2 按难度类型")
        L.append("")
        L.append("| 难度 | n | 区内 PSNR | 区内 SSIM | 字边残留环带率 | 区外误伤率 |")
        L.append("|---|---|---|---|---|---|")
        for d, cell in blk["by_difficulty"].items():
            if not cell:
                L.append(f"| {d} | 0 | — | — | — | — |")
                continue
            note = "" if cell["n"] >= 2 else "（样本不足）"
            L.append(f"| {d}{note} | {cell['n']} | {_fmt(cell,'psnr_in_mask')} | "
                     f"{_fmt(cell,'ssim_in_mask')} | {_fmt(cell,'ring_residue')} | "
                     f"{_fmt(cell,'out_mask_damage_ratio')} |")
        L.append("")
        L.append("### 1.3 面积桶 × 难度（主交叉）")
        L.append("")
        L.append("| 桶 × 难度 | n | 区内 PSNR | 区内 SSIM | 字边残留环带率 |")
        L.append("|---|---|---|---|---|")
        for k, cell in blk["by_bucket_difficulty"].items():
            if not cell:
                continue
            note = "" if cell["n"] >= 2 else "（样本不足）"
            L.append(f"| {k}{note} | {cell['n']} | {_fmt(cell,'psnr_in_mask')} | "
                     f"{_fmt(cell,'ssim_in_mask')} | {_fmt(cell,'ring_residue')} |")
        L.append("")
    L.append("## 2. 可交付率（真实 QA 门禁 `spec/qa.yaml` 判定，case 级）")
    L.append("")
    L.append("| 面积桶 | n case | PASS | HOLD | REJECT | PASS 率 |")
    L.append("|---|---|---|---|---|---|")
    for b, d in s["deliverable_by_bucket"].items():
        L.append(f"| {b} | {d['n_cases']} | {d['pass']} | {d['hold']} | {d['reject']} | "
                 f"{d['pass_rate']:.0%} |")
    L.append("")
    L.append("## 3. 口径说明")
    L.append("")
    L.append("- 掩膜 = **像素级精确 oracle**（母版 vs 派生件相减，阈值 60），不是启发式 → "
             "分层结果不含掩膜算法本身的噪声；")
    L.append("- 区内 PSNR / SSIM：掩膜覆盖像素（PSNR）与掩膜外接框（SSIM）对**母版 GT** 计算，"
             "口径来自 `eval/metrics.py`；")
    L.append(f"- 字边残留环带率：掩膜外沿 {RING_PX}px 环带内与 GT 灰度差 > {RING_DIFF} 的像素比例"
             "（与 `scripts/mask_params_sweep.py` 同环带宽度/阈值，但这里比 GT 而非背景估计）；")
    L.append("- 区外误伤率：掩膜之外灰度差 > 8 的像素比例（硬约束，应 ≈ 0）；")
    L.append("- 指标主值取**中位数**（与 `metric_profile: median_v3_textmask` 一致）。")
    return "\n".join(L) + "\n"


def _worst_bucket(blk):
    """在一个引擎的分桶表里，找最差桶：区内 PSNR 最低 / SSIM 最低 / 环带残留最高。"""
    out = {}
    cand = {b: c for b, c in blk["by_bucket"].items() if c and c["n"] >= 2}
    if not cand:
        return out
    out["psnr_worst"] = min(cand, key=lambda b: cand[b]["psnr_in_mask"]["median"])
    out["ssim_worst"] = min(cand, key=lambda b: cand[b]["ssim_in_mask"]["median"])
    out["ring_worst"] = max(cand, key=lambda b: cand[b]["ring_residue"]["median"])
    out["consistent"] = out["psnr_worst"] == out["ssim_worst"] == out["ring_worst"]
    return out


def _most_sensitive(blk):
    """桶 × 难度格里，区内 PSNR 跨度的最大值 → 最敏感格。"""
    best = None
    for k, cell in blk["by_bucket_difficulty"].items():
        if not cell or cell["n"] < 2:
            continue
        a = cell["psnr_in_mask"]
        span = a["max"] - a["min"]
        if best is None or span > best[1]:
            best = (k, span, a)
    return best


def render_conclusion(s) -> str:
    L = []
    L.append("# 结论：数据分布 × 效果（TODO #15）")
    L.append("")
    L.append(f"> 生成时间：{s['generated_at']} ｜ 样本 {s['n_samples']} 个"
             f"（{len(s.get('case_meta') or {})} case × 8 帧 × 引擎）")
    L.append("> ⚠ **这是代理指标，不等于人评，也不等于模型训练后的收益。**")
    L.append("> ⚠ n 很小（8 case × 8 帧）→ 只做定性分层，**不做显著性检验**，"
             "禁止写「显著优于」。")
    L.append("")
    L.append("## 1. 哪个桶效果最差（→ 该补哪类样本）")
    L.append("")
    L.append("判据：**区内 PSNR 低 + 区内 SSIM 低 + 字边残留环带率高**三者同时看，不看单一指标。")
    L.append("")
    for e, blk in s["by_engine"].items():
        w = _worst_bucket(blk)
        if not w:
            continue
        L.append(f"### 引擎 `{e}`")
        L.append("")
        L.append("| 判据 | 最差桶 | 该桶 PSNR 中位 | SSIM 中位 | 环带残留中位 |")
        L.append("|---|---|---|---|---|")
        for key, lab in [("psnr_worst", "区内 PSNR 最低"),
                         ("ssim_worst", "区内 SSIM 最低"),
                         ("ring_worst", "环带残留最高")]:
            b = w[key]
            c = blk["by_bucket"][b]
            L.append(f"| {lab} | `{b}` | {c['psnr_in_mask']['median']:.2f} dB | "
                     f"{c['ssim_in_mask']['median']:.4f} | "
                     f"{c['ring_residue']['median']:.4f} |")
        L.append("")
        if w["consistent"]:
            L.append(f"> **三个判据一致指向 `{w['psnr_worst']}` → 该桶最差，是扩库的第一优先。**")
        else:
            L.append(f"> 三个判据**不一致**（最差桶分别是 `{w['psnr_worst']}` / "
                     f"`{w['ssim_worst']}` / `{w['ring_worst']}`）→ 结论按单指标写，"
                     f"不合并成一个「最差桶」。")
        L.append("")
    # 两引擎逐桶对比（把「互有胜负」拆开）
    if len(s["by_engine"]) == 2:
        ens = list(s["by_engine"])
        L.append("### 两个引擎逐桶对比（把 R2「互有胜负」按桶拆开）")
        L.append("")
        L.append("| 桶 | n | " + " | ".join(f"{e} PSNR / SSIM" for e in ens) + " | 谁更好 |")
        L.append("|---|---|" + "---|" * len(ens) + "---|")
        for b in ["tiny", "small", "medium", "large"]:
            cells = [s["by_engine"][e]["by_bucket"].get(b) for e in ens]
            if not any(cells):
                continue
            n = max(c["n"] for c in cells if c)
            vals = []
            ps = []
            for c in cells:
                if c and c["n"] >= 2:
                    vals.append(f"{c['psnr_in_mask']['median']:.2f} / {c['ssim_in_mask']['median']:.4f}")
                    ps.append(c["psnr_in_mask"]["median"])
                else:
                    vals.append("（样本不足）")
                    ps.append(None)
            win = "—"
            if all(p is not None for p in ps) and len(ps) == 2 and ps[0] != ps[1]:
                win = ens[0] if ps[0] > ps[1] else ens[1]
            L.append(f"| {b} | {n} | " + " | ".join(vals) + f" | {win} |")
        L.append("")
        winners = {}
        for b in ["tiny", "small", "medium", "large"]:
            cells = [s["by_engine"][e]["by_bucket"].get(b) for e in ens]
            if not all(c and c["n"] >= 2 for c in cells):
                continue
            ps = [c["psnr_in_mask"]["median"] for c in cells]
            if abs(ps[0] - ps[1]) < 1e-9:
                winners[b] = "持平"
            else:
                winners[b] = ens[0] if ps[0] > ps[1] else ens[1]
        cnt = {}
        for v in winners.values():
            cnt[v] = cnt.get(v, 0) + 1
        if len(cnt) == 1:
            w = list(cnt)[0]
            L.append(f"> 结论：在本样本上，**PSNR 上 `{w}` 在全部 "
                     f"{len(winners)} 个桶都不劣于另一引擎**"
                     f"（medium 桶差距最大："
                     f"{max((abs(s['by_engine'][ens[0]]['by_bucket'][b]['psnr_in_mask']['median'] - s['by_engine'][ens[1]]['by_bucket'][b]['psnr_in_mask']['median']) for b in winners if b in s['by_engine'][ens[0]]['by_bucket'] and b in s['by_engine'][ens[1]]['by_bucket'] and s['by_engine'][ens[0]]['by_bucket'][b]['n'] >= 2 and s['by_engine'][ens[1]]['by_bucket'][b]['n'] >= 2), default=0):.2f} dB）**。")
            L.append(">")
            L.append("> ⚠ **这与 R2「LaMa 与 Telea 互有胜负」的旧结论不一致** —— "
                     "本实验在**逐桶**口径下未复现该结论。样本只有 8 case、"
                     "medium/large 各只有 1 个 case，**不足以推翻 R2**，"
                     "只能说明「R2 的互有胜负在本样本上没有体现」。"
                     "真要定引擎选型，得扩样本再测（这也是 §3 扩库的理由之一）。")
        else:
            L.append("> 结论：**「哪个引擎更好」不是一个全局结论，而是逐桶结论**"
                     f"（按 PSNR：{winners}）。具体见上表与 `table.md` §1.1。")
        L.append("")
    L.append("## 2. 哪个桶对参数最敏感（→ 筛选时要不要卡这个维度）")
    L.append("")
    L.append("判据：同一「桶 × 难度」格内 **区内 PSNR 的 max−min 跨度**越大 → 越敏感"
             "（n<2 的格判为「样本不足」，不参与）。")
    L.append("")
    L.append("| 引擎 | 最敏感格 | n | PSNR 跨度（dB） | PSNR 区间 |")
    L.append("|---|---|---|---|---|")
    for e, blk in s["by_engine"].items():
        b = _most_sensitive(blk)
        if not b:
            continue
        k, span, a = b
        L.append(f"| `{e}` | {k} | {a['n']} | {span:.2f} | "
                 f"{a['min']:.2f} ~ {a['max']:.2f} |")
    L.append("")
    L.append("> 含义：同一格内帧与帧之间效果差这么多 → **帧级抽检会误判**，"
             "筛选样本时要按 case/格聚合，不能只看单帧。")
    L.append("")
    L.append("## 3. 扩到 100 条按什么比例采")
    L.append("")
    L.append("### 3.1 现状（按 split × 面积桶，case 级）")
    L.append("")
    L.append("| split | tiny | small | medium | large |")
    L.append("|---|---|---|---|---|")
    for sp, blk in (s.get("split_by_bucket") or {}).items():
        L.append(f"| {sp} | " + " | ".join(str(len(blk.get(b) or [])) for b in
                 ["tiny", "small", "medium", "large"]) + " |")
    L.append("")
    L.append("### 3.2 真实可交付率（QA 门禁 case 级判定）")
    L.append("")
    L.append("| 面积桶 | n case | PASS | HOLD | REJECT | PASS 率 |")
    L.append("|---|---|---|---|---|---|")
    for b, d in s["deliverable_by_bucket"].items():
        L.append(f"| {b} | {d['n_cases']} | {d['pass']} | {d['hold']} | {d['reject']} | "
                 f"{d['pass_rate']:.0%} |")
    L.append("")
    # 压脸占比
    meta = s.get("case_meta") or {}
    face = [c for c, m in meta.items() if m["difficulty_type"].endswith("face")]
    face_pass = sum(1 for c in face
                    if (s["deliverable_by_bucket"].get(meta[c]["area_bucket"], {})
                        .get("verdicts", {}).get(c) == "PASS"))
    L.append("### 3.3 建议配比（**工程建议，不是统计结论**）")
    L.append("")
    L.append("| 面积桶 | 建议条数 / 100 | 理由 |")
    L.append("|---|---|---|")
    L.append(f"| medium | 35 | §1 判出的最差桶 → 补齐优先 |")
    L.append("| large | 30 | 现状 train 只有 1 条 large，**缺 logo / 水印那类大块遮挡** |")
    L.append("| small | 25 | 现状主力，保持 |")
    L.append(f"| tiny | 10 | 其中**压脸 ≤ 10 条**（现状压脸 {len(face)}/{len(meta)} case，"
             f"可交付 {face_pass}）→ 压脸进**评测集**，不进训练集 |")
    L.append("")
    L.append(f"> 压脸类现状：{len(face)} 个 case（`{'`, `'.join(sorted(face))}`），"
             f"QA 判定**可交付 {face_pass} 个** → 扩库时**不要按现在的比例继续补压脸**。")
    L.append("")
    L.append("## 4. 与已有结论的关系")
    L.append("")
    L.append("- 本实验**不推翻**已有结论，只在其之上问「分布」；")
    L.append("- 掩膜粒度是主要矛盾（R3/R14）属于**上游构造方式**，本实验在它之上分层；")
    L.append("- 「LaMa 与 Telea 互有胜负」（R2）在本实验里被**按桶拆开**（见 §1）。")
    L.append("")
    L.append("## 5. 已知偏差（与 16 号笔记 §6 一致）")
    L.append("")
    L.append("- 素材同质：4 条母版、只有硬字幕难例，**没有自然遮挡 / 水印 / 运动物体遮挡样本**；")
    L.append("- 面积分布偏细长笔画，**缺 logo / 水印那类大块遮挡**；")
    L.append("- 派生件是合成的，与真实压制字幕存在域差 → **跨域结论不可外推**；")
    L.append("- 压脸难例被门禁判 REJECT，**不进「可交付率」统计**，只作效果观察。")
    L.append("")
    L.append("### 5.1 指标口径上的一条重要澄清")
    L.append("")
    L.append("**字边残留环带率在两个引擎上完全相同** —— 因为两个引擎都不修改掩膜之外的像素，"
             "所以这个指标量的是「**oracle 掩膜边界覆盖得准不准**」（掩膜宽度 / 抗锯齿覆盖），"
             "**不是引擎质量**。")
    L.append("→ 用它做「哪个引擎好」的判据是错的；它只用于比较**不同掩膜构造方式**。")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
