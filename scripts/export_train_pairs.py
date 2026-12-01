#!/usr/bin/env python3
"""把评测 case 导出成**可训练**的三元组（masked / mask / GT）。

为什么导出（对着 需求 的「了解视频编辑模型的数据需求」）：
    评测集和训练集是两种东西。评测要的是「一条视频 + 一个指标」，
    训练要的是**逐帧的三元组**：被挖了洞的输入（masked）、洞的掩膜（mask）、
    以及该有的原图（GT）。这个仓库里的「合成 GT 法」天然能给出三者：
    母版 = GT，母版 + 烧录字幕 = 退化片，两者相减 = **像素级精确的 mask**。

与 LaMa / STTN / ProPainter 的训练对**同构**（都是 masked + mask + GT 三元组），
差别在 mask 的来源：它们多用人工/粗粒度 mask，我们用相减得到的精确 mask。

三条容易被忽略、但会直接决定训练结果的事（导出时就处理掉）：

    ① **划分必须按母版，不能按 case 随机**
       同一母版派生出的 5 条难例画面内容几乎一样 → 按 case 随机划分会让
       同一段画面同时出现在 train 与 val，指标虚高。→ 本脚本按 master_id 划分。
    ② **mask 要有噪声版本**
       我们的 mask 是像素级精确的，真实场景的 mask 是人画的、很粗。
       只用精确 mask 训练 → 模型在真实 mask 上会掉点。
       → 额外导出**膨胀版** mask（确定性膨胀，训练时再叠加随机抖动）。
    ③ **mask 面积分布要记下来**
       我们的是「细长字幕笔画」，真实场景还有大块遮挡（logo、水印）。
       → 每个 case 的 mask 面积占比写进 meta，分布写进 dataset.json。

用法：
    python scripts/export_train_pairs.py                 # 导出 8 条字幕难例 × 8 帧
    python scripts/export_train_pairs.py --frames 12 --out results/train_pairs
    python scripts/export_train_pairs.py --report-only   # 只看统计，不导出
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.media.imgio import imwrite_unicode  # noqa: E402

OUT_DIR = ROOT / "results" / "train_pairs"
DATASET_JSON = OUT_DIR / "dataset.json"

# 与 eval/metrics.py、pipeline/face_sub.py 的 oracle mask 同一阈值口径
ORACLE_THR = 60
N_FRAMES = 8
# 真实场景 mask 更粗 → 膨胀版（确定性；训练时再叠加随机抖动）
DILATE_PX = 5
# 子标题类难例才有「字幕可擦」这回事
SUBTITLE_TYPES = ("hard_sub_bottom", "hard_sub_face")


def sample_indices(total: int, n: int) -> list[int]:
    if total <= 0:
        return []
    return np.linspace(0, max(total - 1, 0), n).astype(int).tolist()


def read_frames(path: Path, idxs: list[int]) -> list[np.ndarray | None]:
    cap = cv2.VideoCapture(str(path))
    out: list[np.ndarray | None] = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        out.append(fr if ok else None)
    cap.release()
    return out


def per_frame_mask(gt: np.ndarray, deg: np.ndarray, thr: int = ORACLE_THR) -> np.ndarray:
    """逐帧的 oracle mask：母版与派生件相减（通道和 > thr 判为字幕像素）。"""
    diff = np.abs(gt.astype(np.int16) - deg.astype(np.int16)).sum(2)
    return (diff > thr).astype(np.uint8) * 255


def export_case(case: dict, outdir: Path, n_frames: int) -> dict | None:
    cid = case["case_id"]
    master = ROOT / case["master"]
    derived = ROOT / case["derived_file"]
    if not master.is_file() or not derived.is_file():
        print(f"跳过（素材缺失）{cid}")
        return None

    cap = cv2.VideoCapture(str(derived))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    idxs = sample_indices(total, n_frames)
    gts = read_frames(master, idxs)
    degs = read_frames(derived, idxs)

    cdir = outdir / cid
    for sub in ("gt", "masked", "mask", "mask_dilated"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    areas = []
    kept = 0
    for k, (g, d) in enumerate(zip(gts, degs)):
        if g is None or d is None:
            continue
        m = per_frame_mask(g, d)
        area = float((m > 0).mean())
        if area <= 0:
            continue                      # 这一帧没有字幕像素 → 不导出（不是训练样本）
        masked = d.copy()
        masked[m > 0] = 0                # 挖洞：输入就是「缺一块」的画面
        dil = cv2.dilate(m, np.ones((DILATE_PX * 2 + 1, DILATE_PX * 2 + 1), np.uint8))
        name = f"{k:06d}.png"
        # cv2.imwrite 在带中文的路径下会静默失败 → 统一走 imencode 写字节
        imwrite_unicode(cdir / "gt" / name, g)
        imwrite_unicode(cdir / "masked" / name, masked)
        imwrite_unicode(cdir / "mask" / name, m)
        imwrite_unicode(cdir / "mask_dilated" / name, dil)
        areas.append(area)
        kept += 1

    if not kept:
        print(f"跳过（没有字幕像素帧）{cid}")
        return None

    meta = {
        "case_id": cid,
        "master": case["master"],
        "master_id": Path(case["master"]).stem,
        "derived": case["derived_file"],
        "license": case.get("license", ""),
        "gt_master_sha256": case.get("gt_master_sha256", ""),
        "difficulty_type": case.get("difficulty_type", ""),
        "n_frames": kept,
        "frame_indices": idxs[:kept],
        "mask_area_ratio": {"mean": round(float(np.mean(areas)), 5),
                            "min": round(float(np.min(areas)), 5),
                            "max": round(float(np.max(areas)), 5)},
        "mask_thr": ORACLE_THR,
        "mask_dilate_px": DILATE_PX,
        "notes": "mask 为母版与派生件相减得到的像素级精确掩膜；"
                 "mask_dilated 为确定性膨胀版（真实场景 mask 更粗）",
    }
    (cdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    return meta


def build_split(masters: list[str], val_ratio: float = 0.25) -> dict:
    """**按母版划分**：同一母版的所有派生 case 必须落在同一侧。"""
    masters = sorted(masters)
    n_val = max(1, int(round(len(masters) * val_ratio))) if len(masters) > 1 else 0
    val = set(masters[-n_val:]) if n_val else set()
    return {"train": [m for m in masters if m not in val],
            "val": sorted(val)}


def main():
    ap = argparse.ArgumentParser(description="导出训练三元组（masked / mask / GT）")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--frames", type=int, default=N_FRAMES)
    ap.add_argument("--report-only", action="store_true", help="只统计，不写文件")
    args = ap.parse_args()

    cases = json.loads((ROOT / "assets" / "cases.json").read_text(encoding="utf-8"))["cases"]
    cases = [c for c in cases if c.get("difficulty_type") in SUBTITLE_TYPES]
    outdir = Path(args.out)
    if not args.report_only:
        outdir.mkdir(parents=True, exist_ok=True)

    metas = []
    for c in cases:
        if args.report_only:
            print(f"{c['case_id']}: {c['difficulty_type']} / {c['license']}")
            continue
        m = export_case(c, outdir, args.frames)
        if m:
            metas.append(m)
            print(f"导出 {c['case_id']}: {m['n_frames']} 帧, "
                  f"mask 面积占比均值 {m['mask_area_ratio']['mean']:.4f}")

    if args.report_only:
        return 0

    split = build_split(sorted({m["master_id"] for m in metas}))
    master_split = {}
    for m in metas:
        master_split[m["master_id"]] = ("val" if m["master_id"] in split["val"]
                                        else "train")
    for m in metas:
        m["split"] = master_split[m["master_id"]]

    areas = [m["mask_area_ratio"]["mean"] for m in metas]
    abs_out = outdir.resolve()
    try:                      # 仓库内就存相对路径，避免 dataset.json 带本机绝对路径
        root_rel = str(abs_out.relative_to(ROOT))
    except ValueError:
        root_rel = str(abs_out)

    dataset = {
        "version": "v1.0",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "root": root_rel,
        "construction": "合成 GT 法：母版 = GT，母版 + 烧录字幕 = 退化片，两者相减 = 像素级精确 mask",
        "layout": {"gt": "GT 帧（母版）", "masked": "挖洞后的输入帧",
                   "mask": "精确掩膜（255=洞）", "mask_dilated": "确定性膨胀版掩膜"},
        "mask_thr": ORACLE_THR,
        "mask_dilate_px": DILATE_PX,
        "n_cases": len(metas),
        "n_frames_total": sum(m["n_frames"] for m in metas),
        "split_rule": "**按母版划分**（同一母版的派生 case 同侧），避免同源画面跨 split 泄漏",
        "splits": {"train": sorted({m["case_id"] for m in metas if m["split"] == "train"}),
                   "val": sorted({m["case_id"] for m in metas if m["split"] == "val"})},
        "master_split": master_split,
        "mask_area_ratio": {"mean": round(float(np.mean(areas)), 5) if areas else None,
                            "min": round(float(np.min(areas)), 5) if areas else None,
                            "max": round(float(np.max(areas)), 5) if areas else None},
        "cases": metas,
        "usage_limits": [
            "素材来自 Wikimedia Commons，许可见各 case 的 license 字段；再分发须遵守原许可",
            "mask 是像素级精确的，真实场景 mask 更粗 → 训练时用 mask_dilated 或叠加随机抖动",
            "只有硬字幕难例；没有自然遮挡/水印/运动物体遮挡的样本",
            "帧数少（每条 8 帧）→ 只能做 patch 级训练，不能直接训长视频时序模型",
        ],
    }
    DATASET_JSON.write_text(json.dumps(dataset, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print(f"\n→ {DATASET_JSON}")
    print(f"train {len(dataset['splits']['train'])} case / "
          f"val {len(dataset['splits']['val'])} case；"
          f"共 {dataset['n_frames_total']} 帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
