#!/usr/bin/env python3
"""掩膜参数扫描：把「逐文字像素掩膜的参数是怎么定的」变成可复核的证据。

背景（R14）：
  人评骂「像毛玻璃拼接、很宽」，归因到掩膜形状 → 换成逐文字像素掩膜。
  但新掩膜带了三个参数（背景估计下采样 ds / 灰度差阈值 thr / 膨胀 dil）。
  **参数不能是拍的**：本脚本扫一遍，把每个参数取值的代价写进
  `results/mask_params_sweep.json`，并在 README/技术报告里引用。

为什么必须扫（扫描得出的两条硬事实）：
  ① **ds 必须随字号缩放**：大字号（文字块高 392px）用固定 ds=8 时，
     背景估计被笔画本身带偏 → 掩膜糊成一片 → 字幕残留从 1331 像素涨到 66751；
     ds=16 时残留回到 1331。固定 ds 在小字号上没问题，在大字号上直接翻车。
  ② **thr=40 与 dil≈块高/40 是折中点**：thr 调低（25/30）→ 掩膜变肥、
     面积上去了；thr 调高 → 细笔画漏擦、残留涨。

口径（与 `eval/metrics.py` 一致，**不另起一套**）：
  - 掩膜由生产代码 `pipeline/subtitle_erase.text_pixel_mask` 产生（只覆盖参数），
    评测与生产不许两套实现；
  - 面积 = 掩膜像素 / 全画幅像素；
  - 残留 = 修完后「比母版亮」的像素数（字幕没擦净就是它）；
  - 区内 PSNR = 对母版，取中位数；
  - 字幕召回 = 掩膜盖住 oracle 字幕像素的比例（oracle 由「母版 vs 派生件」相减得到）。

用法:
    python scripts/mask_params_sweep.py                # 全量，写 results/mask_params_sweep.json
    python scripts/mask_params_sweep.py --cases M1_02   # 只跑某条
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import subtitle_erase as se  # noqa: E402
from pipeline.face_sub import oracle_mask  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 扫描臂：(名称, thr, ds, dil, weak, grow)
#   ds/dil/weak/grow=None = 按文字块高度自适应（生产口径）
#   grow=0 = 关闭「把字的边并进来」的滞回生长（对照组）
ARMS = [
    ("adaptive(thr40)  ← 生产口径", 40, None, None, se.TEXT_DIFF_WEAK, None),
    ("adaptive(thr40) 无滞回(对照)", 40, None, None, None, 0),
    ("adaptive(thr40) 弱阈值16", 40, None, None, 16, None),
    ("adaptive(thr40) 弱阈值4", 40, None, None, 4, None),
    ("adaptive(thr30)", 30, None, None, se.TEXT_DIFF_WEAK, None),
    ("adaptive(thr25)", 25, None, None, se.TEXT_DIFF_WEAK, None),
    ("fixed ds8  thr40", 40, 8, None, se.TEXT_DIFF_WEAK, None),
    ("fixed ds16 thr40", 40, 16, None, se.TEXT_DIFF_WEAK, None),
    ("fixed ds24 thr40", 40, 24, None, se.TEXT_DIFF_WEAK, None),
    ("fixed ds16 thr30", 30, 16, None, se.TEXT_DIFF_WEAK, None),
]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def detect_rect(derived: Path, w: int):
    """这条 case 的字幕搜索范围：底部带 or 压脸框（与生产链路同口径）。"""
    dt = "face"
    band = se.detect_face_subtitle(derived)
    if not band.get("found"):
        dt = "bottom"
        band = se.detect_subtitle_band(derived)
    if not band.get("found"):
        return None, None
    return se.region_of(band, w), dt


def evaluate(derived: Path, master: Path, rect, thr: int, ds, dil,
             weak=None, grow=None, n_frames: int = 9) -> dict:
    """跑一条 case 的一个参数组合，返回面积 / 残留 / 区内 PSNR / 字幕召回。"""
    cd = cv2.VideoCapture(str(derived))
    cm = cv2.VideoCapture(str(master))
    total = int(cd.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(total - 1, 0), min(n_frames, total)).astype(int)

    areas, resid, psnrs, recall = [], [], [], []
    for i in idxs:
        cd.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        cm.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cd.read()
        ok2, ma = cm.read()
        if not (ok and ok2):
            continue
        if float(np.mean(ma)) < 8.0:          # 近黑帧剔除（与 metrics.py 同口径）
            continue
        mask = se.text_pixel_mask(fr, rect, thr=thr, ds=ds, dil=dil,
                                  weak=weak, grow=grow)
        if not (mask > 0).any():
            continue
        out = cv2.inpaint(fr, mask, 4, cv2.INPAINT_TELEA)
        areas.append(float((mask > 0).mean()))
        g_out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        g_mas = cv2.cvtColor(ma, cv2.COLOR_BGR2GRAY)
        resid.append(int(((g_out > 200) & (g_mas <= 200)).sum()))
        x0, y0, x1, y1 = rect
        psnrs.append(psnr(out[y0:y1, x0:x1], ma[y0:y1, x0:x1]))
        om = _oracle_for(derived, master, int(i))
        if om is not None:
            om = cv2.resize(om, (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_NEAREST)
            tot = int((om > 0).sum())
            if tot:
                recall.append(float(((mask > 0) & (om > 0)).sum()) / tot)
    cd.release()
    cm.release()
    if not areas:
        return {"area": None, "residue": None, "psnr": None, "recall": None}
    return {
        "area": round(float(np.mean(areas)), 4),
        "residue": round(float(np.mean(resid)), 1),
        "psnr": round(float(np.median(psnrs)), 2),
        "recall": round(float(np.median(recall)), 3) if recall else None,
    }


_ORACLE_CACHE: dict = {}


def _oracle_for(derived: Path, master: Path, frame_idx: int):
    """该帧的 oracle 字幕像素（母版 vs 派生件相减）。按 case 缓存。"""
    key = (str(derived), str(master))
    if key not in _ORACLE_CACHE:
        got = oracle_mask(derived, master, n_frames=9)
        _ORACLE_CACHE[key] = got[0] if got else None
    return _ORACLE_CACHE[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="all",
                    help="all 或逗号分隔的 case_id（默认只扫字幕类难例）")
    ap.add_argument("--out", default="results/mask_params_sweep.json")
    ap.add_argument("--frames", type=int, default=9)
    args = ap.parse_args()

    cases = json.loads((ROOT / "assets" / "cases.json").read_text(encoding="utf-8"))["cases"]
    if args.cases != "all":
        want = set(args.cases.split(","))
        cases = [c for c in cases if c["case_id"] in want]
    else:
        cases = [c for c in cases
                 if c.get("difficulty_type") in ("hard_sub_bottom", "hard_sub_face")]

    out = {
        "what": "逐文字像素掩膜的参数扫描（生产实现，只覆盖参数）",
        "params_of_production": {
            "thr": se.TEXT_DIFF_THR,
            "ds_rule": f"max({se.TEXT_BG_DS_MIN}, 文字块高/{se.TEXT_BG_DS_DIV})",
            "dil_rule": f"max({se.TEXT_DIL_MIN}, 文字块高/{se.TEXT_DIL_DIV})",
            "weak": se.TEXT_DIFF_WEAK,
            "grow_rule": f"max({se.TEXT_GROW_MIN}, 文字块高/{se.TEXT_GROW_DIV})",
        },
        "metrics": {
            "area": "掩膜像素占全画幅比例",
            "residue": "修完后比母版亮的像素数（字幕残留，越小越好）",
            "psnr": "字幕区内对母版的 PSNR 中位数（dB）",
            "recall": "掩膜盖住 oracle 字幕像素的比例",
            "note": "「无滞回(对照)」= 关掉把字的边并进来的生长，"
                    "对应人评 S1_03「能隐约看到被擦除的中文字幕」那一版",
        },
        "cases": {},
    }

    for c in cases:
        cid = c["case_id"]
        derived = ROOT / c["derived_file"]
        master = ROOT / c["master"]
        if not derived.exists() or not master.exists():
            print(f"跳过（素材缺失）{cid}")
            continue
        cap = cv2.VideoCapture(str(derived))
        ok, fr = cap.read()
        cap.release()
        if not ok:
            continue
        h, w = fr.shape[:2]
        rect, kind = detect_rect(derived, w)
        if rect is None:
            print(f"跳过（未检出字幕）{cid}")
            continue
        block_h = rect[3] - rect[1]
        print(f"\n== {cid}  {w}x{h}  {kind}  rect={rect}  文字块高={block_h}")
        rec = {"rect": list(rect), "kind": kind, "block_h": block_h, "arms": {}}
        for name, thr, ds, dil, weak, grow in ARMS:
            t0 = time.time()
            m = evaluate(derived, master, rect, thr, ds, dil, weak, grow,
                         n_frames=args.frames)
            m["sec"] = round(time.time() - t0, 1)
            rec["arms"][name] = m
            print(f"   {name:30s} area={m['area']}  residue={m['residue']}  "
                  f"psnr={m['psnr']}  recall={m['recall']}")
        out["cases"][cid] = rec

    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
