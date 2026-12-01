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

# 扫描臂：(名称, thr, ds, dil, weak, grow_div)
#   ds/dil=None = 按文字块高度自适应（生产口径）
#   weak=None 或 grow_div=0 = 关闭「把字的边并进来」的滞回生长（对照组）
#   grow_div = 允许从字核往外长的最大距离 = 文字块高 / grow_div
#
# 第三轮人评新增的两条臂（2026-12-01）：
#   人评 M1_02：「擦除范围太宽，擦除效果还是有些明显」—— 上一轮为了压
#   「隐约残影」把生长距离开到 块高/6，掩膜面积涨了 30%，代价就是擦得太宽。
#   现在要回答的问题是：**能不能既不留残影，又不长那么宽**？
#   两条路：① 直接把强阈值降下来（thr 40→24/28），让抗锯齿边本身进掩膜，
#     不靠「往外长」；② 保留滞回但把生长距离收紧（块高/6 → 块高/12）。
#   这就要把「字边残留」和「掩膜面积」放进同一张表里比。
ARMS = [
    # (名称, thr, ds, dil_div, dil_cap, weak, grow_div)
    #   dil_div = 膨胀 = 文字块高 / dil_div；dil_cap = 膨胀的上限（px）
    #   ds=None = 生产自适应口径；weak=None 或 grow_div=0 = 无滞回
    #
    # ⚠ **dil_cap=None 且 dil_div=None ≠ 上一版口径**：dil 传 None 时
    #   生产代码走自己的默认分支（**带 4px 封顶**）→ 复现不出上一版。
    #   所以「上一版口径」必须显式写 dil_div=40（不封顶），
    #   「生产口径」写 dil_cap=4。同一个坑踩过一次：
    #   灌参 v3 之后重跑扫描，上一版那条臂的数字悄悄变成了「thr40 + 封顶」。
    ("thr40 弱阈8 生长1/6 膨胀1/40不封顶 ← 上一版口径(v2)", 40, None, 40, None, se.TEXT_DIFF_WEAK, 6),
    ("thr40 弱阈8 生长1/6 膨胀1/80", 40, None, 80, None, se.TEXT_DIFF_WEAK, 6),
    ("thr40 弱阈8 生长1/6 膨胀封顶4", 40, None, None, 4, se.TEXT_DIFF_WEAK, 6),
    ("thr40 弱阈8 生长1/6 膨胀封顶3", 40, None, None, 3, se.TEXT_DIFF_WEAK, 6),
    ("thr40 弱阈8 生长1/12 膨胀封顶4", 40, None, None, 4, se.TEXT_DIFF_WEAK, 12),
    ("thr40 无滞回 膨胀同生产（对照）", 40, None, None, None, None, 0),
    ("thr40 无滞回 膨胀封顶3（对照）", 40, None, None, 3, None, 0),
    # 隔离变量：只把强阈值 40→32，其余（含膨胀的**不封顶**口径）与上一版一致
    ("thr32 弱阈8 生长1/6 膨胀1/40不封顶", 32, None, 40, None, se.TEXT_DIFF_WEAK, 6),
    ("thr32 弱阈8 生长1/6 膨胀封顶4 ← 生产口径(v3)", 32, None, None, 4, se.TEXT_DIFF_WEAK, 6),
    ("thr28 弱阈8 生长1/6 膨胀封顶4", 28, None, None, 4, se.TEXT_DIFF_WEAK, 6),
    ("fixed ds8 thr40", 40, 8, None, None, se.TEXT_DIFF_WEAK, 6),
    ("fixed ds16 thr40", 40, 16, None, None, se.TEXT_DIFF_WEAK, 6),
    ("fixed ds24 thr40", 40, 24, None, None, se.TEXT_DIFF_WEAK, 6),
]


RING_PX = 8          # 字边残留的环带宽度（紧贴掩膜外沿）
RING_DIFF = 8        # 环带像素与背景估计的灰度差超过它算「还有字的边」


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


def evaluate(derived: Path, master: Path, rect, thr: int, ds, dil_div=None,
             dil_cap=None, weak=None, grow_div=None, n_frames: int = 9) -> dict:
    """跑一条 case 的一个参数组合，返回 面积 / 残留 / 区内 PSNR / 字幕召回 / 字边残留。"""
    cd = cv2.VideoCapture(str(derived))
    cm = cv2.VideoCapture(str(master))
    total = int(cd.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(total - 1, 0), min(n_frames, total)).astype(int)

    x0, y0, x1, y1 = rect
    block_h = max(y1 - y0, 1)
    grow = None if grow_div in (None, 0) else max(
        se.TEXT_GROW_MIN, int(round(block_h / grow_div)))
    dil = None
    if dil_cap is not None:
        # 「膨胀封顶 N」= 生产自适应膨胀再被 N 封顶。
        # 之前这一臂写成 dil_div=None → 走自适应分支，cap 根本没生效，
        # 结果与生产臂逐位相同（假对照）。这里补上：div 缺省取生产口径。
        div = dil_div if dil_div is not None else se.TEXT_DIL_DIV
        dil = max(se.TEXT_DIL_MIN, min(int(round(block_h / div)), dil_cap))
    elif dil_div is not None:
        dil = max(se.TEXT_DIL_MIN, int(round(block_h / dil_div)))
    areas, resid, psnrs, recall, rings = [], [], [], [], []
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
        out = se.inpaint_frame(fr, mask, "opencv_telea")
        areas.append(float((mask > 0).mean()))
        g_out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        g_mas = cv2.cvtColor(ma, cv2.COLOR_BGR2GRAY)
        resid.append(int(((g_out > 200) & (g_mas <= 200)).sum()))
        psnrs.append(psnr(out[y0:y1, x0:x1], ma[y0:y1, x0:x1]))
        # 字边残留：掩膜外沿 RING_PX 宽的环带里，还与背景有差的像素比例
        crop = fr[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        bg = se.background_estimate(
            gray, max(se.TEXT_BG_DS_MIN, int(round(block_h / se.TEXT_BG_DS_DIV))))
        mm = mask[y0:y1, x0:x1]
        ring = cv2.dilate(mm, np.ones((2 * RING_PX + 1,) * 2, np.uint8)) - mm
        if ring.sum() > 50:
            d = np.abs(g_out[y0:y1, x0:x1].astype(np.int32) - bg.astype(np.int32))
            rings.append(float((d[ring > 0] > RING_DIFF).mean()))
        om = _oracle_for(derived, master, int(i))
        if om is not None:
            om = cv2.resize(om, (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_NEAREST)
            tot = int((om > 0).sum())
            if tot:
                recall.append(float(((mask > 0) & (om > 0)).sum()) / tot)
    cd.release()
    cm.release()
    if not areas:
        return {"area": None, "residue": None, "psnr": None, "recall": None,
                "ring": None}
    return {
        "area": round(float(np.mean(areas)), 4),
        "residue": round(float(np.mean(resid)), 1),
        "psnr": round(float(np.median(psnrs)), 2),
        "recall": round(float(np.median(recall)), 3) if recall else None,
        "ring": round(float(np.mean(rings)), 4) if rings else None,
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
            "dil_rule": f"max({se.TEXT_DIL_MIN}, min(文字块高/{se.TEXT_DIL_DIV}, "
                        f"{se.TEXT_DIL_CAP}))",
            "weak": se.TEXT_DIFF_WEAK,
            "grow_rule": f"max({se.TEXT_GROW_MIN}, 文字块高/{se.TEXT_GROW_DIV})",
            "inpaint_radius": se.INPAINT_RADIUS,
            "mask_algo_version": se.MASK_ALGO_VERSION,
        },
        "metrics": {
            "area": "掩膜像素占全画幅比例",
            "ring": "字边残留：掩膜外沿 8px 环带里还与背景有差的像素比例（越小越好）",
            "residue": "修完后比母版亮的像素数（字幕残留，越小越好）",
            "psnr": "字幕区内对母版的 PSNR 中位数（dB）",
            "recall": "掩膜盖住 oracle 字幕像素的比例",
            "note": "「无滞回」= 关掉把字的边并进来的生长（thr 单独决定掩膜宽度）；"
                    "「生长1/12」= 生长距离收到文字块高/12（生产口径是 1/6）",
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
        for name, thr, ds, dil_div, dil_cap, weak, grow_div in ARMS:
            t0 = time.time()
            m = evaluate(derived, master, rect, thr, ds, dil_div, dil_cap,
                         weak, grow_div, n_frames=args.frames)
            m["sec"] = round(time.time() - t0, 1)
            m["grow_div"] = grow_div
            m["dil_div"] = dil_div
            m["dil_cap"] = dil_cap
            rec["arms"][name] = m
            print(f"   {name:34s} area={m['area']}  ring={m['ring']}  "
                  f"residue={m['residue']}  psnr={m['psnr']}  recall={m['recall']}")
        out["cases"][cid] = rec

    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
