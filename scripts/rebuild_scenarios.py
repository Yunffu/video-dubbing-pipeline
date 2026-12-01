#!/usr/bin/env python3
"""重跑场景链路的「画面侧」：擦字幕 → 回贴音轨 → 烧字幕。

为什么单独有这个脚本：
  R14 改了擦除掩膜（整块矩形 → 逐文字像素）和烧录位置（MarginV 对齐被擦带），
  这两处只影响画面，**不需要重跑 ASR / 翻译 / TTS**（那要花钱、要时间，
  而且译文不该因为改了擦除算法而变）。
  所以这里复用 run.json 里已有的译文与音轨，只重做画面三步，
  并把新的掩膜口径与 MarginV 写回 run.json（留痕，可回溯）。

用法:
    python scripts/rebuild_scenarios.py            # 全部有 run.json 的场景
    python scripts/rebuild_scenarios.py --id S2_03
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from pipeline.compose import mux  # noqa: E402
from pipeline.subtitle import build_ass, build_srt, burn_in  # noqa: E402
from scenario_demo import (RESULTS, contact_sheet, detect_region,  # noqa: E402
                            erase_to_h264, grab, raw_path, rel)


class _Seg:
    """最小字幕段（复用 build_ass 需要的 start/end/text 三个字段）。"""

    def __init__(self, d: dict):
        self.start = float(d["start"])
        self.end = float(d["end"])
        self.text = d.get("tgt") or d.get("text") or ""


def margin_for(rect, width: int, height: int, font_size: int = 42) -> int:
    """新字幕放回被擦掉的那条带里（人评 R10：「中文字幕太靠下」）。

    ASS MarginV = 画面底到字幕底边的距离。原字幕被擦掉后，新字幕还贴在画面底
    （默认 32）就会比原字幕更低 → 一眼看出换过字幕。
    MarginV = H - (带中心 + 字号 * 0.6)
    只对**全宽底部带**这么做；压脸字幕是画面里的一小块，
    按它的中心定位会把新字幕扔到画面中间。
    """
    if rect[0] <= 2 and rect[2] >= width - 2:
        center = (rect[1] + rect[3]) / 2
        return max(0, int(round(height - (center + font_size * 0.6))))
    return 32


def rebuild(sid: str) -> dict:
    work = RESULTS / sid
    run_p = work / "run.json"
    if not run_p.exists():
        return {"id": sid, "error": "没有 run.json"}
    run = json.loads(run_p.read_text(encoding="utf-8"))
    aid = (run.get("asset") or {}).get("id") or sid
    src = raw_path(aid)
    rect, det = detect_region(src)

    import cv2
    cap = cv2.VideoCapture(str(src))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # 1) 擦字幕（新的逐文字像素掩膜）
    erased = work / "erased.mp4"
    info = erase_to_h264(src, erased, rect, "opencv_telea")

    # 2) 字幕文件（按被擦带重算 MarginV）
    segs = [_Seg(s) for s in run.get("segments") or []]
    font_size = 42
    mv = margin_for(rect, w, h, font_size)
    ass_path = build_ass(segs, work / "subtitles.ass", width=w, height=h,
                         font_size=font_size, margin_v=mv)
    build_srt(segs, work / "subtitles.srt")

    # 3) 回贴音轨（复用已有 TTS 音轨）+ 4) 烧字幕
    wav = work / "dub_track.wav"
    dub = work / "dub.mp4"
    if wav.exists():
        ok, err = mux(erased, wav, dub)
    else:
        ok, err = False, "没有 dub_track.wav（这条场景走的是「只换字幕」分支）"
    final = work / "final.mp4"
    if ok:
        ok, err = burn_in(dub, ass_path, final)
    else:
        ok, err = burn_in(erased, ass_path, final)

    # 5) 接触印相
    sheet = None
    if final.exists():
        t = 12.0
        a, b, c = grab(src, t), grab(erased, t), grab(final, t)
        if a is not None and b is not None and c is not None:
            sheet = contact_sheet([("original", a), ("erased", b), ("final", c)],
                                  work / "contact_sheet.png")

    run["stages"] = [s for s in run.get("stages", [])
                     if s.get("name") not in ("erase", "burn_subtitles")]
    run["stages"].insert(0, {"name": "erase", **info})
    run["stages"].append({"name": "burn_subtitles", "ok": ok, "error": err,
                           "source": rel(dub if ok and dub.exists() else erased),
                           "margin_v": mv, "font_size": font_size})
    run["rebuild"] = {"script": "scripts/rebuild_scenarios.py",
                      "note": "只重跑画面侧（擦除/回贴/烧录），译文与音轨沿用上一轮",
                      "rect": list(rect), "detection": det.get("kind")}
    if sheet:
        run["contact_sheet"] = str(sheet)
    run_p.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"id": sid, "asset": aid, "rect": list(rect), "margin_v": mv,
            "mask_area_ratio": info.get("mask_area_ratio"),
            "mask_area_ratio_rect": info.get("mask_area_ratio_rect"),
            "mask_fallback_frames": info.get("mask_fallback_frames"),
            "burn_ok": ok, "error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", help="场景 id（S1_02 等），可多次")
    args = ap.parse_args()
    ids = args.id or [d.name for d in sorted(RESULTS.iterdir())
                      if d.is_dir() and (d / "run.json").exists()]
    for sid in ids:
        r = rebuild(sid)
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
