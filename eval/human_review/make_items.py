#!/usr/bin/env python3
"""生成人评条目：成片 + 指标 + 成本，凑成一份「可看可打分」的清单。

每条包含三样东西，正好对应用户提的三件事：
  - **成片**（人看的）      → mp4（OpenCV 修补，快）
  - **自动指标**（参考列）  → 与 `eval/runner.py` 同口径（中位数 + 剔除近黑帧）
  - **成本**（钱）         → 从 `eval/cost.py` 的口径取（离线翻译时为 0）

**两组条目，维度不同**（这是「哪些维度可评」的决定性约束，不能混着评）：

  A 组 erase   —— 8 条字幕擦除片段。**无音轨**，所以只有「擦除痕迹」这一维可评，
                 其余维度留空（不是 0 分，是不适用）。
  B 组 scenario —— 4 条成片（S1_02/S1_03/S2_01/S2_03）。**有英文配音 + 烧录字幕**，
                 可评擦除/断句/翻译腔/字幕遮挡四维；没有 PSNR 这类图像指标，
                 参考列换成流水线自身的数字（段数/时长/token/变速超限）。

用法:
    python eval/human_review/make_items.py --groups all --out results/human_review/items
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from eval.metrics import subtitle_erase_in_memory  # noqa: E402
from pipeline import subtitle_erase as se  # noqa: E402
from pipeline.pricing import canonical_model, price_of  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def fingerprint(*parts) -> str:
    """片段指纹：**这条打分是对哪一版片段打的**。

    条目 id 是 case_id —— 换算法重生成片段后 id 不变，但画面已经变了。
    指纹 = 算法版本 + 素材摘要 + 关键指标，任何一处变了指纹就变 →
    人评台据此把旧打分判为 stale（作废），避免拿旧结论冒充新结论。
    """
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _crop_ctx(rect, frame_w: int, frame_h: int, zoom_h_min: int = 200):
    """裁一块「看得清」的区域（压脸字幕的对照用）。

    横着放宽 30%（字幕本身窄，不放宽看不出脸），竖着至少 zoom_h_min 高
    且以字幕带为中心（要看到脸，不能只看到一条字幕）。
    """
    x0, y0, x1, y1 = rect
    pad = int((x1 - x0) * 0.15)
    cx0 = max(0, x0 - pad)
    cx1 = min(frame_w, x1 + pad)
    ch = max((y1 - y0) * 3, zoom_h_min)
    cy = (y0 + y1) // 2
    cy0 = max(0, cy - ch // 2)
    cy1 = min(frame_h, cy + ch // 2)
    return cx0, cy0, cx1, cy1


def render(derived: Path, master: Path, out_mp4: Path, band: dict,
           scheme: str = "opencv_telea", zoom_mp4: Path | None = None,
           zoom_half_w: int = 460) -> dict:
    """出片：字幕擦除后的成片（人评看的就是这个）。

    ⚠️ 编码必须是 **H.264**：OpenCV 只能写 `mp4v`（MPEG-4 Part 2），
    而 Chrome / Edge **不解码**它 → 浏览器里是黑屏（内容其实好好的）。
    所以这里写完临时文件后统一用 ffmpeg 转成 libx264 / yuv420p 再替换。

    zoom_mp4 不为空时，额外出一条**放大对照片**（左=擦之前，右=擦之后）：
    人评第四轮四条压脸条目全部留空，备注「这个视频是想擦除哪里的字幕？」——
    整帧里那条字幕只有几十像素高，人根本看不出来该看哪儿。
    放大对照片把「该看的那块」直接摆到眼前。
    """
    cap = cv2.VideoCapture(str(derived))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, y0, x1, y1 = se.region_of(band, w)
    rect = (x0, y0, x1, y1)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw = out_mp4.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frames = 0
    modes = {}
    areas = []
    zw = None
    zraw = None
    if zoom_mp4 is not None:
        cx0, cy0, cx1, cy1 = _crop_ctx(rect, w, h)
        zh = max(int(zoom_half_w * (cy1 - cy0) / max(cx1 - cx0, 1)), 1)
        zraw = zoom_mp4.with_suffix(".raw.mp4")
        zw = cv2.VideoWriter(str(zraw), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (zoom_half_w * 2, zh))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        # 逐帧「逐文字像素」掩膜：边界落在干净背景上，修补才不会糊成毛玻璃
        mask, used = se.build_frame_mask(fr, rect, mode="text")
        modes[used] = modes.get(used, 0) + 1
        areas.append(float((mask > 0).mean()))
        after = se.inpaint_frame(fr, mask, scheme)
        vw.write(after)
        if zw is not None:
            a = fr[cy0:cy1, cx0:cx1]
            b = after[cy0:cy1, cx0:cx1]
            a = cv2.resize(a, (zoom_half_w, zh), interpolation=cv2.INTER_NEAREST)
            b = cv2.resize(b, (zoom_half_w, zh), interpolation=cv2.INTER_NEAREST)
            sep = np.full((zh, 3, 3), 255, dtype=np.uint8)
            zw.write(np.hstack([a, sep, b]))
        frames += 1
    cap.release()
    vw.release()
    to_h264(raw, out_mp4)
    if zw is not None:
        zw.release()
        to_h264(zraw, zoom_mp4)
    return {"output": str(out_mp4.relative_to(ROOT)), "frames": frames,
            "mask_rect": [x0, y0, x1, y1], "fps": fps,
            "mask_mode_hist": modes,
            "mask_area_ratio": round(sum(areas) / len(areas), 4) if areas else None,
            "codec": "h264"}


def to_h264(src: Path, dst: Path) -> None:
    """mp4v → H.264（浏览器能播的唯一保证）。"""
    r = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"转 H.264 失败：{r.stderr[:300]}")
    src.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="all")
    ap.add_argument("--out", default="results/human_review/items")
    ap.add_argument("--frames", type=int, default=12, help="算指标用的采样帧数")
    ap.add_argument("--groups", default="all",
                    help="要生成哪几组：erase,scenario 或 all")
    args = ap.parse_args()

    groups = set(args.groups.split(","))
    if "all" in groups:
        groups = {"erase", "scenario"}
    cases = json.loads((ROOT / "assets" / "cases.json").read_text(encoding="utf-8"))["cases"]
    if args.cases != "all":
        want = set(args.cases.split(","))
        cases = [c for c in cases if c["case_id"] in want or c["difficulty_type"] in want]

    outdir = ROOT / args.out
    items = []
    if "erase" in groups:
        items.extend(erase_items(cases, outdir, args.frames))
    if "scenario" in groups:
        items.extend(scenario_items(ROOT))

    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / "items.json"
    p.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    n_a = sum(1 for it in items if it.get("group") == "erase")
    n_b = len(items) - n_a
    print(f"\n→ {p}（A 组擦除 {n_a} 条 + B 组成片 {n_b} 条）")
    print("下一步：python eval/human_review/review_ui.py")


def erase_items(cases: list, outdir: Path, frames: int) -> list:
    """A 组：字幕擦除片段（无音轨 → 只有「擦除痕迹」一维可评）。"""
    items = []
    for c in cases:
        dt = c.get("difficulty_type")
        if dt not in ("hard_sub_bottom", "hard_sub_face"):
            continue
        derived = ROOT / c["derived_file"]
        master = ROOT / c["master"]
        if not derived.exists() or not master.exists():
            print(f"跳过（素材缺失）{c['case_id']}")
            continue
        is_face = dt == "hard_sub_face"
        band = se.detect_face_subtitle(derived) if is_face else se.detect_subtitle_band(derived)
        if not band.get("found"):
            print(f"跳过（未检出字幕）{c['case_id']}")
            continue
        rect = se.region_of(band, int(cv2.VideoCapture(str(derived)).get(cv2.CAP_PROP_FRAME_WIDTH)))

        mm = subtitle_erase_in_memory(derived, master, rect, scheme="opencv_telea",
                                      n_frames=frames)
        if "error" in mm:
            print(f"跳过（{mm['error']}）{c['case_id']}")
            continue

        vid = outdir / f"{c['case_id']}.mp4"
        # 压脸条目额外出一条「放大对照片」（左=擦之前，右=擦之后）：
        # 整帧里那条字幕只有几十像素高，不放大评审根本不知道该看哪儿
        # （人评第四轮：四条压脸条目全部留空，备注「这个视频是想擦除哪里的字幕？」）。
        zoom_vid = (outdir / f"{c['case_id']}__zoom.mp4") if is_face else None
        meta = render(derived, master, vid, band, zoom_mp4=zoom_vid)
        metrics = {
            "psnr_in_mask": mm["after"]["psnr_in_mask"]["median"],
            "psnr_in_mask_p25": mm["after"]["psnr_in_mask"]["p25"],
            "psnr_in_mask_p75": mm["after"]["psnr_in_mask"]["p75"],
            "ssim_in_mask": mm["after"]["ssim_in_mask"]["median"],
            "psnr_baseline": mm["baseline"]["psnr_in_mask"]["median"],
            "psnr_delta": mm["delta"]["psnr_in_mask"],
            "untouched_out_mask": mm["untouched_out_mask"],
            "mask_area_ratio": meta.get("mask_area_ratio"),
            "mask_fallback_frames": mm.get("mask_fallback_frames", 0),
        }
        fp = fingerprint("erase-textmask-v2", c["case_id"], derived.stat().st_size,
                         str(zoom_vid or ""),
                         json.dumps(meta, sort_keys=True, ensure_ascii=False),
                         json.dumps(metrics, sort_keys=True, ensure_ascii=False))

        items.append({
            "id": c["case_id"],
            "title": f"{c['case_id']}（{dt}）",
            "group": "erase",
            "dims": ["erase"],
            "difficulty_type": dt,
            "video": meta["output"],
            "master": c["master"],
            # 「擦之前」的那一版（派生件 = 母版 + 烧录的硬字幕）。
            # 评审页要并排放它，否则只看成片根本不知道该看哪儿
            # （人评第三轮：四条压脸条目全部留空，备注「这个视频是想擦除哪里的字幕？」）。
            "derived": c["derived_file"],
            # 压脸条目的「放大对照片」（左=擦之前，右=擦之后）；没有则为 null
            "zoom": (str(zoom_vid.relative_to(ROOT)) if zoom_vid else None),
            "fingerprint": fp,
            "metrics": metrics,
            "cost": {"usd": 0.0, "note": "本条为字幕擦除环节，无模型调用；"
                                         "译制环节成本见 eval/cost.py"},
            "auto_note": ("指标仅供参考，判定权在人（overall 字段由人填）。"
                          "本条无音轨 → 只有「擦除痕迹」一维可评，其余维度留空。"
                          + ("本条是**压在人脸上**的字幕：字幕很小、位置在人脸附近。"
                             "请看第三条视频「放大对照（左=擦之前，右=擦之后）」，"
                             "再看整帧里脸上那块有没有糊、有没有残影。"
                             if is_face else "")),
        })
        print(f"✓ {c['case_id']}  psnr={items[-1]['metrics']['psnr_in_mask']} "
              f"ssim={items[-1]['metrics']['ssim_in_mask']}  → {vid.name}")
    return items


# B 组：成片条目（有音轨 → 四维可评，但没有 PSNR 这类图像指标）
SCENARIO_DIMS = ["erase", "break", "style", "sub"]


def _stage(run: dict, name: str) -> dict:
    for s in run.get("stages") or []:
        if s.get("name") == name:
            return s or {}
    return {}


def scenario_items(root: Path) -> list:
    """从 results/scenarios/*/run.json 生成成片条目。"""
    items = []
    base = root / "results" / "scenarios"
    if not base.is_dir():
        return items
    for d in sorted(base.iterdir()):
        run_p = d / "run.json"
        final = d / "final.mp4"
        if not run_p.exists() or not final.exists():
            continue
        run = json.loads(run_p.read_text(encoding="utf-8"))
        sid = d.name
        tr = _stage(run, "translate")
        asr = _stage(run, "asr")
        tts = _stage(run, "tts")
        cstats = _stage(run, "compose_audio").get("stats") or {}
        tokens = int(tr.get("cost") or 0)
        model = tr.get("model") or "deepseek-flash"
        p = price_of(model, peak=False) or {}
        lo = tokens / 1e6 * p.get("cache_miss_in", 0.0)
        hi = tokens / 1e6 * p.get("out", 0.0)
        segs = run.get("segments") or []
        dur = max([float(s.get("end") or 0) for s in segs], default=0.0)
        bounds = cstats.get("tempo_bounds") or [None, None]
        reference = {
            "字幕段数": len(segs),
            "成片时长s": round(dur, 2),
            "语向": f"{run.get('src_lang')} → {run.get('tgt_lang')}",
            "ASR 段数": asr.get("segments"),
            "ASR 实时因子 RTF": (asr.get("extra") or {}).get("realtime_factor"),
            "翻译模型": model,
            "翻译 token": tokens,
            "翻译耗时ms": tr.get("elapsed_ms"),
            "TTS 耗时ms": tts.get("elapsed_ms"),
            "变速超限段数": cstats.get("overshoot"),
            "最大需求变速": cstats.get("max_required_tempo"),
            "变速上限": bounds[1],
            "擦除引擎": run.get("engine"),
        }
        items.append({
            "id": sid,
            "title": run.get("label") or sid,
            "group": "scenario",
            "dims": list(SCENARIO_DIMS),
            "difficulty_type": "scenario",
            "video": str(final.relative_to(root)),
            "fingerprint": fingerprint("scenario-burn-v1", sid, final.stat().st_size,
                                       json.dumps(reference, sort_keys=True, ensure_ascii=False),
                                       json.dumps([(s.get("start"), s.get("end"), s.get("tgt"))
                                                   for s in segs], ensure_ascii=False)),
            "metrics": {},
            "reference": reference,
            "segments": segs,
            "cost": {"usd": round(lo, 8),
                     "note": f"翻译 {tokens} token，按非高峰单价折算下界 "
                             f"${lo:.8f}（上界 ${hi:.8f}）；ASR/TTS 走本地栈，实际 $0"},
            "auto_note": "本条有英文配音 + 烧录字幕，可评四维；"
                         "口型未做（本项目不做唇同步），故无 lip 维度。"
                         "参考列是流水线自身的数字，不是画面质量指标；判定权在 overall。",
        })
        print(f"✓ {sid}  {len(segs)} 段 / {dur:.1f}s / {tokens} token  → {final.name}")
    return items


if __name__ == "__main__":
    main()
