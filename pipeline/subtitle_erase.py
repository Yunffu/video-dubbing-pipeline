"""字幕擦除（硬字幕 → 抹掉重绘）。

两种方案（对比表的两列）：
  A  opencv_telea / opencv_ns  —— 自研基线，零额外依赖，纯 CPU，**可解释**
  B  video-subtitle-remover     —— Apache-2.0，内置 STTN/LaMa/ProPainter/OpenCV，CPU 可跑

为什么先做 A：它是我们唯一能**用 GT 算指标**的方案（合成 GT 法：母版 + 烧录字幕 = 派生件，
母版就是 GT），先把指标口径和评测链路打通，B 方案再作为「效果更好但更重」的对照组接进来。

擦除区间的确定：复用 scripts/detect_hardsub.py 的横带边缘密度法找底部高密度带，
取该带上下各留一点余量作为字幕区（全宽）。这是「可解释的启发式」，不是黑盒模型。

指标口径（对应 spec/subtitle_erase.yaml）：
  - psnr_in_mask   字幕区内 PSNR —— 擦得干不干净（越高越好）
  - psnr_out_mask  区外 PSNR —— 有没有误伤（应≈原片）
  两套数：in_memory（修补算法本身，编码前）/ file（成片落盘后，含重编码损失）。
  **两者必须分开报**：mp4v 重编码本身就有损，混在一起会把编码损失误判成擦除失败。
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .media import probe as media_probe

N_BANDS = 20
BOTTOM_FRACTION = 0.30
ABS_FLOOR = 800.0
REL_FACTOR = 2.0

# --- 逐文字像素掩膜（text mask）参数 -------------------------------------
# 为什么要有它（人评 R10 → QA 门禁 REJECT 的直接原因）：
#   整块矩形带做掩膜时，人评原话是「像两块毛玻璃拼接」「很宽，会拉长画面」
#   「完全挡住了人脸」。根因不是引擎，是**掩膜形状**：
#   ① 掩膜把字幕周围的干净背景也圈进去了 → 修补动了一片本来没问题的画面；
#   ② 修补算法的边界取样来自掩膜边缘 → 边缘落在**字迹上**时，
#      填进来的就是字的颜色 → 这就是「毛玻璃」的来源。
#   所以掩膜必须「贴着字，但边界落在干净背景上」。
#
# 做法：把文字块按 ds 倍下采样后取中位数 → 得到**无字的背景估计**
#   （笔画比窗口细，中位数自然把它抹掉），再用 |像素 - 背景| > thr 找出笔画，
#   最后膨胀 dil 像素，让掩膜边界落在背景而不是字上。
# ds 与 dil 都按**文字块高度**缩放：大字号（160px）的抗锯齿/描边比小字号（48px）宽得多。
TEXT_DIFF_THR = 32        # 与背景的灰度差超过它算笔画（字核）
# 为什么从 40 降到 32（实测，8 条字幕难例）：
#   强阈值定「字核」，弱阈值（8）管「字的边」。thr=40 时字的抗锯齿过渡
#   一半落在字核外 → 靠「往外长」（滞回生长）去够，代价是掩膜外扩。
#   thr=32 让过渡像素直接进字核 → 不用长那么远：
#   字边残留（环带）0.0854 → 0.0716（每条 case 都更小，最多 −49%），
#   掩膜面积几乎不变（0.1005 → 0.1017），区内 PSNR 持平（20.33 → 20.32dB），
#   字幕像素召回不变（0.966）。人评那轮「擦得太宽、擦得明显」指的就是这一圈。
TEXT_BG_DS_DIV = 14       # 背景估计下采样倍数 = 文字块高 / 14
TEXT_BG_DS_MIN = 3
TEXT_DIL_DIV = 40         # 膨胀（留出干净背景边界）= 文字块高 / 40
TEXT_DIL_MIN = 2
# 膨胀的**上限**（px）：大字号按比例算出来的膨胀会过大（块高 224 → 6px），
# 掩膜边界离字太远 → 补出来的背景带一大圈「擦过的印子」。
# 封顶 4 后实测（8 条字幕难例）：掩膜面积 0.1005 → 0.0994、
# 字边残留（环带）0.0854 → 0.0704、区内 PSNR 持平（20.33 → 20.26dB）、
# 字幕像素召回不变（0.966）—— 面积更小、痕迹更轻，两头都要到了。
TEXT_DIL_CAP = 4
BLANK_BAND_STD = 8.0      # 带内灰度标准差低于它 = 这一帧是空白/淡出，没有字可擦

# --- 字的「边」也要擦（人评 S1_03：「能隐约看到被擦除的中文字幕」）-----------
# 现象：只按 thr=40 找笔画时，**字核**被圈住了，字周围那一圈
#   （抗锯齿过渡 + 暗描边）留在掩膜外 —— 实测紧贴掩膜外沿 8px 的环带里
#   还有 32%（S1_03）/ 52%（S2_03）的像素与背景有偏差，
#   擦完字没了、**字的轮廓还在**，于是「隐约看到被擦除的中文字幕」。
# 修法：滞回阈值 —— 强阈值（40）取字核，弱阈值（8）取字的边缘，
#   只把**与字核连通**的弱阈值像素并进掩膜（连通性天然挡住远处背景纹理），
#   并限制只能从字核往外长 grow 像素。
# 实测（S1_03 / S2_03 / S1_02）：环带残留 32%→6%、52%→8%、12%→3%，
#   掩膜面积只涨 30%（0.075→0.102，仍远小于整块矩形掩膜的 0.217）。
TEXT_DIFF_WEAK = 8        # 弱阈值：字核外那一圈「边」的灰度差门槛
TEXT_GROW_DIV = 6         # 允许从字核往外长的最大距离 = 文字块高 / 6
TEXT_GROW_MIN = 6

# 掩膜算法版本：**改掩膜算法就必须改这个号**。
# 场景链路的擦除产物有复用缓存（work/erase_state.json），
# 缓存键只有矩形的话，改了算法还会复用旧版本的擦除结果 ——
# 那样评测里看到的还是「上一版的擦除效果」，自己骗自己。
MASK_ALGO_VERSION = "text-hysteresis-v3"

# 修补半径（cv2.inpaint 的第三个参数）。
# 取样半径大 → 洞里的填充来自更远处的背景 → 大洞（M1_02 那种整幅 1080×144 的
# 满屏字幕底板）里不会出现从洞边往里辐射的条纹。
# 实测（8 条字幕难例，区内 PSNR 中位数）：半径 4 → 19.96dB，8 → 20.24dB，
# 12 → 20.34dB；再大收益趋平。NS 算法与 TELEA 在 12 附近持平（20.31 vs 20.34）。
# 成本：仍是毫秒级，没有理由不用。
INPAINT_RADIUS = 12

# 落盘编码器：mp4v = MPEG-4 Part 2，通用但有损；ffv1 走 MKV 无损（用于纯算法评测）
LOSSLESS_FOURCC = "FFV1"


def band_densities(gray: np.ndarray) -> np.ndarray:
    """每条横带的拉普拉斯方差（边缘密度代理）。"""
    h = gray.shape[0]
    bh = h // N_BANDS
    out = np.zeros(N_BANDS)
    for k in range(N_BANDS):
        strip = gray[k * bh:(k + 1) * bh, :]
        if strip.size:
            out[k] = cv2.Laplacian(strip, cv2.CV_64F).var()
    return out


def _candidate_run(d: np.ndarray, med: float) -> tuple[int, int] | None:
    """在底部区域找「连续合格带」的整体范围。

    v1 的 bug：只取 argmax 那一带 → 双行字幕只擦到第二行，残留半屏字。
    现在取所有同时满足绝对下限与相对倍数的带，再取**包含峰值带的连续段**，
    避免把底部零散的高频带并进来（误伤）。
    """
    k_min = int((1 - BOTTOM_FRACTION) * N_BANDS)
    rel = d / max(med, 1.0)
    cand = [k for k in range(k_min, N_BANDS)
            if d[k] >= ABS_FLOOR and rel[k] >= REL_FACTOR]
    if not cand:
        return None
    k_best = max(cand, key=lambda k: d[k])
    runs, cur = [], [cand[0]]
    for k in cand[1:]:
        if k == cur[-1] + 1:
            cur.append(k)
        else:
            runs.append(cur)
            cur = [k]
    runs.append(cur)
    for run in runs:
        if k_best in run:
            return run[0], run[-1]
    return runs[0][0], runs[0][-1]


def detect_subtitle_band(video: Path, n_frames: int = 12) -> dict:
    """找硬字幕所在的横带。返回 {y0, y1, bands, hit_ratio, mean_ratio, found}。

    口径与 scripts/detect_hardsub.py 一致：底部 30% 区域找边缘密度高的带，
    要求同时满足绝对下限（ABS_FLOOR）与相对倍数（REL_FACTOR），避免暗帧假阳性。
    取「包含峰值带的连续合格段」作为字幕带（双行字幕要一起擦）。
    """
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return {"found": False, "error": "读不到帧"}
    idxs = np.linspace(0, total - 1, min(n_frames, total)).astype(int)
    hits = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        d = band_densities(gray)
        med = float(np.median(d))
        run = _candidate_run(d, med)
        if run is None:
            continue
        hits.append((run, float(d[run[1]] / max(med, 1.0))))
    cap.release()
    if not hits:
        return {"found": False, "reason": "未检出稳定的底部高密度带"}
    h = None
    cap = cv2.VideoCapture(str(video))
    ok, fr = cap.read()
    if ok:
        h = fr.shape[0]
    cap.release()
    k_lo = min(r[0] for r, _ in hits)
    k_hi = max(r[1] for r, _ in hits)
    bh = (h or 720) // N_BANDS
    return {"found": True, "bands": [k_lo, k_hi],
            "y0": max(k_lo * bh - 4, 0), "y1": min((k_hi + 1) * bh + 4, h or 720),
            "hit_ratio": round(len(hits) / max(len(idxs), 1), 2),
            "mean_ratio": round(sum(v for _, v in hits) / len(hits), 2)}


def make_mask(h: int, w: int, y0: int, y1: int) -> np.ndarray:
    """字幕区掩膜（全宽横带）。评测路径与生产路径共用同一个函数，避免两套实现漂移。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[max(y0, 0):min(y1, h), :] = 255
    return mask


def make_mask_rect(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """字幕区掩膜（矩形）。人脸字幕不是全宽横带，必须按矩形擦。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = 255
    return mask


# ---------------------------------------------------------------- 逐文字像素掩膜

def background_estimate(gray: np.ndarray, ds: int) -> np.ndarray:
    """**无字背景估计**：下采样后取中位数，再放大回原尺寸。

    为什么用「下采样 + 中位数」而不是形态学开闭运算：
      开/闭运算要求结构元素的尺寸**大于笔画宽度**才抹得掉字。
      实测字幕字号是画面高的 1/12（本项目 48~160px），笔画宽度随之变化，
      固定核（13~41px）在 160px 字号上会漏字 → 掩膜残缺 → 字幕擦不干净。
      下采样后笔画变成 1~2px，任何小窗口的中位数都能把它抹掉，
      而且窗口大小跟着文字块高度走，不用手工调核。

    ds 太小 → 中位数窗口装不下整块文字 → 背景里留着字；
    ds 太大 → 背景被过度平滑 → 正常纹理也被当成字。
    实测 ds = 文字块高/14（最小 3）在 8 条字幕难例上最稳。
    """
    h, w = gray.shape[:2]
    ds = max(1, int(ds))
    small = cv2.resize(gray, (max(w // ds, 1), max(h // ds, 1)),
                       interpolation=cv2.INTER_AREA)
    k = 5 if min(small.shape) >= 5 else 3
    med = cv2.medianBlur(small, k)
    return cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)


def text_pixel_mask(frame: np.ndarray, rect: tuple[int, int, int, int],
                    thr: int = TEXT_DIFF_THR,
                    ds: int | None = None, dil: int | None = None,
                    weak: int | None = TEXT_DIFF_WEAK,
                    grow: int | None = None) -> np.ndarray:
    """逐帧的「逐文字像素」掩膜：在 rect 内找出字幕笔画本身。

    返回全画幅的 uint8 掩膜（255 = 要擦）。
    rect 只是**搜索范围**（由字幕带/压脸检测给出），真正的掩膜只圈住笔画。

    `ds` / `dil` / `weak` / `grow` 只给参数扫描用（`scripts/mask_params_sweep.py`）：
    默认 None = 按文字块高度自适应（生产链路的口径）。
    `weak=None` 或 `grow=0` = 关闭「把字的边并进来」的滞回生长（对照臂）。
    """
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = rect
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    out = np.zeros((h, w), dtype=np.uint8)
    if x1 <= x0 or y1 <= y0:
        return out
    crop = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    block_h = max(y1 - y0, 1)
    if ds is None:
        ds = max(TEXT_BG_DS_MIN, int(round(block_h / TEXT_BG_DS_DIV)))
    bg = background_estimate(gray, ds)
    diff = cv2.absdiff(gray, bg)
    m = (diff > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if grow is None:
        grow = max(TEXT_GROW_MIN, int(round(block_h / TEXT_GROW_DIV)))
    if weak is not None and grow > 0:
        m = _grow_edges(m, diff, weak, grow)
    if dil is None:
        dil = max(TEXT_DIL_MIN, int(round(block_h / TEXT_DIL_DIV)))
        dil = min(dil, TEXT_DIL_CAP)
    m = cv2.dilate(m, np.ones((dil * 2 + 1, dil * 2 + 1), np.uint8))
    out[y0:y1, x0:x1] = m
    return out


def _grow_edges(seed: np.ndarray, diff: np.ndarray, weak: int,
                grow: int) -> np.ndarray:
    """把字的「边」（抗锯齿过渡 + 暗描边）并进掩膜。

    做法：弱阈值（`weak`）取「疑似字的边缘」，连通域分析后只保留
    **含字核的连通域**，再用距离变换限制「离字核不超过 grow 像素」。

    为什么要连通域 + 距离上限，而不是直接按弱阈值全取：
      弱阈值会把背景纹理（胶片颗粒、树叶）也标成候选，
      直接全取 → 掩膜糊成一片 → 又是人评骂的「毛玻璃」；
      连通性保证只跟着字走，距离上限保证不会顺着弱阈值一路拖到远处。
    """
    weak_mask = (diff > weak).astype(np.uint8)
    n, labels = cv2.connectedComponents(weak_mask, connectivity=8)
    seed_ids = np.unique(labels[seed > 0])
    seed_ids = seed_ids[seed_ids > 0]
    if not len(seed_ids):
        return seed
    dist = cv2.distanceTransform((seed == 0).astype(np.uint8), cv2.DIST_L2, 3)
    keep = np.isin(labels, seed_ids) & (dist <= grow)
    return keep.astype(np.uint8) * 255


def build_frame_mask(frame: np.ndarray, rect: tuple[int, int, int, int],
                     mode: str = "text") -> tuple[np.ndarray, str]:
    """按模式给出这一帧的掩膜。返回 (mask, 实际使用的模式)。

    text 模式找不到笔画时怎么兜底，取决于「这一帧到底有没有东西」：
      - 带内几乎均匀（空白/淡出尾帧）→ **什么都不擦**（模式 "no_text"）。
        兜底成矩形会把一片空白抹成毛玻璃 —— 实测 S1_03 尾部 61 帧是白场，
        兜底成矩形等于在白幕上贴一块灰板，正是人评骂的那现象。
      - 带内有内容（画面很忙，背景估计失效）→ 回退到矩形（模式 "rect_fallback"），
        宁可糊一点也别把字幕原样留下。
    两种情况都由调用方计数上报 —— 不静默。
    """
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = rect
    if mode == "rect":
        return make_mask_rect(h, w, x0, y0, x1, y1), "rect"
    m = text_pixel_mask(frame, rect)
    if (m > 0).any():
        return m, "text"
    x0c, y0c = max(0, int(x0)), max(0, int(y0))
    x1c, y1c = min(w, int(x1)), min(h, int(y1))
    crop = frame[y0c:y1c, x0c:x1c]
    if crop.size == 0:
        return np.zeros((h, w), dtype=np.uint8), "no_text"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < BLANK_BAND_STD:
        return np.zeros((h, w), dtype=np.uint8), "no_text"
    return make_mask_rect(h, w, x0, y0, x1, y1), "rect_fallback"


def detect_face_subtitle(video: Path, n_frames: int = 16) -> dict:
    """找压在脸上的字幕，返回带 "rect" 的 band 结构。

    和 detect_subtitle_band 返回同一套字段，这样擦除/评测链路
    不需要为「人脸字幕」单开一条路径。
    """
    from . import face_sub

    res = face_sub.detect(video, n_frames=n_frames)
    if not res.get("found"):
        return {"found": False, "reason": res.get("reason", "未检出人脸字幕"),
                "kind": "face", "detail": res}
    x0, y0, x1, y1 = res["rect"]
    return {"found": True, "kind": "face", "rect": [x0, y0, x1, y1],
            "face": res.get("face"), "detail": res}


def region_of(band: dict, w: int) -> tuple[int, int, int, int]:
    """把 band 结构统一成矩形 (x0, y0, x1, y1)。

    底部字幕 → 全宽横带；人脸字幕 → 检测出的矩形。
    """
    if band.get("rect"):
        x0, y0, x1, y1 = band["rect"]
        return int(x0), int(y0), int(x1), int(y1)
    return 0, int(band["y0"]), int(w), int(band["y1"])


def inpaint_frame(fr: np.ndarray, mask: np.ndarray, scheme: str = "opencv_telea") -> np.ndarray:
    """单帧修补。scheme: opencv_telea / opencv_ns。"""
    flag = cv2.INPAINT_TELEA if scheme == "opencv_telea" else cv2.INPAINT_NS
    return cv2.inpaint(fr, mask, INPAINT_RADIUS, flag)


def _psnr(a: np.ndarray, b: np.ndarray, region=None) -> float:
    """PSNR（dB）。

    region 可以是 (y0, y1)（全宽行带）或 (x0, y0, x1, y1)（矩形，人脸字幕用）。
    """
    if region:
        if len(region) == 2:
            a = a[region[0]:region[1]]
            b = b[region[0]:region[1]]
        else:
            x0, y0, x1, y1 = region
            a = a[y0:y1, x0:x1]
            b = b[y0:y1, x0:x1]
    if a.size == 0:
        return 99.0
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-9:
        return 99.0
    return round(10 * np.log10((255.0 ** 2) / mse), 2)


def erase_video(video: Path, out_path: Path, scheme: str = "opencv_telea",
                band: dict | None = None, n_frames: int = 12,
                gt: Path | None = None, lossless: bool = False,
                eval_frames: int = 12, mask_mode: str = "text") -> dict:
    """把硬字幕带抹掉（逐帧流式处理，不缓存整片）。

    scheme: opencv_telea / opencv_ns（方案 A）
    gt: 母版路径（仅「合成 GT 法」的派生件有）。给了就算 in_memory 指标。
    lossless: 用 FFV1/MKV 无损落盘（评测用；成片仍建议 mp4v）
    mask_mode: text = 逐文字像素掩膜（默认，修人评暴露的「毛玻璃/遮脸」）；
               rect  = 整块矩形带（旧口径，留着做对照）
    返回 detail：band / scheme / 处理帧数 / 耗时 / 是否检出字幕 / PSNR（若给 gt）
    """
    t0 = time.time()

    if band is None:
        band = detect_subtitle_band(video, n_frames=n_frames)
    if not band.get("found"):
        return {"ok": False, "degraded": True,
                "error": band.get("reason") or band.get("error", "未检出字幕"),
                "band": band}

    fb = media_probe.ffmpeg_bin()
    if not fb:
        return {"ok": False, "degraded": True, "error": "找不到 ffmpeg", "band": band}

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 统一成矩形：底部字幕是全宽横带，人脸字幕是检测出的矩形
    x0, y0, x1, y1 = region_of(band, w)

    cap_gt = None
    if gt is not None:
        cap_gt = cv2.VideoCapture(str(gt))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if lossless:
        out_path = out_path.with_suffix(".mkv")
        fourcc = cv2.VideoWriter_fourcc(*LOSSLESS_FOURCC)
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    flag = cv2.INPAINT_TELEA if scheme == "opencv_telea" else cv2.INPAINT_NS
    rect = (x0, y0, x1, y1)

    # 区外区域 = 掩膜补集。底部字幕时退化成上下两条横带（与旧口径一致），
    # 人脸字幕时多出左右两条竖带。
    out_regions = [(0, 0, w, y0), (0, y1, w, h)]
    if x0 > 0:
        out_regions.append((0, y0, x0, y1))
    if x1 < w:
        out_regions.append((x1, y0, w, y1))

    # 采样帧索引：均匀抽 eval_frames 帧算 PSNR（长片不必逐帧比）
    n_eval = 0
    if cap_gt is not None and total > 0:
        n_eval = min(eval_frames, total)
        eval_idx = set(np.linspace(0, total - 1, n_eval).astype(int).tolist())
    else:
        eval_idx = set()

    psnr_in, psnr_out = [], []
    idx = 0
    frames = 0
    areas = []
    mode_hist = {}
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        mask, used = build_frame_mask(fr, rect, mode=mask_mode)
        mode_hist[used] = mode_hist.get(used, 0) + 1
        areas.append(float((mask > 0).mean()))
        out = cv2.inpaint(fr, mask, INPAINT_RADIUS, flag)
        vw.write(out)
        frames += 1

        if idx in eval_idx and cap_gt is not None:
            cap_gt.set(cv2.CAP_PROP_POS_FRAMES, idx)
            okg, fg = cap_gt.read()
            if okg:
                psnr_in.append(_psnr(out, fg, (x0, y0, x1, y1)))
                for reg in out_regions:
                    psnr_out.append(_psnr(out, fg, reg))
        idx += 1

    cap.release()
    if cap_gt is not None:
        cap_gt.release()
    vw.release()

    if not frames:
        return {"ok": False, "degraded": True, "error": "没有读到帧", "band": band}

    res = {"ok": True, "degraded": False, "error": "",
           "scheme": scheme, "band": band, "frames": frames,
           "elapsed_ms": int((time.time() - t0) * 1000),
           "output": str(out_path),
           "mask_rows": [y0, y1], "mask_rect": [x0, y0, x1, y1],
           "mask_mode": mask_mode,
           "mask_mode_hist": mode_hist,
           "mask_fallback_frames": mode_hist.get("rect_fallback", 0),
           "mask_no_text_frames": mode_hist.get("no_text", 0),
           # 实测掩膜面积（逐帧像素占比的均值），不再是「矩形面积」的估计值
           "mask_area_ratio": round(sum(areas) / len(areas), 4) if areas else 0.0,
           "mask_area_ratio_rect": round(((x1 - x0) * (y1 - y0)) / max(w * h, 1), 4),
           "note": "自研基线：逐帧独立修复，无时序一致性（运动镜头会闪）"}
    if psnr_in:
        res["psnr_in_mask"] = round(sum(psnr_in) / len(psnr_in), 2)
        res["psnr_out_mask"] = round(sum(psnr_out) / len(psnr_out), 2)
        res["eval_frames"] = len(psnr_in)
        res["psnr_source"] = "in_memory（编码前，纯修补算法）"
    return res


def evaluate_erase(erased: Path, gt: Path, mask_rows: tuple[int, int],
                   n_frames: int = 12) -> dict:
    """评估**落盘文件**的擦除质量（合成 GT 法）。

    gt = 母版（无字幕）；erased = 擦除后的派生件。
    - 字幕区 PSNR：擦得干不干净（越高越好）
    - 区外 PSNR：有没有误伤（应≈原片，>40dB 视为无可见损失）

    注意：这里量到的是「文件」→ 包含重编码损失。想隔离算法本身请用
    erase_video(..., gt=...) 返回的 in_memory 指标。
    """
    cap_e = cv2.VideoCapture(str(erased))
    cap_g = cv2.VideoCapture(str(gt))
    n_e = int(cap_e.get(cv2.CAP_PROP_FRAME_COUNT))
    n_g = int(cap_g.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(n_e, n_g)
    if n <= 0:
        cap_e.release(); cap_g.release()
        return {"error": "读不到帧"}
    idxs = np.linspace(0, n - 1, min(n_frames, n)).astype(int)
    in_vals, out_vals = [], []
    for i in idxs:
        cap_e.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        cap_g.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok1, fe = cap_e.read()
        ok2, fg = cap_g.read()
        if not (ok1 and ok2):
            continue
        in_vals.append(_psnr(fe, fg, mask_rows))
        out_vals.append(_psnr(fe, fg, (0, mask_rows[0])))
        out_vals.append(_psnr(fe, fg, (mask_rows[1], fe.shape[0])))
    cap_e.release(); cap_g.release()
    if not in_vals:
        return {"error": "没有可比帧"}
    return {"psnr_in_mask": round(sum(in_vals) / len(in_vals), 2),
            "psnr_out_mask": round(sum(out_vals) / len(out_vals), 2),
            "frames_compared": len(in_vals),
            "threshold_hint": {"psnr_in_mask": 30, "psnr_out_mask": 40},
            "psnr_source": "file（落盘后，含重编码损失）",
            "source": "合成 GT 法（母版即 GT）"}


# ---------------------------------------------------------------------------
# 局部法字幕行检测（针对「画面本身很忙」的素材）
# ---------------------------------------------------------------------------

LOCAL_MIN_RUN = 8          # 文字行最小连续高度（px）
LOCAL_MAX_RUN_RATIO = 0.25  # 单个文字带最大占画面高度比例
LOCAL_SPIKE = 2.0          # 相对上下邻居的密度突增倍数
LOCAL_ABS_FLOOR = 30.0     # 行密度的绝对下限
GAP_TOL_FRAC = 0.025      # 合并文字行段时允许的最大空隙（按画面高比例；
                          # 实测双行字幕两条线之间的「密度低谷」约 15px @720p ≈ 0.021h）


def _row_density(gray: np.ndarray) -> np.ndarray:
    """每行的拉普拉斯方差（文字行的边缘密度远高于平滑背景）。"""
    return cv2.Laplacian(gray, cv2.CV_64F).var(axis=1)


def _local_runs(dens: np.ndarray, y_from: int, y_to: int) -> list[tuple[int, int]]:
    """在 [y_from, y_to) 里找「相对上下邻居突然变密」的连续行段。

    为什么用局部基准而不是全局中位数：
      全局法（detect_subtitle_band）拿「全帧中位数」当基准，
      动画/快剪素材整帧边缘密度都很高 → 字幕行不再突出 → 判定失效。
      实测 S2_02（手绘动画）：全局法 hit_ratio=0.08（12 帧只中 1 帧）。
    """
    n = len(dens)
    runs: list[tuple[int, int]] = []
    cur: list[int] = []
    for y in range(y_from, min(y_to, n)):
        lo = max(y - 9, 0)
        hi = min(y + 10, n)
        neigh = np.concatenate([dens[lo:max(y - 3, 0)], dens[min(y + 4, n):hi]])
        base = float(np.median(neigh)) if neigh.size else 0.0
        if dens[y] >= LOCAL_ABS_FLOOR and dens[y] >= LOCAL_SPIKE * max(base, 1.0):
            cur.append(y)
        else:
            if len(cur) >= LOCAL_MIN_RUN:
                runs.append((cur[0], cur[-1] + 1))
            cur = []
    if len(cur) >= LOCAL_MIN_RUN:
        runs.append((cur[0], cur[-1] + 1))
    return runs


def detect_text_rows(video: Path, n_frames: int = 24,
                     bottom_fraction: float = 0.45) -> dict:
    """逐帧用局部法找文字行，再在帧之间取一致的行带。

    返回 {found, y0, y1, hit_ratio, kind:"local_rows", ...}
    与 detect_subtitle_band 同结构，下游 region_of / make_mask 不用改。

    附带收益：这条路径给出的行带**比 20 带粗粒度法更贴近真实文字**，
    直接服务于「收紧 mask」这件事（mask 越贴合文字，修补越不容易误伤背景）。
    """
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return {"found": False, "reason": "读不到帧"}
    idxs = np.linspace(0, total - 1, min(n_frames, total)).astype(int)
    hits: list[tuple[int, int]] = []
    h = None
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        if h is None:
            h = fr.shape[0]
        dens = _row_density(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        y_from = int(h * (1 - bottom_fraction))
        runs = _local_runs(dens, y_from, h)
        runs = [r for r in runs
                if (r[1] - r[0]) <= LOCAL_MAX_RUN_RATIO * h]
        if not runs:
            continue
        # 取最靠近画面底部的一条（字幕习惯在下三分之一）
        lo, hi = max(runs, key=lambda r: r[1])
        hits.append((lo, hi))
    cap.release()
    if not hits:
        return {"found": False, "reason": "局部法未检出文字行"}

    y0 = int(np.median([a for a, _ in hits]))
    y1 = int(np.median([b for _, b in hits]))
    y0 = max(y0 - 3, 0)
    y1 = min(y1 + 3, h or 720)
    return {"found": True, "kind": "local_rows", "y0": y0, "y1": y1,
            "hit_ratio": round(len(hits) / max(len(idxs), 1), 2),
            "per_frame_hits": len(hits),
            "n_frames": int(len(idxs))}


# 「上方还有没有另一套硬字幕」的判据参数 ---------------------------------
# 人评 S2_03 判 1 分：「字幕未擦除」。根因不是掩膜不够细，是**只擦了一条带**：
# 竖屏政务片里同时有两套硬字幕 —— 演讲者自带的英文字幕（画面中部偏下）
# 和平台加的中文字幕（更靠下）。20 带粗粒度法只返回**一条**带，
# 于是英文那行根本没进掩膜 → 成片里留着原文字幕。
EXTRA_PEAK_RATIO = 0.5    # 候选文字行的峰值密度 ≥ 主字幕带参考密度的这个比例
EXTRA_MIN_SPAN = 0.25     # 亮像素横向跨度 ≥ 画面宽的这个比例（是文字行，不是零散纹理）
EXTRA_MIN_H = 10          # 文字行最小高度（px）
EXTRA_CX_LO, EXTRA_CX_HI = 0.2, 0.8   # 文字行横向中心的允许区间（字幕居中）

# 「字幕块会上下移动」这条缺陷的参数 ---------------------------------
# 人评第三轮 S2_03：「有时候完整擦除了英文字幕，有时候完全没遮住」。
# 带子按时间中位定 → 字幕块上移的帧整行落在掩膜外。
# MOTION_MARGIN_FRAC = 允许上下各扩多少（按画面高）；
# MOTION_GAP_FRAC    = 隔多远以内的行还算「同一套字幕」（按画面高）。
MOTION_MARGIN_FRAC = 0.06
MOTION_GAP_FRAC = 0.03


def _row_profile(video: Path, n_frames: int = 16):
    """时间中位的行密度剖面 + 采样帧。

    取中位数而不是逐帧：逐帧的密度会被编码噪声和运动镜头打散，
    中位数剖面稳定得多，且**一次算完**后面所有判据都能复用。
    """
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None, [], 0, 0
    idxs = np.linspace(0, total - 1, min(n_frames, total)).astype(int)
    rows, frames = [], []
    h = w = 0
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        if not h:
            h, w = fr.shape[:2]
        rows.append(_row_density(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)))
        frames.append(fr)
    cap.release()
    if not rows:
        return None, [], 0, 0
    return np.median(np.array(rows), axis=0), frames, h, w


def _line_runs(prof: np.ndarray, thr: float, y_from: int, y_to: int,
               gap: int) -> list[tuple[int, int]]:
    """剖面上按阈值切出的文字行段（小于 gap 的空隙算同一行，例如双行字幕）。"""
    seg = prof[y_from:y_to]
    on = seg >= thr
    runs, cur = [], None
    for i, v in enumerate(on):
        if v:
            cur = [i, i] if cur is None else [cur[0], i]
        elif cur is not None and (i - cur[1]) > gap:
            runs.append((cur[0], cur[1] + 1))
            cur = None
    if cur is not None:
        runs.append((cur[0], cur[1] + 1))
    return [(y_from + a, y_from + b) for a, b in runs]


def _bright_span(frames: list, y0: int, y1: int, w: int) -> tuple[float, float]:
    """采样帧里该行的亮像素横向跨度（占画面宽）与中心位置。"""
    lo, hi = 10 ** 9, -1
    for fr in frames:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)[y0:y1]
        cols = np.where(g.max(axis=0) > 180)[0]
        if cols.size:
            lo = min(lo, int(cols.min()))
            hi = max(hi, int(cols.max()))
    if hi < 0:
        return 0.0, 0.5
    return (hi - lo) / max(w, 1), (lo + hi) / 2 / max(w, 1)


def detect_extra_subtitle_bands(video: Path, main_band: dict,
                                n_frames: int = 16,
                                search_bottom_fraction: float = 0.45,
                                peak_ratio: float = EXTRA_PEAK_RATIO,
                                min_span: float = EXTRA_MIN_SPAN) -> list[dict]:
    """主字幕带**上方**是否还有另一套硬字幕（有就一起擦掉）。

    判据（每一条都是为了把「另一套字幕」和画面里的姓名条/水印/logo 区分开）：
      ① 峰值密度 ≥ 主字幕带参考密度的 peak_ratio 倍 —— 字幕是刻意加的大字，
         密度远高于台标/姓名条（实测 S2_03 上方那套 0.74×，S1_02 姓名条只有 0.39×）；
      ② 亮像素横向跨度 ≥ 25% 画面宽 —— 是成行的文字，不是零散高光；
      ③ 横向中心在画面中部 ±30% —— 字幕居中，台标/姓名条通常靠边；
      ④ 与主字幕带完全分离（在其上方）。

    返回 [{"y0","y1","peak","span"}]，空列表 = 没有第二套字幕。
    """
    prof, frames, h, w = _row_profile(video, n_frames)
    if prof is None or not h:
        return []
    my0 = int(main_band.get("y0", 0))
    my1 = int(main_band.get("y1", h))
    if my0 <= 2 or my1 <= my0:
        return []

    # 参考密度：主带内「文字行」峰值的中位数。
    # 用主带自己的高密度行做基准，而不是全帧 —— 全帧基准会把台标也拉进来。
    band_seg = prof[my0:my1]
    bthr = max(25.0, 0.25 * float(np.percentile(band_seg, 90)))
    main_lines = _line_runs(prof, bthr, my0, my1, gap=2)
    if not main_lines:
        return []
    ref = float(np.median([float(prof[a:b].max()) for a, b in main_lines]))
    if ref <= 0:
        return []

    y_from = int(h * (1 - search_bottom_fraction))
    if y_from >= my0:
        return []
    thr = max(60.0, 0.28 * float(np.percentile(prof[int(h * 0.55):], 90)))
    gap = max(2, int(0.012 * h))
    cands = []
    for a, b in _line_runs(prof, thr, y_from, my0, gap=gap):
        if b - a < EXTRA_MIN_H or b > my0:
            continue
        peak = float(prof[a:b].max())
        if peak < peak_ratio * ref:
            continue
        span, cx = _bright_span(frames, a, b, w)
        if span < min_span or not (EXTRA_CX_LO <= cx <= EXTRA_CX_HI):
            continue
        cands.append({"y0": a, "y1": b, "peak": round(peak, 1),
                      "span": round(span, 2)})

    # 相邻候选合并成一条带
    bands, cur = [], None
    for c in cands:
        if cur is None:
            cur = dict(c)
        elif c["y0"] - cur["y1"] <= max(2, int(0.03 * h)):
            cur["y1"] = c["y1"]
            cur["peak"] = max(cur["peak"], c["peak"])
        else:
            bands.append(cur)
            cur = dict(c)
    if cur is not None:
        bands.append(cur)
    return bands


def expand_bands_to_motion(video: Path, rects: list[tuple[int, int, int, int]],
                           n_frames: int = 16,
                           margin_frac: float = MOTION_MARGIN_FRAC,
                           gap_frac: float = MOTION_GAP_FRAC) -> list[dict]:
    """把字幕带沿竖直方向扩到「**跨帧文字行的并集**」。

    为什么必须扩（人评第三轮 S2_03：「有时候完整擦除了英文字幕，
    有时候完全没遮住（遮盖位置定位不对）」）：
      字幕带是按**时间中位**剖面定的，而字幕块本身会上下移动 ——
      实测 S2_03：同一句英文硬字幕在有的帧位于 849-880，有的帧位于 823-854，
      差 26px。带子只按中位位置定 → 上移的那些帧，整行落在掩膜外，
      原字幕原封不动留在成片里。**表现就是「有时擦干净，有时没擦到」。**
      掩膜本身是逐帧按像素收紧的，所以把**搜索范围**放宽不会让掩膜变肥；
      真正被擦的仍然只有当前帧的笔画。

    做法：采样若干帧，逐帧找出「与本带相邻的文字行」（密度 ≥ 带内基准的
    一个比例、且有亮像素），取这些行在时间上的**并集**作为新的带。
    只扩到与本带**紧邻**的行（间隙 ≤ gap_frac×画面高），
    避免把上方远处的画面内容（台标、姓名条）卷进来。
    """
    prof_frames = []
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return [{"rect": list(r), "expanded": False} for r in rects]
    idxs = np.linspace(0, total - 1, min(n_frames, total)).astype(int)
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            prof_frames.append(fr)
    cap.release()
    if not prof_frames:
        return [{"rect": list(r), "expanded": False} for r in rects]

    h, w = prof_frames[0].shape[:2]
    margin = max(8, int(h * margin_frac))
    gap = max(4, int(h * gap_frac))

    out = []
    for r in rects:
        _, y0, _, y1 = r
        lo_bound, hi_bound = max(0, y0 - margin), min(h, y1 + margin)
        # 带内基准密度（取每帧带内峰值的中位数）
        refs = []
        for fr in prof_frames:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            d = cv2.Laplacian(g, cv2.CV_64F).var(axis=1)
            seg = d[y0:y1]
            if seg.size:
                refs.append(float(np.percentile(seg, 99)))
        if not refs:
            out.append({"rect": list(r), "expanded": False})
            continue
        ref = float(np.median(refs)) or 1.0

        ny0, ny1 = y0, y1
        for fr in prof_frames:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            d = cv2.Laplacian(g, cv2.CV_64F).var(axis=1)
            bright = (g > 200).sum(axis=1)
            rows = [y for y in range(lo_bound, hi_bound)
                    if d[y] >= 0.4 * ref and bright[y] >= 3]
            if not rows:
                continue
            # 切成段，只保留**与本带相交或紧邻**的段
            segs, cur = [], []
            for y in rows:
                if cur and y - cur[-1] <= 3:
                    cur.append(y)
                else:
                    if cur:
                        segs.append((cur[0], cur[-1]))
                    cur = [y]
            if cur:
                segs.append((cur[0], cur[-1]))
            for a, b in segs:
                if b < y0 - gap or a > y1 + gap:
                    continue
                ny0 = min(ny0, a)
                ny1 = max(ny1, b)
        out.append({"rect": [r[0], max(0, ny0), r[2], min(h, ny1)],
                    "expanded": (ny0, ny1) != (y0, y1),
                    "y0": max(0, ny0), "y1": min(h, ny1)})
    return out


def tighten_band(video: Path, y0: int, y1: int, n_frames: int = 12,
                 rel: float = 0.25, abs_floor: float = 25.0) -> tuple[int, int]:
    """在**已检测出的横带内**再定位真实文字行，把 mask 收紧。

    为什么要这一步（任务 #6）：
      20 带粗粒度法给出的带子通常比文字本身大一圈（实测 M1_01：
      带 rows 806-1030，占画面高 20.7%；真实文字只占 ~60px）。
      带子里绝大部分是**干净背景** —— 拿它当 mask 去做修补，等于
      在大片本来没问题的地方动手，既拖慢又更容易糊。
      收紧到文字行后，mask 面积比从 0.21 降到 ~0.08，
      同一套引擎的 mask 内 PSNR 明显更高（oracle mask 口径下 29.96dB）。

    做法：带内逐行密度取**时间中位数**（去编码噪声），
          阈值 = max(abs_floor, rel × 带内 75 分位)，
          超过阈值的连续行（含 ≤2 行空隙）就是文字行。
    """
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return y0, y1
    idxs = np.linspace(0, total - 1, min(n_frames, total)).astype(int)
    rows = []
    h = None
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        if h is None:
            h = fr.shape[0]
        rows.append(_row_density(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)))
    cap.release()
    if not rows:
        return y0, y1
    prof = np.median(np.array(rows), axis=0)
    h = h or len(prof)
    lo = max(0, min(y0, h - 2))
    hi = max(lo + 2, min(y1, h))
    seg = prof[lo:hi]
    if seg.size == 0:
        return y0, y1
    thr = max(abs_floor, rel * float(np.percentile(seg, 90)))
    on = seg >= thr
    # 允许 ≤GAP_TOL 行的空隙：**烧录字幕通常是两行**，两行之间有 5 行左右的缝
    # （实测 M1_04：oracle 行 548-602 与 608-661，缝在 603-607）。
    # 只取「最长的一段」会丢掉其中一行 → 字幕擦不干净（实测 recall 只有 0.40）。
    gap_tol = max(6, int(GAP_TOL_FRAC * h))
    merged = []
    cur = None
    for i, v in enumerate(on):
        if v:
            if cur is None:
                cur = [i, i]
            else:
                cur[1] = i
        else:
            if cur is not None and (i - cur[1]) > gap_tol:
                merged.append(tuple(cur))
                cur = None
    if cur is not None:
        merged.append(tuple(cur))
    if not merged:
        return y0, y1
    a, b = max(merged, key=lambda r: sum(on[r[0]:r[1]]))
    ny0 = max(lo + a - 2, 0)
    ny1 = min(lo + b + 3, h)
    if ny1 - ny0 < 8:      # 收得太狠就放弃，保持原带
        return y0, y1
    return ny0, ny1
