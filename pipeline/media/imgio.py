#!/usr/bin/env python3
"""非 ASCII 路径下的图片读写（Windows）。

为什么需要它：`cv2.imwrite` / `cv2.imread` 走的是 ANSI 路径，
在本项目路径里带中文（`AI应用开发与Agent工具学习`）时会**静默失败**
—— `imwrite` 返回 False 不报错、`imread` 返回 None，
于是「导出成功但目录是空的」这种坑会一路骗到训练脚本里。

统一走 `imencode/imencode + numpy.fromfile`：
失败必须看得见（抛异常，不返回 None）。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imwrite_unicode(path: str | Path, img: np.ndarray) -> Path:
    """写图片；编码或落盘失败都抛异常（不静默）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".png", img)
    if not ok:
        raise RuntimeError(f"图片编码失败：{p}")
    p.write_bytes(buf.tobytes())
    if not p.is_file() or p.stat().st_size == 0:
        raise RuntimeError(f"图片落盘失败：{p}")
    return p


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """读图片；读不到抛 FileNotFoundError（不返回 None 让调用方猜）。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"图片不存在：{p}")
    buf = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(buf, flags)
    if img is None:
        raise RuntimeError(f"图片解码失败：{p}")
    return img
