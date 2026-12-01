#!/usr/bin/env python3
"""训练对读取器：把导出的三元组变成能直接喂给修补模型的 batch。

**为什么需要它**：导出（`scripts/export_train_pairs.py`）只负责「造数据」，
读取器负责「怎么取数据」。这两件事必须分开，因为取数据的方式决定训练结果：

    ① **划分按母版**（不是按 case / 帧）
       同一母版派生出的难例画面几乎一样 → 按帧随机划分 = 同一段画面同时出现在
       train 与 val，指标必然虚高。→ 这里按 `dataset.json` 的 `master_split` 取。

    ② **mask 要有噪声版本**
       我们的 mask 是像素级精确的（相减得来），真实场景的 mask 是人画的、很粗。
       只用精确 mask 训练 → 模型在真实 mask 上掉点。→ 提供 `mask_dilated` 变体，
       并叠加**确定性可复现**的随机抖动（平移 + 涨缩）。

    ③ **mask 面积分布要能被采样**
       我们的 mask 面积占比只有 0.5%~12%，真实场景还有大块遮挡（logo、水印）。
       → 提供按面积分桶采样（`area_bucket`），让训练不会只见到细长字幕笔画。

用���：
    from pipeline.inpaint.dataset import TrainPairDataset
    ds = TrainPairDataset(split="train", patch_size=256, mask_variant="dilated")
    x, m, y = ds[0]["masked"], ds[0]["mask"], ds[0]["gt"]
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

from pipeline.media.imgio import imread_unicode

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET_JSON = ROOT / "results" / "train_pairs" / "dataset.json"

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


# ---------------------------------------------------------------- 纯 Python 部分

def load_index(dataset_json: str | Path = DEFAULT_DATASET_JSON) -> dict:
    """读 dataset.json，返回原始索引（不依赖 torch，便于离线自测）。"""
    p = Path(dataset_json)
    if not p.is_file():
        raise FileNotFoundError(
            f"找不到 {p}；先跑 `python scripts/export_train_pairs.py` 导出三元组")
    return json.loads(p.read_text(encoding="utf-8"))


def index_split(index: dict, split: str = "train", dataset_json: str | Path | None = None) -> list[dict]:
    """按 master_split 取出某个 split 的所有帧样本。

    注意这里用 `master_split` 而不是 `splits.case_id`：
    case 级的划分是给人看的，帧级的取样必须直接锚到母版，避免以后有人
    手工改了 case 划分就漏掉母版级的一致性。
    """
    if split not in ("train", "val"):
        raise ValueError(f"split 只能是 train / val，收到 {split!r}")
    master_split = index.get("master_split") or {}
    cases = index.get("cases") or []
    root = index.get("root")
    if not root:
        if dataset_json is None:
            raise ValueError("dataset.json 缺 root 字段，且没给 dataset_json 路径")
        root = str(Path(dataset_json).parent)
    root_path = Path(root)
    if not root_path.is_absolute():
        root_path = ROOT / root_path          # dataset.json 里存的是相对仓库根的路径
    out: list[dict] = []
    for c in cases:
        cid = c["case_id"]
        side = master_split.get(c.get("master_id"), c.get("split"))
        if side != split:
            continue
        cdir = root_path / cid
        for k in range(c["n_frames"]):
            out.append({
                "case_id": cid,
                "master_id": c.get("master_id"),
                "frame": f"{k:06d}.png",
                "dir": cdir,
                "mask_area_ratio": c["mask_area_ratio"]["mean"],
                "split": side,
            })
    return out


def check_split_leakage(index: dict) -> list[str]:
    """**按母版检查泄漏**：同一母版不能同时出现在 train 与 val。返回违规母版列表。"""
    master_split = index.get("master_split") or {}
    if not master_split:
        return []
    by_master: dict[str, set[str]] = {}
    for c in index.get("cases") or []:
        mid = c.get("master_id")
        side = master_split.get(mid, c.get("split"))
        by_master.setdefault(mid, set()).add(side)
    return sorted(m for m, sides in by_master.items() if len(sides) > 1)


def area_buckets(index: dict, edges: tuple[float, ...] = (0.02, 0.06, 0.12)) -> dict:
    """按 mask 面积占比分桶，给「按面积采样」用。"""
    names = ["tiny", "small", "medium", "large"]
    out = {n: [] for n in names}
    for c in index.get("cases") or []:
        a = c["mask_area_ratio"]["mean"]
        if a <= edges[0]:
            b = "tiny"
        elif a <= edges[1]:
            b = "small"
        elif a <= edges[2]:
            b = "medium"
        else:
            b = "large"
        out[b].append(c["case_id"])
    return out


# ---------------------------------------------------------------- 图像处理

def jitter_mask(mask: np.ndarray, rng: random.Random, max_shift: int = 6,
                max_scale: int = 3) -> np.ndarray:
    """给精确 mask 加随机抖动：随机平移 + 随机涨缩（用同一个 mask 撑开或收缩）。

    真实场景的 mask 是人画的：既可能比字迹宽，也可能只盖住一半。
    只训精确 mask → 模型学成「像素级贴边修复」，遇到粗 mask 就崩。
    """
    m = mask.copy()
    if max_shift:
        dx, dy = rng.randint(-max_shift, max_shift), rng.randint(-max_shift, max_shift)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        m = cv2.warpAffine(m, M, (m.shape[1], m.shape[0]),
                           flags=cv2.INTER_NEAREST, borderValue=0)
    if max_scale:
        k = rng.choice([-1, 1]) * rng.randint(1, max_scale)
        if k > 0:
            kern = np.ones((k * 2 + 1, k * 2 + 1), np.uint8)
            m = cv2.dilate(m, kern)
        elif k < 0:
            m = cv2.erode(m, np.ones((-k * 2 + 1, -k * 2 + 1), np.uint8))
    return m


def crop_around_mask(img: np.ndarray, mask: np.ndarray, size: int,
                     rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """以 mask 外接框为中心裁一块 size×size（出界用 edge 复制补齐）。

    为什么裁 patch 而不是整帧：
      - 整帧里洞占比 0.5%，模型大部分算力花在没用的背景上；
      - LaMa/STTN 这类模型本来就是 patch 级训练的。
    """
    h, w = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        y0, x0 = 0, 0
    else:
        cx, cy = int(xs.mean()), int(ys.mean())
        x0, y0 = cx - size // 2, cy - size // 2
    x0 = max(0, min(x0, max(w - size, 0)))
    y0 = max(0, min(y0, max(h - size, 0)))
    x1, y1 = min(x0 + size, w), min(y0 + size, h)
    out_i = img[y0:y1, x0:x1]
    out_m = mask[y0:y1, x0:x1]
    ph, pw = size - out_i.shape[0], size - out_i.shape[1]
    if ph > 0 or pw > 0:
        out_i = cv2.copyMakeBorder(out_i, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
        out_m = cv2.copyMakeBorder(out_m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    if out_i.shape[0] != size or out_i.shape[1] != size:
        out_i = cv2.resize(out_i, (size, size), interpolation=cv2.INTER_LINEAR)
        out_m = cv2.resize(out_m, (size, size), interpolation=cv2.INTER_NEAREST)
    return out_i, out_m


def to_tensor(img_bgr: np.ndarray, mask: np.ndarray, normalize: str = "unit"):
    """BGR uint8 → (CHW float32, CHW float32)。mask 取 0/1。"""
    import torch

    img = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    if normalize == "imagenet":
        img = (img - _MEAN) / _STD
    t_img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
    t_mask = torch.from_numpy((mask > 0).astype(np.float32)[None, :])
    return t_img, t_mask


# ---------------------------------------------------------------- Dataset

class TrainPairDataset:
    """修补模型的训练对数据集（masked / mask / GT）。

    与 torch.utils.data.Dataset 同接口（`__len__` / `__getitem__`），
    这样能直接丢进 DataLoader；但本机只有 torch CPU 版、且不想让整个仓库
    强依赖 torch，所以 torch 在 `__init__` 里才 import。
    """

    def __init__(self, dataset_json: str | Path = DEFAULT_DATASET_JSON,
                 split: str = "train", patch_size: int = 256,
                 mask_variant: str = "mask", normalize: str = "unit",
                 jitter: bool = True, jitter_max_shift: int = 6,
                 jitter_max_scale: int = 3, seed: int = 0,
                 area_bucket: str | None = None):
        import torch  # noqa: F401  (延迟导入：纯 Python 部分不需要 torch)
        from torch.utils.data import Dataset

        self._base = Dataset
        self.index = load_index(dataset_json)
        self.dataset_json = Path(dataset_json)
        self.split = split
        self.patch_size = patch_size
        self.mask_variant = mask_variant
        self.normalize = normalize
        self.jitter = jitter
        self.jitter_max_shift = jitter_max_shift
        self.jitter_max_scale = jitter_max_scale
        self.seed = seed
        self.area_bucket = area_bucket
        self.samples = index_split(self.index, split, dataset_json=self.dataset_json)
        if area_bucket:
            allowed = set(area_buckets(self.index).get(area_bucket, []))
            self.samples = [s for s in self.samples if s["case_id"] in allowed]
        if not self.samples:
            raise ValueError(f"split={split} 下没有样本（area_bucket={area_bucket}）")

    # -- 兼容 torch.utils.data.Dataset 的协议
    def __len__(self) -> int:
        return len(self.samples)

    def _rng(self, i: int) -> random.Random:
        """**按样本索引派生种子** → 同一样本在任何 epoch 取到同样的抖动，
        但不同样本互不相关；也让「复现某次训练」只需要记住 epoch 与 seed。"""
        return random.Random((self.seed * 1000003) ^ (i * 2654435761))

    def _read(self, s: dict, name: str) -> np.ndarray:
        p = Path(s["dir"]) / name / s["frame"]
        return imread_unicode(p, cv2.IMREAD_COLOR)

    def __getitem__(self, i: int) -> dict:
        import torch

        s = self.samples[i]
        rng = self._rng(i)
        gt = self._read(s, "gt")
        masked = self._read(s, "masked")
        mask = self._read(s, self.mask_variant if self.mask_variant != "dilated"
                          else "mask_dilated")
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        if self.jitter:
            mask = jitter_mask(mask, rng, self.jitter_max_shift, self.jitter_max_scale)

        if self.patch_size and self.patch_size > 0:
            gt_p, mask_p = crop_around_mask(gt, mask, self.patch_size, rng)
            masked_p, _ = crop_around_mask(masked, mask, self.patch_size, rng)
        else:
            gt_p, mask_p, masked_p = gt, mask, masked

        t_gt, t_mask = to_tensor(gt_p, mask_p, self.normalize)
        t_masked, _ = to_tensor(masked_p, mask_p, self.normalize)
        return {
            "masked": t_masked,      # 输入：洞被挖掉（mask 区域为 0）
            "mask": t_mask,          # 洞的位置（0/1）
            "gt": t_gt,              # 目标：原图
            "case_id": s["case_id"],
            "master_id": s["master_id"],
            "frame": s["frame"],
        }

    # -- 便捷：拼一个 batch（无 DataLoader 时的最小可用形态）
    def collate(self, idxs: list[int]) -> dict:
        import torch
        items = [self[i] for i in idxs]
        return {
            "masked": torch.stack([it["masked"] for it in items]),
            "mask": torch.stack([it["mask"] for it in items]),
            "gt": torch.stack([it["gt"] for it in items]),
            "case_id": [it["case_id"] for it in items],
            "master_id": [it["master_id"] for it in items],
        }
