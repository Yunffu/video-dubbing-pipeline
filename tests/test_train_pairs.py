#!/usr/bin/env python3
"""训练对导出与读取器的离线断言（不联网、不跑模型）。

为什么要有这个测试：
  训练数据最危险的不是「报错」，而是**看起来对但口径错了**——
  划分泄漏了、mask 不是二值、masked 根本没被挖空，这些都会安静地把训练指标刷高。
  所以这里钉死四件事：
    ① 导出结构完整（每个 case 四套图 + meta，帧数一致）；
    ② **划分不泄漏**（同一母版不同时出现在 train 与 val）；
    ③ 三元组语义正确（mask 二值、masked 在洞里为 0、mask 外 gt≈派生件）；
    ④ 读取器输出形状/确定性正确（抖动可复现、同一 seed 结果一致）。

跑法：python tests/test_train_pairs.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.inpaint.dataset import (  # noqa: E402
    area_buckets, check_split_leakage, index_split, jitter_mask, load_index,
)
from pipeline.media.imgio import imread_unicode  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FAILED = []


def torch_allclose(a, b):
    import torch
    return bool(torch.allclose(a, b))


def check(cond, name, detail=""):
    if cond:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILED.append(name)


DATASET_JSON = ROOT / "results" / "train_pairs" / "dataset.json"

print("[1] 导出产物结构")
check(DATASET_JSON.is_file(), "dataset.json 存在（先跑 scripts/export_train_pairs.py）")
if not DATASET_JSON.is_file():
    raise SystemExit(1)

index = load_index(DATASET_JSON)
base = DATASET_JSON.parent
for key in ("cases", "master_split", "splits", "mask_area_ratio", "usage_limits"):
    check(key in index, f"dataset.json 含字段 {key}")

cases = index["cases"]
check(len(cases) > 0, "至少导出 1 条 case", f"{len(cases)} 条")

ok_struct = True
ok_frames = True
for c in cases:
    cdir = base / c["case_id"]
    for sub in ("gt", "masked", "mask", "mask_dilated"):
        if not (cdir / sub).is_dir():
            ok_struct = False
    names = sorted(p.name for p in (cdir / "gt").glob("*.png")) if (cdir / "gt").is_dir() else []
    if len(names) != c["n_frames"]:
        ok_frames = False
    if not (cdir / "meta.json").is_file():
        ok_struct = False
check(ok_struct, "每个 case 都有 gt/masked/mask/mask_dilated 四套图 + meta.json")
check(ok_frames, "GT 帧数与 meta.n_frames 一致")

print("[2] 划分不泄漏（按母版）")
leak = check_split_leakage(index)
check(not leak, "同一母版不跨 train/val", f"泄漏母版 {leak}")

tr = index_split(index, "train")
va = index_split(index, "val")
tr_m = {s["master_id"] for s in tr}
va_m = {s["master_id"] for s in va}
check(not (tr_m & va_m), "train/val 的母版集合不相交", f"交集 {tr_m & va_m}")
check(len(tr) + len(va) == sum(c["n_frames"] for c in cases),
      "两个 split 的样本数之和 = 总帧数",
      f"{len(tr)}+{len(va)} vs {sum(c['n_frames'] for c in cases)}")
check(len(va) > 0 and len(tr) > 0, "train 与 val 都非空",
      f"train {len(tr)} / val {len(va)}")

print("[3] 三元组语义")
ok_binary = True
ok_hole = True
ok_outside = True
ok_nonzero = True
for c in cases:
    cdir = base / c["case_id"]
    for name in sorted(p.name for p in (cdir / "mask").glob("*.png")):
        m = imread_unicode(cdir / "mask" / name, cv2.IMREAD_GRAYSCALE)
        masked = imread_unicode(cdir / "masked" / name, cv2.IMREAD_COLOR)
        gt = imread_unicode(cdir / "gt" / name, cv2.IMREAD_COLOR)
        if m is None or masked is None or gt is None:
            ok_binary = False
            continue
        vals = set(np.unique(m).tolist())
        if not vals <= {0, 255}:
            ok_binary = False
        if (m > 0).sum() == 0:
            ok_nonzero = False
        # 洞里必须是 0（LaMa 的输入约定），不是涂成灰色
        if masked[m > 0].size and not np.all(masked[m > 0] == 0):
            ok_hole = False
        # oracle 语义：mask 之外不应再有「显著差异」像素（阈值同导出脚本的 60）
        diff = np.abs(gt.astype(np.int16) - masked.astype(np.int16)).sum(2)
        if ((diff > 60) & (m == 0)).any():
            ok_outside = False
check(ok_binary, "mask 是严格二值 {0,255}")
check(ok_nonzero, "每帧 mask 都有非零像素（没有空样本混进训练集）")
check(ok_hole, "masked 在洞内为 0（真挖空）")
check(ok_outside, "mask 之外无显著差异像素（oracle mask 覆盖了全部字幕差异）")

print("[4] 面积分布与分桶")
areas = [c["mask_area_ratio"]["mean"] for c in cases]
check(abs(index["mask_area_ratio"]["mean"] - float(np.mean(areas))) < 1e-4,
      "dataset.json 的面积均值与各 case 一致")
buckets = area_buckets(index)
covered = {cid for v in buckets.values() for cid in v}
check(covered == {c["case_id"] for c in cases}, "面积分桶覆盖全部 case",
      f"{len(covered)}/{len(cases)}")

print("[5] 读取器")
try:
    from pipeline.inpaint.dataset import TrainPairDataset
    ds = TrainPairDataset(split="train", patch_size=128, mask_variant="dilated")
    check(len(ds) == len(tr), "train split 样本数与索引一致", f"{len(ds)} vs {len(tr)}")
    item = ds[0]
    check(tuple(item["masked"].shape) == (3, 128, 128), "masked 形状 (3,H,W)",
          str(tuple(item["masked"].shape)))
    check(tuple(item["mask"].shape) == (1, 128, 128), "mask 形状 (1,H,W)",
          str(tuple(item["mask"].shape)))
    check(tuple(item["gt"].shape) == (3, 128, 128), "gt 形状 (3,H,W)",
          str(tuple(item["gt"].shape)))
    check(item["mask"].dtype.__str__().startswith("torch.float32"), "mask 是 float32")
    check(float(item["mask"].max()) <= 1.0 and float(item["mask"].min()) >= 0.0,
          "mask 取值归一到 0/1")
    check("case_id" in item and "master_id" in item, "样本带 case_id/master_id（便于溯源）")

    a = ds[0]["masked"]
    b = ds[0]["masked"]
    check(torch_allclose(a, b), "同一索引两次取值一致（抖动可复现）")

    ds2 = TrainPairDataset(split="train", patch_size=128, mask_variant="dilated", seed=7)
    check(not torch_allclose(ds2[0]["masked"], a), "不同 seed 抖动不同（掩膜有噪声）")

    batch = ds.collate([0, 1, 2])
    check(tuple(batch["masked"].shape) == (3, 3, 128, 128), "collate 拼出 (B,3,H,W)",
          str(tuple(batch["masked"].shape)))
except Exception as e:  # pragma: no cover
    check(False, "读取器可用", repr(e))

print("[6] mask 抖动语义")
import random  # noqa: E402
m = np.zeros((64, 64), np.uint8)
m[30:34, 10:50] = 255
j = jitter_mask(m, random.Random(0), max_shift=6, max_scale=3)
check(j.shape == m.shape, "抖动后尺寸不变")
check((j > 0).sum() > 0, "抖动后仍有洞")
check(np.array_equal(jitter_mask(m, random.Random(0), 6, 3), j),
      "同种子抖动结果一致（可复现）")


print()
if FAILED:
    print(f"✗ {len(FAILED)} 条失败：{FAILED}")
    raise SystemExit(1)
print("✓ 训练对导出与读取器断言全部通过")
