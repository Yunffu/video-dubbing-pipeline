#!/usr/bin/env python3
"""把「打给旧指纹、但内容其实没变」的人评重新挂到当前指纹上。

背景（2026-12-01 第三次人评）：
    人评台起在 8765 端口上，同一端口**同时活了两个进程** ——
    早上 08:59 那个加载的是**旧条目表**，11:22 那个加载的是新条目表。
    Windows 的 `SO_REUSEADDR` 让两个进程都 bind 成功，浏览器随机命中其中一个，
    于是用户这一轮的打分被写上了**旧指纹**（旧条目表的 fingerprint）。
    而条目里的 `video` 路径两边完全一样、片源文件在打分时刻之后也没再改过
    （场景成片最新 11:03、擦除样例最新 11:15，打分发生在 11:34），
    所以**分是有效的，只是指纹标签过期** —— 直接判 stale 会白扔一次人评。

这个脚本做的是「有据可查的改标签」，不是「一律当成新的」：
    1. 从 git 历史里取出每个条目**曾经用过的所有指纹**；
    2. 打分的 `_fp` 命中其中某个历史指纹、且不等于当前指纹 → 认定为「过期标签」；
    3. 额外校验：该条目当前引用的片源文件**存在**，且**修改时间早于评分文件**；
    4. 全部通过才改标签，并把改动写进 `results/human_review/reviews.retag.json` 留痕。

条件有一条不满足就**跳过并报出来**，绝不静默改。

用法:
    python scripts/retag_reviews.py            # 改标签（会写 reviews.json）
    python scripts/retag_reviews.py --dry-run  # 只报告不改
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ITEMS = ROOT / "results" / "human_review" / "items" / "items.json"
REVIEWS = ROOT / "results" / "human_review" / "reviews.json"
RETAG_LOG = ROOT / "results" / "human_review" / "reviews.retag.json"
ITEMS_REL = "results/human_review/items/items.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def historical_fingerprints() -> dict:
    """每个条目 id 在 git 历史里出现过的所有指纹。"""
    out: dict = {}
    try:
        revs = subprocess.run(["git", "log", "--format=%H", "--", ITEMS_REL],
                               cwd=ROOT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               timeout=60).stdout.split()
    except Exception as e:
        print(f"读 git 历史失败：{e}")
        return out
    for rev in revs:
        try:
            raw = subprocess.run(["git", "show", f"{rev}:{ITEMS_REL}"], cwd=ROOT,
                                 capture_output=True, text=True,
                                 encoding="utf-8", errors="replace",
                                 timeout=60).stdout
        except Exception:
            continue
        d = _load_str(raw)
        if not d:
            continue
        items = d["items"] if isinstance(d, dict) and isinstance(d.get("items"), list) else d
        if not isinstance(items, list):
            continue
        for it in items:
            if isinstance(it, dict) and it.get("id") and it.get("fingerprint"):
                out.setdefault(it["id"], set()).add(it["fingerprint"])
    return {k: sorted(v) for k, v in out.items()}


def _load_str(raw: str):
    try:
        return json.loads(raw)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    items_doc = _load(ITEMS)
    items = items_doc["items"] if isinstance(items_doc, dict) else items_doc
    reviews = _load(REVIEWS) or {}
    hist = historical_fingerprints()
    cur = {it["id"]: it for it in items}

    review_mtime = REVIEWS.stat().st_mtime
    retag, skipped = [], []

    for iid, rec in reviews.items():
        want = (cur.get(iid) or {}).get("fingerprint")
        got = (rec or {}).get("_fp")
        if not want or got == want:
            continue
        old_fps = [f for f in hist.get(iid, []) if f != want]
        if got not in old_fps:
            skipped.append({"id": iid, "reason": "旧指纹不在 git 历史里，不认",
                            "_fp": got})
            continue
        # 片源必须存在，且早于评分文件（说明打分时看到的就是现在这版片）
        video = (cur.get(iid) or {}).get("video")
        vp = ROOT / video if video else None
        if not vp or not vp.exists():
            skipped.append({"id": iid, "reason": f"片源缺失：{video}"})
            continue
        if vp.stat().st_mtime > review_mtime:
            skipped.append({"id": iid,
                            "reason": "片源比评分文件还新，分可能打给别的版本",
                            "video": video})
            continue
        retag.append({"id": iid, "old_fp": got, "new_fp": want, "video": video})

    print(f"可改标签 {len(retag)} 条 · 跳过 {len(skipped)} 条")
    for r in retag:
        print(f"  ✓ {r['id']}  {r['old_fp']} → {r['new_fp']}")
    for s in skipped:
        print(f"  ✗ {s['id']}  {s['reason']}")

    if args.dry_run:
        print("（dry-run，未写文件）")
        return
    if not retag:
        return

    for r in retag:
        reviews[r["id"]]["_fp"] = r["new_fp"]
    REVIEWS.write_text(json.dumps(reviews, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    RETAG_LOG.write_text(json.dumps(
        {"what": "过期指纹改标签（片源未变，仅标签指向旧条目表）",
         "items": retag}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ 已改 {len(retag)} 条，痕迹写入 {RETAG_LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
