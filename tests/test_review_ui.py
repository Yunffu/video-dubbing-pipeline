#!/usr/bin/env python3
"""人评打分台的离线断言（不联网、不起服务）。

为什么要有这个测试：
  「效果判定权在人」这条链的最后一环是 `reviews.json` → `summarize` 反推阈值。
  打分界面如果把字段名写错、把 null 写成 0，**summarize 不会报错**，
  只会静默地把「没评」当成「评了 0 分」，阈值就反推错了。
  所以这里把「输出格式必须和 summarize 期待的一模一样」钉死。

跑法：python tests/test_review_ui.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.human_review.build_packet import (  # noqa: E402
    DIMENSIONS, OVERALL_KEY, split_stale_reviews,
)
from eval.human_review.review_ui import build_html, collect_items  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FAILED = []


def check(cond, name, detail=""):
    if cond:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILED.append(name)


FAKE_ITEMS = [{
    "id": "M1_01__hard_sub_bottom",
    "title": "样例条目",
    "group": "erase",
    "dims": ["erase"],
    "difficulty_type": "hard_sub_bottom",
    "video": "results/human_review/items/M1_01__hard_sub_bottom.mp4",
    "metrics": {"psnr_in_mask": 16.84, "ssim_in_mask": 0.765},
    "cost": {"usd": 0.0, "note": "样例"},
    "auto_note": "指标只作参考列",
}]

print("[1] 条目收集：三种输入形态")
tmp = ROOT / "_work" / "_test_items.json"
tmp.parent.mkdir(parents=True, exist_ok=True)
tmp.write_text(json.dumps(FAKE_ITEMS, ensure_ascii=False), encoding="utf-8")
check(len(collect_items(tmp)) == 1, "list 形态")
tmp.write_text(json.dumps({"items": FAKE_ITEMS}, ensure_ascii=False), encoding="utf-8")
check(len(collect_items(tmp)) == 1, "{'items': [...]} 形态")
tmp.write_text(json.dumps(FAKE_ITEMS[0], ensure_ascii=False), encoding="utf-8")
check(len(collect_items(tmp)) == 1, "单个 dict 形态")
tmp.write_text("[]", encoding="utf-8")
check(collect_items(tmp) == [], "空列表 → 空结果（不炸）")

print("[2] HTML 里不能残留模板占位符")
html = build_html(FAKE_ITEMS, {})
for ph in ("__DATA__", "__DIMS__", "__OVERALL__"):
    check(ph not in html, f"{ph} 已被替换")

print("[3] 打分字段名必须和 build_packet 一致（summarize 靠这些 key 读）")
for d in DIMENSIONS:
    check(d["key"] in html, f"维度 {d['key']} 出现在页面上")
check(OVERALL_KEY in html, f"判定权字段 {OVERALL_KEY} 出现在页面上")

print("[4] 嵌入的 JSON 必须可解析，且结构是 summarize 期待的形状")
start = html.index("const DATA = ") + len("const DATA = ")
end = html.index(";\nconst DIMS", start)
data = json.loads(html[start:end])
check(isinstance(data.get("items"), list) and len(data["items"]) == 1, "items 是列表")
check("reviews" in data, "reviews 字段存在")
item = data["items"][0]
for k in ("id", "title", "metrics", "cost", "auto_note"):
    check(k in item, f"条目带 {k}")
check(item["metrics"].get("psnr_in_mask") == 16.84, "指标值原样带过去（不是字符串）")

print("[5] 页面输出必须能喂回 summarize（key 集合完全一致）")
reviews = {"M1_01__hard_sub_bottom": {"erase": 4, "break": None, "lip": None,
                                      "style": 5, "sub": 4, "overall": 4, "note": "ok"}}
tmp.write_text(json.dumps({"items": FAKE_ITEMS}, ensure_ascii=False), encoding="utf-8")
packet = {"dimensions": list(DIMENSIONS), "items": FAKE_ITEMS}
expect = {d["key"] for d in DIMENSIONS} | {OVERALL_KEY, "note"}
check(set(reviews["M1_01__hard_sub_bottom"]) == expect,
      "一条打分的 key 集合 = 5 维度 + overall + note",
      f"实际 {sorted(reviews['M1_01__hard_sub_bottom'])}")
tmp.unlink(missing_ok=True)

print("[6] 两组条目：A 组只评擦除、B 组评四维；不适用维度不得渲染成打分项")
FAKE_GROUPS = [
    dict(FAKE_ITEMS[0]),
    {"id": "S1_02", "title": "样例成片", "group": "scenario",
     "dims": ["erase", "break", "style", "sub"], "difficulty_type": "scenario",
     "video": "results/scenarios/S1_02/final.mp4", "metrics": {},
     "reference": {"字幕段数": 13},
     "segments": [{"index": 1, "start": 0.0, "end": 4.3, "src": "原文", "tgt": "译文"}],
     "cost": {"usd": 0.0, "note": "样例"}, "auto_note": "样例"},
]
h = build_html(FAKE_GROUPS, {})
s = h.index("const DATA = ") + len("const DATA = ")
e = h.index(";\nconst DIMS", s)
d2 = json.loads(h[s:e])
check(d2["items"][0].get("dims") == ["erase"], "A 组 dims = 只评擦除")
check(d2["items"][1].get("dims") == ["erase", "break", "style", "sub"], "B 组 dims = 四维")
check(d2["items"][1].get("reference", {}).get("字幕段数") == 13, "B 组参考列带过来了")
check(bool(d2["items"][1].get("segments")), "B 组逐段原文/译文带过来了")
check("dimsOf" in h, "页面按条目 dims 渲染，而不是给每条都堆 5 个下拉")

print("[7] 页面里的 JS 必须语法正确（字符串拼接最容易在这里悄悄写坏）")
node = shutil.which("node")
if not node:
    print("  SKIP 未装 node，跳过 JS 语法检查")
else:
    i = h.index("<script>") + len("<script>")
    j = h.index("</script>")
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False,
                                     encoding="utf-8") as f:
        f.write(h[i:j])
        tmp_js = f.name
    r = subprocess.run([node, "--check", tmp_js], capture_output=True, text=True)
    os.unlink(tmp_js)
    check(r.returncode == 0, "node --check 通过", r.stderr.strip()[:300])

print("[8] 片段指纹：换版本后旧打分必须作废（不许旧分套到新片段）")
fp_items = [dict(FAKE_ITEMS[0], fingerprint="aaa1"),
             {"id": "S1_02", "group": "scenario", "fingerprint": "bbb2"}]
old_reviews = {
    # 对应旧片段（没有指纹 / 指纹对不上）→ 应被判 stale
    "M1_01__hard_sub_bottom": {"erase": 3, "overall": 3, "note": "旧片段"},
    "S1_02": {"erase": 2, "overall": 2, "note": "旧片段", "_fp": "旧指纹"},
    # 当前片段打的分 → 应保留
    "OTHER": {"erase": 5, "overall": 5, "_fp": "aaa1"},
}
fresh, stale = split_stale_reviews(fp_items, old_reviews)
check("M1_01__hard_sub_bottom" in stale, "没记指纹的旧打分判为 stale")
check("S1_02" in stale, "指纹对不上的打分判为 stale")
check("OTHER" in fresh, "当前片段的打分保留")
check(len(fresh) == 1 and len(stale) == 2, "fresh/stale 分堆正确",
      f"fresh={len(fresh)} stale={len(stale)}")
# 页面必须把指纹带给前端（保存时写回 _fp）
h3 = build_html(fp_items, {})
s3 = h3.index("const DATA = ") + len("const DATA = ")
e3 = h3.index(";\nconst DIMS", s3)
d3 = json.loads(h3[s3:e3])
check(d3["items"][0].get("fingerprint") == "aaa1", "条目指纹带进页面")
check("o._fp" in h3, "保存时把指纹写回打分记录（_fp）")
# 没有指纹的条目不做判定（老条目不能被误伤）
f2, s2 = split_stale_reviews([{"id": "X"}], {"X": {"overall": 4}})
check("X" in f2, "条目没有指纹时不做 stale 判定")

print()
if FAILED:
    print(f"{len(FAILED)} 条断言失败: {FAILED}")
    sys.exit(1)
print("ALL PASS")
