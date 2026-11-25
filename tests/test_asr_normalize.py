#!/usr/bin/env python3
"""ASR 后处理（纠错表 + 标点归一）的离线断言（不联网、不跑模型）。

为什么要有这个测试：
  纠错表是**会改写文本**的规则 —— 改对了译文变好，改错了就是静默的质量倒退，
  而且不会报错（下游只看到「一条正常的字幕」）。
  所以这里把两件事钉死：
    ① 该改的确实改了（观察到的 badcase 能被修掉）
    ② 不该改的确实没被改（上下文相近的正确文本不被误伤）

跑法：python tests/test_asr_normalize.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.asr.normalize import (  # noqa: E402
    apply_corrections, load_corrections, normalize_punct, normalize_text,
    strip_cjk_spaces)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FAILED = []


def check(cond, name, detail=""):
    if cond:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILED.append(name)


RULES = load_corrections(ROOT / "assets" / "asr_corrections.json")

print("[1] 规则表能加载，且每条都有 id/pattern/replace/reason")
check(len(RULES) >= 5, f"规则数 {len(RULES)} ≥ 5")
for r in RULES:
    missing = [k for k in ("id", "pattern", "replace", "reason") if not r.get(k)]
    check(not missing, f"规则 {r.get('id', '?')} 字段齐全", f"缺 {missing}")

print("[2] 观察到的 badcase 能被修掉（S1_02/S1_03 实跑原文）")
# 期望值保持**原字形**：本层只修错字，不做简繁转换（见 normalize.py 的设计说明）
cases = [
    ("當晚,都聽好在表演內講像方面收穫破風",
     "當晚,都挺好在表演內獎方面收穫頗豐"),
    ("蘇大強這一夫親形象與以往的都不太一樣",
     "蘇大強這一父親形象與以往的都不太一樣"),
    ("它年僅真實的講述的歷史",
     "它形象真實的講述的歷史"),
    ("主要创始人之一陳督秀先生",
     "主要创始人之一陳獨秀先生"),
    ("它年仅真实的讲述的历史",
     "它形象真实的讲述的历史"),
]
for src, want in cases:
    out, hits = apply_corrections(src, RULES)
    check(want in out, f"修掉：{src[:12]}…", f"得到 {out}")
    check(len(hits) > 0, "  ↳ 有命中记录")

print("[3] 不该被改的不能被改（上下文相近的正确文本）")
keep = [
    "你们都听好了",           # 「都听好」+「了」→ 不能动
    "年仅20岁就出道",         # 「年仅」+ 数字 → 不能动
    "他获得过最佳男主角",     # 正常文本
    "收获颇丰的一年",         # 已经是对的
]
for src in keep:
    out, hits = apply_corrections(src, RULES)
    check(out == src, f"原样保留：{src}", f"被改成 {out}")

print("[4] 标点归一：中文用全角，英文用半角")
out, n = normalize_punct("正阳门外小女人也获得了五项提名,竞争相当激烈.", "zh")
check(out == "正阳门外小女人也获得了五项提名，竞争相当激烈。", "中文标点归一", out)
out, n = normalize_punct("3.14 是圆周率，Mr. Smith 说的。", "zh")
check("3.14" in out and "Mr. Smith" in out, "小数点/英文缩写不动", out)
out, _ = normalize_punct("你好，世界。", "en")
check(out == "你好,世界.", "英文语境用半角", out)

print("[5] 汉字之间的空格去掉，英文词间空格保留")
check(strip_cjk_spaces("当 我 在 表演", "zh") == "当我在表演", "汉字间空格去掉")
check(strip_cjk_spaces("hello world 字幕", "en") == "hello world 字幕", "英文空格保留")

print("[6] 统一入口返回记账信息")
out, info = normalize_text("當晚,都聽好在表演內講像方面收穫破風", lang="zh", rules=RULES)
check(info["corrections"], "记下了纠错命中")
check(info["punct_changed"] >= 1, "记下了标点改动数")
check("收穫頗豐" in out and "都挺好" in out, "最终文本正确", out)

print("[7] 坏表/坏路径不炸整条链路")
check(load_corrections(None) == [], "None 路径 → 空表")
check(load_corrections(ROOT / "assets" / "不存在.json") == [], "文件不存在 → 空表")
bad = ROOT / "_work" / "_bad_rules.json"
bad.parent.mkdir(parents=True, exist_ok=True)
bad.write_text("{not json", encoding="utf-8")
check(load_corrections(bad) == [], "坏 JSON → 空表")
bad.unlink(missing_ok=True)

print()
if FAILED:
    print(f"{len(FAILED)} 条断言失败: {FAILED}")
    sys.exit(1)
print("ALL PASS")
