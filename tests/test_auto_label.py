#!/usr/bin/env python3
"""自动打标工具的离线断言（**不联网、不调 API**）。

为什么要有这个测试：
  自动打标的产出要拿去做「一致率」判断，而一致率本身很容易被**解析层的 bug** 污染：
  模型回了个数组、回了一段带围栏的 JSON、或者干脆复述了原文（没打分），
  如果解析层把这些当成成功，一致率就是假的。
  所以这里钉死：
    ① JSON 解析要能吃围栏 / 吃裸对象，解析不出来必须报错；
    ② 打分行协议要严格：条数对不上 → 判无效输出（不能当成功）；
    ③ 投票与一致率的算法口径固定；
    ④ 离线桩能把全流程跑通（说明流程本身没断）。

跑法：python tests/test_auto_label.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.auto_label import (  # noqa: E402
    OfflineVLM, VLMError, agreement, analyze, normalize_judge,
    parse_judge_lines, parse_json_loose, spearman,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FAILED = []


def check(cond, name, detail=""):
    if cond:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILED.append(name)


print("[1] JSON 解析")
check(parse_json_loose('{"a": 1}') == {"a": 1}, "裸 JSON 对象")
check(parse_json_loose('```json\n{"a": 2}\n```') == {"a": 2}, "带 ```json 围栏")
check(parse_json_loose('好的，结果是：{"a": 3}') == {"a": 3}, "前后带说明文字")
try:
    parse_json_loose("完全不是 JSON")
    check(False, "解析失败必须报错")
except VLMError:
    check(True, "解析失败必须报错")

print("[2] 打分行协议")
text = ("1|4|4|3|生硬\n2|5|5|5|自然\nOVERALL|4|整体尚可\n")
j = parse_judge_lines(text)
check(j["parsed_segments"] == 2, "解析出 2 段", str(j))
check(j["overall"] == 4.0, "overall 取自 OVERALL 行", str(j))
check(abs(j["segment_mean"] - round((11 / 3 + 15 / 3) / 2, 3)) < 1e-6, "逐段均值算对",
      str(j["segment_mean"]))
bad = parse_judge_lines("模型只是把原文又抄了一遍")
check(bad["parsed_segments"] == 0, "复述原文 → 0 段（判无效输出）", str(bad))
check(bad["overall"] is None, "复述原文 → 无 overall（不猜默认值）")

print("[3] judge 归一化")
n = normalize_judge({"segments": [{"faithful": 5, "natural": 4, "subtitle_fit": 5}]})
check(n["overall"] == 4.67, "缺 overall 时用逐段均值", str(n["overall"]))
check(n["parsed_segments"] == 1, "归一化后仍带条数", str(n))
n2 = normalize_judge([{"faithful": 3, "natural": 3, "subtitle_fit": 3}])
check(n2["parsed_segments"] == 1, "模型只回数组也能归一化", str(n2))

print("[4] 一致率与秩相关")
check(agreement("yes", "YES") is True, "大小写不敏感")
check(agreement("yes", "no") is False, "不同就是不一致")
check(agreement(None, "no") is None, "缺值 → 不计入")
check(spearman([1, 2, 3], [1, 2, 3]) == 1.0, "完全同序 → ρ=1")
check(spearman([1, 2, 3], [3, 2, 1]) == -1.0, "完全反序 → ρ=-1")
check(spearman([1, 2], [1, 2]) is None, "n<3 不给相关系数")

print("[5] 一致率分析")
labels = {"C1": {"aggregate": {"has_subtitle": {"value": "yes"},
                                "subtitle_position": {"value": "bottom"},
                                "over_face": {"value": "no"}}}}
rules = {"C1": {"has_subtitle": "yes", "subtitle_position": "bottom", "over_face": "no"}}
erase = {"C1": {"aggregate": {"patch_artifact": {"value": "yes"},
                              "erase_region_too_wide": {"value": "yes"},
                              "deliverable": {"value": "no"}},
                   "human": {"erase": 2, "overall": 1, "note": "很宽，像毛玻璃拼接"}}}
judge = {"S1": {"judge": {"overall": 4, "note": "尚可"}}}
reviews = {"C1": {"erase": 2, "overall": 1, "note": "很宽，像毛玻璃拼接"},
           "S1": {"style": 4, "overall": 4}}
res = analyze(labels, rules, erase, judge, reviews)
check(res["label_vs_rule"]["summary"]["has_subtitle"]["rate"] == 1.0,
      "打标一致率算对", str(res["label_vs_rule"]["summary"]))
check(res["erase_vs_human"]["summary"]["rate"] == 1.0,
      "C1 一致率算对（人评 1 分 + VLM 不可交付）",
      str(res["erase_vs_human"]["summary"]))
check(res["erase_vs_human"]["summary"]["artifact_rate"] == 1.0,
      "C2 一致率算对（人评原话含『宽』+ VLM 有痕迹）",
      str(res["erase_vs_human"]["summary"]))

print("[6] 离线桩：全流程不崩")
vlm = OfflineVLM()
ans, usage = vlm.chat_json([{"role": "user", "content": "over_face has_subtitle"}])
check(ans.get("has_subtitle") == "yes", "离线桩能回 JSON", str(ans))
raw, _ = vlm.chat_text([{"role": "user", "content": "序号|忠实度\n原句：a\n原句：b"}])
jj = parse_judge_lines(raw)
check(jj["parsed_segments"] == 2, "离线桩的打分行条数对得上", str(jj))

print()
if FAILED:
    print(f"FAILED {len(FAILED)}: {FAILED}")
    raise SystemExit(1)
print("ALL PASS")
