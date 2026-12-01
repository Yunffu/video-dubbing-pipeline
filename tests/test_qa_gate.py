#!/usr/bin/env python3
"""QA 门禁的离线断言（不联网、不跑模型、不重算像素指标）。

为什么要有这个测试：
  门禁的**阈值口径**一旦漂移，报告就会静默地放行坏数据 —— 比没有门禁更危险。
  所以这里钉死四件事：
    ① spec 自身自洽（规则表 ↔ verdict 表对不上就报错退出）；
    ② 比较语义统一（op 是「通过」的比较式，不是「触发」的比较式）；
    ③ 几何计算正确（矩形重叠率、ASS 字幕框、烧录位置间距）；
    ④ **人评暴露的坏数据确实被门禁打回**（4 条压脸字幕），
       且**修好的那条不许再被打回**（4 条底部字幕：掩膜面积必须仍 ≤ 阈值）。

跑法：python tests/test_qa_gate.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.qa_gate import (  # noqa: E402
    Spec, SpecError, ass_text_box, burned_sub_gap, check_cases,
    erased_band_y, load_erase_records, load_spec, rect_overlap_ratio,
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


print("[1] spec 自洽")
spec = load_spec()
check(True, "spec/qa.yaml 可加载且自洽")
check(len(spec.rules) == len(spec.hard) + len(spec.hold),
      "每条规则都进了某个判定档",
      f"{len(spec.rules)} 规则 / {len(spec.hard)}+{len(spec.hold)} 档")

# 规则没进任何档 → 必须报错（否则变成永不生效的死规则）
bad = json.loads(json.dumps(spec.doc))
bad["verdict"]["hold_rules"] = [r for r in bad["verdict"]["hold_rules"]
                               if r != "near_duplicate"]
try:
    Spec(bad)
    check(False, "规则漏档时报错")
except SpecError as e:
    check("near_duplicate" in str(e), "规则漏档时报错", str(e))

# severity 与档位不符 → 必须报错
bad2 = json.loads(json.dumps(spec.doc))
for r in bad2["rules"]:
    if r["id"] == "mask_area_too_large":
        r["severity"] = "hold"
try:
    Spec(bad2)
    check(False, "severity 与档位不符时报错")
except SpecError as e:
    check("mask_area_too_large" in str(e), "severity 与档位不符时报错", str(e))

print("[2] 比较语义：op 是「通过」的比较式")
check(spec.passes("duration_too_short", 5.0), "时长 5.0 s 通过")
check(not spec.passes("duration_too_short", 4.9), "时长 4.9 s 不通过")
check(spec.passes("mask_area_too_large", 0.18), "mask 占比 0.18 通过")
check(not spec.passes("mask_area_too_large", 0.207), "mask 占比 0.207 不通过")
check(spec.passes("near_duplicate", 6), "汉明距离 6 通过")
check(not spec.passes("near_duplicate", 5), "汉明距离 5 不通过")
check(spec.passes("face_fully_covered", 0.29), "人脸重叠 29% 通过")
check(not spec.passes("face_fully_covered", 0.479), "人脸重叠 47.9% 不通过")

print("[3] 几何计算")
# rect=[x0,y0,x1,y1]，face=[x,y,w,h]
r = rect_overlap_ratio([745, 427, 1056, 480], [949, 378, 68, 94])
check(abs(r - (68 * 45) / (68 * 94)) < 1e-6, "压脸重叠率计算正确", f"{r:.4f}")
r2 = rect_overlap_ratio([0, 0, 10, 10], [100, 100, 20, 20])
check(r2 == 0.0, "不相交时重叠率为 0", f"{r2}")

print("[4] ASS 字幕框与烧录位置")
ass_text = """[Script Info]
PlayResX: 720
PlayResY: 1280

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,Microsoft YaHei,42,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2.4,1.2,2,40,40,32,1

[Events]
Dialogue: 0,0:00:00.00,0:00:04.26,Main,,0,0,0,,第一行\\N第二行
"""
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "t.ass"
    p.write_text(ass_text, encoding="utf-8")
    box = ass_text_box(p)
    # 底部居中：底边 = 1280-32 = 1248；两行 → 顶边 = 1248 - 42*1.2*2 = 1147.2
    check(box is not None and abs(box[1] - 1248.0) < 1e-6,
          "ASS 底边 = PlayResY - MarginV", str(box))
    check(box is not None and abs(box[0] - (1248.0 - 42 * 1.2 * 2)) < 1e-6,
          "ASS 顶边按行数估算", str(box))

    # 烧录位置与擦除带：重叠 → 0；在带子上方 → 取间隙
    run = {"stages": [{"name": "erase", "rect": [0, 892, 720, 1092]}], "ass": str(p)}
    check(burned_sub_gap(run) is not None and burned_sub_gap(run) > 0,
          "烧录字幕落在擦除带之外时报出间距", str(burned_sub_gap(run)))
    run2 = {"stages": [{"name": "erase", "rect": [0, 1140, 720, 1280]}], "ass": str(p)}
    check(burned_sub_gap(run2) == 0.0, "烧录字幕落在擦除带之内时间距为 0")
    # 没有 rect 时退回 detection.detail
    run3 = {"stages": [{"name": "erase", "reused": True}],
            "detection": {"detail": {"y0": 404, "y1": 460}}, "ass": str(p)}
    check(erased_band_y(run3) == (404.0, 460.0),
          "复用擦除结果时退回 detection.detail 取带子")

print("[5] 回归断言：人评暴露的坏数据必须被打回（R14 后：修好的放行、没修好的仍打回）")
records = load_erase_records()
units = check_cases(spec, records)
by_subject = {u.subject: u for u in units}
bottom = [f"M1_0{i}__hard_sub_bottom" for i in (1, 2, 4)] + ["M3_01__hard_sub_bottom"]
face = [f"M1_0{i}__hard_sub_face" for i in (1, 2, 4)] + ["M3_01__hard_sub_face"]

# R14：底部字幕的掩膜从「整块矩形」换成「逐文字像素」→ 不该再因面积过大被打回；
# 但面积必须**仍 ≤ 阈值**，否则有人把掩膜改回整块矩形时测试要红。
for cid in bottom:
    u = by_subject.get(cid)
    rules = [h["rule"] for h in u.hits] if u else []
    check("mask_area_too_large" not in rules,
          f"{cid} 不再因擦除区域过大被打回（R14 已修）", str(rules))
    area = (records.get(cid, {}).get("metrics") or {}).get("mask_area_ratio")
    check(area is not None and float(area) <= 0.18,
          f"{cid} 掩膜面积占比仍 ≤ 0.18", str(area))
# 压脸字幕：换掩膜形态也修不掉 → 必须仍然打回（这类 case 不自动交付）
for cid in face:
    u = by_subject.get(cid)
    rules = [h["rule"] for h in u.hits] if u else []
    check("face_fully_covered" in rules,
          f"{cid} 因擦除区盖住人脸被打回", str(rules))
    check(u.verdict(spec) == "REJECT" if u else False,
          f"{cid} 判定为 REJECT")

# 非字幕类难例不该被内容层规则误伤
for cid in ("M1_01__low_bitrate", "M1_01__noisy", "M1_01__mouth_occluded"):
    u = by_subject.get(cid)
    check(u is not None and not u.hits and u.verdict(spec) == "PASS",
          f"{cid} 不被内容层规则误伤",
          str([h["rule"] for h in u.hits]) if u else "缺失")

print()
if FAILED:
    print(f"FAILED {len(FAILED)}: {FAILED}")
    raise SystemExit(1)
print("ALL PASS")
