# video-dubbing-pipeline

## 看效果（30 秒版）

成片视频体积大，**不入库**；下载在 [Releases v1.0.0](https://github.com/Yunffu/video-dubbing-pipeline/releases/tag/v1.0.0)（附件，不进 git 历史）。
共 12 个文件 = 4 条场景 × (原片 / 擦除后 / 成片)。
下面四张接触印相是**入库的证据**，每张 = 原片 / 擦除后 / 成片 三格对比。

| 场景一 · 赛博出海（中文硬字幕 → 擦除 → 英译 → 英配 → 成片） | 场景二 · 合法搬运（外片硬字幕 → 擦除 → 换授权字幕 + 中配） |
|---|---|
| ![S1_02](results/scenarios/S1_02/contact_sheet.png) | ![S2_01](results/scenarios/S2_01/contact_sheet.png) |

| 场景三 · 方案A vs 方案B（同 mask 只换修补引擎） | 场景四 · LaMa ONNX 本机实测 |
|---|---|
| ![S1_02 compare](results/scenarios/s3/S1_02_compare.png) | ![LaMa unit](results/scenarios/s4/lama_unit.png) |

一句话结论（细节见 [`docs/notes/15-技术报告.md`](docs/notes/15-技术报告.md)）：

| 结论 | 数字 |
|---|---|
| 字幕擦除**不误伤画面**（区外硬约束） | mask 外恒 **99.0 dB**（8 case × 3 引擎） |
| 内容感知模型（LaMa）**不是决定性修复** | 人脸框内 PSNR 与 Telea **互有胜负**（16.3→23.2 但 30.2→25.5），CPU 上慢 **8~31 倍** → 只做可选高质量档 |
| 掩膜粒度是**主要矛盾**（R3 早期结论 + R14 复核） | 整块矩形 → **逐文字像素**：8/8 case 面积·PSNR·SSIM 同时变好（面积 0.21→0.11，PSNR +0.8~+3.6 dB）；注意早期「收紧到文字行」是负收益，两者是不同干预 |
| 端到端成本 | 40s 成片 **4 次 DeepSeek 调用**，翻译层可离线三级降级 |
| 抗压 | 故障注入 **7/7 PASS**（断网 / 401 / 429 / 5xx / 媒体损坏） |

完整证据链：`results/scenarios/README.md`（四场景汇总）、`results/scenarios/s3/compare_table.md`（方案对照表）、
`results/*/metrics.jsonl`（跑分逐行留痕）。

## Purpose

**视频字幕擦除（视频编辑）的评测与数据基线**；多语言译制流水线是它的真实下游场景。

- **数据侧**：用「合成 GT 法」造训练/评测对 —— 母版 = GT，母版 + 烧录字幕 = 派生件，
  两者相减即字幕像素的**精确位置**（oracle mask）。这与视频修补模型（LaMa / STTN / ProPainter）
  构造训练对的方式**同构**，但我们用它来**构造评测集**：4 母版 → 20 条可确定性重建的 case，
  每条带许可、SHA256、难度标签与清洗规则（见 [`docs/notes/16-数据集卡.md`](docs/notes/16-数据集卡.md)）。
- **评测侧**：把 Pipeline 当被测对象 —— 指标口径、阈值来源、人评校准、成本账单；
  评分标准由**人**定，自动指标只作参考列。
- **应用侧**：ASR → 翻译 → TTS → 字幕处理 → 合成，用来验证「修好的画面能不能真的上生产」，
  并在效果可控时压低 API 账单。

## Status

- [x] 环境就绪（FFmpeg 9.1 @ `D:\tools\ffmpeg` / Docker 29.2.1 / RTX 4060 8GB）
- [x] 素材线闭环（4 母版 + 5 场景素材 / 20 条 case / SHA256 确定性重建）
- [x] 翻译层（可插拔 provider + 自动降级 + 19 项离线自测）
- [x] ASR（faster-whisper int8 CPU）/ TTS（edge-tts）/ 合成（时间轴回贴 + 变速 + 烧字幕）
- [x] 端到端跑通（`results/scenarios/*/final.mp4`，4 次真实 DeepSeek 调用）
- [x] 字幕擦除：OpenCV inpaint（方案 A）落地 + LaMa ONNX（方案 B）对照
- [x] 评测层（`eval/runner.py` 跑分 + 回归 diff + 人评工作台 + 成本账单）
- [x] **QA 门禁**（`spec/qa.yaml` 19 条准入规则 + `eval/qa_gate.py`：48 个主体 → PASS 43 / HOLD 1 / REJECT 4）
- [x] **VLM 自动打标 / 自动质检**（`eval/auto_label.py`：画面打标 vs 规则标签 8/8；擦除质检 vs 人评 C1 1/8、C2 1/8
      —— **旧数字 6/8、7/8 已 stale（11-30 旧片段），本轮 0 条负样本 → 判据侧为空，不是模型退化**）
- [x] **训练对导出**（`scripts/export_train_pairs.py` + `pipeline/inpaint/dataset.py`：
      8 case → 64 个 `(masked, mask, GT)` 三元组，按**母版**划分、附膨胀版 mask）
- [x] 抗压与降级（7/7 故障注入 PASS：断网 / 401 / 429 / 5xx / 媒体损坏）
- [x] 接入层（凭据治理 / 白名单 / 限流 / 退避 / 熔断 / 审计日志）
- [x] 四条真实片源业务链（出海 / 合法搬运 / 内部工具对比 / 选型探路），见 `results/scenarios/README.md`
- [ ] LipSync（**明确不做**，见 `docs/notes/15-技术报告.md` 的能力边界声明）
- [x] 人评打分（**已做 4 轮**：最新一轮 12 条 = 8 条擦除片段 + 4 条成片；结论见技术报告 §9.1 / §9.6）
      ⚠ R14 换掩膜、R18 换掩膜参数后片段都重画 → 旧分数按「片段指纹」判 stale
      （留痕在 `results/human_review/reviews.stale.json`），**结论**（掩膜太宽、遮脸）仍然成立
- [x] 修人评暴露的擦除缺陷（掩膜粒度 / 烧录位置）：逐文字像素掩膜 **8/8 case 面积·PSNR·SSIM 同时变好**，
      新字幕 MarginV 对齐被擦带；门禁 REJECT 8 → 4（剩下 4 条是压脸难例，**改规则口径而不是掩盖**）
- [x] 掩膜参数灌参（`text-hysteresis-v3`）：13 臂 × 8 case 扫描 →
      thr 32 + 膨胀封顶 4px，**字边残留 −17.6%**、面积 −1.1%、PSNR −0.07 dB、召回不变
- [ ] 压脸字幕的人脸重建：字块横跨人脸，经典 inpainting 必然挖掉人脸 → 需人工重绘或生成式引擎（LaMa 实测互有胜负）
- [x] 人评对新片段重新打分（2026-12-01 16:4x 完成）：12 条全评、指纹全对、**0 条 stale**
      → `results/human_review/thresholds.json`：`source=human`、已评 12 / 未评 0
      （整体分 3 分 1 条 / 4 分 10 条 / 5 分 1 条）
- [ ] 阈值仍**不能叫「人眼标定值」**：本轮 **0 条负样本**（`overall ≤2` 一条都没有），
      反推出来的 `good_min` 只是「达标样本的最低水平」，`candidate` 全 `null`、`separable` 全 `false`
      （限制由 `build_packet.py` 自动写进 `thresholds.json` 的 `caveats`）
      → 要拿到可用阈值候选，必须先评出整体不可接受（≤2 分）的样本

## 项目结构

| 目录 | 职责 | 关键文件 |
|---|---|---|
| `pipeline/` | **被测对象**：每个环节一个实现 | `contracts.py`（统一数据契约）、`subtitle_erase.py`（字幕擦除）、`asr/`（识别）、`translate/`（翻译层）、`tts/`（配音）、`compose.py`（合成）、`gateway/`（接入层）、`inpaint/`（修补引擎 + 训练对读取器） |
| `eval/` | **评测层**：跑分、指标、门禁、人评 | `metrics.py`（**指标口径单一来源**）、`runner.py`（跑分+回归）、`qa_gate.py`（准入门禁）、`auto_label.py`（VLM 打标/质检）、`cost.py`（成本账单）、`human_review/`（人评工作台） |
| `scripts/` | **可执行入口**：从素材到成片的每一步 | `fetch_assets.py`（取素材+校验 SHA256）、`make_derived.py`（派生难例）、`export_train_pairs.py`（训练对导出）、`scenario_demo.py`（场景成片）、`mask_params_sweep.py`（掩膜参数扫描）、`dist_effect.py`（数据分布×效果分层）、`translation_quality.py`（术语一致性 / 翻译腔代理指标） |
| `spec/` | **标准层**：契约、阈值、准入规则 | `asr.yaml` `translate.yaml` `tts.yaml` `subtitle_erase.yaml` `compose.yaml` `lipsync.yaml` + `qa.yaml`（19 条准入规则）+ `_fault.yaml`；**每条阈值标来源**（实测 / 人评 / 初版） |
| `assets/` | **素材与 case 描述** | `manifest.json`（来源+许可+SHA256）、`cases.json`（case 集 = 配置）、`glossary.json`（术语表）、`raw/`（母版，不入库）/ `derived/`（派生难例，不入库） |
| `models/` | 随仓库走的模型权重 | `face_detection_yunet_2023mar.onnx`（人脸检测，用于压脸字幕定位） |
| `results/` | **证据链**（mp4 不入库，指标/报告入库） | `scenarios/*/run.json`（成片各阶段耗时与变速）、`train_pairs/dataset.json`、`qa/qa_report.json`、`auto_label/auto_label.json`、`mask_params_sweep.json`、`human_review/`（人评包） |
| `docs/notes/` | 学习笔记与调研 | 见下方「文档索引」 |
| `tests/` | 不联网的自测 | `test_translate.py` / `test_pricing.py` / `test_review_ui.py` / `test_qa_gate.py` / `test_auto_label.py` / `test_train_pairs.py` |

### 数据流向

```
母版 assets/raw/*.mp4
   │  scripts/make_derived.py（烧录硬字幕）
   ▼
派生难例 assets/derived/*_hard_sub_{bottom,face}.mp4 ──┐
   │  母版 = GT，两者相减 = oracle mask              │
   ▼                                                  │
① 字幕擦除  pipeline/subtitle_erase.py                │
   （背景差分 → 逐文字像素掩膜 → 膨胀封顶 → inpaint）  │
   ▼                                                  │
② ASR        pipeline/asr（faster-whisper int8 CPU）   │
   ▼                                                  │
③ 翻译       pipeline/translate（硬字符上限 + 长度返工轮）
   ▼                                                  │
④ TTS        pipeline/tts（edge-tts）                 │
   ▼                                                  │
⑤ 合成       pipeline/compose.py（时间轴回贴 + 变速钳位 + 烧 ASS 字幕）
   ▼
成片 results/scenarios/<id>/final.mp4  +  run.json（各阶段耗时/变速/漂移）
   │
   ├─→ ⑥ 质检  eval/qa_gate.py  → PASS / HOLD / REJECT + 打回清单
   ├─→ ⑦ VLM   eval/auto_label.py → 打标 + 与规则/人评的一致率
   └─→ ⑧ 人评  eval/human_review/ → 看片打分 → 反推阈值（source=human）
                    │
                    ▼
              训练对 results/train_pairs/（masked / mask / GT 三元组 + 膨胀版）
```

> 一句话：**前五步造产物，后三步验产物**；产物与验收分开，是这个项目能做「回归」的前提。

## 扩展点

以下 5 个口子**只改配置/数据，不用改代码**——每条给出「改哪个文件、加什么、代价多少」。

| # | 想做什么 | 改哪个文件 | 加什么 | 代价 |
|---|---|---|---|---|
| ① | **加一个新场景 / 新难例** | `assets/cases.json` + `scripts/scenario_demo.py` | `cases.json` 加一条 case 描述（`case_id` / `master` / `derived_file` / `difficulty_type` / `license`）；场景成片跑 `python scripts/scenario_demo.py s1 --id <新ID>` | **分钟级**：case 描述即配置，无需改代码；新母版还要先 `scripts/fetch_assets.py` 拉素材并校验 SHA256 |
| ② | **加一条标注/准入规则** | `spec/qa.yaml` | 一条 rule（`id` / `severity`: reject\|hold / `op` / `threshold` / **`source`: 实测\|人评\|初版** / `fix` 修复指引）；`eval/qa_gate.py` 自动读，不用改代码 | **分钟级**；但 `threshold` 必须先有出处——没实测过就标「初版」，不许冒充「实测」 |
| ③ | **换字幕修补引擎** | `pipeline/subtitle_erase.py`（`scheme`：`opencv_telea` / `opencv_ns`）+ `pipeline/inpaint/lama_onnx.py`（方案 B，生成式内容感知，ONNX CPU 可跑） | `scheme` 已是参数；接生成式引擎时按 `LamaOnnx.inpaint(img, mask)` 的签名包一层即可 | `telea` 零依赖可当基线；LaMa 实测**人脸框内 PSNR 互有胜负**、CPU **1.5–10 s/帧** → 只适合当「可选高质量档」，不能当默认 |
| ④ | **换指标口径** | `eval/metrics.py`（**全链路唯一口径来源**） | 改 `subtitle_erase_in_memory` 等函数；注意**口径指纹**（`metric_profile`）跨 run 比较时会校验，不一致会提示「两轮口径不同 → pass/fail 不可直接比」 | 改一处全链路生效，但**历史结论会失效**（R1 就是口径错导致整轮作废）→ 改完必须重跑并写复盘 |
| ⑤ | **扩数据集 / 按分布采样** | `scripts/export_train_pairs.py` + `pipeline/inpaint/dataset.py::area_buckets()` | `export_train_pairs.py` 导出 `(masked, mask, GT)` 三元组（按**母版**划分防泄漏，附确定性膨胀版 mask）；`area_buckets()` 按 mask 面积占比分 tiny/small/medium/large 四桶，`TrainPairDataset(area_bucket=...)` 按桶采样 | 导出是**分钟级**；但当前只有 8 case / 64 帧，medium/large 各 1 条 → **按桶采样的结论会是小样本噪声**，扩到百条才谈得上配比 |

> **已知边界（选之前先看）**：动画字幕检测 hit_ratio **0.08**（未覆盖）；
> 压脸难例 4 条门禁 **REJECT**（字块横跨人脸，需人工重绘或生成式引擎）；
> 数据量小（8 case / 64 帧）；掩膜面积只覆盖**细长笔画**（0.52%~12.11%），
> 没有大块遮挡样本。详见 `docs/notes/19-职责对照表.md` §6。

## 文档索引

| 文件 | 内容 |
|---|---|
| `docs/notes/05-业务标准与阈值.md` | 每条标准来自哪、谁拍板 |
| `docs/notes/06-要点速记.md` | 场景 → 知识点 → 答案骨架 → 本项目证据 |
| `docs/notes/09-抗压与失败归类.md` | 故障注入矩阵 + 失败四分类（含我们自己的 5 个 bug） |
| `docs/notes/10-选型结论与badcase清单.md` | 引擎/mask 粒度对照实验 + 选谁 + badcase |
| `docs/notes/12-复盘与迭代记录.md` | R1–R6 迭代记录（含一次结论反转的完整留痕） |
| `docs/notes/13-接入层与网关实践.md` | 网关五职责 + 实测延迟 + 熔断语义 |
| `docs/notes/14-成本口径与账单.md` | token→美元 口径 + 账单 + 降本该往哪儿使劲 |
| `docs/notes/15-技术报告.md` | 作品本体（项目说明/讲解用） |
| `docs/notes/16-数据集卡.md` | 评测集的数据集卡（来源/许可/字段/清洗规则/使用限制） |
| `docs/notes/17-视频编辑模型的数据需求.md` | 训练对构造：修补模型要什么数据、我们造了什么、差在哪 |
| `docs/notes/18-数据分布与效果分析.md` | 分布分层实验：设计 + **已执行**（128 行实测，结论见 `results/dist_effect/conclusion.md`） |
| `docs/notes/19-职责对照表.md` | 评审方视角：5 条职责逐条对应实测数字与证据路径（含未做项） |
| `docs/notes/20-交付说明与缺口清单.md` | **做了什么 / 没做什么 / 缺口清单与判据**（交付与讲解的第一份自述） |
| `docs/notes/21-项目材料.md` | 项目说明文案（可直接粘贴）+ 材料清单 + 讲解必答三题 |
| `docs/notes/技术选型检索台账.md` | 每条技术主张 × 结论 × 证据 URL × 是否采用 |

## How to run

```bash
# 1) 重建母版：按 manifest.json 下载 → 校验 SHA256 → 规格统一（25fps/h264/aac 48k）
python scripts/fetch_assets.py

# 2) 生成 case 集（每条 case 记录其 GT 母版与对应指标）
python scripts/build_cases.py

# 3) 单个文件的入库自检（JSON + Markdown 表）
python scripts/probe_media.py <file.mp4> --json out.json --md out.md

# 4) 从母版派生难例（母版即 GT）
python scripts/make_derived.py <母版.mp4> --outdir assets/derived --name M1_01

# 5) 自动挑"有人声、画面不黑"的片段窗口
python scripts/scan_segment.py <源文件>

# 6) 翻译层：看当前会用到哪些后端
python scripts/translate_cli.py --describe

# 7) 翻译层：离线跑通（不需要任何密钥）
python scripts/translate_cli.py --text "Welcome to the finals." --src en --tgt zh

# 8) 翻译层自测（不联网）
python tests/test_translate.py

# 9) 成本口径自测（不联网）
python tests/test_pricing.py

# 9b) 人评打分台格式自测（不联网、不起服务）
python tests/test_review_ui.py

# 10) 成本账单（含反事实对比：本地栈 vs 托管 API）
python eval/cost.py --scan results/scenarios

# 11) 字幕擦除跑分（8 条 case，出 metrics.jsonl + table.md + badcases.md）
python eval/runner.py --case-set all

# 12) 人评工作台：出题 → （人打分）→ 反推阈值
python eval/human_review/make_items.py --cases all
python eval/human_review/review_ui.py    # 打分界面：浏览器里看片点分，保存后直接写 reviews.json
python eval/human_review/build_packet.py build --items results/human_review/items/items.json \
       --out results/human_review/packet.json
python eval/human_review/build_packet.py summarize --packet results/human_review/packet.json \
       --reviews results/human_review/reviews.json --out results/human_review/thresholds.json

# 13) 抗压：故障注入（断网 / 401 / 429 / 5xx / 媒体损坏）
python scripts/fault_test.py --json results/fault.json   # 7 条用例全跑

# 14) QA 门禁：数据/产物能不能进下游（PASS / HOLD / REJECT + 打回清单）
python eval/qa_gate.py                 # 报告 results/qa/qa_report.json + results/qa/rejected.md
python tests/test_qa_gate.py           # 门禁的离线断言（38 条）

# 15) VLM 自动打标 / 擦除质检 / 译文预评分（要密钥；--offline 用本地桩不花钱）
python eval/auto_label.py --task all   # 52 次调用 ≈ $0.0087（峰值价）
python tests/test_auto_label.py        # 解析层与一致率口径的离线断言（23 条）

# 16) 训练对导出（masked / mask / GT 三元组，按母版划分）
python scripts/export_train_pairs.py   # 8 case × 8 帧 → results/train_pairs/
python tests/test_train_pairs.py       # 导出结构 + 划分不泄漏 + 读取器（32 条）

# 17) 掩膜参数扫描（逐文字像素掩膜的 ds/thr/dil 是怎么定的）
python scripts/mask_params_sweep.py    # → results/mask_params_sweep.json
```

> FFmpeg 需在 PATH 中（本机路径：`D:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin`）。

## 翻译层

设计要点：**只认协议不认厂商**，换模型只改配置，不改代码。

| 后端 | 配置 | 说明 |
|---|---|---|
| `deepseek` | `DEEPSEEK_API_KEY` | 默认 `https://api.deepseek.com/v1` + `deepseek-flash`（官方定价页当前只列 `deepseek-flash` / `deepseek-v4-pro`；旧名 `deepseek-chat` 实测仍可调用、由 V4.1-Flash 承载，成本按 flash 价折算，见 `pipeline/pricing.py`） |
| `openai_compatible` | `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` | Kimi、通义、GLM、vLLM、Ollama 共用同一套实现 |
| `offline` | 无 | Argos-Translate → 术语表替换 → 原文透传（三级降级） |
| `auto`（默认） | — | DeepSeek → 自定义端点 → 离线，**任一失败自动降级下一级并留痕** |

密钥放在项目根目录 `.env`（不入库）：

```
DEEPSEEK_API_KEY=sk-...
TRANSLATE_GLOSSARY=assets/glossary.json
```

降级不会静默发生：每次降级都会写进 `stat.extra["attempts"]`、`stat.degraded` 和 `warnings`，
这是 需求 职责 3「评估稳定性」要的数据来源。

## Notes

见 `docs/notes/`。
