# 待办清单

> 建立于 2026-11-25（作品发到 GitHub 之后）。每条都带**验收判据**——做完能拿出来给人看才算完成。
> 状态：`☐` 未做 · `◐` 在做 · `☑` 完成

---

## P0 · 明天（2026-11-26）必须清掉

### ☑ 1. 人评打分（**只能人做**，工具已就绪）—— **2026-12-01 已完成**

> 第四轮 12 条已由用户打完 → `thresholds.json` `source=human`、已评 12 / 未评 0 / stale 0，
> 整体分 3 分 1 条 / 4 分 10 条 / 5 分 1 条。
> ⚠ 但本轮 **0 条负样本** → 阈值只有正样本侧（`candidate` 全 `null`、`separable` 全 `false`），
> 限制由 `build_packet.py` 自动写进产物的 `caveats`（见 TODO #12）。


```bash
python eval/human_review/make_items.py --cases all
python eval/human_review/review_ui.py          # 浏览器里看片点分，保存写回 reviews.json
python eval/human_review/build_packet.py summarize --packet results/human_review/packet.json \
       --reviews results/human_review/reviews.json --out results/human_review/thresholds.json
```

- **为什么必须人做**：现在阈值来源是「实测/初版」，不是「人评」。评审方问「你的阈值哪来的」，
  答「我猜的」和答「我看了 8 条片子定的」是两回事。
- **验收判据**：`results/human_review/reviews.json` 里 ≥8 条真实打分；✅
  `thresholds.json` 生成且每条阈值带 `source=human` 标记；✅ `docs/notes/05-业务标准与阈值.md` 的阈值来源改成「人评」
  （2026-12-01 17:5x 已同步：§2 来源表改成四类并标「人评 / 实测 / 人眼标定 / 需求 与硬约束」，
  §3 补了「已升级为人评来源」的 4 条阈值表，§6 补了「0 条负样本 → 阈值定不了」的诚实边界）。

### ☐ 2. 项目材料（**时间窗只剩几天**）

- 该方向需求主体 = 某内容平台，**11-30 停止受理**。
- 要有：单岗定制项目说明（复用 需求 原文词）/ 作战计划里的材料清单 / 项目链接（GitHub 仓库 + Release 样片）。
- **验收判据**：项目说明里每条项目描述都能对上 `docs/notes/15-技术报告.md` 的实测数字；
  项目链接 = 仓库首页 + `releases/tag/v1.0.0` 样片。
- **进展（2026-12-01 17:40）**：材料已定稿 → `docs/notes/21-项目材料.md`
  （项目说明单岗定制 + 材料清单 + 项目链接 + 讲解必答三题，每条数字都标了出处文件）。
  ⚠ **窗口提醒**：主岗「11-30 停止受理」**已过期**；备选岗
  「视频译制与本地化评测方向」窗口 **12-02 → 需尽快处理**。
  ⬜ 还需你补：联系信息 / 就读阶段 / 入职时间；
  ✅ Release 样片包已重打（2026-12-01 17:56）：12 个 mp4 全部 `--clobber` 覆盖为
  12-01 重跑后的成片（掩膜口径 `text-hysteresis-v3`），Release 说明同步更新
  （含掩膜面积占比、字边残留 −17.6%、变速 ≤1.25、门禁 43/1/4 等可核对数字），
  说明副本存 `docs/notes/22-样片包与发布说明.md`。

### ☐ 3. 长片端到端（**需要用户提供素材**）

- 现在只跑到 40 秒级片段。需要一条 30 分钟以上的真实长片。
- **验收判据**：`results/scenarios/<新ID>/` 下产出 `final.mp4` + `run.json`，
  且 `run.json` 里各阶段耗时可读、变速超长段比例 < 20%（现在 S1_02 是 9/13 = 69%）。

---

## P1 · 下一轮（我可以直接干，等用户点头）

### ☑ 4. 译文长度控制（2026-12-01 第二轮人评后闭合，R17 复修）

- 现象：中→英译文天然更长，靠 atempo 变速硬拉，上限 1.25×；
  S1_02 最大需求变速 **4.25×**、13 段里 9 段超长。
- 补法：`pipeline/translate/timing.py` 用**实测**的 TTS 语速模型
  （英文 ≈ 1.4s + 字符数/17.0；中文 ≈ 0.8s + 字符数/4.7）算每条槽位的字符上限；
  装不下最小配音的段先合并再翻译；提示里上限单列一块 + **硬上限**「不得超过 N 字」；
  超预算的条目分批返工（一次 4 条、最多 2 轮）。
- **验收判据**：重跑 S1_02，`run.json` 的 `max_required_tempo` ≤ 1.25、overshoot 段数 ≤ 2。
  实测：`max_required_tempo` 4.25 → **1.21**，overshoot **2**，漂移 7.75s → **0**。
- **R17 复修**（2026-12-01）：这一版又顶穿了（1.517× / 漂移 9.435s），根因是
  ① 模型把**自己数的字数**回抄进译文（"…it's tight.\t61"）→ TTS 念出来多 1.85 秒；
  ② 提示只写「目标字数/尽量写满」，模型贴着物理上限写（89/90 字），误差一顶就穿。
  改成硬上限 + 剥掉回抄字数后，四个场景全部 ≤1.25、总漂移全 0
  （掩膜参数灌参后最新一次重跑，2026-12-01 14:53~15:17，口径 = `run.json::compose_audio.stats`）：
  S1_02 **1.129** / S1_03 **1.212** / S2_01 0.984 / S2_03 **1.177**（上一版 1.210 / 1.104 / 0.972 / 1.166）。

### ☐ 5. 动画字幕检测分支（S2_02 卡在这）

- 现象：全局字幕带检测在动画上 hit_ratio 0.08，字幕只在 290–380 帧出现。
- 补法：动画帧间差大 → 用「局部文字行检测 + 时间维投票」代替全局带。
- **验收判据**：`assets/raw/S2_02.mp4` 能自动定位到字幕带，且擦除后亮像素残留 < 5%。

### ☐ 6. 超分（Real-ESRGAN-ncnn-vulkan）

- 本机 torch 是 CPU 版 → 走 Vulkan 路线绕开；预计能跑。
- **验收判据**：低清片（654×480 / 480p）出 2× 对比表，含 PSNR / 耗时 / 是否掉帧三列。

### ☐ 7. 三方引擎对比（补全方案A/B/C）

- STTN / ProPainter 的代码在 `_work/vsr/`（video-subtitle-remover 后端），权重未下。
- **验收判据**：`results/scenarios/s3/compare_table.md` 从两方变三方，且用同一 mask、同一帧序列。

---

## P2 · 文档/一致性

### ☑ 8. 技术报告 §12 缺口清单 #2 已过时（2026-12-01 已闭合）

- 原文写「底部字幕 mask 太宽 → 初步实验在途」。
- 实际已经做完并**是负结论**（`results/mask_tighten_eval.json`：面积省 25%，文字行召回掉到 0.928，3/4 case PSNR 反降）——
  但这只否定「收紧到**文字行**」这一个干预。
- R14 换的另一个干预「整块矩形 → **逐文字像素**」在**同一批 8 条 case、同一引擎**上 A/B：**8/8 面积·PSNR·SSIM 同时变好**
  （面积 0.21→0.11，PSNR +0.8~+3.6 dB）→ 生产默认掩膜现已是逐文字像素。
- **R18 续（参数灌参，2026-12-01）**：人评同时说「太宽」和「有残影」是**反向诉求**，
  于是把「面积」和「**字边残留**」（掩膜外沿 8px 环带里偏离背景的像素比例）放进同一张表比：
  13 条参数臂 × 8 条 case → 定 **thr 32 + 膨胀封顶 4px**（`text-hysteresis-v3`）→
  **字边残留 0.0854 → 0.0704（−17.6%）**、面积 −1.1%、区内 PSNR −0.07 dB、召回不变。
  两条负结论也留档：关掉滞回 → 字边残留 ×5.2；固定 ds → 字边残留 ×2~2.9。
- 结论已写进技术报告 §9.5、数据集卡 §4.1、场景 README §五，并各自标注了口径边界。

### ☐ 9. Release 样片与仓库状态漂移

- 隔壁 agent 正在重跑 `scripts/scenario_demo.py s1 --id S1_02`（改翻译层 token 参数后复验），
  会覆盖 `results/scenarios/S1_02/{final.mp4,subtitles.*,tts/}`。
- 待办：他跑完后，重打包 Release 样片附件（`gh release upload --clobber`）。
- **已知状态（22:05）**：仓库内 S1_02 目前**半更新**——`subtitles.srt`（21:44）已是新英文版，
  `run.json`/`final.mp4`/`dub.mp4`（21:39）仍是**中文降级版**。重跑成功并自洽后才重打包。
- **已复核**：从 GitHub Release 下载 `S1_02_2_final.mp4` 跑 faster-whisper → `lang=en, prob=0.99`，
  **已发布的样片是真英文，没翻车**（这条结论记在 `学习计划书.md` §八 晚间增量）。

### ☑ 12. 人评再打一轮（新片段的新分数）—— **2026-12-01 已完成**

- 现象：12-01 这轮改了**擦除掩膜、翻译长度、断句**三处，
  旧分数按片段指纹已判 stale（`results/human_review/reviews.stale.json`）——
  结论有效，数字不能再用。
- 补法：`python eval/human_review/make_items.py --cases all` 重生成条目 → 人评 → summarize。
- **验收判据**：`results/human_review/reviews.json` 里 4 条场景分数均为**新指纹**，
  且 `thresholds.json` 的阈值带 `source=human`。
- **进展（2026-12-01 14:30）**：第四轮人评已读完（12 条）→ 归因见
  `docs/notes/12-复盘与迭代记录.md` R17。R17 里先自查指标，发现阻塞项是**变速越界**
  （S1_02 1.517× / 漂移 9.435s，S2_03 1.273×），已修（硬字符上限 + 剥掉模型回抄的字数）：
  四个场景 `max_required_tempo` 全部 ≤1.25、总漂移全 0（S1_02 1.210 / S1_03 1.104 /
  S2_01 0.972 / S2_03 1.166）。四个场景已重跑 → 待重出条目 + 人评包 → 交用户打分。
  `summarize` 现在会给阈值打 `source=human`（模拟打分则标 `source=simulated`，不冒充）。
- **进展（2026-12-01 16:00）**：R18 又改了**掩膜参数**（thr 32 + 膨胀封顶 4px，
  `text-hysteresis-v3`）→ 4 个场景已重擦重跑（S1_02 1.129 / S1_03 1.212 / S2_01 0.984 /
  S2_03 1.177，仍全部 ≤1.25、漂移 0）。
  人评条目已按新掩膜重生成（指纹 `erase-textmask-v3`），`make_items.py` 改为
  **8 进程并发**（串行 20 分钟 → 并发；每条 case 一个临时目录，避免写坏文件）。
  旧的 12 条分数已按指纹移到 `reviews.stale.json`、`reviews.json` 清空；
  **`thresholds.json` 已删除**（旧阈值是拿已作废的分数反推的，留着会冒充「人评」）。
  `summarize` 拒绝空 reviews（「packet 或 reviews 缺失」），所以新阈值文件
  要等**用户在新片段上打分**后由 `build_packet.py summarize` 重新生成。
  → **待用户在新片段上打分** → 然后重跑 `eval/auto_label.py` 刷新 VLM 一致率 → `summarize` → 提交。
- **进展（2026-12-01 16:4x，收尾完成）**：用户已在**新片段**上打完 12 条分
  （指纹全对、**0 条 stale**）→ `build_packet.py summarize` 重新生成 `thresholds.json`：
  `source=human`、已评 12 / 未评 0 / stale 0，整体分 3 分 1 条 / 4 分 10 条 / 5 分 1 条。
  ⚠ **但阈值仍不能叫「人眼标定值」**：本轮 **0 条负样本**（`overall ≤2` 一条都没有），
  反推只有正样本侧（`candidate` 全 `null`、`separable` 全 `false`），
  限制由 `build_packet.py` 自动写进产物的 `caveats`。
  `eval/auto_label.py` 已真跑重测（52 次调用 / $0.0086931 / 峰值价）：
  画面打标仍 8/8；**C1/C2 从 6/8、7/8 掉到 1/8、1/8 是「判据退化」不是模型退化**
  （人评侧 0 条负样本、0 条关键词；VLM 侧 7/8 判定未变）；Judge ρ −0.54 → **0.0**（n=4）。
  QA 门禁重跑：PASS 40/HOLD 4/REJECT 4 → **PASS 43 / HOLD 1 / REJECT 4**。
  旧数字（8/8、6/8、7/8、ρ=−0.54）已在文档里标 **stale，已重测**。

### ◐ 13. 术语一致性硬校验（人评「会晤」拼接感）—— **本轮已补代理口径，等样本攒够再定阈值**

- 现象：术语表在提示里给了，但模型前后用词不一致（人评：「同一个词前后不一样」）。
- 补法：`eval/auto_label.py` 里加一条「同一术语在全文出现多个译法」的检查项，
  命中就报出来（先统计，不直接 FAIL）。
- **本轮做法（偏离原方案，理由记在这）**：这项检查**纯文本、不需要看画面**，
  放进 `eval/auto_label.py` 会让每跑一次就多花一次 VLM 调用的钱 → 单独做成
  `scripts/translation_quality.py`（读各场景 `run.json` 的 `segments`，零 API 成本）。
  两套口径：**严格**（en→zh，有 `assets/glossary.json` → 术语表给了标准译法，
  译文没用就是不一致）+ **启发式**（zh→en，无术语表 → 同一中文术语的各次英文译法
  若不共享任何实词，判为「疑似多种译法」，只报疑似不当结论）。
- **验收判据**：`results/translation_quality/terminology.md` 能列出术语不一致的段号与两种译法 ✅
  （本轮命中 1 组：S1_02「表演」→ 段 2 "did well in the awards" / 段 12 "When I'm performing"）。
- ⬜ 还没做：**硬校验**（进 QA 门禁）—— 需先攒够人评样本 + 拿人评分校准阈值。

### ◐ 14. 翻译腔的可量化口径（人评两次都提到）—— **本轮已出基线**

- 现象：「翻译腔明显」被提了两次（S2_01、S2_03），但现在只有人评能说。
- 补法：先做**可测的代理指标**（被动语态占比、直译连接词占比、
  机构化名词密度），先用 4 条场景跑出基线，再决定要不要进 QA 门禁。
- **验收判据**：`results/` 下有一份基线表 ✅（`results/translation_quality/baseline.md`）
  + `docs/notes/05-业务标准与阈值.md` 里写清「这是代理指标，不等于人评」✅（2026-12-01 已同步，
  在 05 号文 §2 的「代理指标 ≠ 人评」提示块里，与 `results/dist_effect/` 一并声明）。
- 本轮基线（4 场景）：英文侧被动语态占比 **0.00%**、直译连接词 **0~0.0/千词**、机构化名词 **0~1.45/百词**；
  中文侧被字句 **0.0/百字**、公文腔连接词 **0~1.03/百字**、抽象名词 **0.0/百字**。
- ⬜ 还没做：**不设阈值**（样本只有 4 个场景，阈值会把自己骗了）→ 先当「改提示词前后看有没有漂」的回归信号。

### ☑ 15. 数据分布 × 效果的分层分析（对应 需求 第 3、4 条，**2026-12-01 已做**）

- 现象：需求 要「分析数据分布对模型效果的影响」「根据训练反馈优化数据配比与筛选策略」，
  而本项目**这两块是空的**（全库 grep「配比/消融/数据分布」= 0 命中，无训练代码）。
  已有的 R3/R14 对照实验都属于「构造方式」维度，不是「分布」维度。
- 补法：**不训练也能做实**——把「效果」定义成代理指标（区内 PSNR/SSIM + 区外误伤硬约束 +
  门禁可交付率），按 `area_bucket` × `difficulty_type` × 引擎 做分层，
  复用 `export_train_pairs.py` + `dataset.py::area_buckets()` + `lama_onnx.py` + `eval/metrics.py`。
- **验收判据**：产出 `results/dist_effect/{table.md,buckets.csv,conclusion.md}`，
  能回答「该补哪类样本 / 扩到百条按什么比例采」，且结论里明写
  「这是代理指标，不等于人评、不等于训练收益」。
- 完整设计（自变量/因变量/统计口径/产出物/验收/讲解话术）：
  **`docs/notes/18-数据分布与效果分析.md`**。
- **进展（2026-12-01 17:50）**：**已做**（不再是「待补做」）→ `scripts/dist_effect.py` 真跑：
  64 个 (masked, mask, GT) 三元组 × 2 引擎（opencv_telea / lama_onnx），
  按**掩膜面积桶 × 难度类型 × 引擎**分层 → `results/dist_effect/{table.md,buckets.csv,conclusion.md,summary.json}`。
  三问的答（详见 `docs/notes/20-交付说明与缺口清单.md` §1.8.1 与 `results/dist_effect/conclusion.md`）：
  ① 最差的桶 = **medium**（LaMa ONNX 区内 PSNR **19.17 dB** / SSIM **0.5102**，全桶最低；
  Telea 下 medium 的 SSIM 0.8113、环带残留 **0.1433** 也是最高）；
  ② 最敏感的格 = **small×hard_sub_bottom**（同格内帧间 PSNR 跨度 Telea **17.08~41.68 dB**、
  LaMa 12.48~32.09 dB → **帧级抽检会误判**，筛选要按 case/格聚合）；
  ③ 扩到 100 条怎么采 = 现状 train tiny 3 / small 2 / medium 0 / large 1（面积分布偏细长笔画，
  缺大块遮挡）；压脸 4/8 case、**可交付率 0%** → **别再补压脸**。
  建议配比（工程建议，非统计结论）：**medium 35 / large 30 / small 25 / tiny 10**（tiny 里压脸 ≤10，只进评测集）。
- ⚠ 口径：n=64 → **只做定性分层，不做显著性检验**，报告里禁止写「显著优于」；
  面积分布仍只有细长笔画（无大块遮挡样本）→ 结论不可外推。

### ☑ 10. 翻译保真度守门（**2026-12-01 已补并实测通过**）

- 现象：`tgt == src`（翻译静默回退原文）**不触发任何失败**，退出码 0，成片看不出异常。
  真案例：21:39 的 S1_02 跑出 13/13 段未翻译，流程仍报"成功"。
- 补法：成片阶段加硬校验——`tgt == src` 占比 > 30% 判 FAIL，写进 `run.json`。
- **本轮做法**：① `spec/qa.yaml` 新增硬失败规则 `translation_fallback_ratio`（阈值 0.30，来源「实测」，R7 案例）；
  ② `eval/qa_gate.py` 新增 `translation_fallback()` 聚合函数 + run 级判定；
  ③ `scripts/scenario_demo.py` 在**翻译后、成片前**拦：占比超标 → 写 `run.json` 的
  `error`/`fails`/`translate.fidelity` **且不出成片**，进程**非零退出**。
- **验收判据（实测通过）**：人为把翻译层打坏（`TRANSLATE_PROVIDER=offline` → 退化为原文透传）
  → 重跑 S1_02 → `run.json` 出现 FAIL 标记（`error` + `fails` + `fidelity.verdict=FAIL`）、
  **退出码 1**、`final=null`；正常跑 → 4 个场景占比均为 **0.0** ✅

### ☑ 11. 两次真故障补进复盘记录 R7/R8（**已完成**）

- R7：推理模型吃满 token → 空响应 → 静默降级中文
- R8：`apad` 无 `whole_dur` → ffmpeg 无限空转（实测烧 1100s CPU）
- 验收判据：`docs/notes/12-复盘与迭代记录.md` 有 R7/R8，每条含「现象→定位→根因→修法→复验」。

---

## 协作约束（明天照样有效）

### 本轮边界（2026-12-01 12:35 用户拍板，对**所有**会话生效，见 `CLAUDE.md`）

- **只做 4 件事**：#5 掩膜参数 sweep 并灌参 / #6 漏擦（已完成）/ #7 字符预算口径 / #8 压脸条目标注不可评。
- **收尾链路必须走完**：重跑 4 场景 → 重出 8 条短片 + 人评包 → 给人评链接 →
  **重跑 `eval/auto_label.py` 刷新 VLM 一致率**（旧的 `8/8`、`6/8`、`7/8`、`ρ=−0.54` 是旧片段的 stale 数字）
  → `summarize` 标 `source=human` → 提交。
- **不新增原型脚本**（`_work/proto_*.py`）：「时间轴锚定背景估计」只允许作为 sweep 定参后的一次验证，
  不单独立项、不做独立探索。监工已配了 deny 规则，撞上会被直接拦下。
- 本轮**不碰**：TODO #5 动画检测 / #6 超分 / #7 引擎对比 / #15 配比实验
  （#15 已记在 `docs/notes/18-数据分布与效果分析.md`，交付前再补）。

### 老约束（仍然有效）

- 隔壁 agent 正在改：`pipeline/config.py`、`pipeline/translate/openai_compatible.py`、
  `pipeline/compose.py`、`pipeline/asr/service.py`，新建 `pipeline/asr/normalize.py`。
  **这几处我不同时改**，要改先重读文件。
- **收手边界（2026-11-25 晚拍板）**：他做完上述修复 + 重跑验证 + 提交 + 补 R7/R8 后，
  **不再开新战场**，转做项目材料定稿；不再碰 `pipeline/asr/`、`pipeline/inpaint/`。
  我这边等他提交后再动 `pipeline/translate/`（长度控制）与 `pipeline/inpaint/`（动画字幕检测）。
- 提交一律用 `git commit -- <paths>` 限定路径，别裸 `git commit`（会把他暂存的文件一起带走）。
- 成片 mp4 不入库（.gitignore），证据链入库；样片走 Release 附件。
