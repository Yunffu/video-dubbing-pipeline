# 跑分结果 2026-12-01_mask_text

stage: `subtitle_erase` · spec: `spec/subtitle_erase.yaml` · 通过 **8/8**（其中 WARN 8 条：硬约束过了，只是没达到本档调优指标）

判定口径：硬约束（区外不误伤 / untouched≥60dB）不过 → **FAIL**；字幕区 PSNR/SSIM 按方案分档：A档 25dB/0.75、B档 30dB/0.90，未达本档 → **WARN**（不判 FAIL）。

| case | 难度 | 结果 | 档位 | 字幕区 PSNR | 基线 | Δ | SSIM | 区外Δ | A档 | B档 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_01__hard_sub_bottom | hard_sub_bottom | WARN | A | 17.42 | 10.36 | 7.06 | 0.828 | 0.0 | ❌✅ | ❌❌ |  |
| M1_01__hard_sub_face | hard_sub_face | WARN | A | 18.6 | 7.58 | 11.02 | 0.688 | 0.0 | ❌❌ | ❌❌ |  |
| M1_02__hard_sub_bottom | hard_sub_bottom | WARN | A | 23.045 | 7.245 | 15.8 | 0.815 | 0.0 | ❌✅ | ❌❌ |  |
| M1_02__hard_sub_face | hard_sub_face | WARN | A | 22.805 | 7.445 | 15.36 | 0.702 | 0.0 | ❌❌ | ❌❌ |  |
| M1_04__hard_sub_bottom | hard_sub_bottom | WARN | A | 16.99 | 10.66 | 6.33 | 0.488 | 0.0 | ❌❌ | ❌❌ |  |
| M1_04__hard_sub_face | hard_sub_face | WARN | A | 19.08 | 8.14 | 10.94 | 0.531 | 0.0 | ❌❌ | ❌❌ |  |
| M3_01__hard_sub_bottom | hard_sub_bottom | WARN | A | 22.365 | 8.8 | 13.565 | 0.849 | 0.0 | ❌✅ | ❌❌ |  |
| M3_01__hard_sub_face | hard_sub_face | WARN | A | 24.68 | 7.735 | 16.945 | 0.842 | 0.0 | ❌✅ | ❌❌ |  |
