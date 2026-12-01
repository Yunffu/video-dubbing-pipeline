# 跑分结果 2026-12-01_mask_rect

stage: `subtitle_erase` · spec: `spec/subtitle_erase.yaml` · 通过 **8/8**（其中 WARN 8 条：硬约束过了，只是没达到本档调优指标）

判定口径：硬约束（区外不误伤 / untouched≥60dB）不过 → **FAIL**；字幕区 PSNR/SSIM 按方案分档：A档 25dB/0.75、B档 30dB/0.90，未达本档 → **WARN**（不判 FAIL）。

| case | 难度 | 结果 | 档位 | 字幕区 PSNR | 基线 | Δ | SSIM | 区外Δ | A档 | B档 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_01__hard_sub_bottom | hard_sub_bottom | WARN | A | 16.32 | 10.36 | 5.96 | 0.763 | 0.0 | ❌✅ | ❌❌ |  |
| M1_01__hard_sub_face | hard_sub_face | WARN | A | 16.6 | 7.58 | 9.02 | 0.679 | 0.0 | ❌❌ | ❌❌ |  |
| M1_02__hard_sub_bottom | hard_sub_bottom | WARN | A | 21.925 | 7.245 | 14.68 | 0.769 | 0.0 | ❌✅ | ❌❌ |  |
| M1_02__hard_sub_face | hard_sub_face | WARN | A | 22.055 | 7.445 | 14.61 | 0.671 | 0.0 | ❌❌ | ❌❌ |  |
| M1_04__hard_sub_bottom | hard_sub_bottom | WARN | A | 16.1 | 10.66 | 5.44 | 0.402 | 0.0 | ❌❌ | ❌❌ |  |
| M1_04__hard_sub_face | hard_sub_face | WARN | A | 17.09 | 8.14 | 8.95 | 0.456 | 0.0 | ❌❌ | ❌❌ |  |
| M3_01__hard_sub_bottom | hard_sub_bottom | WARN | A | 18.78 | 8.8 | 9.98 | 0.799 | 0.0 | ❌✅ | ❌❌ |  |
| M3_01__hard_sub_face | hard_sub_face | WARN | A | 22.475 | 7.735 | 14.74 | 0.808 | 0.0 | ❌✅ | ❌❌ |  |
