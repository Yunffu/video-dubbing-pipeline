# 跑分结果 2026-12-01_023813

stage: `subtitle_erase` · spec: `spec/subtitle_erase.yaml` · 通过 **8/8**（其中 WARN 7 条：硬约束过了，只是没达到本档调优指标）

判定口径：硬约束（区外不误伤 / untouched≥60dB）不过 → **FAIL**；字幕区 PSNR/SSIM 按方案分档：A档 25dB/0.75、B档 30dB/0.90，未达本档 → **WARN**（不判 FAIL）。

| case | 难度 | 结果 | 档位 | 字幕区 PSNR | 基线 | Δ | SSIM | 区外Δ | A档 | B档 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_01__hard_sub_bottom | hard_sub_bottom | WARN | A | 16.98 | 10.25 | 6.73 | 0.833 | 0.0 | ❌✅ | ❌❌ |  |
| M1_01__hard_sub_face | hard_sub_face | WARN | A | 15.15 | 8.1 | 7.05 | 0.586 | 0.0 | ❌❌ | ❌❌ |  |
| M1_02__hard_sub_bottom | hard_sub_bottom | WARN | A | 22.885 | 7.24 | 15.645 | 0.809 | 0.0 | ❌✅ | ❌❌ |  |
| M1_02__hard_sub_face | hard_sub_face | WARN | A | 23.065 | 7.425 | 15.64 | 0.701 | 0.0 | ❌❌ | ❌❌ |  |
| M1_04__hard_sub_bottom | hard_sub_bottom | WARN | A | 17.14 | 10.67 | 6.47 | 0.492 | 0.0 | ❌❌ | ❌❌ |  |
| M1_04__hard_sub_face | hard_sub_face | WARN | A | 19.16 | 8.13 | 11.03 | 0.533 | 0.0 | ❌❌ | ❌❌ |  |
| M3_01__hard_sub_bottom | hard_sub_bottom | WARN | A | 23.62 | 8.75 | 14.87 | 0.881 | 0.0 | ❌✅ | ❌❌ |  |
| M3_01__hard_sub_face | hard_sub_face | PASS | A | 25.185 | 7.74 | 17.445 | 0.848 | 0.0 | ✅✅ | ❌❌ |  |
