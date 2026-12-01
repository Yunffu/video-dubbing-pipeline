# badcase 清单 2026-12-01_mask_rect

FAIL 0 个（占 0/8）；WARN 8 个（硬约束已过，仅未达本档调优指标）。

## M1_01__hard_sub_bottom（hard_sub_bottom）[WARN]

- 状态：ok · 档位：A（方案A（OpenCV inpaint，纯CPU））
- 未达调优项 `psnr_in_mask`：16.32 < 阈值 25.0
- mask：rows 806–1030 （bands=[15, 18]，命中率 1.0）

## M1_01__hard_sub_face（hard_sub_face）[WARN]

- 状态：ok · 档位：A（方案A（OpenCV inpaint，纯CPU））
- 未达调优项 `psnr_in_mask`：16.6 < 阈值 25.0
- 未达调优项 `ssim_in_mask`：0.679 < 阈值 0.75
- mask（人脸矩形）：[745, 427, 1056, 480]

## M1_02__hard_sub_bottom（hard_sub_bottom）[WARN]

- 状态：ok · 档位：A（方案A（OpenCV inpaint，纯CPU））
- 未达调优项 `psnr_in_mask`：21.925 < 阈值 25.0
- mask：rows 1436–1828 （bands=[15, 18]，命中率 1.0）

## M1_02__hard_sub_face（hard_sub_face）[WARN]

- 状态：ok · 档位：A（方案A（OpenCV inpaint，纯CPU））
- 未达调优项 `psnr_in_mask`：22.055 < 阈值 25.0
- 未达调优项 `ssim_in_mask`：0.671 < 阈值 0.75
- mask（人脸矩形）：[239, 965, 640, 1027]

## M1_04__hard_sub_bottom（hard_sub_bottom）[WARN]

- 状态：ok · 档位：A（方案A（OpenCV inpaint，纯CPU））
- 未达调优项 `psnr_in_mask`：16.1 < 阈值 25.0
- 未达调优项 `ssim_in_mask`：0.402 < 阈值 0.75
- mask：rows 536–688 （bands=[15, 18]，命中率 1.0）

## M1_04__hard_sub_face（hard_sub_face）[WARN]

- 状态：ok · 档位：A（方案A（OpenCV inpaint，纯CPU））
- 未达调优项 `psnr_in_mask`：17.09 < 阈值 25.0
- 未达调优项 `ssim_in_mask`：0.456 < 阈值 0.75
- mask（人脸矩形）：[478, 259, 772, 306]

## M3_01__hard_sub_bottom（hard_sub_bottom）[WARN]

- 状态：ok · 档位：A（方案A（OpenCV inpaint，纯CPU））
- 未达调优项 `psnr_in_mask`：18.78 < 阈值 25.0
- mask：rows 332–460 （bands=[14, 18]，命中率 1.0）

## M3_01__hard_sub_face（hard_sub_face）[WARN]

- 状态：ok · 档位：A（方案A（OpenCV inpaint，纯CPU））
- 未达调优项 `psnr_in_mask`：22.475 < 阈值 25.0
- mask（人脸矩形）：[142, 124, 494, 179]

