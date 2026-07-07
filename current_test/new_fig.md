# 繪製新電流訊號圖
參考原本/phase_a_results_act_wrench_100k_v2/fig_gripper_phase_overlay.png， 以下僅需針對episode0進行新繪圖，並做出以下調整。

## 電流訊號濾波
先單獨做episode0，電流訊號濾波
1.**設定閾值** : 電流值小於1，則壓到0
2.**加入濾波器**: 試著加入一階 IIR 低通（指數移動平均 EMA），平滑係數設為0.1， 過濾掉抖動訊號。

## 夾爪狀態圖表更新
原本/phase_a_results_act_wrench_100k_v2/fig_gripper_phase_overlay.png 夾爪狀態跟電流訊號是疊圖 並加上segmentation標記。 我現在想要
1. subplot 上面一張夾爪狀態、下面一張電流訊號，並且x軸要對齊 
2. 兩張狀態圖都要加上segmentation標記，並把原本圖標的pre/grisp/post 改名成 Approach / Grasp & Place / Retreat。 
