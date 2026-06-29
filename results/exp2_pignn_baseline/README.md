# 实验2：PI-GNN Residual Baseline

本目录是独立实验输出，不修改原初稿文件。

## 实验目的

将 PI-GNN 作为 gated delta-q 的学习型 residual baseline。控制律为：

`q_final = clip(q_DCC + Δq_GNN, -q_cap, q_cap)`

## 数据划分

- 训练集 case33 days: `[820, 824, 828, 832, 836, 844, 848, 852, 858, 862, 866, 870, 874, 876, 884, 886, 888, 890, 892, 894, 896, 898, 900, 902, 906, 908, 910, 912]`
- 验证集 case33 days: `[914, 916, 918, 920]`
- 测试集 case33 top12 days: `[879, 904, 905, 880, 878, 882, 856, 881, 868, 846, 840, 841]`
- case141 top3 zero-shot days: `[865, 856, 879]`

训练标签来自 gated delta-q 的 `voltage_proportional_k1_bmax0p2` 策略，PI-GNN 不替代主方法，只作为对比算法。

## case33 top12 汇总

| case              | scope   | method                                        | seed   |   days |   mean_out_pct |   max_v |   high_steps |   low_steps |     q_abs |   line_loss |   curtailment |   curtailment_mwh |     reward |   dcc_converged_ratio |   physical_constraint_violation |   destroy_sum |   inference_time_sec_total |   inference_time_ms_per_step | reference_source                                                                                                                                            |   days_std |   mean_out_pct_std |     max_v_std |   high_steps_std |   low_steps_std |     q_abs_std |   line_loss_std |   curtailment_std |   curtailment_mwh_std |    reward_std |   dcc_converged_ratio_std |   physical_constraint_violation_std |   destroy_sum_std |   inference_time_sec_total_std |   inference_time_ms_per_step_std |   train_time_sec |   train_time_sec_std |   best_val_loss |   best_val_loss_std |   best_epoch |   best_epoch_std |   epochs_ran |   epochs_ran_std |
|:------------------|:--------|:----------------------------------------------|:-------|-------:|---------------:|--------:|-------------:|------------:|----------:|------------:|--------------:|------------------:|-----------:|----------------------:|--------------------------------:|--------------:|---------------------------:|-----------------------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------:|-------------------:|--------------:|-----------------:|----------------:|--------------:|----------------:|------------------:|----------------------:|--------------:|--------------------------:|------------------------------------:|------------------:|-------------------------------:|---------------------------------:|-----------------:|---------------------:|----------------:|--------------------:|-------------:|-----------------:|-------------:|-----------------:|
| case33_3min_final | top12   | degraded_dcc_iter03_drop0p5                   |        |     12 |    0.0231955   | 1.07794 |   1148       |          30 | 0.0756414 |    0.112741 |      1255.25  |          nan      | -0.0472381 |              0.257292 |                               0 |             0 |                  nan       |                   nan        | analysis_outputs\case33_hybrid_gated_q_compensation_phase2e\top_candidates\case33_top12_limitedq_iter03_drop0p5_none_summary.csv                            |        nan |      nan           | nan           |        nan       |             nan | nan           |   nan           |       nan         |         nan           | nan           |                       nan |                                 nan |               nan |                      nan       |                     nan          |          nan     |            nan       |   nan           |       nan           |      nan     |        nan       |          nan |              nan |
| case33_3min_final | top12   | gated_delta_q_voltage_proportional_k1_bmax0p2 |        |     12 |    0.000462963 | 1.04998 |      0       |          30 | 0.0870275 |    0.12103  |      1255.25  |          nan      | -0.0468183 |              0.257292 |                               0 |             0 |                  nan       |                   nan        | analysis_outputs\case33_hybrid_gated_q_compensation_phase2e\top_candidates\case33_top12_limitedq_iter03_drop0p5_voltage_proportional_k1_bmax0p2_summary.csv |        nan |      nan           | nan           |        nan       |             nan | nan           |   nan           |       nan         |         nan           | nan           |                       nan |                                 nan |               nan |                      nan       |                     nan          |          nan     |            nan       |   nan           |       nan           |      nan     |        nan       |          nan |              nan |
| case33_3min_final | top12   | full_dcc_iter20_drop0                         |        |     12 |    8.9436e-05  | 1.04752 |      0       |           7 | 0.172859  |    0.177549 |       355.718 |          nan      | -0.0292984 |              0.667187 |                               0 |             0 |                  nan       |                   nan        | analysis_outputs\case33_final_reference_comparison\top_candidates\case33_top12_limitedq_iter20_drop0_hybrid_dcc_summary.csv                                 |        nan |      nan           | nan           |        nan       |             nan | nan           |   nan           |       nan         |         nan           | nan           |                       nan |                                 nan |               nan |                      nan       |                     nan          |          nan     |            nan       |   nan           |       nan           |      nan     |        nan       |          nan |              nan |
| case33_3min_final | top12   | pignn_residual_baseline_mean3                 | 0,1,2  |     12 |    0.000506804 | 1.05003 |      7.33333 |          30 | 0.0877387 |    0.120828 |      1255.25  |           62.7624 | -0.0469442 |              0.257292 |                               0 |             0 |                    2.45755 |                     0.426659 | computed_by_run_exp2_pignn_residual_baseline.py                                                                                                             |          0 |        2.02999e-05 |   6.71466e-05 |          5.24934 |               0 |   0.000682515 |     0.000196088 |         3.816e-12 |           1.94633e-13 |   8.27094e-05 |                         0 |                                   0 |                 0 |                        0.01068 |                       0.00185416 |          126.391 |              7.39547 |     4.84114e-09 |         2.68529e-09 |      121.667 |          6.79869 |          300 |                0 |

## 结论

- PI-GNN 没有优于 gated delta-q。PI-GNN mean_out_pct=0.000506804, max_v=1.05003; gated delta-q mean_out_pct=0.000462963, max_v=1.04998。
- 不建议写进论文主文作为正结果；适合放在附录或消融部分，作为学习型 residual baseline 的负结果。

## 输出文件

- `summary.csv`：方法级汇总。
- `per_day_summary.csv`：逐日结果。
- `seed_summary.csv`：PI-GNN 三个随机种子的训练与测试结果。
- `training_log.csv`：训练/验证曲线数据。
- `training_curves.png`：训练曲线。
- `case33_top12_method_comparison.png`：case33 top12 方法对比柱状图。
- `实验2_PI-GNN对比算法_结果分析.docx`：中文结果分析文档。
