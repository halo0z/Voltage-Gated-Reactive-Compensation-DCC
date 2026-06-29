# 实验3：PI-GNN + Safety Projection

本目录是独立实验输出，不修改原初稿文件。

## 实验目的

训练 PI-GNN residual controller，并通过容量安全投影保证最终动作满足 `q_final ∈ [-q_cap, q_cap]`。

```text
q_pre = q_DCC + Δq_PI-GNN
q_final = clip(q_pre, -q_cap, q_cap)
```

## 训练设置

- seeds: `[0, 1, 2]`
- epochs: `500`
- case33 train days: `[820, 824, 828, 832, 836, 844, 848, 852, 858, 862, 866, 870, 874, 876, 884, 886, 888, 890, 892, 894, 896, 898, 900, 902, 906, 908, 910, 912]`
- case33 val days: `[914, 916, 918, 920]`
- case33 top12 test days: `[879, 904, 905, 880, 878, 882, 856, 881, 868, 846, 840, 841]`
- case141 top3 days: `[865, 856, 879]`
- Exp2 PI-GNN baseline source present: `True`

## case33 top12 方法对比

| method                                        |   mean_out_pct |   max_v |   high_steps |   low_steps |     q_abs |   line_loss |   curtailment |     reward |   physical_constraint_violation |   destroy_sum |
|:----------------------------------------------|---------------:|--------:|-------------:|------------:|----------:|------------:|--------------:|-----------:|--------------------------------:|--------------:|
| degraded_dcc_iter03_drop0p5                   |    0.0231955   | 1.07794 |   1148       |     30      | 0.0756414 |    0.112741 |      1255.25  | -0.0472381 |                               0 |             0 |
| gated_delta_q_voltage_proportional_k1_bmax0p2 |    0.000462963 | 1.04998 |      0       |     30      | 0.0870275 |    0.12103  |      1255.25  | -0.0468183 |                               0 |             0 |
| full_dcc_iter20_drop0                         |    8.9436e-05  | 1.04752 |      0       |      7      | 0.172859  |    0.177549 |       355.718 | -0.0292984 |                               0 |             0 |
| pignn_imitation_baseline_exp2                 |    0.000506804 | 1.05003 |      7.33333 |     30      | 0.0877387 |    0.120828 |      1255.25  | -0.0469442 |                               0 |             0 |
| pignn_physics_safety_projection               |    0.000473485 | 1.05    |      2.66667 |     29.3333 | 0.0873261 |    0.120442 |      1255.25  | -0.0469037 |                               0 |             0 |

## case141 泛化结果

| scope          | method                                           |   mean_out_pct |   max_v |   high_steps |   low_steps |    q_abs |   line_loss |     reward |   physical_constraint_violation |
|:---------------|:-------------------------------------------------|---------------:|--------:|-------------:|------------:|---------:|------------:|-----------:|--------------------------------:|
| top3_zero_shot | pignn_imitation_baseline_exp2                    |      0.063485  | 1.0696  |       72     |     363.667 | 0.419328 |     2.4813  | -0.121856  |                               0 |
| top3_zero_shot | degraded_dcc_iter03_drop0p5                      |      0.187431  | 1.11404 |      385     |     321     | 0.307204 |     2.00217 | -0.1224    |                               0 |
| top3_zero_shot | gated_delta_q_voltage_proportional_k1_bmax0p2    |      0.0495223 | 1.06578 |        7     |     321     | 0.431915 |     2.57231 | -0.121096  |                               0 |
| top3_zero_shot | full_dcc_iter20_drop0                            |      0.042435  | 1.04595 |        0     |     266     | 0.594849 |     3.70997 | -0.0753153 |                               0 |
| top3_zero_shot | pignn_physics_safety_projection                  |      0.054078  | 1.07286 |      108.667 |     329.333 | 0.409197 |     2.43965 | -0.121551  |                               0 |
| top3_finetune  | pignn_physics_safety_projection_finetune_case141 |      0.0479347 | 1.06979 |       36     |     319.667 | 0.424179 |     2.50986 | -0.121306  |                               0 |

## 消融实验

| case               | scope          | method                                           | ablation                | seed   |   days |   days_std |   mean_out_pct |   mean_out_pct_std |   max_v |   max_v_std |   high_steps |   high_steps_std |   low_steps |   low_steps_std |     q_abs |   q_abs_std |   line_loss |   line_loss_std |   curtailment |   curtailment_std |   curtailment_mwh |   curtailment_mwh_std |     reward |   reward_std |   dcc_converged_ratio |   dcc_converged_ratio_std |   physical_constraint_violation |   physical_constraint_violation_std |   destroy_sum |   destroy_sum_std |   inference_time_sec_total |   inference_time_sec_total_std |   inference_time_ms_per_step |   inference_time_ms_per_step_std |   train_time_sec |   train_time_sec_std |   best_val_loss |   best_val_loss_std |   best_epoch |   best_epoch_std |   epochs_ran |   epochs_ran_std | reference_source                                |
|:-------------------|:---------------|:-------------------------------------------------|:------------------------|:-------|-------:|-----------:|---------------:|-------------------:|--------:|------------:|-------------:|-----------------:|------------:|----------------:|----------:|------------:|------------:|----------------:|--------------:|------------------:|------------------:|----------------------:|-----------:|-------------:|----------------------:|--------------------------:|--------------------------------:|------------------------------------:|--------------:|------------------:|---------------------------:|-------------------------------:|-----------------------------:|---------------------------------:|-----------------:|---------------------:|----------------:|--------------------:|-------------:|-----------------:|-------------:|-----------------:|:------------------------------------------------|
| case33_3min_final  | top12          | pignn_imitation_only_no_projection               | imitation_only          | 0,1,2  |     12 |          0 |    0.00048576  |        3.25253e-05 | 1.05007 | 0.000110662 |      5.33333 |          6.84755 |     29.3333 |        0.942809 | 0.0876227 | 0.00114109  |    0.120447 |     0.000180884 |       1255.25 |       2.69365e-11 |           62.7624 |           1.34954e-12 | -0.046932  |  0.000113628 |              0.257292 |                         0 |                               0 |                                   0 |             0 |                 0 |                   2.47401  |                     0.0103791  |                     0.429515 |                      0.00180193  |        119.992   |             1.27596  |     1.04207e-06 |         1.25252e-06 |          407 |        58.1263   |          500 |                0 | computed_by_run_exp3_pignn_safety_projection.py |
| case141_3min_final | top3_zero_shot | pignn_imitation_only_no_projection               | imitation_only          | 0,1,2  |      3 |          0 |    0.0547692   |        0.00413679  | 1.07231 | 0.000687364 |    108       |         31.0161  |    336.667  |        9.28559  | 0.410952  | 0.00451787  |    2.44457  |     0.0156715   |       7453.69 |       1.32435e-07 |          372.685  |           6.62177e-09 | -0.121588  |  0.000162526 |              0.255556 |                         0 |                               0 |                                   0 |             0 |                 0 |                   0.656184 |                     0.00208063 |                     0.455683 |                      0.00144488  |        119.992   |             1.27596  |     1.04207e-06 |         1.25252e-06 |          407 |        58.1263   |          500 |                0 | computed_by_run_exp3_pignn_safety_projection.py |
| case33_3min_final  | top12          | pignn_imitation_projection                       | imitation_projection    | 0,1,2  |     12 |          0 |    0.00048576  |        3.25253e-05 | 1.05007 | 0.000110662 |      5.33333 |          6.84755 |     29.3333 |        0.942809 | 0.0876227 | 0.00114109  |    0.120447 |     0.000180884 |       1255.25 |       2.69365e-11 |           62.7624 |           1.34954e-12 | -0.046932  |  0.000113628 |              0.257292 |                         0 |                               0 |                                   0 |             0 |                 0 |                   2.49088  |                     0.00420233 |                     0.432445 |                      0.000729571 |        120.206   |             0.55416  |     1.04207e-06 |         1.25252e-06 |          407 |        58.1263   |          500 |                0 | computed_by_run_exp3_pignn_safety_projection.py |
| case141_3min_final | top3_zero_shot | pignn_imitation_projection                       | imitation_projection    | 0,1,2  |      3 |          0 |    0.0547692   |        0.00413679  | 1.07231 | 0.000687364 |    108       |         31.0161  |    336.667  |        9.28559  | 0.410952  | 0.00451787  |    2.44457  |     0.0156715   |       7453.69 |       1.32435e-07 |          372.685  |           6.62177e-09 | -0.121588  |  0.000162526 |              0.255556 |                         0 |                               0 |                                   0 |             0 |                 0 |                   0.660289 |                     0.00181892 |                     0.458534 |                      0.00126314  |        120.206   |             0.55416  |     1.04207e-06 |         1.25252e-06 |          407 |        58.1263   |          500 |                0 | computed_by_run_exp3_pignn_safety_projection.py |
| case33_3min_final  | top12          | pignn_physics_no_projection                      | physics_no_projection   | 0,1,2  |     12 |          0 |    0.000473485 |        1.87238e-05 | 1.05    | 0.000119378 |      2.66667 |          3.77124 |     29.3333 |        0.942809 | 0.0873261 | 0.000810229 |    0.120442 |     0.000166974 |       1255.25 |       2.80896e-11 |           62.7624 |           1.40291e-12 | -0.0469037 |  7.49678e-05 |              0.257292 |                         0 |                               0 |                                   0 |             0 |                 0 |                   2.5061   |                     0.00203171 |                     0.435087 |                      0.000352727 |        120.928   |             0.801826 |     1.0192e-06  |         5.59945e-07 |          426 |        28.3314   |          500 |                0 | computed_by_run_exp3_pignn_safety_projection.py |
| case141_3min_final | top3_zero_shot | pignn_physics_no_projection                      | physics_no_projection   | 0,1,2  |      3 |          0 |    0.054078    |        0.00335948  | 1.07286 | 0.00153632  |    108.667   |         26.4491  |    329.333  |        6.12826  | 0.409197  | 0.0030506   |    2.43965  |     0.0123238   |       7453.69 |       1.33693e-07 |          372.685  |           6.68463e-09 | -0.121551  |  0.000131253 |              0.255556 |                         0 |                               0 |                                   0 |             0 |                 0 |                   0.664245 |                     0.00433347 |                     0.461281 |                      0.00300935  |        120.928   |             0.801826 |     1.0192e-06  |         5.59945e-07 |          426 |        28.3314   |          500 |                0 | computed_by_run_exp3_pignn_safety_projection.py |
| case33_3min_final  | top12          | pignn_physics_safety_projection                  | full_physics_projection | 0,1,2  |     12 |          0 |    0.000473485 |        1.87238e-05 | 1.05    | 0.000119378 |      2.66667 |          3.77124 |     29.3333 |        0.942809 | 0.0873261 | 0.000810229 |    0.120442 |     0.000166974 |       1255.25 |       2.80896e-11 |           62.7624 |           1.40291e-12 | -0.0469037 |  7.49678e-05 |              0.257292 |                         0 |                               0 |                                   0 |             0 |                 0 |                   2.49951  |                     0.010272   |                     0.433943 |                      0.00178333  |        121.298   |             0.503684 |     1.0192e-06  |         5.59945e-07 |          426 |        28.3314   |          500 |                0 | computed_by_run_exp3_pignn_safety_projection.py |
| case141_3min_final | top3_zero_shot | pignn_physics_safety_projection                  | full_physics_projection | 0,1,2  |      3 |          0 |    0.054078    |        0.00335948  | 1.07286 | 0.00153632  |    108.667   |         26.4491  |    329.333  |        6.12826  | 0.409197  | 0.0030506   |    2.43965  |     0.0123238   |       7453.69 |       1.33693e-07 |          372.685  |           6.68463e-09 | -0.121551  |  0.000131253 |              0.255556 |                         0 |                               0 |                                   0 |             0 |                 0 |                   0.662342 |                     0.00198804 |                     0.45996  |                      0.00138058  |        121.298   |             0.503684 |     1.0192e-06  |         5.59945e-07 |          426 |        28.3314   |          500 |                0 | computed_by_run_exp3_pignn_safety_projection.py |
| case141_3min_final | top3_finetune  | pignn_physics_safety_projection_finetune_case141 | case141_finetune        | 0,1,2  |      3 |          0 |    0.0479347   |        0.00180214  | 1.06979 | 0.000794075 |     36       |          9.89949 |    319.667  |       16.7398   | 0.424179  | 0.00079532  |    2.50986  |     0.0105515   |       7453.69 |       1.22995e-08 |          372.685  |           6.14959e-10 | -0.121306  |  3.65825e-05 |              0.255556 |                         0 |                               0 |                                   0 |             0 |                 0 |                   0.679465 |                     0.00433772 |                     0.471851 |                      0.0030123   |          2.59512 |             0.164402 |     0.00018262  |         1.75392e-05 |           79 |         0.816497 |           80 |                0 | computed_by_run_exp3_pignn_safety_projection.py |

## 结论

- PI-GNN + safety projection 没有明确优于 gated delta-q。PI-GNN mean_out_pct=0.000473485, max_v=1.05; gated delta-q mean_out_pct=0.000462963, max_v=1.04998。
- 不建议替代当前 gated delta-q 主方法；更适合作为扩展实验、消融或负结果。

## 文件说明

- `summary.csv`: 方法级汇总。
- `per_day_summary.csv`: 每日评估汇总。
- `seed_summary.csv`: 每个 seed 的训练与评估汇总。
- `ablation_summary.csv`: 四种消融设置汇总。
- `training_log.csv`: 每个 epoch 的训练和验证损失。
- `training_curves.png`: 训练曲线。
- `case33_method_comparison.png`: case33 top12 方法对比图。
- `case141_generalization_comparison.png`: case141 zero-shot/fine-tune 对比图。
- `实验3_PI-GNN安全投影主方法_结果分析.docx`: 中文分析文档。
- `export_exp3/README_EXPORT.md`: 下载到 Windows 结果目录的说明。
