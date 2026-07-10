# 扩展实验总报告：数据谱、Chinchilla 比例与 Muon/AdamW

## 关键校正

Chinchilla 的常见经验规律是训练 token 数约为参数量的 20 倍，即 `D ≈ 20N`，等价于 `D/N ≈ 20`；不是 `N = 20D`。本轮实验按 `trained_tokens / n_params ≈ 20` 设置，但本地语料的 unique tokens 最高约 1.67M，因此很多 run 使用重复采样。报告中同时记录 `unique_tokens` 和 `trained_tokens`。

## AdamW final activation spectrum 集中程度是什么意思

把训练后模型的 activation 展平成矩阵，对其协方差/SVD 谱做统计：`top10_energy` 越高、`eRank_norm` 越低、`slope` 越负，表示激活能量越集中在少数方向，几何越各向异性。它和原始数据各向同性有关，但不是同一个量；tokenizer、embedding、网络层和优化器都会把原始数据几何重新塑形。

## 实验 1：五档 unique data 规模

| dataset   |   unique_tokens |   unique_tokens_per_param |   data_erank_norm |   data_top10_energy |   adamw_val_loss |   muon_val_loss |   muon_advantage_pct |
|:----------|----------------:|--------------------------:|------------------:|--------------------:|-----------------:|----------------:|---------------------:|
| data_128k |     131072.0000 |                    0.1134 |            0.3213 |              0.2133 |           7.3078 |          7.9397 |              -7.9527 |
| data_256k |     262144.0000 |                    0.2268 |            0.3453 |              0.2222 |           6.0923 |          6.5104 |              -6.4189 |
| data_512k |     524288.0000 |                    0.4536 |            0.3749 |              0.2218 |           6.1522 |          6.2495 |              -1.5569 |
| data_1m   |    1048576.0000 |                    0.9073 |            0.3903 |              0.2173 |           5.8493 |          5.7919 |               0.9906 |
| data_full |    1672868.0000 |                    1.4475 |            0.4024 |              0.2140 |           5.7958 |          5.7092 |               1.5157 |

Best-so-far loss:

| dataset   |   adamw_best_val_loss |   muon_best_val_loss |   muon_best_advantage_pct |   unique_tokens |
|:----------|----------------------:|---------------------:|--------------------------:|----------------:|
| data_128k |                6.5113 |               6.6632 |                   -2.2799 |     131072.0000 |
| data_256k |                6.0457 |               6.2702 |                   -3.5790 |     262144.0000 |
| data_512k |                6.1522 |               6.2456 |                   -1.4963 |     524288.0000 |
| data_1m   |                5.8493 |               5.7919 |                    0.9906 |    1048576.0000 |
| data_full |                5.7958 |               5.7092 |                    1.5157 |    1672868.0000 |

结果：在 small1 模型且 `D/N≈20` 固定时，Muon 在 128k/256k/512k unique tokens 上落后，在 1M/full 上转正。data5 的 threshold regression 最支持数据谱阈值：

| predictor                          |   spearman_rho |   p_value |
|:-----------------------------------|---------------:|----------:|
| init_data_erank_norm               |         0.982  | 8.648e-11 |
| init_data_svd_entropy              |         0.982  | 8.648e-11 |
| adam_final_activation_top10_energy |         0.9786 | 2.645e-10 |
| init_activation_slope              |         0.2571 | 0.3549    |
| init_activation_erank_norm         |         0.1643 | 0.5585    |

| predictor             |   threshold |   left_n |   right_n |   left_mean_advantage |   right_mean_advantage |   effect_right_minus_left |   r2_stump |
|:----------------------|------------:|---------:|----------:|----------------------:|-----------------------:|--------------------------:|-----------:|
| init_data_erank_norm  |      0.3453 |        6 |         9 |              -0.525   |                0.01554 |                    0.5405 |     0.8744 |
| init_data_svd_entropy |      0.8466 |        6 |         9 |              -0.525   |                0.01554 |                    0.5405 |     0.8744 |
| init_data_erank_norm  |      0.3631 |        6 |         9 |              -0.525   |                0.01554 |                    0.5405 |     0.8744 |
| init_data_svd_entropy |      0.8537 |        6 |         9 |              -0.525   |                0.01554 |                    0.5405 |     0.8744 |
| init_data_slope       |     -0.7504 |        9 |         6 |               0.01554 |               -0.525   |                   -0.5405 |     0.8744 |

## 实验 2：五档模型规模

| model_size   |     n_params |   unique_tokens_per_param |   adamw_best_val_loss |   muon_best_val_loss |   muon_best_advantage_pct |   adamw_val_loss |   muon_val_loss |   muon_advantage_pct |
|:-------------|-------------:|--------------------------:|----------------------:|---------------------:|--------------------------:|-----------------:|----------------:|---------------------:|
| xsmall       |  848352.0000 |                    1.9719 |                6.1156 |               6.0407 |                    1.2407 |           6.1233 |          6.0492 |               1.2240 |
| small1       | 1155712.0000 |                    1.4475 |                5.7958 |               5.7092 |                    1.5157 |           5.7958 |          5.7092 |               1.5157 |
| small2       | 1918272.0000 |                    0.8721 |                5.4390 |               5.3696 |                    1.2917 |           5.4390 |          5.3696 |               1.2917 |
| medium1      | 2902272.0000 |                    0.5764 |                5.3557 |               5.2813 |                    1.4106 |           5.4474 |          5.3443 |               1.9303 |
| medium2      | 5829504.0000 |                    0.2870 |                5.3040 |               5.2030 |                    1.9404 |           7.8012 |          6.0708 |              28.5035 |

结果：在 full mixed_large 上，best-so-far 下 Muon 在五个模型规模都小幅领先。final loss 对 medium2 的学习率/过拟合非常敏感，因此应优先看 best-so-far 或加入 learning-rate schedule 后重跑。

| predictor                         |   spearman_rho |   p_value |
|:----------------------------------|---------------:|----------:|
| adam_final_activation_svd_entropy |         0.7429 |  0.001509 |
| adam_final_activation_erank_norm  |         0.7429 |  0.001509 |
| adam_final_weight_svd_entropy     |         0.7393 |  0.001636 |
| init_activation_slope             |         0.7321 |  0.001913 |
| init_n_params                     |         0.7201 |  0.002464 |

## 实验 3：主动干预数据几何

| result_set         | intervention                 | dataset                       |   data_erank_norm |   data_slope |   data_top10_energy |   adamw_best_val_loss |   muon_best_val_loss |   muon_best_advantage_pct |
|:-------------------|:-----------------------------|:------------------------------|------------------:|-------------:|--------------------:|----------------------:|---------------------:|--------------------------:|
| natural_geometry   | large_anisotropic_pc1        | mixed_large_anisotropic_pc1   |            0.4277 |      -0.7346 |              0.1952 |                0.3967 |               0.5465 |                  -27.3702 |
| natural_geometry   | large_original               | mixed_large_original          |            0.4024 |      -0.7684 |              0.2140 |                5.3040 |               5.2030 |                    1.9404 |
| natural_geometry   | small_isotropic_balanced     | wiki_small_isotropic_balanced |            0.2026 |      -0.9262 |              0.3180 |                3.2811 |               3.2836 |                   -0.0793 |
| natural_geometry   | small_original               | wiki_small_original           |            0.3978 |      -0.7277 |              0.2101 |                6.0193 |               6.0494 |                   -0.4951 |
| strong_small_iso   | small_flat_unigram_alpha0.25 | wiki_small_flat_unigram_a025  |            0.8577 |      -0.1349 |              0.0281 |                8.9735 |               8.9730 |                    0.0047 |
| strong_large_aniso | large_sharp_unigram_alpha2.0 | mixed_large_sharp_unigram_a2  |            0.0187 |      -1.5540 |              0.8083 |                2.9031 |               2.9027 |                    0.0133 |

自然 block 重采样没有按预期改变谱，因此不能作为强因果证据。强 unigram 干预确实改变了谱：small_flat 把 eRank_norm 提到约 0.858，large_sharp 把 eRank_norm 压到约 0.019、top10_energy 提到约 0.808。结果显示：小数据被强行 isotropic 后 AdamW/Muon 近乎打平；大数据被强行 anisotropic 后 best-so-far 也近乎打平，final 仍是 Muon 略好。这反驳了“数据几何单独决定优化器优劣”的强版本。

## 结论

1. 支持的部分：在自然数据 prefix 的五档 unique-data 实验中，存在明显阈值；`init_data_erank_norm` 与 Muon advantage 的 Spearman rho 约 0.982。
2. 需要修正的部分：仅仅把 token 分布变 isotropic/aniso 不足以让 Muon/AdamW 按原假设翻转；语言结构、任务熵、重复采样和训练动态同样关键。
3. 更稳妥的机制表述：数据规模/数据谱会影响激活谱和优化器优势，但 Muon 的优势更像出现在“有可学习结构、数据足够大、AdamW 容易出现谱集中/训练动态不理想”的 regime，而不是由原始数据各向同性单独触发。

## 主要文件

- `data5`: `muon_spectral_probe/results_data5_chinchilla_v1`
- `model5`: `muon_spectral_probe/results_model5_chinchilla_v1`
- `natural_geometry`: `muon_spectral_probe/results_geometry_intervention_v1`
- `strong_small_iso`: `muon_spectral_probe/results_geometry_strong_small_iso_v1`
- `strong_large_aniso`: `muon_spectral_probe/results_geometry_strong_large_aniso_v1`
- combined final: `muon_spectral_probe/results_extended_summary_v1/combined_final_aggregate.csv`
- combined best: `muon_spectral_probe/results_extended_summary_v1/combined_best_aggregate.csv`
- figures: `muon_spectral_probe/results_extended_summary_v1`