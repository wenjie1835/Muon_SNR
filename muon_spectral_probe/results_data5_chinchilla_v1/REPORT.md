# Extended Chinchilla / Geometry Report

Chinchilla-style accounting uses trained_tokens / n_params. Note that unique_tokens can be much smaller when the local corpus is resampled for more steps.

## Aggregate

| experiment       | scale_axis         | intervention   | dataset   | model_size   |   n |     n_params |   trained_tokens |   trained_tokens_per_param |   unique_tokens |   unique_tokens_per_param |   data_erank_norm |   data_slope |   data_top10_energy |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:-----------------|:-------------------|:---------------|:----------|:-------------|----:|-------------:|-----------------:|---------------------------:|----------------:|--------------------------:|------------------:|-------------:|--------------------:|-----------------:|----------------:|----------------------:|---------------------:|
| data5_chinchilla | unique_data_tokens | none           | data_128k | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |     131072.0000 |                    0.1134 |            0.3213 |      -0.6773 |              0.2133 |           7.3078 |          7.9397 |               -0.6319 |              -7.9527 |
| data5_chinchilla | unique_data_tokens | none           | data_1m   | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |    1048576.0000 |                    0.9073 |            0.3903 |      -0.7584 |              0.2173 |           5.8493 |          5.7919 |                0.0574 |               0.9906 |
| data5_chinchilla | unique_data_tokens | none           | data_256k | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |     262144.0000 |                    0.2268 |            0.3453 |      -0.7382 |              0.2222 |           6.0923 |          6.5104 |               -0.4181 |              -6.4189 |
| data5_chinchilla | unique_data_tokens | none           | data_512k | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |     524288.0000 |                    0.4536 |            0.3749 |      -0.7590 |              0.2218 |           6.1522 |          6.2495 |               -0.0973 |              -1.5569 |
| data5_chinchilla | unique_data_tokens | none           | data_full | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |    1672868.0000 |                    1.4475 |            0.4024 |      -0.7684 |              0.2140 |           5.7958 |          5.7092 |                0.0866 |               1.5157 |

## Strongest Threshold Correlations

| predictor                          |   spearman_rho |   p_value |
|:-----------------------------------|---------------:|----------:|
| init_data_erank_norm               |         0.9820 |    0.0000 |
| init_data_svd_entropy              |         0.9820 |    0.0000 |
| adam_final_activation_top10_energy |         0.9786 |    0.0000 |
| init_activation_slope              |         0.2571 |    0.3549 |
| init_activation_erank_norm         |         0.1643 |    0.5585 |
| init_activation_svd_entropy        |         0.1643 |    0.5585 |
| init_activation_top10_energy       |        -0.1179 |    0.6757 |
| adam_final_grad_svd_entropy        |        -0.2143 |    0.4431 |
| adam_final_weight_svd_entropy      |        -0.8214 |    0.0002 |
| init_data_slope                    |        -0.8838 |    0.0000 |
| adam_final_activation_slope        |        -0.9464 |    0.0000 |
| adam_final_activation_svd_entropy  |        -0.9750 |    0.0000 |

## Best Threshold Stumps

| predictor                          |   threshold |   left_n |   right_n |   left_mean_advantage |   right_mean_advantage |   effect_right_minus_left |   r2_stump |
|:-----------------------------------|------------:|---------:|----------:|----------------------:|-----------------------:|--------------------------:|-----------:|
| init_data_erank_norm               |      0.3453 |        6 |         9 |               -0.5250 |                 0.0155 |                    0.5405 |     0.8744 |
| init_data_svd_entropy              |      0.8466 |        6 |         9 |               -0.5250 |                 0.0155 |                    0.5405 |     0.8744 |
| init_data_erank_norm               |      0.3631 |        6 |         9 |               -0.5250 |                 0.0155 |                    0.5405 |     0.8744 |
| init_data_svd_entropy              |      0.8537 |        6 |         9 |               -0.5250 |                 0.0155 |                    0.5405 |     0.8744 |
| init_data_slope                    |     -0.7504 |        9 |         6 |                0.0155 |                -0.5250 |                   -0.5405 |     0.8744 |
| init_data_slope                    |     -0.7584 |        9 |         6 |                0.0155 |                -0.5250 |                   -0.5405 |     0.8744 |
| adam_final_activation_top10_energy |      0.4998 |        6 |         9 |               -0.5250 |                 0.0155 |                    0.5405 |     0.8744 |
| adam_final_activation_erank_norm   |      0.5444 |        9 |         6 |                0.0155 |                -0.5250 |                   -0.5405 |     0.8744 |
| adam_final_activation_svd_entropy  |      0.8537 |        9 |         6 |                0.0155 |                -0.5250 |                   -0.5405 |     0.8744 |
| adam_final_activation_slope        |     -2.0054 |        9 |         6 |                0.0155 |                -0.5250 |                   -0.5405 |     0.8744 |
| adam_final_activation_top10_energy |      0.5059 |        7 |         8 |               -0.4685 |                 0.0337 |                    0.5022 |     0.7828 |
| adam_final_activation_erank_norm   |      0.5586 |       10 |         5 |               -0.0251 |                -0.5518 |                   -0.5267 |     0.7688 |

## Files

- bpe_scaling_logs.csv
- advantage_table_extended.csv
- aggregate_extended.csv
- threshold_regression_table.csv
- threshold_search.csv