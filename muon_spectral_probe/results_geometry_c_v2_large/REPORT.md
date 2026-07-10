# Extended Chinchilla / Geometry Report

Chinchilla-style accounting uses trained_tokens / n_params. Note that unique_tokens can be much smaller when the local corpus is resampled for more steps.

## Aggregate

| experiment    | scale_axis   | intervention      | dataset                   | model_size   |   n |     n_params |   trained_tokens |   trained_tokens_per_param |   unique_tokens |   unique_tokens_per_param |   data_erank_norm |   data_slope |   data_top10_energy |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:--------------|:-------------|:------------------|:--------------------------|:-------------|----:|-------------:|-----------------:|---------------------------:|----------------:|--------------------------:|------------------:|-------------:|--------------------:|-----------------:|----------------:|----------------------:|---------------------:|
| geometry_c_v2 | intervention | isotropy_decrease | large_mixed_iso_minus_a2  | medium2      |   3 | 5829504.0000 |   116600832.0000 |                    20.0018 |    1672868.0000 |                    0.2870 |            0.0187 |      -1.5540 |              0.8083 |           3.3392 |          3.2259 |                0.1133 |               3.5151 |
| geometry_c_v2 | intervention | isotropy_increase | large_mixed_iso_plus_a025 | medium2      |   3 | 5829504.0000 |   116600832.0000 |                    20.0018 |    1672868.0000 |                    0.2870 |            0.9105 |      -0.1213 |              0.0231 |          12.1151 |         11.0172 |                1.0979 |               9.9649 |
| geometry_c_v2 | intervention | original          | large_mixed_original      | medium2      |   3 | 5829504.0000 |   116600832.0000 |                    20.0018 |    1672868.0000 |                    0.2870 |            0.4024 |      -0.7684 |              0.2140 |           7.8012 |          6.0708 |                1.7304 |              28.5035 |

## Strongest Threshold Correlations

| predictor                         |   spearman_rho |   p_value |
|:----------------------------------|---------------:|----------:|
| adam_final_weight_svd_entropy     |         0.6500 |    0.0581 |
| init_activation_erank_norm        |         0.5167 |    0.1544 |
| init_activation_svd_entropy       |         0.5167 |    0.1544 |
| init_activation_slope             |         0.5000 |    0.1705 |
| adam_final_activation_svd_entropy |         0.4833 |    0.1875 |
| adam_final_activation_erank_norm  |         0.4833 |    0.1875 |
| init_data_svd_entropy             |         0.4743 |    0.1970 |
| init_data_erank_norm              |         0.4743 |    0.1970 |
| init_data_slope                   |         0.4743 |    0.1970 |
| adam_final_grad_svd_entropy       |         0.4667 |    0.2054 |
| adam_final_activation_slope       |        -0.0667 |    0.8647 |
| init_activation_top10_energy      |        -0.4833 |    0.1875 |

## Best Threshold Stumps

| predictor                  |   threshold |   left_n |   right_n |   left_mean_advantage |   right_mean_advantage |   effect_right_minus_left |   r2_stump |
|:---------------------------|------------:|---------:|----------:|----------------------:|-----------------------:|--------------------------:|-----------:|
| init_data_erank_norm       |      0.0187 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_data_erank_norm       |      0.1722 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_data_erank_norm       |      0.3257 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_data_svd_entropy      |      0.7801 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_data_svd_entropy      |      0.6030 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_data_svd_entropy      |      0.4259 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_activation_erank_norm |      0.2623 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_activation_erank_norm |      0.3077 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_activation_erank_norm |      0.3530 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_data_slope            |     -1.2398 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_data_slope            |     -1.5540 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |
| init_data_slope            |     -0.9255 |        3 |         6 |                0.1133 |                 1.4141 |                    1.3008 |     0.8482 |

## Files

- bpe_scaling_logs.csv
- advantage_table_extended.csv
- aggregate_extended.csv
- threshold_regression_table.csv
- threshold_search.csv