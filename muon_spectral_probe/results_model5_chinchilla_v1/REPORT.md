# Extended Chinchilla / Geometry Report

Chinchilla-style accounting uses trained_tokens / n_params. Note that unique_tokens can be much smaller when the local corpus is resampled for more steps.

## Aggregate

| experiment        | scale_axis   | intervention   | dataset     | model_size   |   n |     n_params |   trained_tokens |   trained_tokens_per_param |   unique_tokens |   unique_tokens_per_param |   data_erank_norm |   data_slope |   data_top10_energy |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:------------------|:-------------|:---------------|:------------|:-------------|----:|-------------:|-----------------:|---------------------------:|----------------:|--------------------------:|------------------:|-------------:|--------------------:|-----------------:|----------------:|----------------------:|---------------------:|
| model5_chinchilla | model_params | none           | mixed_large | medium1      |   3 | 2902272.0000 |    58048512.0000 |                    20.0011 |    1672868.0000 |                    0.5764 |            0.4024 |      -0.7684 |              0.2140 |           5.4474 |          5.3443 |                0.1031 |               1.9303 |
| model5_chinchilla | model_params | none           | mixed_large | medium2      |   3 | 5829504.0000 |   116600832.0000 |                    20.0018 |    1672868.0000 |                    0.2870 |            0.4024 |      -0.7684 |              0.2140 |           7.8012 |          6.0708 |                1.7304 |              28.5035 |
| model5_chinchilla | model_params | none           | mixed_large | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |    1672868.0000 |                    1.4475 |            0.4024 |      -0.7684 |              0.2140 |           5.7958 |          5.7092 |                0.0866 |               1.5157 |
| model5_chinchilla | model_params | none           | mixed_large | small2       |   3 | 1918272.0000 |    38371328.0000 |                    20.0031 |    1672868.0000 |                    0.8721 |            0.4024 |      -0.7684 |              0.2140 |           5.4390 |          5.3696 |                0.0693 |               1.2917 |
| model5_chinchilla | model_params | none           | mixed_large | xsmall       |   3 |  848352.0000 |    16973824.0000 |                    20.0080 |    1672868.0000 |                    1.9719 |            0.4024 |      -0.7684 |              0.2140 |           6.1233 |          6.0492 |                0.0740 |               1.2240 |

## Strongest Threshold Correlations

| predictor                          |   spearman_rho |   p_value |
|:-----------------------------------|---------------:|----------:|
| adam_final_activation_svd_entropy  |         0.7429 |    0.0015 |
| adam_final_activation_erank_norm   |         0.7429 |    0.0015 |
| adam_final_weight_svd_entropy      |         0.7393 |    0.0016 |
| init_activation_slope              |         0.7321 |    0.0019 |
| init_n_params                      |         0.7201 |    0.0025 |
| adam_final_activation_slope        |         0.7143 |    0.0028 |
| adam_final_grad_svd_entropy        |         0.6786 |    0.0054 |
| init_activation_svd_entropy        |        -0.6214 |    0.0134 |
| init_activation_erank_norm         |        -0.6571 |    0.0078 |
| adam_final_activation_top10_energy |        -0.6750 |    0.0058 |
| init_activation_top10_energy       |        -0.7500 |    0.0013 |

## Best Threshold Stumps

| predictor                          |    threshold |   left_n |   right_n |   left_mean_advantage |   right_mean_advantage |   effect_right_minus_left |   r2_stump |
|:-----------------------------------|-------------:|---------:|----------:|----------------------:|-----------------------:|--------------------------:|-----------:|
| init_activation_erank_norm         |       0.3838 |        3 |        12 |                1.7304 |                 0.0833 |                   -1.6471 |     0.9993 |
| init_activation_erank_norm         |       0.4079 |        3 |        12 |                1.7304 |                 0.0833 |                   -1.6471 |     0.9993 |
| init_activation_svd_entropy        |       0.8164 |        3 |        12 |                1.7304 |                 0.0833 |                   -1.6471 |     0.9993 |
| init_activation_svd_entropy        |       0.8181 |        3 |        12 |                1.7304 |                 0.0833 |                   -1.6471 |     0.9993 |
| adam_final_activation_top10_energy |       0.2025 |        3 |        12 |                1.7304 |                 0.0833 |                   -1.6471 |     0.9993 |
| adam_final_weight_svd_entropy      |       0.9771 |       12 |         3 |                0.0833 |                 1.7304 |                    1.6471 |     0.9993 |
| adam_final_activation_erank_norm   |       0.7976 |       12 |         3 |                0.0833 |                 1.7304 |                    1.6471 |     0.9993 |
| init_n_params                      | 2902272.0000 |       12 |         3 |                0.0833 |                 1.7304 |                    1.6471 |     0.9993 |
| init_n_params                      | 3487718.4000 |       12 |         3 |                0.0833 |                 1.7304 |                    1.6471 |     0.9993 |
| init_n_params                      | 5536780.8000 |       12 |         3 |                0.0833 |                 1.7304 |                    1.6471 |     0.9993 |
| adam_final_activation_erank_norm   |       0.7302 |       12 |         3 |                0.0833 |                 1.7304 |                    1.6471 |     0.9993 |
| init_activation_top10_energy       |       0.3952 |        3 |        12 |                1.7304 |                 0.0833 |                   -1.6471 |     0.9993 |

## Files

- bpe_scaling_logs.csv
- advantage_table_extended.csv
- aggregate_extended.csv
- threshold_regression_table.csv
- threshold_search.csv