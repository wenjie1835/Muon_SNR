# Extended Chinchilla / Geometry Report

Chinchilla-style accounting uses trained_tokens / n_params. Note that unique_tokens can be much smaller when the local corpus is resampled for more steps.

## Aggregate

| experiment            | scale_axis   | intervention             | dataset                       | model_size   |   n |     n_params |   trained_tokens |   trained_tokens_per_param |   unique_tokens |   unique_tokens_per_param |   data_erank_norm |   data_slope |   data_top10_energy |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:----------------------|:-------------|:-------------------------|:------------------------------|:-------------|----:|-------------:|-----------------:|---------------------------:|----------------:|--------------------------:|------------------:|-------------:|--------------------:|-----------------:|----------------:|----------------------:|---------------------:|
| geometry_intervention | intervention | large_anisotropic_pc1    | mixed_large_anisotropic_pc1   | medium2      |   3 | 5829504.0000 |   116600832.0000 |                    20.0018 |    1672832.0000 |                    0.2870 |            0.4277 |      -0.7346 |              0.1952 |           0.4452 |          0.5801 |               -0.1349 |             -23.3329 |
| geometry_intervention | intervention | large_original           | mixed_large_original          | medium2      |   3 | 5829504.0000 |   116600832.0000 |                    20.0018 |    1672868.0000 |                    0.2870 |            0.4024 |      -0.7684 |              0.2140 |           7.8012 |          6.0708 |                1.7304 |              28.5035 |
| geometry_intervention | intervention | small_isotropic_balanced | wiki_small_isotropic_balanced | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |     532224.0000 |                    0.4605 |            0.2026 |      -0.9262 |              0.3180 |           3.2811 |          3.2836 |               -0.0025 |              -0.0793 |
| geometry_intervention | intervention | small_original           | wiki_small_original           | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |     532319.0000 |                    0.4606 |            0.3978 |      -0.7277 |              0.2101 |           6.0193 |          6.0494 |               -0.0300 |              -0.4951 |

## Strongest Threshold Correlations

| predictor                          |   spearman_rho |   p_value |
|:-----------------------------------|---------------:|----------:|
| adam_final_weight_svd_entropy      |         0.3566 |    0.2551 |
| adam_final_grad_svd_entropy        |         0.3357 |    0.2861 |
| adam_final_activation_top10_energy |         0.1888 |    0.5567 |
| init_activation_svd_entropy        |         0.0979 |    0.7621 |
| init_activation_erank_norm         |         0.0979 |    0.7621 |
| init_activation_top10_energy       |         0.0210 |    0.9484 |
| init_n_params                      |         0.0000 |    1.0000 |
| init_activation_slope              |        -0.1469 |    0.6488 |
| adam_final_activation_svd_entropy  |        -0.1958 |    0.5419 |
| adam_final_activation_erank_norm   |        -0.1958 |    0.5419 |
| adam_final_activation_slope        |        -0.2098 |    0.5128 |
| init_data_erank_norm               |        -0.3455 |    0.2714 |

## Best Threshold Stumps

| predictor                     |   threshold |   left_n |   right_n |   left_mean_advantage |   right_mean_advantage |   effect_right_minus_left |   r2_stump |
|:------------------------------|------------:|---------:|----------:|----------------------:|-----------------------:|--------------------------:|-----------:|
| adam_final_weight_svd_entropy |      0.9774 |        9 |         3 |               -0.0558 |                 1.7304 |                    1.7862 |     0.9954 |
| adam_final_weight_svd_entropy |      0.9768 |        9 |         3 |               -0.0558 |                 1.7304 |                    1.7862 |     0.9954 |
| adam_final_grad_svd_entropy   |      0.9275 |        9 |         3 |               -0.0558 |                 1.7304 |                    1.7862 |     0.9954 |
| adam_final_grad_svd_entropy   |      0.9332 |        9 |         3 |               -0.0558 |                 1.7304 |                    1.7862 |     0.9954 |
| adam_final_grad_svd_entropy   |      0.9248 |        8 |         4 |               -0.0457 |                 1.2636 |                    1.3093 |     0.6339 |
| adam_final_grad_svd_entropy   |      0.9248 |        8 |         4 |               -0.0457 |                 1.2636 |                    1.3093 |     0.6339 |
| adam_final_weight_svd_entropy |      0.9766 |        8 |         4 |               -0.0457 |                 1.2636 |                    1.3093 |     0.6339 |
| adam_final_weight_svd_entropy |      0.9766 |        8 |         4 |               -0.0457 |                 1.2636 |                    1.3093 |     0.6339 |
| adam_final_weight_svd_entropy |      0.9765 |        7 |         5 |               -0.0364 |                 0.9888 |                    1.0252 |     0.4251 |
| adam_final_weight_svd_entropy |      0.9765 |        7 |         5 |               -0.0364 |                 0.9888 |                    1.0252 |     0.4251 |
| init_activation_erank_norm    |      0.3807 |        5 |         7 |                0.9846 |                -0.0335 |                   -1.0180 |     0.4192 |
| init_activation_erank_norm    |      0.3811 |        5 |         7 |                0.9846 |                -0.0335 |                   -1.0180 |     0.4192 |

## Files

- bpe_scaling_logs.csv
- advantage_table_extended.csv
- aggregate_extended.csv
- threshold_regression_table.csv
- threshold_search.csv