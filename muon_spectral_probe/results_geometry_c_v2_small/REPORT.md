# Extended Chinchilla / Geometry Report

Chinchilla-style accounting uses trained_tokens / n_params. Note that unique_tokens can be much smaller when the local corpus is resampled for more steps.

## Aggregate

| experiment    | scale_axis   | intervention      | dataset                  | model_size   |   n |     n_params |   trained_tokens |   trained_tokens_per_param |   unique_tokens |   unique_tokens_per_param |   data_erank_norm |   data_slope |   data_top10_energy |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:--------------|:-------------|:------------------|:-------------------------|:-------------|----:|-------------:|-----------------:|---------------------------:|----------------:|--------------------------:|------------------:|-------------:|--------------------:|-----------------:|----------------:|----------------------:|---------------------:|
| geometry_c_v2 | intervention | isotropy_decrease | small_wiki_iso_minus_a2  | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |     532319.0000 |                    0.4606 |            0.0169 |      -1.6181 |              0.8274 |           2.8204 |          2.8435 |               -0.0231 |              -0.8107 |
| geometry_c_v2 | intervention | isotropy_increase | small_wiki_iso_plus_a025 | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |     532319.0000 |                    0.4606 |            0.8577 |      -0.1349 |              0.0281 |           9.2304 |          9.2551 |               -0.0247 |              -0.2668 |
| geometry_c_v2 | intervention | original          | small_wiki_original      | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |     532319.0000 |                    0.4606 |            0.3978 |      -0.7277 |              0.2101 |           6.0193 |          6.0494 |               -0.0300 |              -0.4951 |

## Strongest Threshold Correlations

| predictor                          |   spearman_rho |   p_value |
|:-----------------------------------|---------------:|----------:|
| init_activation_top10_energy       |         0.1833 |    0.6368 |
| adam_final_weight_svd_entropy      |         0.1000 |    0.7980 |
| adam_final_activation_slope        |        -0.0333 |    0.9322 |
| init_data_svd_entropy              |        -0.0527 |    0.8929 |
| init_data_erank_norm               |        -0.0527 |    0.8929 |
| init_data_slope                    |        -0.0527 |    0.8929 |
| adam_final_activation_svd_entropy  |        -0.0667 |    0.8647 |
| adam_final_grad_svd_entropy        |        -0.0667 |    0.8647 |
| adam_final_activation_erank_norm   |        -0.0667 |    0.8647 |
| adam_final_activation_top10_energy |        -0.0833 |    0.8312 |
| init_activation_erank_norm         |        -0.1833 |    0.6368 |
| init_activation_svd_entropy        |        -0.1833 |    0.6368 |

## Best Threshold Stumps

| predictor                    |   threshold |   left_n |   right_n |   left_mean_advantage |   right_mean_advantage |   effect_right_minus_left |   r2_stump |
|:-----------------------------|------------:|---------:|----------:|----------------------:|-----------------------:|--------------------------:|-----------:|
| init_activation_slope        |     -1.9477 |        6 |         3 |               -0.0220 |                -0.0337 |                   -0.0116 |     0.3255 |
| init_activation_slope        |     -1.9504 |        6 |         3 |               -0.0220 |                -0.0337 |                   -0.0116 |     0.3255 |
| init_activation_erank_norm   |      0.5456 |        5 |         4 |               -0.0216 |                -0.0313 |                   -0.0097 |     0.2516 |
| init_activation_erank_norm   |      0.5442 |        5 |         4 |               -0.0216 |                -0.0313 |                   -0.0097 |     0.2516 |
| init_activation_svd_entropy  |      0.8549 |        5 |         4 |               -0.0216 |                -0.0313 |                   -0.0097 |     0.2516 |
| init_activation_svd_entropy  |      0.8543 |        5 |         4 |               -0.0216 |                -0.0313 |                   -0.0097 |     0.2516 |
| init_activation_svd_entropy  |      0.8537 |        5 |         4 |               -0.0216 |                -0.0313 |                   -0.0097 |     0.2516 |
| init_activation_erank_norm   |      0.5470 |        5 |         4 |               -0.0216 |                -0.0313 |                   -0.0097 |     0.2516 |
| init_activation_slope        |     -1.9648 |        5 |         4 |               -0.0216 |                -0.0313 |                   -0.0097 |     0.2516 |
| init_activation_slope        |     -1.9596 |        5 |         4 |               -0.0216 |                -0.0313 |                   -0.0097 |     0.2516 |
| init_activation_top10_energy |      0.5223 |        4 |         5 |               -0.0313 |                -0.0216 |                    0.0097 |     0.2516 |
| init_activation_top10_energy |      0.5234 |        4 |         5 |               -0.0313 |                -0.0216 |                    0.0097 |     0.2516 |

## Files

- bpe_scaling_logs.csv
- advantage_table_extended.csv
- aggregate_extended.csv
- threshold_regression_table.csv
- threshold_search.csv