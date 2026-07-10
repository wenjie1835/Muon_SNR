# Extended Chinchilla / Geometry Report

Chinchilla-style accounting uses trained_tokens / n_params. Note that unique_tokens can be much smaller when the local corpus is resampled for more steps.

## Aggregate

| experiment                   | scale_axis   | intervention                 | dataset                      | model_size   |   n |     n_params |   trained_tokens |   trained_tokens_per_param |   unique_tokens |   unique_tokens_per_param |   data_erank_norm |   data_slope |   data_top10_energy |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:-----------------------------|:-------------|:-----------------------------|:-----------------------------|:-------------|----:|-------------:|-----------------:|---------------------------:|----------------:|--------------------------:|------------------:|-------------:|--------------------:|-----------------:|----------------:|----------------------:|---------------------:|
| strong_geometry_intervention | intervention | small_flat_unigram_alpha0.25 | wiki_small_flat_unigram_a025 | small1       |   3 | 1155712.0000 |    23117824.0000 |                    20.0031 |     532319.0000 |                    0.4606 |            0.8577 |      -0.1349 |              0.0281 |           9.2304 |          9.2551 |               -0.0247 |              -0.2668 |

## Strongest Threshold Correlations

| predictor                          |   spearman_rho |   p_value |
|:-----------------------------------|---------------:|----------:|
| adam_final_grad_svd_entropy        |         1.0000 |    0.0000 |
| init_activation_top10_energy       |         0.5000 |    0.6667 |
| adam_final_weight_svd_entropy      |         0.5000 |    0.6667 |
| init_activation_erank_norm         |        -0.5000 |    0.6667 |
| init_activation_svd_entropy        |        -0.5000 |    0.6667 |
| init_activation_slope              |        -0.5000 |    0.6667 |
| adam_final_activation_svd_entropy  |        -0.5000 |    0.6667 |
| adam_final_activation_erank_norm   |        -0.5000 |    0.6667 |
| adam_final_activation_top10_energy |        -0.5000 |    0.6667 |
| adam_final_activation_slope        |        -0.5000 |    0.6667 |

## Best Threshold Stumps

No valid threshold splits.

## Files

- bpe_scaling_logs.csv
- advantage_table_extended.csv
- aggregate_extended.csv
- threshold_regression_table.csv
- threshold_search.csv