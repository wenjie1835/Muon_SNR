# Extended Chinchilla / Geometry Report

Chinchilla-style accounting uses trained_tokens / n_params. Note that unique_tokens can be much smaller when the local corpus is resampled for more steps.

## Aggregate

| experiment                   | scale_axis   | intervention                 | dataset                      | model_size   |   n |     n_params |   trained_tokens |   trained_tokens_per_param |   unique_tokens |   unique_tokens_per_param |   data_erank_norm |   data_slope |   data_top10_energy |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:-----------------------------|:-------------|:-----------------------------|:-----------------------------|:-------------|----:|-------------:|-----------------:|---------------------------:|----------------:|--------------------------:|------------------:|-------------:|--------------------:|-----------------:|----------------:|----------------------:|---------------------:|
| strong_geometry_intervention | intervention | large_sharp_unigram_alpha2.0 | mixed_large_sharp_unigram_a2 | medium2      |   3 | 5829504.0000 |   116600832.0000 |                    20.0018 |    1672868.0000 |                    0.2870 |            0.0187 |      -1.5540 |              0.8083 |           3.3392 |          3.2259 |                0.1133 |               3.5151 |

## Strongest Threshold Correlations

| predictor                          |   spearman_rho |   p_value |
|:-----------------------------------|---------------:|----------:|
| adam_final_activation_erank_norm   |         1.0000 |    0.0000 |
| init_activation_slope              |         1.0000 |    0.0000 |
| adam_final_weight_svd_entropy      |         1.0000 |    0.0000 |
| adam_final_activation_slope        |         1.0000 |    0.0000 |
| adam_final_activation_svd_entropy  |         1.0000 |    0.0000 |
| init_activation_erank_norm         |         0.5000 |    0.6667 |
| init_activation_svd_entropy        |         0.5000 |    0.6667 |
| adam_final_grad_svd_entropy        |         0.5000 |    0.6667 |
| init_activation_top10_energy       |        -0.5000 |    0.6667 |
| adam_final_activation_top10_energy |        -1.0000 |    0.0000 |

## Best Threshold Stumps

No valid threshold splits.

## Files

- bpe_scaling_logs.csv
- advantage_table_extended.csv
- aggregate_extended.csv
- threshold_regression_table.csv
- threshold_search.csv