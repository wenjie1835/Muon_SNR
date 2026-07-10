# Extended Chinchilla / Geometry Report

Chinchilla-style accounting uses trained_tokens / n_params. Note that unique_tokens can be much smaller when the local corpus is resampled for more steps.

## Aggregate

| experiment       | scale_axis         | intervention   | dataset   | model_size   |   n |     n_params |   trained_tokens |   trained_tokens_per_param |   unique_tokens |   unique_tokens_per_param |   data_erank_norm |   data_slope |   data_top10_energy |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:-----------------|:-------------------|:---------------|:----------|:-------------|----:|-------------:|-----------------:|---------------------------:|----------------:|--------------------------:|------------------:|-------------:|--------------------:|-----------------:|----------------:|----------------------:|---------------------:|
| data5_chinchilla | unique_data_tokens | none           | data_128k | small1       |   1 | 1155712.0000 |       32768.0000 |                     0.0284 |     131072.0000 |                    0.1134 |            0.8932 |      -1.8479 |              0.7679 |           8.9957 |          8.9927 |                0.0030 |               0.0336 |
| data5_chinchilla | unique_data_tokens | none           | data_1m   | small1       |   1 | 1155712.0000 |       32768.0000 |                     0.0284 |    1048576.0000 |                    0.9073 |            0.8654 |      -1.8147 |              0.7986 |           9.0018 |          8.9984 |                0.0033 |               0.0368 |
| data5_chinchilla | unique_data_tokens | none           | data_256k | small1       |   1 | 1155712.0000 |       32768.0000 |                     0.0284 |     262144.0000 |                    0.2268 |            0.8912 |      -1.7672 |              0.7711 |           8.9988 |          8.9957 |                0.0032 |               0.0350 |
| data5_chinchilla | unique_data_tokens | none           | data_512k | small1       |   1 | 1155712.0000 |       32768.0000 |                     0.0284 |     524288.0000 |                    0.4536 |            0.9460 |      -0.4193 |              0.7770 |           9.0046 |          9.0020 |                0.0027 |               0.0295 |
| data5_chinchilla | unique_data_tokens | none           | data_full | small1       |   1 | 1155712.0000 |       32768.0000 |                     0.0284 |    1672868.0000 |                    1.4475 |            0.8823 |      -1.8105 |              0.7830 |           9.0041 |          9.0001 |                0.0040 |               0.0446 |

## Strongest Threshold Correlations

| predictor                          |   spearman_rho |   p_value |
|:-----------------------------------|---------------:|----------:|
| init_activation_top10_energy       |         0.6000 |    0.2848 |
| adam_final_weight_svd_entropy      |         0.4000 |    0.5046 |
| adam_final_activation_slope        |         0.3000 |    0.6238 |
| init_activation_erank_norm         |        -0.1000 |    0.8729 |
| init_activation_svd_entropy        |        -0.1000 |    0.8729 |
| adam_final_activation_top10_energy |        -0.1000 |    0.8729 |
| adam_final_activation_svd_entropy  |        -0.3000 |    0.6238 |
| init_data_slope                    |        -0.3000 |    0.6238 |
| adam_final_activation_erank_norm   |        -0.3000 |    0.6238 |
| init_activation_slope              |        -0.3000 |    0.6238 |
| adam_final_grad_svd_entropy        |        -0.3000 |    0.6238 |
| init_data_svd_entropy              |        -0.9000 |    0.0374 |

## Best Threshold Stumps

No valid threshold splits.

## Files

- bpe_scaling_logs.csv
- advantage_table_extended.csv
- aggregate_extended.csv
- threshold_regression_table.csv
- threshold_search.csv