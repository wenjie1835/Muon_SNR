# BPE Scaling Threshold Report

This run uses a trained ByteLevel BPE tokenizer, 3 seeds, longer training than the byte-level probe, and two model scales.

## Final Advantage

| dataset     | model_size   |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:------------|:-------------|-----------------:|----------------:|----------------------:|---------------------:|
| mixed_large | medium       |           5.8721 |          5.5456 |                0.3265 |               5.8895 |
| mixed_large | small        |           5.5718 |          5.4313 |                0.1405 |               2.5881 |
| wiki_large  | medium       |           5.9043 |          5.6243 |                0.2800 |               4.9784 |
| wiki_large  | small        |           5.7014 |          5.5544 |                0.1471 |               2.6476 |
| wiki_small  | medium       |           5.9628 |          5.8769 |                0.0860 |               1.4621 |
| wiki_small  | small        |           5.9205 |          5.9326 |               -0.0121 |              -0.2048 |

## Strongest Spearman Correlations With Muon Advantage

| predictor                          |   spearman_rho |   p_value |
|:-----------------------------------|---------------:|----------:|
| adam_final_activation_top10_energy |         0.9711 |    0.0000 |
| init_data_erank_norm               |         0.6951 |    0.0014 |
| init_data_svd_entropy              |         0.6951 |    0.0014 |
| init_n_params                      |         0.4819 |    0.0429 |
| init_activation_top10_energy       |         0.4716 |    0.0482 |
| adam_final_weight_svd_entropy      |         0.1207 |    0.6332 |
| init_activation_svd_entropy        |        -0.4530 |    0.0590 |
| init_activation_erank_norm         |        -0.4530 |    0.0590 |
| init_activation_slope              |        -0.5026 |    0.0335 |
| init_data_slope                    |        -0.6951 |    0.0014 |

## Best Threshold Stumps

| predictor                          |   threshold |   left_n |   right_n |   left_mean_advantage |   right_mean_advantage |   effect_right_minus_left |   r2_stump |
|:-----------------------------------|------------:|---------:|----------:|----------------------:|-----------------------:|--------------------------:|-----------:|
| adam_final_activation_slope        |     -1.0171 |        6 |        12 |                0.3032 |                 0.0904 |                   -0.2129 |     0.7593 |
| adam_final_activation_slope        |     -0.8910 |        6 |        12 |                0.3032 |                 0.0904 |                   -0.2129 |     0.7593 |
| adam_final_activation_top10_energy |      0.4835 |       12 |         6 |                0.0904 |                 0.3032 |                    0.2129 |     0.7593 |
| adam_final_activation_top10_energy |      0.4523 |       12 |         6 |                0.0904 |                 0.3032 |                    0.2129 |     0.7593 |
| adam_final_activation_erank_norm   |      0.2071 |        6 |        12 |                0.3032 |                 0.0904 |                   -0.2129 |     0.7593 |
| adam_final_activation_erank_norm   |      0.1570 |        6 |        12 |                0.3032 |                 0.0904 |                   -0.2129 |     0.7593 |
| adam_final_activation_svd_entropy  |      0.6879 |        6 |        12 |                0.3032 |                 0.0904 |                   -0.2129 |     0.7593 |
| adam_final_activation_svd_entropy  |      0.7350 |        6 |        12 |                0.3032 |                 0.0904 |                   -0.2129 |     0.7593 |
| adam_final_activation_top10_energy |      0.4460 |       11 |         7 |                0.0851 |                 0.2810 |                    0.1959 |     0.6879 |
| adam_final_grad_svd_entropy        |      0.8132 |        5 |        13 |                0.3129 |                 0.1030 |                   -0.2099 |     0.6669 |

## Caveat

This is still a mechanism-scale experiment. The threshold regression has small N and should be interpreted as a screening result, not a final statistical claim.