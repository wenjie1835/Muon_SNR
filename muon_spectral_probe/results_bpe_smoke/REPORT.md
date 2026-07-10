# BPE Scaling Threshold Report

This run uses a trained ByteLevel BPE tokenizer, 3 seeds, longer training than the byte-level probe, and two model scales.

## Final Advantage

| dataset    | model_size   |   adamw_val_loss |   muon_val_loss |   muon_advantage_loss |   muon_advantage_pct |
|:-----------|:-------------|-----------------:|----------------:|----------------------:|---------------------:|
| wiki_small | small        |           7.2534 |          7.2975 |               -0.0441 |              -0.6043 |

## Strongest Spearman Correlations With Muon Advantage

| predictor   | spearman_rho   | p_value   |
|-------------|----------------|-----------|

## Best Threshold Stumps

No valid threshold splits.

## Caveat

This is still a mechanism-scale experiment. The threshold regression has small N and should be interpreted as a screening result, not a final statistical claim.