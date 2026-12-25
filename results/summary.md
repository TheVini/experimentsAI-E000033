| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Failed to train (> 3.0) | Tuning: best val / median val (12 trials), trials diverged / failed |
|---|---|---|---|---|---|---|---|
| fp_ln | 10 | 1.5749 ± 0.0115 | [1.5667, 1.5832] | 50 | 0 | 0 | 1.4028 / 1.4795, 0 / 0 |
| fp_scaled_res | 10 | 1.6475 ± 0.0169 | [1.6354, 1.6596] | 40 | 0 | 0 | 1.5085 / 1.9701, 0 / 0 |
| tern_ln | 10 | 1.6685 ± 0.0094 | [1.6618, 1.6752] | 64 | 0 | 0 | 1.5440 / 1.9354, 0 / 0 |
| tern_rms | 10 | 1.6388 ± 0.0094 | [1.6320, 1.6455] | 78 | 0 | 0 | 1.5193 / 1.9435, 0 / 0 |
| tern_scaled_res | 10 | 1.6973 ± 0.0128 | [1.6881, 1.7064] | 101 | 0 | 0 | 1.5401 / 2.0029, 0 / 0 |

Confirmatory differences (treatment minus baseline, nats/char, positive = treatment worse; Welch; Holm over 2 comparisons; TOST margin ±0.02)

| Comparison | Δ (nats) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| tern_scaled_res_vs_tern_ln | +0.0287 | [+0.0181, +0.0394] | +2.56 | 0.0000 | 0.0000 | 0.9495 | no |
| fp_scaled_res_vs_fp_ln | +0.0726 | [+0.0588, +0.0863] | +5.01 | 0.0000 | 0.0000 | 1.0000 | no |
| tern_rms_vs_tern_ln (exploratory) | -0.0298 | [-0.0386, -0.0209] | -3.17 | 0.0000 | nan | 0.9839 | no |
| tern_scaled_res_vs_tern_rms (exploratory) | +0.0585 | [+0.0479, +0.0691] | +5.20 | 0.0000 | nan | 1.0000 | no |
| tern_ln_vs_fp_ln (exploratory) | +0.0936 | [+0.0837, +0.1035] | +8.90 | 0.0000 | nan | 1.0000 | no |
| tern_scaled_res_vs_fp_scaled_res (exploratory) | +0.0498 | [+0.0356, +0.0640] | +3.31 | 0.0000 | nan | 0.9998 | no |
