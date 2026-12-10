# Seed sets (all Ironclad A0, sts_lightspeed)

| set | generator | n | use |
|---|---|---|---|
| eval-150 | 10007 + i*7919, i = 0..149 | 150 | development A/B (every arm since mainline_v1) |
| training | 10007 + i*7919, i = 150..1749 | 1600 | Phase 3 harvest (nets/h1); never evaluated on |
| holdout-150 | 20011 + i*104729, i = 0..149 | 150 | gates only |
| eval500 | 40009 + i*1000003, i = 0..499 | 500 | large baseline evals (tight CIs, death taxonomy); added 2026-11-08 |

Overlap check (2026-11-08): eval500 shares 0 seeds with eval-150, training, holdout-150, or any seed ever run under sim_logs/.
| bench-selfplay | 1018000013 + i*434, i = 0..99 | 100 | throughput benchmark (greedy / K=4 / K=8), 2026-12-10; never gated on |
| cont-wpot | 1019000013 + w*31 + i*434, w = 0..13, i = 0..19 | 280 | continuation gate, W-priced potions, 2026-12-10 |
| p1-teacher | 2000000013 + w*7 + i*4337 | open-ended | P1 warm-start data (mainline K=8 play logs); TRAINING ONLY, never evaluated on |
| p1-selfplay | 3000000019 + k*4349 | open-ended | P1 PPO self-play games; TRAINING ONLY |
| p1-dev | 2100000017 + i*4339, i = 0..499 | 500 | P1 development evals (greedy net in sts_vecenv); selection set, not a final gate |
