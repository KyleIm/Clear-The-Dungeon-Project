# Adaptive Shop V3 · Final 1,025,000-episode results

V3 completed the full local training budget and all 42 scheduled evaluation boundaries. The latest checkpoint is byte-identical to the 1,025,000-episode archive. SQLite agrees with the checkpoint's watermarks, sequential episode count and live action count. Training processed **55,834,171 live actions**, averaged **11.98 floors**, reached **floor 52**, and recorded **72 timeouts** and **0 clears**. The source database occupied about 31 GiB at completion.

## Fixed-seed performance

The fixed rows use 128 matched game and policy seed pairs. Each policy in this table uses deterministic masked Combat and Reward choices during evaluation.

| Policy and checkpoint | Mean floor | Median | Maximum | Clears | Timeouts |
|---|---:|---:|---:|---:|---:|
| Phase 3B-2 PPO reference, uniform-random shops | 11.31 | 11 | 22 | 0 | 0 |
| V3 step zero, no-edit shops | 13.39 | 14 | 28 | 0 | 0 |
| V3 at 1,000,000, before Reward transfer | 13.38 | 13 | 30 | 0 | 0 |
| V3 at 1,000,000, after Reward transfer | 13.51 | 13.5 | 30 | 0 | 0 |
| **V3 at 1,025,000, after final PPO adaptation** | **13.28** | **14** | **30** | **0** | **0** |

The final policy averaged 1.97 floors above the matched Phase 3B-2 PPO reference with uniform shops and 0.11 floors below V3's step-zero no-edit control. Final adaptation reduced mean depth by 0.23 floors relative to the 1,000,000-episode post-transfer checkpoint. It improved on 53 seeds, tied on 18, and reached a lower floor on 57. The historical million-episode Uniform Random baseline averaged 3.53 floors, with zero clears and a maximum of 27. Its seed set differs from V3's fixed panel. [Phase 3B-2 PPO](../combat_rl_1m/training_report.md) · [Uniform Random](../baseline_random_1m_results.md) · [Floor reach](floor_reach.csv) · [Paired evaluations](paired_panel.csv)

![Fixed-panel mean floor and learning losses](progress.png)

## Shop promotion and Reward transfer

The incumbent stayed at version 0 throughout all 20 Shop boundaries. No single-head or combined candidate met the promotion rules. The retained policy therefore continued to use no-edit shops. The final adaptation block held the Shop weights and retained version fixed, as verified by the two boundary checkpoints. [Head promotion history](head_promotion.csv) · [Paired promotion tests](promotion_variants.csv) · [Single-head comparison outcomes](shop_comparisons.csv) · [Unused resources by checkpoint](checkpoint_unused_resources.csv)

Reward transfer ran at all 20 Shop boundaries. At the last transfer, on held-out guidance states, mean Gold probability rose by **0.718 percentage points** and Potion fell by **3.113 percentage points**. Mean KL was **0.03195** against the configured 0.05 limit. On the separate fixed evaluation panel, mean depth increased from 13.38 to 13.51 across that transfer. Gold choices went from 0/1,585 to 3/1,601, and the Potion choice rate at 90–100% HP fell from 86.68% to 84.62%. The decision denominators change with the trajectories. [Reward probability shifts](reward_probability_shift.csv) · [Contextual Q estimates](reward_q_context.csv) · [Reward choices in context](reward_context.csv) · [Boundary diagnostics](boundary_decisions.json)

## Runtime

Measured training time was **5 h 56 min 58 s**. The final checkpoint recorded **6 h 21 min 31 s** elapsed, including evaluation and checkpoint work. The one-second resource sampler recorded a training process-tree RSS peak of approximately 2,604 MiB and GPU memory peak of 372 MiB. Report generation follows the final checkpoint and reads the committed SQLite rows to build the aggregate tables and plots. [Training throughput](throughput.csv) · [Counterfactual throughput](counterfactual_throughput.csv) · [Evaluation timing](evaluation_timing.csv) · [Disk usage](disk_usage.csv)
