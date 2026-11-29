# Phase 3C · One million episodes

## Main result

The local constrained-Shop and Combat-PPO run completed **1,000,000 training episodes** from fresh weights. The final checkpoint averaged **floor 9.69** on the fixed 128-seed evaluation panel, with **zero clears**. It went farther than the uniform policy but fell short of both Phase 3B-2 PPO references. The highest floor in the final evaluation was **32**.

| Policy on the same 128 seed pairs | Mean furthest floor | Max | Clears | Hybrid wins / ties / losses |
|---|---:|---:|---:|---:|
| Uniform random | 3.51 | 13 | 0 | 108 / 5 / 15 |
| Phase 3B-2 PPO + random shop | 11.31 | 22 | 0 | 34 / 12 / 82 |
| Phase 3B-2 PPO + no-edit shop | 13.39 | 28 | 0 | 28 / 11 / 89 |
| Phase 3C Combat PPO + constrained Reward and Shop Q | 9.69 | 32 | 0 | — |

Here a win means going farther on a shared game and policy seed pair. Floor reach and clear are separate outcomes. All final panels used the 10,000-action limit and recorded no timeouts. The exact 95% binomial interval for zero clears in 128 episodes is **0–2.84%** for each policy. These panels were reused throughout development. No independent final panel or Steam clear-rate measurement was performed. The historical million-game uniform baseline is a separate descriptive cohort, and the Phase 3C 100,000-episode pilot is excluded from these comparisons. [Historical baseline](../baseline_random_1m_results.md) · [Phase 3B-2 results](../combat_rl_1m/training_report.md) · [Analysis protocol](../final_analysis/README.md)

## Run integrity and final adaptation

The final archive and `latest.pt` both record 1,000,000 completed training episodes and the 1,000,000-episode evaluation. SQLite contains 1,000,000 training rows, 201 post-update evaluation panels of 128 episodes, 100 pre-update panels of 128 episodes, and 128 no-edit reference episodes. The final checkpoint's committed row watermarks match the database. The learner's final three checkpoints have identical Q model tensors and different Combat PPO tensors.

| Completed training episodes | Fixed-panel mean floor | Clears |
|---:|---:|---:|
| 990,000 | 9.930 | 0 |
| 995,000 | 10.492 | 0 |
| 1,000,000 | 9.688 | 0 |

The final exploration-free adaptation improved the midpoint score by 0.56 floors and then lost 0.80 floors. The final mean was 0.24 floors below the start of the tail. The comparison of full policies against Phase 3B-2 also changes the Combat initialization and Reward learner. It cannot isolate an effect of the shop constraints alone. [Training schedule and Q targets](../constrained_shop_rl.md)

## Resources and constraints

| Metric | Measured |
|---|---:|
| Training engine actions | 91,795,343 |
| Training work, including Q updates | 10,734.5 s |
| Evaluation work across all panels | 457.7 s |
| Recorded cumulative wall time through the final evaluation and checkpoint boundary | 14,433.3 s |
| Episode and action throughput per second of training work | 93.2 episodes/s · 8,551 actions/s |
| Mean process-tree CPU use, normalized to host capacity | 17.5% |
| Peak summed process-tree RSS | 2,777 MiB |
| Peak system RAM used | 20,194 MiB |
| Mean GPU utilization / peak device memory used | 2.54% / 336 MiB |
| Final database file / all checkpoint files at the final recorded boundary | 11.12 GiB / 17.31 GiB |

Resource observations are point samples. Device utilization includes other applications, and summed process RSS can include shared pages. The checkpoint footprint is the boundary snapshot and can omit files saved immediately afterward.

Recorded shop exits contained **1,656,814 training slot allocations**, **49,691 fixed-evaluation allocations** and **24,695 pre-Q evaluation allocations**. All had positive use counts and zero minimum-mana violations. All five Q heads reached the 49,152 recent and 16,384 archived records per head. Training had **126 timeouts**: 120 repeated Mimic states, three repeated Doppelganger states, two other Mimic action-limit cases and one Slime action-limit case. A repeated snapshot is the recorded timeout classification. Establishing a true deadlock for each episode requires a separate replay. [Known Mimic deadlock](../mimic_timeout_analysis.md)

## Training outcomes and learning dynamics

The training cohort averaged **floor 9.84**, with median **10** and maximum **100**. It reached floor 11 in 339,187 episodes, floor 20 in 65,342, floor 50 in 1,636, and floor 100 in five. Two episodes cleared (**0.0002%**), 999,872 ended in defeat, and 126 timed out (**0.0126%**). The two clears occurred at completed training episodes 592,084 and 594,304. Training uses a changing policy and mixes exploration and exploitation.

The 490,000-episode checkpoint had one clear in 128 fixed-panel episodes, the only clear across all scheduled evaluation panels. Its panel mean was 11.625. The highest mean was **14.492 at 185,000 episodes**, with maximum floor 60 and zero clears. Selecting that checkpoint after inspecting the repeated panel would require independent confirmation.

Across 100 matched pre/post-Q fits, mean floor rose at 47 boundaries and fell at 53. The average within-boundary change was +0.036 floors, ranging from −5.078 to +5.422. Repeated panels and successive policy updates make these descriptive measurements.

![Training blocks and fixed-panel learning curve](learning_curve.png)

## Final paired comparisons

| Hybrid compared with | Mean floor difference | Relative difference | 95% paired bootstrap CI | Holm-adjusted p |
|---|---:|---:|---:|---:|
| Uniform random | +6.180 | +176.2% | +5.180 to +7.227 | 0.0003 |
| PPO + random shop | −1.625 | −14.4% | −2.625 to −0.578 | 0.0026 |
| PPO + no-edit shop | −3.703 | −27.7% | −4.852 to −2.508 | 0.0003 |

Inference used 20,000 paired bootstrap resamples, 20,000 paired sign flips and Holm correction over six comparisons. Intervals are pointwise. The hybrid reached floor 11 on **32/128** seeds and floor 20 on **10/128**, versus 99/128 and 3/128 for PPO with random shops. The hybrid reached deeper in a smaller subset while its overall mean fell. [Descriptive statistics](summary.csv) · [All pairwise contrasts and effect sizes](paired.csv) · [Per-floor reach](floor_reach.csv)

![Fixed-panel floor reach](floor_reach.png)

![Paired differences on the fixed panel](paired_comparison.png)

## Reward and shop behavior

Potion was selected **706 of 1,112 times (63.49%)**, followed by Exchange (27.16%), Gold (5.13%), Initialize (3.78%) and Stat (0.45%). At 90–100% HP, Potion accounted for 109 of 186 decisions (58.60%). Phase 3B-2 selected Potion 86.59% of the time on its final fixed panel. Decision-state distributions differ because the policies visit different states. The conditional chart describes behavior within the recorded states. [Phase 3B-2 reward statistics](../combat_rl_1m/training_report.md)

The final panel supplied 42 recorded shop exits: 32 at floor 10, nine at floor 20 and one at floor 30. The mean entry gold was 1,583, mean spend was 1,526, and the mean spend rate among individual visits with positive entry gold was 78.7%. Exits averaged 1.14 remaining mana and had no unused stat points. The 170 equipped slots had a median of five uses and a range of two to 41. Defend was equipped in 14 of 25 exits where it had been learned. Shop statistics condition on surviving to each floor and describe the builds that the policy chose.

![Reward distribution](reward_selection.png)

![Reward selection by HP](conditional_reward.png)

![Shop stat allocation](shop_stats.png)

![Most common learned and equipped skills](shop_skills.png)

![Shop mana allocation](shop_mana.png)

![Replay occupancy and sampled absolute errors](replay.png)

[Learning curve](learning_curve.csv) · [Pre/post-Q comparisons](q_update_comparison.csv) · [Final reward contexts](reward_context.csv) · [Shop skill availability and selections](shop_skills.csv) · [Replay occupancy](replay_occupancy.csv)

## Conclusion

The final hybrid policy outperformed uniform random on the shared panel. Both Phase 3B-2 policies retained higher mean floor reach. Every recorded equipped slot had a positive use count and met the minimum mana requirement, while the aggregate policy still made less consistent early progress. The isolated training and mid-run clears demonstrate completion paths inside the simulator. They do not establish a stable clear rate for the final checkpoint. Raw training data and checkpoints are stored locally. [Read-only analysis and reproduction](../final_analysis/README.md)

[Six floor-100 episodes and the reconstructed Dragon fight](../phase3c_dragon_cases.md)
