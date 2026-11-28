# Constrained Shop Phase 3C · 100,000 episodes

The run used the restored Phase 3B skill-trait encoding. The latest checkpoint matches the 100,000-episode archive and the SQLite watermarks. All 100,000 training games and the final 128 evaluation games completed. Training consumed 6,932,631 simulator actions, reached floor 60, and recorded five action-limit timeouts and zero clears. The timeout records identify Mimic and repeated observed turn snapshots. They do not establish identical hidden combat states.

The final fixed panel averaged **8.36 floors**, with median 9, maximum 18, and zero clears and timeouts. It averaged **2.95 floors below** the Phase 3B-2 PPO with random shops, **5.03 below** the same PPO with no-edit shops, and **4.85 above** matched uniform random. The highest checkpoint mean was **10.91**, first reached at 40,000 games and repeated at 45,000. The final checkpoint finished below both Phase 3B-2 references on this panel.

Training took 711.46 seconds, and evaluation took 21.04 seconds. The final checkpoint recorded 767.30 seconds elapsed. [Phase 3B-2 results](../combat_rl_1m/training_report.md) · [Phase 3C design](../constrained_shop_rl.md)

## Detailed results

| Cohort | Boundary | Episodes | Mean floor | Median | Max | Clears | Clear rate | Timeouts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Constrained policy evaluation | 0 | 128 | 4.000 | 4 | 12 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 5,000 | 128 | 4.766 | 4 | 11 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 10,000 | 128 | 10.773 | 10 | 40 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 15,000 | 128 | 10.523 | 10 | 40 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 20,000 | 128 | 10.672 | 10 | 39 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 25,000 | 128 | 10.672 | 10 | 39 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 30,000 | 128 | 9.594 | 10 | 31 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 35,000 | 128 | 9.594 | 10 | 31 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 40,000 | 128 | 10.906 | 10 | 27 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 45,000 | 128 | 10.906 | 10 | 27 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 50,000 | 128 | 10.062 | 10 | 34 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 55,000 | 128 | 10.305 | 10 | 34 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 60,000 | 128 | 10.188 | 10 | 21 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 65,000 | 128 | 10.172 | 10 | 21 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 70,000 | 128 | 6.609 | 5 | 25 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 75,000 | 128 | 6.633 | 5 | 25 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 80,000 | 128 | 6.352 | 5 | 15 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 85,000 | 128 | 6.352 | 5 | 15 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 90,000 | 128 | 9.273 | 9 | 21 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 95,000 | 128 | 9.273 | 9 | 21 | 0 | 0.00% | 0 |
| Constrained policy evaluation | 100,000 | 128 | 8.359 | 9 | 18 | 0 | 0.00% | 0 |
| Phase 3B-2 PPO + No-edit Shop | 0 | 128 | 13.391 | 14 | 28 | 0 | 0.00% | 0 |
| Training | 5,000 | 5,000 | 5.012 | 4 | 21 | 0 | 0.00% | 0 |
| Training | 10,000 | 5,000 | 4.733 | 4 | 21 | 0 | 0.00% | 0 |
| Training | 15,000 | 5,000 | 10.754 | 10 | 60 | 0 | 0.00% | 0 |
| Training | 20,000 | 5,000 | 8.857 | 10 | 35 | 0 | 0.00% | 1 |
| Training | 25,000 | 5,000 | 10.763 | 10 | 54 | 0 | 0.00% | 0 |
| Training | 30,000 | 5,000 | 8.539 | 10 | 25 | 0 | 0.00% | 0 |
| Training | 35,000 | 5,000 | 9.759 | 10 | 38 | 0 | 0.00% | 0 |
| Training | 40,000 | 5,000 | 8.170 | 9 | 24 | 0 | 0.00% | 0 |
| Training | 45,000 | 5,000 | 10.840 | 10 | 42 | 0 | 0.00% | 0 |
| Training | 50,000 | 5,000 | 8.769 | 10 | 24 | 0 | 0.00% | 0 |
| Training | 55,000 | 5,000 | 10.294 | 10 | 50 | 0 | 0.00% | 1 |
| Training | 60,000 | 5,000 | 8.481 | 10 | 26 | 0 | 0.00% | 0 |
| Training | 65,000 | 5,000 | 10.509 | 10 | 35 | 0 | 0.00% | 0 |
| Training | 70,000 | 5,000 | 8.608 | 10 | 23 | 0 | 0.00% | 0 |
| Training | 75,000 | 5,000 | 6.438 | 5 | 36 | 0 | 0.00% | 1 |
| Training | 80,000 | 5,000 | 5.943 | 5 | 25 | 0 | 0.00% | 0 |
| Training | 85,000 | 5,000 | 6.206 | 5 | 30 | 0 | 0.00% | 0 |
| Training | 90,000 | 5,000 | 5.917 | 5 | 21 | 0 | 0.00% | 0 |
| Training | 95,000 | 5,000 | 9.352 | 10 | 29 | 0 | 0.00% | 0 |
| Training | 100,000 | 5,000 | 8.088 | 9 | 23 | 0 | 0.00% | 2 |

## Paired evaluation comparisons

| Boundary | Reference | Pairs | Farther / tied / shorter | Mean floor delta |
|---:|---|---:|---|---:|
| 0 | Phase 3B-2 PPO + Random Shop | 128 | 6 / 7 / 115 | -7.312 |
| 0 | Phase 3A matched Uniform Random | 128 | 63 / 19 / 46 | +0.492 |
| 0 | Phase 3B-2 PPO + No-edit Shop | 128 | 6 / 6 / 116 | -9.391 |
| 5,000 | Phase 3B-2 PPO + Random Shop | 128 | 10 / 4 / 114 | -6.547 |
| 5,000 | Phase 3A matched Uniform Random | 128 | 85 / 22 / 21 | +1.258 |
| 5,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 10 / 3 / 115 | -8.625 |
| 10,000 | Phase 3B-2 PPO + Random Shop | 128 | 38 / 24 / 66 | -0.539 |
| 10,000 | Phase 3A matched Uniform Random | 128 | 114 / 2 / 12 | +7.266 |
| 10,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 32 / 10 / 86 | -2.617 |
| 15,000 | Phase 3B-2 PPO + Random Shop | 128 | 36 / 24 / 68 | -0.789 |
| 15,000 | Phase 3A matched Uniform Random | 128 | 114 / 2 / 12 | +7.016 |
| 15,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 29 / 10 / 89 | -2.867 |
| 20,000 | Phase 3B-2 PPO + Random Shop | 128 | 44 / 17 / 67 | -0.641 |
| 20,000 | Phase 3A matched Uniform Random | 128 | 114 / 3 / 11 | +7.164 |
| 20,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 32 / 13 / 83 | -2.719 |
| 25,000 | Phase 3B-2 PPO + Random Shop | 128 | 44 / 17 / 67 | -0.641 |
| 25,000 | Phase 3A matched Uniform Random | 128 | 114 / 3 / 11 | +7.164 |
| 25,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 32 / 13 / 83 | -2.719 |
| 30,000 | Phase 3B-2 PPO + Random Shop | 128 | 40 / 8 / 80 | -1.719 |
| 30,000 | Phase 3A matched Uniform Random | 128 | 109 / 5 / 14 | +6.086 |
| 30,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 30 / 10 / 88 | -3.797 |
| 35,000 | Phase 3B-2 PPO + Random Shop | 128 | 40 / 8 / 80 | -1.719 |
| 35,000 | Phase 3A matched Uniform Random | 128 | 109 / 5 / 14 | +6.086 |
| 35,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 30 / 10 / 88 | -3.797 |
| 40,000 | Phase 3B-2 PPO + Random Shop | 128 | 47 / 17 / 64 | -0.406 |
| 40,000 | Phase 3A matched Uniform Random | 128 | 115 / 2 / 11 | +7.398 |
| 40,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 31 / 12 / 85 | -2.484 |
| 45,000 | Phase 3B-2 PPO + Random Shop | 128 | 47 / 17 / 64 | -0.406 |
| 45,000 | Phase 3A matched Uniform Random | 128 | 115 / 2 / 11 | +7.398 |
| 45,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 31 / 12 / 85 | -2.484 |
| 50,000 | Phase 3B-2 PPO + Random Shop | 128 | 37 / 15 / 76 | -1.250 |
| 50,000 | Phase 3A matched Uniform Random | 128 | 109 / 5 / 14 | +6.555 |
| 50,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 30 / 8 / 90 | -3.328 |
| 55,000 | Phase 3B-2 PPO + Random Shop | 128 | 39 / 12 / 77 | -1.008 |
| 55,000 | Phase 3A matched Uniform Random | 128 | 109 / 5 / 14 | +6.797 |
| 55,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 33 / 7 / 88 | -3.086 |
| 60,000 | Phase 3B-2 PPO + Random Shop | 128 | 40 / 13 / 75 | -1.125 |
| 60,000 | Phase 3A matched Uniform Random | 128 | 114 / 2 / 12 | +6.680 |
| 60,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 29 / 9 / 90 | -3.203 |
| 65,000 | Phase 3B-2 PPO + Random Shop | 128 | 40 / 13 / 75 | -1.141 |
| 65,000 | Phase 3A matched Uniform Random | 128 | 114 / 2 / 12 | +6.664 |
| 65,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 29 / 9 / 90 | -3.219 |
| 70,000 | Phase 3B-2 PPO + Random Shop | 128 | 19 / 12 / 97 | -4.703 |
| 70,000 | Phase 3A matched Uniform Random | 128 | 87 / 14 / 27 | +3.102 |
| 70,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 14 / 10 / 104 | -6.781 |
| 75,000 | Phase 3B-2 PPO + Random Shop | 128 | 20 / 12 / 96 | -4.680 |
| 75,000 | Phase 3A matched Uniform Random | 128 | 88 / 14 / 26 | +3.125 |
| 75,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 15 / 10 / 103 | -6.758 |
| 80,000 | Phase 3B-2 PPO + Random Shop | 128 | 17 / 10 / 101 | -4.961 |
| 80,000 | Phase 3A matched Uniform Random | 128 | 92 / 13 / 23 | +2.844 |
| 80,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 12 / 7 / 109 | -7.039 |
| 85,000 | Phase 3B-2 PPO + Random Shop | 128 | 17 / 10 / 101 | -4.961 |
| 85,000 | Phase 3A matched Uniform Random | 128 | 92 / 13 / 23 | +2.844 |
| 85,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 12 / 7 / 109 | -7.039 |
| 90,000 | Phase 3B-2 PPO + Random Shop | 128 | 31 / 14 / 83 | -2.039 |
| 90,000 | Phase 3A matched Uniform Random | 128 | 110 / 5 / 13 | +5.766 |
| 90,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 25 / 9 / 94 | -4.117 |
| 95,000 | Phase 3B-2 PPO + Random Shop | 128 | 31 / 14 / 83 | -2.039 |
| 95,000 | Phase 3A matched Uniform Random | 128 | 110 / 5 / 13 | +5.766 |
| 95,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 25 / 9 / 94 | -4.117 |
| 100,000 | Phase 3B-2 PPO + Random Shop | 128 | 22 / 6 / 100 | -2.953 |
| 100,000 | Phase 3A matched Uniform Random | 128 | 110 / 4 / 14 | +4.852 |
| 100,000 | Phase 3B-2 PPO + No-edit Shop | 128 | 16 / 5 / 107 | -5.031 |

Measured training 711.5 s and evaluation 21.0 s.

![Fixed-panel floor depth and losses](progress.png)

- [Per-floor reach](floor_reach.csv) and [paired comparisons](paired.csv)
- [Reward selections and legal Q statistics in context](reward_context.csv) and [selected Q bands](q_bands.csv)
- [Shop allocations and purchases](shop.csv), [Combat skills](combat.csv) and [loadout outcomes](loadouts.csv)
- [Timeout causes](timeouts.csv), [rollout and loss timing](updates.csv), [evaluation time](evaluation.csv) and [resources and disk](resource_snapshots.json)

Recorded Q estimates are in additional floors, with one extra utility unit for a clear. Promotion-based experiments from the prior Phase 3C are excluded. Low sample counts in context or loadout tables limit inference.
