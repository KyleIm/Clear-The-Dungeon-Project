# Clear The Dungeon Project

## Introduction

Dungeon & Rogue is a turn-based roguelike available on Steam. To clear a run, the player must reach floor 100 and defeat its final boss. Finite skill uses make each fight a resource decision. Rewards and shops add a longer horizon: taking gold today may pay off only if the player survives to spend it, while changing a loadout can help against one enemy and leave it exposed to another. This project asks how much locally trained reinforcement learning policies can improve those decisions. **A clear rate of at least 90% in the Steam game is the research goal. It has yet to be achieved or measured.** [Steam store](https://store.steampowered.com/app/3998090/) · [Game mechanics](docs/game_mechanics.md)

## 1. Game analysis and Python simulator

We analyzed the Dungeon & Rogue 1.00 Ren’Py source and extracted the data into JSON: 88 skill definitions, 55 enemy variants and 11 regions. The simulator models skill power, accuracy and priority, type interactions, status effects, enemy action rules, combat resolution, stage bosses and alternate routes. Victory rewards and shops connect encounters through skills, gold, stat redistribution, purchases and mana allocation. The mechanics report documents variants, late floors and the final boss. [Static data](data/) · [Game mechanics](docs/game_mechanics.md)

The headless engine exposes seeded reset, state snapshots, legal actions, and state transitions across combat, rewards, shops and events. An episode ends on defeat or clear. Experiment runners can also stop a game at an action cap and record a timeout. The observation inventory distinguishes information visible in the game from values trackable from play history or internal to the simulator. [Simulator guide](docs/simulator.md) · [Observation inventory](docs/observation_space.md)

A private reference harness ran the original Ren’Py game logic with presentation stubbed. The independent audit matched 2,642 full-turn cases, 78 status cases, 2,200 enemy AI cases, 201 progression encounters and 14 shop operations. Four Hybrid cases raised an exception in the reference, and separate probes exposed source-level Reroll and Imitation exceptions. Two simulator reward-list errors around Doppelganger's Imitation were fixed and verified with regression and reference tests. This evidence covers the audited source and cases. Equivalence to the packaged Steam runtime remains unverified. [Fidelity audit](docs/simulator_fidelity.md) · [Known issues](docs/known_issues.md)

## 2. Computational environment and performance optimization

The local benchmark machine uses Windows 11 Home build 26200, an AMD Ryzen AI 7 350 with 8 physical and 16 logical cores, 32 GiB RAM and an NVIDIA GeForce RTX 5070 Laptop GPU with 8,151 MiB reported by the driver. The Python environment uses CPython 3.12.10 and PyTorch 2.15.0+cu132 with bundled CUDA 13.2. SQLite stores experiment telemetry. NumPy and Matplotlib support numerical work and visualization. The analysis environment adds pandas and SciPy, and includes scikit-learn for follow-up modeling. [Hardware benchmark](docs/hardware_benchmark.md) · [Analysis dependencies](analysis/requirements.txt)

| Workers | Simulator-only steps/s | Process CPU | Synthetic CUDA pipeline steps/s | Pipeline process CPU |
|---:|---:|---:|---:|---:|
| 1 | 11,984 | 6.25% | 10,076 | 7.2% |
| 2 | 28,459 | 12.48% | — | — |
| 4 | 49,501 | 24.95% | 35,442 | 27.2% |
| 8 | 70,380 | 49.58% | 50,675 | 50.7% |
| 12 | — | — | 52,841 | 66.3% |
| 16 | 90,193 | 94.15% | 54,357 | 73.7% |

![Archived standalone simulator and synthetic pipeline benchmarks by worker count](docs/final_analysis/benchmark_workers.png)

*Median step throughput and measured process CPU use as a percentage of total logical CPU capacity. The simulator-only workload samples legal actions. The synthetic pipeline adds data transport, GPU inference and optimization with synthetic targets. Dashes indicate unmeasured settings.*

Phase 3B-2 grouped twelve live game slots into six processes, used batched CPU inference and CUDA PPO updates, reused the next decision's critic prediction, and amortized IPC and SQLite writes. Checkpoints carry model, optimizer, random state and resume information. In the 1,200-episode real PPO benchmark, the selected configuration processed 164.37 episodes/s versus 87.72 for the CUDA baseline. The actual million-episode run recorded 89,472,157 actions in 15,118.51 seconds of collection and optimization, about 66.1 episodes/s and 5,918 actions/s. Evaluation and checkpoint time are excluded from those full-run rates. Episode length and workload differ across these measurements. [PPO runtime benchmark](docs/combat_reward_performance.md) · [Million-episode training report](docs/combat_rl_1m/training_report.md)

## 3. Reinforcement learning experiments

### 3-A. Uniform random baseline

The baseline samples uniformly from the legal actions supplied by the game engine at each decision. Across **1,000,000 historical episodes**, the mean furthest floor was **3.53**, median **3**, and maximum **27**. Floors 5, 10 and 20 were reached in **21.0555%**, **2.7955%** and **0.0064%** of runs. The SQLite records contain **999,913 defeats**, **87 action-limit timeouts**, **zero clears** and **zero execution errors**. The separate matched 128-seed evaluation below supplies the controls for policy comparisons. [Historical baseline and floor reach curve](docs/baseline_random_1m_results.md) · [Baseline runner](docs/baseline_random_1m.md)

**Mimic–Counter deadlock.** All 87 timeouts reproduced the same pattern. Both skills have priority −1. The faster Rogue is put in the first slot, which skips priority −1 execution, so Counter keeps its uses. Mimic takes the second slot but refuses to copy Counter. Sacrifice requires every equipped, unlocked skill to be exhausted. Counter's retained use therefore keeps Sacrifice unavailable. The source reference matched 435 controlled turns from the repeated states. The engine retains the original behavior, and the 10,000-action experiment cap records it separately from defeat. [Timeout investigation](docs/mimic_timeout_analysis.md)

### 3-B. PPO-based Combat and Reward optimization

Proximal Policy Optimization (PPO) updates a policy from trajectories collected under the current weights. The clipped policy-ratio objective limits large probability shifts. A value function estimates future return for advantage estimation. Here a shared 583-input, two-layer encoder (128 tanh units per layer) feeds a seven-action Combat head, a five-action Reward head and a scalar critic. The observation encodes the two actors, six skill slots, floor, region, gold, the offered reward skill and the active phase. A mask limits sampling and argmax to legal actions. Shop and event actions use the original uniform policy. [PPO implementation and observation specification](docs/combat_reward_rl.md)

The reward is **+1 per floor advanced**. The fixed settings use Adam at 0.0003, discount 0.999, GAE λ 0.95, entropy coefficient 0.01 and PPO clip range 0.2. Rollouts use up to 12 live slots over 128 decision rounds, with four update epochs and 256-transition minibatches. Evaluations use masked argmax on the same fixed 128 game and policy seed pairs at each checkpoint. [Training settings](docs/combat_reward_rl.md)

| Evaluation policy | Episodes | Mean furthest floor | Maximum | Clears |
|---|---:|---:|---:|---:|
| Uniform random | 128 | 3.51 | 13 | 0 |
| Phase 3B-2 PPO + random shop | 128 | 11.31 | 22 | 0 |
| Phase 3B-2 PPO + no-edit shop | 128 | 13.39 | 28 | 0 |
| Phase 3C hybrid | 128 | 9.69 | 32 | 0 |

On the matched panel, PPO with random shops gained **7.80 floors on average** (about **222.5%**), winning on 114 seeds, tying on 7 and losing on 7. The evaluation mean peaked at 11.91 at 950,000 episodes before finishing at 11.31. Across the separate million training episodes, the mean was 11.00, the maximum was **51**, and the clear count was **zero**. No-edit reuses the same final Combat and Reward actor and leaves each shop unchanged. Its mean was another 2.08 floors higher. [Training and paired results](docs/combat_rl_1m/training_report.md) · [No-edit reference](docs/constrained_shop_rl_100k/README.md)

![Phase 3B-2 training and evaluation learning curves](docs/combat_rl_1m/learning_curves.png)

#### Limitations of Phase 3-B

Potion accounted for 86.59% of selected rewards on the final fixed evaluation panel. This shows a preference for immediate recovery in that evaluation. It leaves open how the same model would value long-term resources under a stronger shop policy. Random shop moves can leave stat points and mana unused and can exit with equipped skills allotted zero uses. In the separate historical random replay at the floor-10 shop, exits with no unused stat points reached floor 12 in 87.67% of cases, and exits with more than 100 unused points reached it in 0.13%. Exits with no unused mana or no zero-use skills also progressed more often. These are survivor-conditioned associations. The no-edit comparison measures a change in the shop policy with the actor held fixed. Both findings motivate modeling shop decisions as part of long-term character growth. [PPO reward selections](docs/combat_rl_1m/training_report.md) · [Shop exit cohort analysis](docs/shop_exit_replay/report.md)

### 3-C. Hybrid PPO and constrained Q-value optimization

The final million-episode experiment starts with fresh weights and replay. Masked Combat PPO retains the 583-input encoder and its seven combat outputs and critic. A separate shared Q encoder uses a 754-value state and a 73-value candidate skill descriptor, with 128/64 tanh layers and five heads for Reward, Gold, Stat, Skill and Mana. Legal action-specific scores guide decisions. Stat evaluates complete sampled allocations. The Q heads regress a **Monte Carlo outcome**: the episode's furthest floor minus the floor of the decision, plus one for a clear. The target comes from the completed trajectory and has no Bellman bootstrap. Timeout trajectories are excluded from Q fitting. [Model and targets](docs/constrained_shop_rl.md)

The first 5,000 episodes update Combat PPO with uniform rewards and constrained-random shops. Subsequent 5,000-episode blocks alternate exploration with frozen Combat, 80% greedy Q and 20% uniform Reward per decision, and constrained-random shops, with exploitation that updates Combat and uses greedy Q for Reward and Shop. Q fits at the warmup and exploration boundaries. The final 10,000 episodes use frozen Reward and Shop Q weights without forced exploration while Combat adapts. Each Q head retains up to 49,152 recent experiences plus 16,384 archived experiences prioritized by error, rarity and observed depth. [Schedule and replay](docs/constrained_shop_rl.md)

The shop follows Gold → Stats → Skills → Mana. It spends on affordable legal deterministic purchases until exhausted and bounds optional rerolls. It uses all available stat points. Each equipped skill first receives at least 15 mana through `ceil(15 / current cost)` uses. Remaining mana is allocated as long as an equipped skill fits, using Q scoring in exploitation and uniform sampling among legal candidates in exploration. The preliminary 100,000-episode experiment informed these constraints and replay changes. Its results remain in the archive and are excluded from final comparisons. [Shop constraint details](docs/constrained_shop_rl.md) · [Preliminary report](docs/constrained_shop_rl_100k/README.md)

**Phase 3C completed 1,000,000 training episodes.** There were two training clears and one intermediate fixed-panel clear at 490,000 episodes. The final checkpoint averaged floor 9.69 with zero clears on 128 matched seeds. It gained 6.18 floors against uniform random but trailed PPO with random and no-edit shops by 1.63 and 3.70 floors. An independent final panel and Steam evaluation remain open. [Final results and figures](docs/constrained_shop_rl_1m/README.md)

## 4. Quantitative performance analysis

| Analysis | Reporting |
|---|---|
| Descriptive statistics | Mean, median, standard deviation, quantiles, maximum, clear and timeout rates, and empirical reach by floor |
| Matched comparisons | Four policies on identical seed pairs; mean and relative floor gains, win/tie/loss, paired standardized effect size |
| Statistical inference | 95% paired bootstrap and exact binomial intervals; paired sign-flip tests with Holm adjustment |
| Learning dynamics | Fixed-panel curve, training distributions by mode, pre/post-Q panels, final adaptation and replay diagnostics |
| Reward policy | Overall and conditional choices by HP, gold, distance to shop and stat drift; joint contexts and Q outcome bands |
| Shop policy | Spend rates and purchases, stat and mana distributions, equipment conditional on acquisition, uses, constraints and subsequent reach |

The analysis reads completed SQLite telemetry without loading checkpoints or running simulations. The training panel reused fixed seeds. An independent final panel is required to assess generalization. Cohorts conditioned on reaching a shop describe associations among surviving builds and can be sparse. [Analysis protocol, figure captions and local commands](docs/final_analysis/README.md)

## 5. Discussion and future work

Sparse evidence of deep runs makes long-horizon credit assignment difficult. Additional exploration can disclose useful strategies while lowering short-term performance. Monte Carlo value targets vary with chance and with the Combat and Shop policies that generated the trajectory. Old replay can preserve rare outcomes but represents an earlier policy. Greedy sequential construction also limits discovery of interactions between skills, stats and types. Future work can evaluate joint character-build optimization, hierarchical reinforcement learning and larger independent seed panels.

Transferring to Steam requires checking which observations can be extracted from the release, building a gameplay interface and measuring full-run clear rates with uncertainty. Simulator depth and clear rates are interim research outcomes. The 90% Steam target remains an open research objective. [Observation inventory](docs/observation_space.md) · [Final evaluation protocol](docs/final_analysis/README.md)

### Reproduce locally

Run `python -m simulator --seed 42` for terminal play. See the [simulator and test guide](docs/simulator.md), [Phase 3C Windows launchers](docs/constrained_shop_rl.md) and [post-training analysis commands](docs/final_analysis/README.md). The original game source, assets, credentials, local checkpoints and raw experiment databases are kept outside the public results.
