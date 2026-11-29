# Clear The Dungeon Project

## Introduction

This project investigates whether machine learning can successfully clear a self-developed turn-based roguelike game through reinforcement learning. The project developer built Dungeon & Rogue and released it on Steam. A clear requires reaching floor 100 and defeating Dragon. The project reproduced the rules in a headless Python simulator, trained several decision policies and recorded three clears in the simulator. [Steam store](https://store.steampowered.com/app/3998090/) · [Dragon case studies](docs/phase3c_dragon_cases.md)

## 1. Game analysis and Python simulator

We analyzed the Dungeon & Rogue 1.00 Ren’Py source and extracted the data into JSON: 88 skill definitions, 55 enemy variants and 11 regions. The simulator models skill power, accuracy and priority, type interactions, status effects, enemy action rules, combat resolution, stage bosses and alternate routes. Victory rewards and shops connect encounters through skills, gold, stat redistribution, purchases and mana allocation. The mechanics report documents variants, late floors and the final boss. [Static data](data/) · [Game mechanics](docs/game_mechanics.md)

The headless engine exposes seeded reset, state snapshots, legal actions, and state transitions across combat, rewards, shops and events. An episode ends on defeat or clear. Experiment runners can also stop a game at an action cap and record a timeout. The observation inventory distinguishes information visible in the game from values trackable from play history or internal to the simulator. [Simulator guide](docs/simulator.md) · [Observation inventory](docs/observation_space.md)

A private reference harness ran the original Ren’Py game logic with presentation stubbed. The independent audit matched 2,642 full-turn cases, 78 status cases, 2,200 enemy AI cases, 201 progression encounters and 14 shop operations. Four Hybrid cases raised an exception in the reference, and separate probes exposed source-level Reroll and Imitation exceptions. Two simulator reward-list errors around Doppelganger's Imitation were fixed and verified with regression and reference tests. This evidence covers the audited source and cases. Equivalence to the packaged Steam runtime remains unverified. [Fidelity audit](docs/simulator_fidelity.md) · [Known issues](docs/known_issues.md)

## 2. Computational environment and performance optimization

The local benchmark machine uses Windows 11 Home build 26200, an AMD Ryzen AI 7 350 with 8 physical and 16 logical cores, 32 GiB RAM and an NVIDIA GeForce RTX 5070 Laptop GPU with 8,151 MiB reported by the driver. The Python environment uses CPython 3.12.10 and PyTorch 2.15.0+cu132 with bundled CUDA 13.2. SQLite stores experiment telemetry. NumPy and Matplotlib support numerical work and visualization. The analysis uses NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, Matplotlib 3.11.2 and scikit-learn 1.9.1. [Hardware benchmark](docs/hardware_benchmark.md) · [Analysis dependencies](analysis/requirements.txt)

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

Phase 3B grouped twelve live game slots into six processes, used batched CPU inference and CUDA PPO updates, reused the next decision's critic prediction, and amortized IPC and SQLite writes. Checkpoints carry model, optimizer, random state and resume information. In the 1,200-episode real PPO benchmark, the selected configuration processed 164.37 episodes/s versus 87.72 for the CUDA baseline. The actual million-episode run recorded 89,472,157 actions in 15,118.51 seconds of collection and optimization, about 66.1 episodes/s and 5,918 actions/s. Evaluation and checkpoint time are excluded from those full-run rates. Episode length and workload differ across these measurements. [PPO runtime benchmark](docs/combat_reward_performance.md) · [Million-episode training report](docs/combat_rl_1m/training_report.md)

## 3. Reinforcement learning experiments

| Phase | Combat policy | Reward policy | Shop policy | Episodes |
|---|---|---|---|---:|
| 3A | Uniform random | Uniform random | Uniform random | 1,000,000 |
| 3B | PPO | PPO | Uniform random | 1,000,000 |
| 3C | PPO | Q-value | Constrained Q-value | 1,000,000 |

### 3-A. Uniform random baseline

The baseline samples uniformly from the legal actions supplied by the game engine at each decision. Across **1,000,000 historical episodes**, the mean furthest floor was **3.53**, median **3**, and maximum **27**. Floors 5, 10 and 20 were reached in **21.0555%**, **2.7955%** and **0.0064%** of runs. The SQLite records contain **999,913 defeats**, **87 action-limit timeouts**, **zero clears** and **zero execution errors**. The separate matched 128-seed evaluation below supplies the controls for policy comparisons. [Historical baseline and floor reach curve](docs/baseline_random_1m_results.md) · [Baseline runner](docs/baseline_random_1m.md)

**Mimic–Counter deadlock.** All 87 timeouts reproduced the same pattern. Both skills have priority −1. The faster Rogue is put in the first slot, which skips priority −1 execution, so Counter keeps its uses. Mimic takes the second slot but refuses to copy Counter. Sacrifice requires every equipped, unlocked skill to be exhausted. Counter's retained use therefore keeps Sacrifice unavailable. The source reference matched 435 controlled turns from the repeated states. The engine retains the original behavior, and the 10,000-action experiment cap records it separately from defeat. [Timeout investigation](docs/mimic_timeout_analysis.md)

### 3-B. PPO-based Combat and Reward optimization

Proximal Policy Optimization (PPO) updates a policy from trajectories collected under the current weights. The clipped policy-ratio objective limits large probability shifts. A value function estimates future return for advantage estimation. Here a shared 583-input, two-layer encoder (128 tanh units per layer) feeds a seven-action Combat head, a five-action Reward head and a scalar critic. The observation encodes the two actors, six skill slots, floor, region, gold, the offered reward skill and the active phase. A mask limits sampling and argmax to legal actions. Shop and event actions use the original uniform policy. [PPO implementation and observation specification](docs/combat_reward_rl.md)

The reward is **+1 per floor advanced**. The fixed settings use Adam at 0.0003, discount 0.999, GAE λ 0.95, entropy coefficient 0.01 and PPO clip range 0.2. Rollouts use up to 12 live slots over 128 decision rounds, with four update epochs and 256-transition minibatches. Evaluations use masked argmax on the same fixed 128 game and policy seed pairs at each checkpoint. [Training settings](docs/combat_reward_rl.md)

Across one million training episodes, Phase 3B averaged floor 11.00, reached floor 51 at its deepest, and recorded zero clears. By about 300,000 episodes, improvement had largely leveled off. The mean of the 25,000 training episodes ending at 300,000 was 11.02. Later windows stayed between 10.80 and 11.32. The separate checkpoint evaluation showed a similar plateau, averaging 11.70 at 300,000 and fluctuating around that level through the end. [Phase 3B curves and evaluation data](docs/combat_rl_1m/training_report.md)

![Phase 3B training and evaluation learning curves](docs/combat_rl_1m/learning_curves.png)

#### Motivation for Phase 3C

Three observations motivated the redesign. Floor reach had largely leveled off by about 300,000 episodes. The PPO Reward policy chose Potion in 86.59% of its final evaluation decisions. Uniformly random shop decisions could leave stat points and mana unused or equip skills with zero uses. The telemetry leaves the cause of the Potion preference unresolved. [Phase 3B reward statistics](docs/combat_rl_1m/training_report.md) · [Shop exit analysis](docs/shop_exit_replay/report.md)

### 3-C. Hybrid PPO and constrained Q-value optimization

The final million-episode experiment starts with fresh weights and replay. Masked Combat PPO retains the 583-input encoder and its seven combat outputs and critic. A separate shared Q encoder uses a 754-value state and a 73-value candidate skill descriptor, with 128/64 tanh layers and five heads for Reward, Gold, Stat, Skill and Mana. To address the observed Potion preference, the Reward head estimates the long-term expected return of each legal choice directly with Monte Carlo regression. Stat evaluates complete sampled allocations. The Q heads regress a **Monte Carlo outcome**: the episode's furthest floor minus the floor of the decision, plus one for a clear. The target comes from the completed trajectory and has no Bellman bootstrap. Timeout trajectories are excluded from Q fitting. [Model and targets](docs/constrained_shop_rl.md)

The first 5,000 episodes update Combat PPO with uniform rewards and constrained-random shops. Subsequent 5,000-episode blocks alternate exploration with frozen Combat, 80% greedy Q and 20% uniform Reward per decision, and constrained-random shops, with exploitation that updates Combat and uses greedy Q for Reward and Shop. Q fits at the warmup and exploration boundaries. The final 10,000 episodes use frozen Reward and Shop Q weights without forced exploration while Combat adapts. The pilot's fixed-panel mean reached 10.91 around 40,000–45,000 episodes and fell to 8.36 by 100,000. To limit the loss of rare successes and reduce regressions, replay grew from 4,096 to 65,536 records per head. Q fitting draws from both the 49,152-record recent buffer and the 16,384-record high-information archive, which prioritizes prediction error, rarity and observed depth. This was a design objective. The final run did not isolate the effect of the archive. [Schedule and replay](docs/constrained_shop_rl.md) · [Pilot run](docs/constrained_shop_rl_100k/README.md)

To avoid waste seen under random shop decisions, Phase 3C constrains gold spending, stat allocation and minimum mana allocation. The shop follows Gold → Stats → Skills → Mana. It spends on affordable legal deterministic purchases until exhausted and bounds optional rerolls. It uses all available stat points. Each equipped skill first receives at least 15 mana through `ceil(15 / current cost)` uses. Remaining mana is allocated as long as an equipped skill fits, using Q scoring in exploitation and uniform sampling among legal candidates in exploration. [Shop constraint details](docs/constrained_shop_rl.md)

**Phase 3C completed 1,000,000 training episodes.** There were two training clears and one intermediate fixed-panel clear at 490,000 episodes. The final checkpoint averaged floor 9.69 with zero clears on 128 matched seeds. It gained 6.18 floors against uniform random and trailed Phase 3B by 1.63 floors. The training mean was 9.84 versus 11.00 in Phase 3B, while 1,636 training episodes reached floor 50 versus one in Phase 3B. Five reached floor 100. [Final results and figures](docs/constrained_shop_rl_1m/README.md)

![Mean furthest floor in 25,000-episode training windows for Phase 3B and Phase 3C, with the full Phase 3A mean and two Phase 3C training clears marked](docs/figures/training_curves_comparison.png)

*Phase 3B and 3C use identical non-overlapping 25,000-episode training windows. The dashed line is the mean of all one million Phase 3A episodes. The markers show both Phase 3C training clears within the same window.*

| Metric | Phase 3B | Phase 3C |
|---|---:|---:|
| Mean furthest floor | 11.003 | 9.841 |
| Median furthest floor | 11 | 10 |
| Floor 20 reach rate | 3.454% | **6.534%** |
| Floor 50 reach count | 1 | **1,636** |
| Maximum floor reached | 51 | **100** |
| Training-time clears | 0 | **2** |

Although the mean furthest floor decreased by approximately 10.6% from Phase 3B to Phase 3C, the probability of reaching floor 20 increased by a factor of 1.89. Furthermore, the number of episodes reaching floor 50 increased from 1 to 1,636.

Phase 3B demonstrated more consistent early-game survival, whereas Phase 3C exhibited more frequent early-game failures but substantially greater potential for long-term survival and progression. This improvement in tail performance ultimately enabled successful game clears.

#### Dragon clears and Ella’s two routes

The six floor-100 cases contain five training episodes and one evaluation episode.

| Branch at floor 35 | Reached floor 100 | Cleared | Lost to Dragon |
|---|---:|---:|---:|
| A · Help Ella | 4 | 1 | 3 |
| B · Pickpocket Ella | 2 | 2 | 0 |

The clears chose Stat 47, 45 and 48 times. The 490,000-episode evaluation clear entered Dragon with base HP/ATK/DEF/SPD 168/77/144/11 and base ACC/EVA/DR 13/15/20. Its live HP/ATK/DEF were 336/362/684. All equipped skills were exhausted. The Rogue defeated Dragon with four Sacrifices and finished at 116/336 HP. The five training episodes have shop exits and aggregate actions, with no complete turn traces. [Six case studies](docs/phase3c_dragon_cases.md)

![After the Gate Boss reward, Help Ella leads to a shop and resets temporary ranks. Pickpocket Ella leads to a fight and another reward before both routes reach Dragon.](docs/figures/ella_routes.png)

The route is chosen at floor 35. The Help route opens a chance to tailor a build for Dragon. The shop restores HP and memorized uses, resets temporary ranks, and retains permanent base growth. The current shop policy may lack sufficiently specialized Dragon builds. Pickpocket adds Final Ella and skips the automatic shop reset. Potion restores HP while retaining accumulated ranks. Choosing Initialize at a reward resets them. The observed Pickpocket clear carried large ATK and DEF increases, consistent with the run's use of Dinolize. These cases illustrate the trade-off. They cannot rank the routes by clear probability. [Case evidence](docs/phase3c_dragon_cases.md) · [Mechanics](docs/game_mechanics.md)

## 4. Quantitative analysis and machine learning post-processing

The final 128-seed means were **3.51, 11.31 and 9.69** for 3A, 3B and 3C. The hybrid–PPO difference was −1.625 floors (95% paired bootstrap interval −2.648 to −0.578; Holm p = 0.00225 across three contrasts). The historical reach curve shows the separate tail advantage of 3C. Zero observed probabilities are omitted on the log axis. Each final panel recorded zero clears, and the reused seeds limit claims about generalization.

**Supervised learning** predicts later survival from the character build and identifies predictive variables. A scikit-learn random forest predicted floor-20 reach from floor-10 shop exits with ROC-AUC **0.897** on the pooled 3A/3C held-out set and **0.801** on the late-3C holdout. Adding skill composition raised temporal ROC-AUC from 0.739 to 0.801. HP and SPD led the held-out importance among the four main stats.

**Unsupervised learning** groups similar builds and compares their prevalence across Phases 3A, 3B and 3C and their subsequent survival. The clusters primarily differed in resource allocation. Phase 3B lacked recorded main stats at shop exit and contributes to the shared resource-and-skill clustering. [Phase 4 methods, tables, graphs and reproduction](docs/phase4/README.md)

![Historical floor reach, logarithmic scale](docs/phase4/reach_log.png)

## 5. Discussion and future work

The simulator and policies produced multiple verified clears, and the policy with the deepest training tail had a lower final mean than Phase 3B. Sparse long-horizon feedback, a changing exploration policy, and interactions among stats, skills, types and mana complicate optimization. The post-processing models describe relationships within the recorded shop cohorts. An independent evaluation panel is needed to check whether policy performance generalizes.

1. **Optimize character builds jointly.** Use the survival and build analyses to propose candidate combinations. Test skill–skill, skill–stat and type interactions, joint allocation of stats and mana, and boss-specific plans.
2. **Target a stable simulator clear rate of at least 90%.** Preserve Phase 3C's ability to build for deep runs while improving the consistency of early-game survival. Incorporate promising build strategies into Reward and Shop policy learning, and evaluate early survival, deep-floor reach and clear rates on independent seeds.
3. **Transfer to the Steam release.** Extract observable state, connect the policy to a macro-based gameplay interface, and measure automated full-run clears in Steam.

![Roadmap from Phase 4 build analysis through joint build optimization and reinforcement learning to Steam automation](docs/figures/future_work_roadmap.png)

### Reproduce locally

Run `python -m simulator --seed 42` for terminal play. See the [simulator and test guide](docs/simulator.md), [training launchers](docs/constrained_shop_rl.md) and [Phase 4 reproduction instructions](docs/phase4/README.md). Raw experiment databases, checkpoints, game source and private assets are kept locally.
