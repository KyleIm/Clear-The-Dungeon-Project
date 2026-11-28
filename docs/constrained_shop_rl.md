# Phase 3C · Constrained Shop Q-learning and Combat PPO

The 1,000,000-episode run starts at episode zero with randomly initialized Combat and Q networks, fresh optimizers and empty replay. It keeps the original simulator, the Phase 3A historical reference, and the Phase 3B-2 program and results. The 100,000-episode Phase 3C run is preliminary and excluded from the final comparison. Its published report and local data remain available. [Preliminary 100,000-episode report](constrained_shop_rl_100k/README.md)

## Policies and training schedule

| Block | Combat | Reward | Shop |
|---|---|---|---|
| First 5,000 | Update masked PPO | Uniform over legal rewards | Random, constrained |
| Next 5,000 and later exploration blocks | Frozen PPO | 80% masked Q argmax, 20% uniform over legal rewards per decision | Random, constrained |
| Alternating exploitation blocks | Update masked PPO | Masked Q argmax | Q-guided, constrained |
| 990,001–1,000,000 | Update masked PPO for both blocks | Frozen masked Q argmax | Frozen Q-guided, constrained |

The first block and subsequent exploration blocks fit the five return heads at their ending checkpoint. Both learners stay separate. PPO uses only Combat transitions, with the reward equal to advancement across the bridged simulator actions. A clear adds one utility unit. A fixed evaluation runs at episode zero and every 5,000 episodes with masked argmax Combat and Reward and constrained Shop. An independent no-edit reference replays the existing Phase 3B-2 million-episode checkpoint with the same 128 evaluation seed pairs. That checkpoint supplies only the reference actor. The new PPO uses the existing 583 inputs, 128/128 tanh layers, seven Combat logits, shared value branch, and the Phase 3B-2 optimizer and PPO settings. The no-edit, matched PPO with random Shop, and matched Uniform Random comparison means are 13.39, 11.31, and 3.51 floors, respectively. [Phase 3B-2 results](combat_rl_1m/training_report.md) · [Uniform Random archive](baseline_random_1m_results.md)

## Shared Q observations and independent output heads

The two-layer Q encoder uses 128 and 64 tanh units. All five heads are trained only during the Q fitting stages. The encoder takes a 754-entry state and a 73-entry candidate vector, for 827 inputs.

| Observation group | Entries |
|---|---:|
| Current character values, type and status indicators | 26 |
| Base HP and base ACC/EVA/DR, with additional base ATK/DEF/SPD from the preceding group | 4 |
| Six relative current-vs-base stat changes | 6 |
| Floor, gold, distance to shop, unused points, max and remaining mana, slot count, reroll cost and per-shop reroll flag | 9 |
| Region one-hot | 11 |
| Acquired skill mask and current costs indexed by game skill ID | 176 |
| Purchase-history flags | 5 |
| Six ordered slot rows with 73 skill traits and a use count each | 444 |
| Offered Reward skill traits, without a use count | 73 |
| **State total** | **754** |
| Candidate action skill traits | 73 |
| **Q encoder total** | **827** |

| Input group | Phase 3B Combat and Reward PPO | Phase 3C Reward and Shop Q |
|---|---:|---:|
| Player | 26 | 26 |
| Monster | 26 | 0 |
| Six equipped or planned slots | 444 | 444 |
| Floor, region and gold | 13 | 13 |
| Offered Reward skill | 73 | 73 |
| Phase flag | 1 | 0 |
| Additional 3C stats, resources, purchase history, acquired skills and costs | 0 | 198 |
| Candidate action skill traits | 0 | 73 |
| **Encoder total** | **583** | **827** |

Slot, offer and candidate vectors reuse Phase 3B's `skill_features` directly. Each trait vector contains presence, four type entries, power, accuracy, priority and 65 category entries. A slot also has the Phase 3B scaled use count in its original position. Gold skill discounts, Skill choices and Mana Memorize candidates supply their own traits. Gold purchases, type changes, reroll and hold, along with Reward and Stat actions, supply zeros in the candidate block. The acquired-skill mask and cost columns keep their existing skill ID order. Output IDs and legality masks also retain their existing order.

The relative changes are derived from the observed current and base stats. The engine stores adjusted values, so these features represent the effects of stat ranks without assuming a hidden discrete rank field. Reward sees the current six slots and remaining uses. Gold and Stat receive zeroed slot rows, and Skill receives only the already chosen prefix with zero uses. All three omit remaining mana from the incoming configuration. Mana sees the newly finalized slots, their current allocations and remaining mana. Reward offer fields are zero outside Reward. The next-shop distance is derived from floor and route, with a separate sentinel when no shop remains. The model never receives random state, future encounters, or the identity of the actual future reroll result.

| Head | Action encoding and score |
|---|---|
| Reward | Five outputs in Gold, Potion, Initialize, Stat and Exchange order. The game masks unavailable choices. |
| Gold | 98 outputs for 88 skill discounts, five items, three type changes, Reroll and leaving the gold stage. Each step masks illegal purchases. Skill discount scores see the discounted skill's traits. |
| Stat | A scalar scorer reads a full four-coordinate allocation in addition to the 64 encoder outputs. A 32-unit tanh layer evaluates each sampled complete allocation. |
| Skill | 88 skill outputs. At each position only feasible unchosen skills are scored, using each candidate's traits and the chosen prefix. |
| Mana | 88 skill outputs. Each action adds one use to an equipped skill whose cost fits the remaining mana. Its score sees that skill's traits. |

For each legal skill-indexed candidate, the network reads the output indexed by that candidate. During a fitting batch it reads the stored action's output. The CPU worker computes the shared state's first-layer contribution once and caches the static skill projections when publishing model weights. The 859-input one-hot Q checkpoints and replay observations use an incompatible schema. Start a new run with the revised encoder in a separate directory if an older run already occupies the default path.

Each replay row records an observed state, the applied or planned legal action, and the actual final utility minus the floor at that decision. Utility is the final floor plus one on a clear. The estimate therefore distinguishes a floor-100 defeat from a clear. All partial Skill and Mana steps receive a Monte Carlo target from the eventual complete build and play trajectory. The model estimates their continuation value and does not score or simulate a completed future trajectory during shop decisions. Action-limit timeouts are stored as telemetry and excluded from target fitting.

## Replay and Q fitting

Each of the five heads has a 65,536-record buffer. The most recent 49,152 are retained in a FIFO ring. The remaining 16,384 slots form an archive for evicted records. The per-episode reservoir keeps at most 12 decisions per head. Observations retain the existing float16 precision and are compressed losslessly with zlib before replay storage. Decompression and conversion to float32 occur in bounded batches.

On eviction, the current Q model predicts outcomes in batches of at most 512. The archive ranks a record by four terms: absolute prediction error capped at 30 floors and divided by 10, final floor divided by 100, and two rarity terms equal to one over the square root of one plus the corresponding recent count. The rarity counts track action and a state bucket built from the decision's floor decade, HP quartile, and character type. A capped min-heap retains the highest scores and prefers newer records on equal scores. Positive and negative prediction errors both count. A surprising early defeat can therefore displace a less informative high-floor outcome. Scores are fixed at insertion. They measure novelty against the current recent partition and can become stale as policy and predictions change.

On each fitting boundary, each nonempty head receives 128 Adam updates at learning rate 0.001 on the same mean-squared-error target scaled by 10. A full 128-row batch draws 96 recent and 32 archived records. Sampling is uniform within each partition and without replacement within each shuffle pass. If the next batch does not fit the remaining shuffled indices, it starts a fresh pass. During fill, the other partition can supply missing rows, up to the number of available unique records. Archive examples carry half the per-record loss weight, so a full 96/32 batch assigns the archive about 14.3% of total weight. This limits policy staleness and prioritization bias. It does not make the mixture an unbiased estimate of any single historical policy. The target and optimizer settings retain the same meaning.

## Constructing a legal Shop exit

1. **Gold.** Spend on legal affordable deterministic options until exhausted. Rank them by predicted value in exploitation. The reroll decision also compares its Q to a predicted continuation when ending the gold stage. Apply at most one actual reroll per visit. The hold estimate is trained from observed gold-stage stops; comparison to a rare reroll state can require extrapolation. Random exploration selects uniformly among currently allowed expenditures, including an eligible reroll. Remaining gold can be below all prices, or the only available expenditure can be a reroll that was declined or reached its cap. All paid moves reduce gold.
2. **Stats.** Reset through the engine, sample a uniform weak composition of the available points, and spend every point through +10 and +1 engine actions. Exploitation evaluates up to 32 complete sampled compositions. The stat menu's ordinary exit refreshes stats and HP. No stat receives a prescribed share.
3. **Skills.** Select the ordered loadout one skill at a time. Use an unequipped learned skill as a temporary spare when swapping an already equipped skill between slots. If all acquired skills are already equipped, the engine offers no spare and the exact slot permutation cannot change legally. In that case each physical position has one feasible choice. Every unlocked slot is filled.
4. **Mana.** Forget old assigned uses and reserve at least 15 mana for each equipped skill through the ordinary Memorize action, using `ceil(15/cost)` uses. Apply all minimum allocations before sampling or scoring any Mana action. Random or Q-guided spending then continues until the remainder is below every equipped skill cost. The rule adds no replay rows for the mandatory allocations.

Across all positive-cost skills, the six largest per-skill minimum expenditures sum to 133, accounting for both original and legally discounted costs. This bounds every distinct loadout even under independent discounts. Starting maximum mana is 170 and can increase. The only zero-cost data entry, Sacrifice, is the Combat fallback and cannot enter an ordinary acquired loadout. If the simulator ever presents an infeasible loadout, the planner reports the required and available mana and stops inside the shop before committing an exit.

The bridge calls the same engine legality and mutation functions for shop edits, then calls the ordinary game action for leaving. Established legal sequences avoid repeated detached state copies. The action cap still counts each original edit, including menu moves. A partial configuration at the cap is a timeout. Completed shop exits require zero unused stat points and no affordable memorize action. An invariant failure aborts the worker with an error instead of applying a violating configuration. Optimization is sequential and limited by the sampled compositions and greedy allocation. There is no resource-use reward bonus or special treatment for a named skill.

## Execution, reporting and recovery

The default budget is 1,000,000 episodes. The final 10,000 games contain two PPO exploitation blocks with unchanged Reward and Shop Q tensors. Keep the original configuration when resuming so the exploitation tail begins at the same saved boundary. The runtime uses 12 game slots over six Windows processes, CPU batched Combat inference, reused critic values, worker-local NumPy Q inference and CUDA optimization. Reward and complete Shop configurations are processed locally within a worker between Combat decisions.

The runner atomically saves weights, optimizers, RNGs, both replay partitions, worker states and SQLite watermarks, including before evaluation and after each 5,000-episode boundary. Resume discards newer uncheckpointed SQLite rows and rejects prior Phase 3C checkpoint schemas. Keep the database and latest checkpoint together. At Q-update boundaries, the runner evaluates the same 128 seeds before and after fitting, with the same Combat weights. Reports retain existing metrics and add replay occupancy, age, outcome, return and action distributions, sampled absolute prediction errors, per-slot minimum-mana compliance and the zero-use rate. They also compare the fixed panel at 990,000, 995,000 and 1,000,000. The disk reserve remains active during training.

Run these from the project root using the existing Python 3.12 CUDA virtual environment:

- [Start training](../run_constrained_shop_rl.bat)
- [Resume training](../resume_constrained_shop_rl.bat)
- [Generate report](../report_constrained_shop_rl.bat)
- [Run minimal verification](../validate_constrained_shop_rl.bat)
- [Configuration](../constrained_rl/training.json)

The default directory is `data/constrained_shop_rl_1m`. An explicit `--stop-at` selects a whole boundary. `--output` selects a separate run location. `--reference` overrides the trusted historical checkpoint for the no-edit control. The launchers require no prompts. Raw data and checkpoints stay local.

## Validation

The 80-episode CUDA fixture reproduced **13.390625 mean floor over the original 128 no-edit reference seeds**. It verified replay restoration and SQLite watermark recovery after a simulated interrupted write. The Q tensors and both replay partitions remained identical across the two shortened final exploitation blocks, while Combat weights changed. Twenty funded shop fixtures and unit tests checked minimum allocation before discretionary Mana actions, legal maximum usage, and safe handling of an infeasible budget.

A full-capacity synthetic fixture filled 327,680 records with representative simulator observations. It added about 116 MiB of process RSS and serialized to about 81 MiB. At that fixture size, 201 full-size archives would occupy about 16 GiB, before SQLite and the rotating latest checkpoint. The existing 100,000-game database was about 0.95 GiB, but future database size and replay compressibility depend on the trajectories. The output drive had roughly 579 GiB free during verification. The million-episode run was left for local execution.
