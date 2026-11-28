# Phase 3C · Constrained Shop Q-learning and Combat PPO

This run starts at episode zero with randomly initialized Combat and Q networks. It keeps the original simulator, the Phase 3A historical reference, and the Phase 3B/3B-2 programs and results. The earlier Phase 3C learners and reports are retained in Git history. Their local experiments remain in their existing directories and do not enter the new learner. [Last commit before the redesign](https://github.com/KyleIm/Clear-The-Dungeon-Project/tree/7b775f9648db7f0f7a719fd4b3ef5f10febb72b2)

## Policies and training schedule

| Block | Combat | Reward | Shop |
|---|---|---|---|
| First 5,000 | Update masked PPO | Uniform over legal rewards | Random, constrained |
| Next 5,000 and later exploration blocks | Frozen PPO | 80% masked Q argmax, 20% uniform over legal rewards per decision | Random, constrained |
| Alternating exploitation blocks | Update masked PPO | Masked Q argmax | Q-guided, constrained |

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

Default Q training uses Adam at 0.001 and 32 batches per available head per fitting boundary. Batch size is at most 128. Mean squared error is applied to targets scaled by 10. The five per-head FIFO buffers keep at most 4,096 complete targets each. Per-episode uniform reservoir sampling keeps at most 12 decisions per head. Dense observations are stored in float16 in the buffer and converted to float32 for updates. Fit samples prioritize recent data by retention and can include earlier Combat versions. The resulting values estimate an evolving behavior policy's outcomes and can extrapolate poorly on rare actions. There is no incumbent promotion test, baseline-relative label, or PPO Reward distillation.

## Constructing a legal Shop exit

1. **Gold.** Spend on legal affordable deterministic options until exhausted. Rank them by predicted value in exploitation. The reroll decision also compares its Q to a predicted continuation when ending the gold stage. Apply at most one actual reroll per visit. The hold estimate is trained from observed gold-stage stops; comparison to a rare reroll state can require extrapolation. Random exploration selects uniformly among currently allowed expenditures, including an eligible reroll. Remaining gold can be below all prices, or the only available expenditure can be a reroll that was declined or reached its cap. All paid moves reduce gold.
2. **Stats.** Reset through the engine, sample a uniform weak composition of the available points, and spend every point through +10 and +1 engine actions. Exploitation evaluates up to 32 complete sampled compositions. The stat menu's ordinary exit refreshes stats and HP. No stat receives a prescribed share.
3. **Skills.** Select the ordered loadout one skill at a time. Use an unequipped learned skill as a temporary spare when swapping an already equipped skill between slots. If all acquired skills are already equipped, the engine offers no spare and the exact slot permutation cannot change legally. In that case each physical position has one feasible choice. Every unlocked slot is filled.
4. **Mana.** Forget old assigned uses, then repeatedly apply the chosen affordable Memorize action to the final loadout. Every cost is positive. Stop when the remaining mana is strictly below every equipped skill cost.

The bridge calls the same engine legality and mutation functions for shop edits, then calls the ordinary game action for leaving. Established legal sequences avoid repeated detached state copies. The action cap still counts each original edit, including menu moves. A partial configuration at the cap is a timeout. Completed shop exits require zero unused stat points and no affordable memorize action. An invariant failure aborts the worker with an error instead of applying a violating configuration. Optimization is sequential and limited by the sampled compositions and greedy allocation. There is no resource-use reward bonus or special treatment for a named skill.

## Execution, reporting and recovery

The initial budget is 100,000 episodes. Set a larger whole-block budget in a copied configuration to extend a run. Resume allows increasing the episode budget while retaining the rest of the configuration. The runtime uses 12 game slots over six Windows processes, CPU batched Combat inference, reused critic values, worker-local NumPy Q inference and CUDA optimization. Reward and complete Shop configurations are processed locally within a worker between Combat decisions. This avoids one IPC round trip per Shop menu action.

The runner atomically saves weights, optimizers, RNGs, bounded replay, worker states and SQLite watermarks, including before evaluation and after each 5,000-episode boundary. A checkpoint identity protects against pairing a database with a different run. Resume discards newer uncheckpointed SQLite rows. Use the configured disk reserve and keep the database and latest checkpoint together. Report aggregation reads committed records and prints progress before exiting. It includes floor reach, head losses and Q distributions, context-conditioned Reward statistics, purchases, loadout changes, resource constraints, Combat performance by loadout, timeout signatures, elapsed times and sampled resources. Repeated timeout snapshots are observational signatures and can miss hidden game state.

Run these from the project root using the existing Python 3.12 CUDA virtual environment:

- [Start training](../run_constrained_shop_rl.bat)
- [Resume training](../resume_constrained_shop_rl.bat)
- [Generate report](../report_constrained_shop_rl.bat)
- [Run minimal verification](../validate_constrained_shop_rl.bat)
- [Configuration](../constrained_rl/training.json)

The default directory is `data/constrained_shop_rl`. An explicit `--stop-at` selects a whole boundary. `--output` selects a separate run location. `--reference` overrides the trusted historical checkpoint for the no-edit control. The launchers require no prompts. Raw data and checkpoints stay local.

## Validation

The bounded CUDA fixture ran 60 episodes in three 20-episode segments, from random initialization. It reproduced **13.390625 mean floor over the original 128 no-edit reference seeds**, exercised both learners and differentiated their frozen periods by checkpoint tensors. It resumed using both optimizer states and removed a deliberately inserted SQLite tail beyond the checkpoint watermark. Twenty funded shop fixtures checked full stat and mana allocation, legal spending, and actual reroll RNG movement only when a reroll occurred. A separate test verifies that all five Q outputs can be updated and the worker's float32 inference agrees with PyTorch. This is a lifecycle and rule check. The 100,000-episode training and its performance comparison remain for the local run.

The subsequent encoding-only check compares slot and offer vectors with Phase 3B, tests partial Shop slots, and checks batched legal candidate scores against explicit PyTorch evaluation. No training episodes were run for this encoding revision.
