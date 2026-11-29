# Final analysis protocol

The million-episode Phase 3C run is complete. This protocol documents the analysis used for the published fixed-panel results. The preliminary Phase 3C cohort is excluded from final performance claims. [Final results and figures](../constrained_shop_rl_1m/README.md)

## Run the analysis

Use the project's Python 3.12 virtual environment from the repository root. The separate requirements file records the verified versions of NumPy, pandas, SciPy, Matplotlib and scikit-learn. The core report uses the first four. Scikit-learn is available for follow-up conditional models. These dependencies leave the training PyTorch and CUDA installation intact.

```powershell
.\.venv\Scripts\python.exe -m pip install -r analysis/requirements.txt
.\.venv\Scripts\python.exe analysis/final_analysis.py --hybrid-db data/constrained_shop_rl_1m/training.sqlite3 --ppo-db data/combat_reward_rl_optimized/training.sqlite3 --output data/final_phase3c_analysis
```

Run once training has finished and the final fixed evaluation has been committed. The default selects the 1,000,000-episode checkpoints and requires all 128 seed pairs per policy. The hybrid database supplies the no-edit reference by default. Use `--reference-db` for a separate SQLite file with that reference split, and `--step`, `--ppo-step` or `--episodes` for other panels. Inputs are opened in read-only mode, and the report writes to a new directory. It requires neither the simulator nor a checkpoint load. It performs data analysis only.

The inputs use the project's `episodes` and hybrid `updates` schema. The PPO database provides the final `eval` and `random` splits. The hybrid database provides its final `eval`, `reference_no_edit` at step 0, historical `eval_pre_q` panels and training telemetry. Descriptive statistics for the separate million-game historical Uniform Random cohort remain in its archived report. [Historical million-episode baseline](../baseline_random_1m_results.md) · [Phase 3B-2 data](../combat_rl_1m/training_report.md) · [Phase 3C run design](../constrained_shop_rl.md)

## Estimands and inference

- Furthest floor is the maximum observed during each episode. Reaching floor 100 and clearing are separate outcomes. Fixed-panel timeouts retain their observed furthest floor and count as runs without a clear. They can censor the floor an episode might eventually have reached. Report sample size, mean, median, sample standard deviation, 5th/25th/75th/95th percentiles, maximum, clear fraction, timeout fraction and empirical floor reach. The empirical curve uses all recorded outcomes.
- Pair policies on the exact `(game_seed, policy_seed)` set. Missing, duplicate and mismatched evaluation seeds are errors. Match simulator revision, game initialization and termination policy when producing the inputs. The archived fixed panel uses a 10,000-action cap. Result files cannot establish protocol equivalence when external cohorts lack configuration metadata.
- For each policy contrast report the paired mean floor difference, relative gain against the reference mean, and wins, ties and losses. The paired standardized effect size is the mean difference divided by the sample standard deviation of differences. It is undefined when that standard deviation is zero. Use 20,000 seeded resamples of matched pairs for 95% percentile intervals and 20,000 within-pair random swaps for a two-sided sign-flip test of the mean. The randomization test assumes label exchangeability within pairs under the null. Use Holm adjustment over the six pairwise tests. Intervals are pointwise.
- Clear-rate intervals are two-sided 95% Clopper–Pearson exact binomial intervals. Zero observed clears still leave a nonzero upper confidence limit. Treat these as uncertainty summaries under a binomial sampling model.
- Checkpoint scores reuse a single fixed panel. Differences across checkpoints are descriptive and can favor choices tuned to those seeds. Final generalization requires a new seed panel selected before inspecting its outcomes, evaluated once after selecting the checkpoint, with the same start and stop rules across policies. The analysis program can consume separate compatible databases for that panel when available. Measurements are simulator results until evaluated in Steam.

## Learning dynamics and policy behavior

| Question | Output and interpretation |
|---|---|
| Did floor reach improve? | `learning_curve.csv` uses fixed panels. `training_by_mode.csv` gives floor and outcome counts by warmup, exploration and exploitation block, separately from evaluation. Compare the 990,000, 995,000 and 1,000,000 panels for final adaptation. Block comparisons reflect policy, sampling and training-time changes together. |
| Did updating Q change controlled outcomes? | `q_update_comparison.csv` compares matched pre/post-Q panels at boundaries that recorded both. The last 10,000 episodes keep Q fixed. |
| What does replay retain? | `replay.csv` contains head and partition occupancy, age groups, outcome and action distributions, and recorded sampled absolute-error bins. Inspect training loss alongside these snapshots. Stat action distributions and some diagnostics are unavailable in older runs. |
| How does Reward depend on state? | `reward_context.csv` provides decision counts and rates by HP decile, gold bucket, stat drift and distance to shop. The joint bucket cross-tabulates all four on evaluation decisions. Inspect its denominator before drawing conclusions. Legal Q estimates have their own counts, means and standard deviations. |
| Do selected Q estimates track outcomes? | `q_outcomes.csv` links the selected Q band counts to episode final floor, clears and timeouts. These are decision-weighted associations. The telemetry has no per-decision floor paired with each selected estimate, which is required for direct calibration to remaining utility outside the sampled replay error diagnostics. |
| How are characters built at shops? | `shop_visits.csv`, `shop_slots.csv` and `shop_purchases.csv` give spend rates, stats, mana, memorized uses, costs, minimum-mana violations and purchases. `shop_skills.csv` reports equip rates conditional on already having learned a skill at exit. `shop_followthrough.csv` groups later floors by exit floor and loadout. `shop_floor_reach.csv` shows post-shop reach among exits. The first floor after the shop typically follows immediately from leaving. |

Shop analyses condition on entering or exiting the relevant shop when those data exist. Comparisons across builds reflect selection into the shop and other build and episode differences. Sparse loadouts and joint reward contexts require counts alongside rates. The recorded associations cannot identify causal effects.

## Figure captions

| Figure | Caption |
|---|---|
| `learning_curve.png` | Mean furthest floor across training blocks and fixed evaluations. The three matched references are horizontal lines. Pre-Q evaluations appear as points where available. |
| `floor_reach.png` | Empirical probability of reaching each floor on the matched panel, including censored timeouts at their observed depth. |
| `paired_comparison.png` | Hybrid minus reference mean floor on shared seeds, with pointwise 95% bootstrap intervals. |
| `reward_selection.png` | Share of all selected rewards on the selected fixed evaluation panel. |
| `conditional_reward.png` | Reward choices by HP decile at decision. Joint and other conditional counts are in the table. |
| `shop_stats.png` | Distribution of base stats across recorded shop exits. |
| `shop_skills.png` | Learned and equipped counts for the 15 most frequently learned skills at shop exits. The table holds the complete list and conditional rates. |
| `shop_mana.png` | Used and remaining mana distributions at recorded exits. Per-slot allocation and violations are reported in the tables. |
| `replay.png` | Buffer occupancy by head and partition and sampled absolute-error counts at the last recorded diagnostic boundary. |

Figures requiring shop, reward or replay records are generated when the selected data contain them. The [worker comparison](benchmark_workers.png) uses the archived [source table](benchmark_workers.csv) and can be rebuilt with `python analysis/plot_benchmarks.py`. It compares only the standalone and synthetic step workloads. The measured PPO episode and game-action rates are in the [training performance report](../combat_reward_performance.md).
