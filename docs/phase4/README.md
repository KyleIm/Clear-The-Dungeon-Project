# Phase 4 · Final research analysis

## Three-policy comparison

| Phase | Historical mean / median | Max | Reached floor 50 | Reached floor 100 | Clears | Timeouts |
|---|---:|---:|---:|---:|---:|---:|
| 3A · Uniform random | 3.527 / 3 | 27 | 0 | 0 | 0 | 87 |
| 3B · PPO, uniform shop | 11.003 / 11 | 51 | 1 | 0 | 0 | 90 |
| 3C · Hybrid PPO and Q-value | 9.841 / 10 | 100 | 1,636 | 5 | 2 | 126 |

Each historical cohort contains one million episodes. The 3B and 3C policies changed during collection. The separate fixed-panel comparison measures the final checkpoints and the matching random reference on identical game and policy seed pairs.

| Candidate vs reference | Mean floor difference | Relative gain | 95% paired bootstrap interval | Win / tie / loss | Paired effect size | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| 3B vs 3A | +7.805 | +222.5% | +7.047 to +8.563 | 114 / 7 / 7 | 1.769 | 0.00015 |
| 3C vs 3A | +6.180 | +176.2% | +5.180 to +7.219 | 108 / 5 / 15 | 1.050 | 0.00015 |
| 3C vs 3B | −1.625 | −14.4% | −2.648 to −0.578 | 34 / 12 / 82 | −0.271 | 0.00225 |

Both analyses retain a timeout's recorded maximum floor and count it as a non-clear. The final fixed panels had zero timeouts and zero clears. Each exact 95% binomial interval for the 128-seed clear rate is 0–2.84%. The paired analysis used 20,000 bootstrap draws and 20,000 sign-flip permutations with seed 42, and Holm correction over three contrasts. The effect size divides the mean paired difference by the sample standard deviation of differences. The evaluation seeds were reused throughout training. The intervals and tests describe this common evaluation design and do not establish out-of-panel performance.

The historical training time for Phase 3B is 15,118.51 s and for Phase 3C is 10,734.53 s, excluding evaluation. Their measured collection and optimization rates were 66.1 and 93.2 episodes/s, or 5,918 and 8,551 engine actions/s. The Phase 3A database stores 3,564.55 **summed per-episode seconds** across workers. The corresponding 280.5 episodes and 5,086 actions per summed episode-second describe per-episode processing, with parallel wall-clock throughput unavailable from those rows. [Historical statistics and quantiles](historical.csv) · [Fixed-panel statistics](evaluation.csv) · [Paired inference](paired.csv) · [Historical reach](reach.csv) · [Fixed-panel per-floor reach](evaluation_reach.csv)

![Historical floor reach](reach.png)

![Historical floor reach on a logarithmic scale](reach_log.png)

Zero reach estimates are omitted on the logarithmic axis.

![Mean, median and maximum floor](floor_summary.png)

![Fixed-panel learning curves](learning.png)

## Learning dynamics and policy behavior

Phase 3C alternated 5,000-episode exploration and exploitation blocks. Across 100 matched pre/post Q-fit panels, the mean floor improved in 47 and declined in 53, with an average within-boundary difference of +0.036 floors. During the final 10,000 episodes, the Q weights stayed fixed while Combat PPO continued. Fixed-panel mean floor moved from 9.93 to 10.49 and then 9.69. Each of Reward, Gold, Stat, Skill and Mana filled its 49,152-record recent buffer and 16,384-record high-information archive. Archive sampling preserves rare and surprising examples collected under older policies, so its distribution can differ from current play. [Q-fit panels and replay diagnostics](../constrained_shop_rl_1m/README.md)

Final evaluation Potion selections fell from 86.59% in Phase 3B to 63.49% in Phase 3C, while Phase 3C selected Exchange 27.16%, Gold 5.13%, Initialize 3.78% and Stat 0.45%. The two policies saw different states. The Phase 3C tables stratify its Reward selections by HP, gold, distance to shop and stat drift. In its highest HP decile, Potion accounted for 109/186 decisions. [Phase 3B reward statistics](../combat_rl_1m/training_report.md) · [Phase 3C conditional Reward tables](../constrained_shop_rl_1m/reward_context.csv)

At floor 10, Phase 3A, 3B and 3C exits averaged 128.53, 128.78 and 0 unused stat points. Mean remaining mana was 83.12, 80.82 and 0.88, with 1.89, 1.76 and 0 zero-use slots per exit. Mean gold spent was 1,044, 37 and 955. Gold on entry also differed substantially. Differences condition on reaching the shop and describe builds under different policies. [Shop policy means](shop_policy_means.csv) · [Dragon cases and Ella routes](../phase3c_dragon_cases.md)

## Data extraction and modeling

The analysis uses archived SQLite opened read-only. SQL aggregates floor and outcome for all three million-episode runs. Build analysis parses selected JSON payloads in batches of 256. For Phase 3A it reads the existing replay export in chunks of 4,096 rows. That export covers the historical episodes that reached floor 11 and was verified against the source episode database. For 3B and 3C, the script systematically samples one completion position out of 20 across the entire run (episode number modulo 20 equals seven). The supervised target is reaching floor 20 after leaving shop 10, or floor 30 after leaving shop 20. Shop floors are modeled separately.

| Phase | Floor 10 exits | Floor 20 exits | Main stats available |
|---|---:|---:|---|
| 3A | 14,120 | 22 | Yes |
| 3B | 32,688 | 442 | No |
| 3C | 16,975 | 2,383 | Yes |

Phase 3B logged skills and resource allocation, but its shop snapshots omit main stats. It contributes to resource summaries and the shared-feature clustering sensitivity analysis. Main-stat prediction and full-build clustering use 3A and 3C. Comparable ACC, EVA and DR were unavailable. Pooling policy cohorts can reveal policy differences, including differences in how resources are allocated and in the subsequent Combat policy. The temporal test provides a within-3C comparison. Timeouts reached after a sampled exit follow the observed-depth label. There was one such observation at each floor among the supervised inputs, so the report retains them.

### Supervised model design

A uses base HP, ATK, DEF and SPD. B adds unused stat points, maximum, used and remaining mana, entry and exit gold, gold spent, number of equipped slots and number of zero-use slots. C adds equipped indicators by skill, Memorize count, the fraction of maximum mana allocated per skill and skill-category counts. Absent skills contribute zeros. Features are determined at the exit. Phase, final depth and outcome are kept out of model inputs.

A seeded stratified five-way group split reserves one fold for test. Three-way stratified group cross-validation runs on the training fold only. Group keys are phase and episode identifier. The temporal test holds out the last 200,000 Phase 3C completion positions at floor 10. Scaling is fitted within each training split in a scikit-learn pipeline. The classifiers are a prior DummyClassifier, LogisticRegression with up to 500 iterations, and an 80-tree RandomForestClassifier with maximum depth 13 and minimum leaf size eight. Balanced accuracy and confusion matrices use a 0.5 probability threshold. Held-out forest permutation importance uses up to 2,000 examples and three repeats. Logistic coefficients are scaled associations and can share signal among correlated columns. [All metrics, confusion matrices and ablations](models.csv) · [Logistic coefficients](coefficients.csv) · [Permutation importance](importance.csv)

| Floor-10 holdout | Best full-feature model | ROC-AUC | Average precision | Balanced accuracy | Brier |
|---|---|---:|---:|---:|---:|
| Pooled, 6,219 exits | Random forest | 0.897 | 0.440 | 0.508 | 0.074 |
| Late Phase 3C, 3,371 exits | Random forest | 0.801 | 0.483 | 0.514 | 0.144 |
| Pooled prior reference | Dummy | 0.500 | 0.109 | 0.500 | 0.097 |
| Late Phase 3C prior reference | Dummy | 0.500 | 0.221 | 0.500 | 0.173 |

The pooled forest ROC-AUC increased from 0.863 with stats to 0.871 with resources and 0.897 with skills. The temporal sequence was 0.736, 0.739 and 0.801. Full-feature logistic regression reached 0.892 and 0.789 respectively and gave better balanced accuracy at the default threshold (0.592 and 0.555). Ranking performance is stronger than classification at the default threshold. At floor 20, the full-feature forest gave 0.709 ROC-AUC and 0.579 average precision on 481 held-out exits. Only 22 Phase 3A exits contributed to the entire floor-20 analysis.

The largest held-out forest permutation drops among main stats were HP (0.0205), SPD (0.0175), DEF (0.0068) and ATK (0.0011). Unused stat points and remaining mana also ranked highly. Individual importance can be diluted across encodings of the same skill. These predictive associations do not identify optimal allocation or causal effects.

![Held-out ROC and precision–recall curves](classifier_curves.png)

![Main stat, resource and skill feature ablations](ablation.png)

![Held-out permutation importance](importance.png)

### Unsupervised build clustering

At floor 10, standardization and division by each group's square-root width limit dominance by the many skill columns. MiniBatchKMeans evaluates 2–7 clusters with five initializations, batch size 1,024 and seed 42. The highest silhouette on a reproducible sample of up to 2,500 exits determines k. PCA projects the same input features into two dimensions for visualization. Phase and outcomes enter only after fitting. Cluster profiles report sample counts, mean stats and resources, equipped, use and mana summaries, and subsequent mean floor and floor-20 reach.

The full-build model selected two clusters (silhouette 0.252; PCA axes explained 20.8% and 10.3%). One contained 4,769 exits with mean 374 unused stat points and 116 remaining mana, and accounted for 33.8% of Phase 3A exits. Its mean final floor was 11.00, with zero floor-20 reaches. The other contained 26,326 exits with mean 1.15 unused points and 24.21 remaining mana. It contained all sampled Phase 3C builds and 66.2% of Phase 3A builds, with mean final floor 14.47 and 12.8% reaching 20. Its mean HP/ATK/DEF/SPD was 122/96/112/68. Wolf Fang and Thunder were the two most commonly equipped skills in both clusters. The strongest split concerns resource use.

Using shared resources and skills across all phases selected three clusters (silhouette 0.222). The near-empty-mana-allocation cluster (mean 166 remaining) contained 41.6% of 3A and 48.2% of 3B and no sampled 3C exits. The high-mana-use cluster (mean 1.59 remaining) contained 44.8%, 51.6% and 87.1%, respectively. Its floor-20 reach was 12.1%, versus 0.3% in the low-use cluster and 10.4% in the third cluster. The third cluster spent the most gold on average (3,900). These modest silhouette scores and overlapping skills support broad resource-use profiles. Fine-grained combat archetypes and skill synergies remain unresolved. [Shared PCA](shared/pca.png) · [Shared cluster plots](shared/cluster_results.png)

![PCA colored by cluster and by phase](pca.png)

![Silhouette, phase mix and subsequent floor 20 reach](cluster_results.png)

![Cluster stat and resource means in standardized units](cluster_heatmap.png)

[Full cluster profiles](cluster_profiles.csv) · [Full-model silhouette](silhouette.csv) · [Shared-feature clustering](shared/cluster_profiles.csv) · [Shared phase mix](shared/cluster_phase_share.csv)

## Reproduce locally

Use the project Python 3.12 virtual environment with the pinned [analysis packages](../../analysis/requirements.txt). The script uses Python sqlite3, NumPy, pandas, SciPy, Matplotlib and scikit-learn. The run reads completed local artifacts from the repository `data/` folder. It writes into a fresh directory and runs without launching the simulator or loading a checkpoint.

```powershell
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='3'
.\.venv\Scripts\python.exe analysis/phase4.py --output data/phase4_final
.\.venv\Scripts\python.exe analysis/phase4.py --shared-only --output data/phase4_shared
```

The script expects the archived baseline SQLite, 3B and 3C training databases, the existing floor-reaching replay export `data/shop_exit_replay/shops.csv`, and `data/skills.json`. Rebuilding the replay export requires the original Phase 3A dataset and the existing [replay program](../shop_exit_replay/report.md). Published outputs are aggregate tables and plots.
