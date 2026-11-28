"""Read completed episode telemetry and write an independent research report."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

RANDOM = "Uniform random"
PPO = "PPO + random shop"
NO_EDIT = "PPO + no-edit shop"
HYBRID = "Hybrid PPO + constrained Q"
FLOORS = np.arange(1, 101)


def read(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def panel(db, split, step, expected):
    frame = pd.read_sql_query(
        "SELECT game_seed,policy_seed,floor,outcome FROM episodes WHERE split=? AND step=?",
        db, params=(split, step),
    )
    if (len(frame) != expected or frame[["game_seed", "policy_seed"]].isna().any().any()
            or frame.game_seed.duplicated().any() or not frame.floor.between(1, 100).all()):
        raise ValueError(f"Invalid panel {split} at {step}. Expected {expected} distinct game seeds.")
    if not frame.outcome.isin(["cleared", "game_over", "timeout"]).all():
        raise ValueError(f"Unrecognized evaluation outcome in {split} at {step}")
    frame[["game_seed", "policy_seed"]] = frame[["game_seed", "policy_seed"]].astype(str)
    return frame.set_index(["game_seed", "policy_seed"]).sort_index()


def describe(frame):
    floor = frame.floor
    clears = int(frame.outcome.eq("cleared").sum())
    interval = binomtest(clears, len(frame)).proportion_ci(method="exact")
    return dict(episodes=len(frame), mean=floor.mean(), median=floor.median(), sd=floor.std(),
                q05=floor.quantile(.05), q25=floor.quantile(.25), q75=floor.quantile(.75),
                q95=floor.quantile(.95), maximum=floor.max(), clears=clears,
                clear_rate=clears/len(frame), clear_ci_low=interval.low, clear_ci_high=interval.high,
                timeout_rate=frame.outcome.eq("timeout").mean())


def compare(candidate, reference, draws, rng):
    if not candidate.index.equals(reference.index):
        raise ValueError("Evaluation game and policy seed panels differ. Pairing requires identical sets.")
    diff = (candidate.floor - reference.floor).to_numpy()
    rng_rows = rng.integers(len(diff), size=(draws, len(diff)))
    low, high = np.quantile(diff[rng_rows].mean(axis=1), [.025, .975])
    observed = diff.sum()
    signs = rng.integers(0, 2, size=(draws, len(diff)), dtype=np.int8) * 2 - 1
    p = (1 + np.count_nonzero(np.abs(signs @ diff) >= abs(observed))) / (draws + 1)
    return dict(pairs=len(diff), win=int((diff > 0).sum()), tie=int((diff == 0).sum()),
                loss=int((diff < 0).sum()), delta=diff.mean(),
                relative_gain=diff.mean()/reference.floor.mean(),
                ci_low=low, ci_high=high, permutation_p=p,
                paired_dz=diff.mean()/diff.std(ddof=1) if diff.std(ddof=1) else np.nan)


def evaluation_curves(db, expected, step):
    rows = db.execute("SELECT DISTINCT step FROM episodes WHERE split='eval' AND step<=? ORDER BY step", (step,))
    steps = [step for (step,) in rows]
    return pd.DataFrame([dict(step=step, **describe(panel(db, "eval", step, expected)))
                         for step in steps])


def episodes_by_mode(db, step):
    rows = db.execute("""
        SELECT json_extract(payload,'$.segment'), json_extract(payload,'$.mode'), floor, outcome, COUNT(*)
        FROM episodes WHERE split='train' AND step<=? GROUP BY 1,2,3,4 ORDER BY 1
    """, (step,))
    return pd.DataFrame(rows, columns=["step", "mode", "floor", "outcome", "episodes"])


def q_updates(db, expected, step):
    boundaries = db.execute("SELECT DISTINCT step FROM episodes WHERE split='eval_pre_q' AND step<=?",
                            (step,))
    rows = []
    for (boundary,) in boundaries:
        before = panel(db, "eval_pre_q", boundary, expected)
        after = panel(db, "eval", boundary, expected)
        if not before.index.equals(after.index):
            raise ValueError(f"Pre/post-Q seeds differ at {boundary}")
        delta = after.floor - before.floor
        rows.append((boundary, len(delta), before.floor.mean(), after.floor.mean(), delta.mean(),
                     (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum()))
    return pd.DataFrame(rows, columns=["step", "pairs", "before", "after", "delta", "win", "tie", "loss"])


def update_metrics(db, step):
    replay, losses = [], []
    for boundary, payload in db.execute("SELECT step,payload FROM updates WHERE step<=?", (step,)):
        row = json.loads(payload)
        for name, value in row.items():
            if name.endswith("_loss") or name.startswith("loss_"):
                losses.append((boundary, row["kind"], name, value))
        for head, partitions in row.get("replay_diagnostics", {}).items():
            for partition, stats in partitions.items():
                for dimension in ("outcomes", "progress", "episode_blocks", "actions", "absolute_error_sample"):
                    for value, count in stats.get(dimension, {}).items():
                        replay.append((boundary, head, partition, dimension, value, count))
                for dimension in ("count", "capacity", "compressed_bytes"):
                    replay.append((boundary, head, partition, dimension, "total", stats[dimension]))
    return (pd.DataFrame(replay, columns=["step", "head", "partition", "dimension", "value", "count"]),
            pd.DataFrame(losses, columns=["step", "kind", "metric", "loss"]))


def policy_details(db, step):
    contexts, q_relationship = defaultdict(Counter), defaultdict(Counter)
    visits, slots, purchases = [], [], Counter()
    skill_exposures = Counter()
    for (payload,) in db.execute("SELECT payload FROM episodes WHERE split='eval' AND step=?", (step,)):
        row = json.loads(payload)
        final = row["floor"]
        for axis, bucket, action, counts in row.get("reward_context", []):
            contexts[axis, bucket, action].update(counts)
        for head, bands in row.get("q_bands", {}).items():
            for band, count in bands.items():
                q_relationship[head, int(band)].update(
                    decisions=count, final_floor_sum=count*final,
                    clears=count*int(row["outcome"] == "cleared"),
                    timeouts=count*int(row["outcome"] == "timeout"))
        for visit in row.get("shop_exits", []):
            shop_floor = visit["floor"]
            loadout = " / ".join(slot["skill"] for slot in visit["slots"])
            mana = sum(slot["uses"] * slot["mana_cost"] for slot in visit["slots"])
            visits.append(dict(shop_floor=shop_floor, final_floor=final, outcome=row["outcome"],
                               loadout=loadout, entry_gold=visit["entry_gold"], exit_gold=visit["exit_gold"],
                               gold_spent=visit["gold_spent"], unused_stats=visit["unused_stat_points"],
                               max_mana=visit["max_mana"], remaining_mana=visit["remaining_mana"],
                               used_mana=mana, min_mana_violations=visit.get("minimum_mana_violations"),
                               **visit["stats"]))
            equipped = {slot["skill"] for slot in visit["slots"]}
            for skill in set(visit["learned"]):
                skill_exposures[shop_floor, skill, "learned"] += 1
                skill_exposures[shop_floor, skill, "equipped"] += skill in equipped
            for slot in visit["slots"]:
                slots.append(dict(shop_floor=shop_floor, final_floor=final, **slot,
                                  mana=slot["uses"]*slot["mana_cost"]))
            for item, count in visit["purchases"].items():
                purchases[shop_floor, item] += count
    rewards = []
    for (axis, bucket, action), c in sorted(contexts.items()):
        n = c["q_count"]
        rewards.append((axis, bucket, action, c["random"], c["greedy"], n,
                        c["q_sum"]/n if n else np.nan,
                        max(0, c["q_square"]/n - (c["q_sum"]/n)**2)**.5 if n else np.nan))
    skills = [(floor, skill, n, skill_exposures[floor, skill, "equipped"])
              for (floor, skill, kind), n in sorted(skill_exposures.items()) if kind == "learned"]
    result = {
        "reward_context": pd.DataFrame(rewards, columns=[
            "axis", "bucket", "reward", "random", "greedy", "q_count", "q_mean", "q_sd"]),
        "q_outcomes": pd.DataFrame(((head, band, c["decisions"], c["final_floor_sum"]/c["decisions"],
                                     c["clears"], c["timeouts"])
                                    for (head, band), c in sorted(q_relationship.items())),
                                   columns=["head", "q_floor_band", "decisions", "mean_episode_final_floor",
                                            "clear_decisions", "timeout_decisions"]),
        "shop_visits": pd.DataFrame(visits),
        "shop_slots": pd.DataFrame(slots),
        "shop_skills": pd.DataFrame(skills, columns=["shop_floor", "skill", "learned", "equipped"]),
        "shop_purchases": pd.DataFrame(((f, k, n) for (f, k), n in sorted(purchases.items())),
                                       columns=["shop_floor", "purchase", "count"]),
    }
    reward = result["reward_context"]
    reward["selected"] = reward.random + reward.greedy
    n = reward.groupby(["axis", "bucket"]).selected.transform("sum")
    reward["selection_rate"] = reward.selected.div(n.where(n > 0))
    skill = result["shop_skills"]
    skill["p_equipped_given_learned"] = skill.equipped / skill.learned
    if visits:
        v = result["shop_visits"]
        v["gold_spend_rate"] = v.gold_spent.div(v.entry_gold.where(v.entry_gold > 0))
        v["zero_unspent_stats"] = v.unused_stats.eq(0)
        v["floor_gain_after_shop"] = v.final_floor - v.shop_floor
        result["shop_followthrough"] = (
            v.groupby(["shop_floor", "loadout"], as_index=False)
            .agg(exits=("final_floor", "size"), mean_final_floor=("final_floor", "mean"),
                 mean_floor_gain=("floor_gain_after_shop", "mean")))
        result["shop_floor_reach"] = pd.DataFrame(
            (floor, target, group.final_floor.ge(target).sum(), len(group))
            for floor, group in v.groupby("shop_floor") for target in range(int(floor)+1, 101)
        ).set_axis(["shop_floor", "target_floor", "reached", "exits"], axis=1)
    return result


def holm(values):
    ranked = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[ranked] = np.minimum(1, np.maximum.accumulate(
        np.asarray(values)[ranked] * (len(values) - np.arange(len(values)))))
    return adjusted


def finish_figure(fig, output, filename):
    fig.savefig(output / filename, dpi=140, bbox_inches="tight")
    plt.close(fig)


def figures(output, summaries, paired, reach, curve, phases, before_after, detail, replay):
    fig, ax = plt.subplots()
    for policy, group in reach.groupby("policy", sort=False):
        ax.step(group.floor, group.probability, where="post", label=policy)
    ax.set(title="Empirical floor reach on the fixed seed panel", xlabel="Floor", ylabel="Probability")
    ax.legend(fontsize=8)
    finish_figure(fig, output, "floor_reach.png")

    primary = paired[paired.candidate.eq(HYBRID)]
    fig, ax = plt.subplots()
    ax.hlines(primary.reference, primary.ci_low, primary.ci_high)
    ax.scatter(primary.delta, primary.reference)
    ax.axvline(0, color="grey", linestyle=":")
    ax.set(title="Paired mean differences with 95% bootstrap intervals", xlabel="Floors gained by hybrid policy")
    finish_figure(fig, output, "paired_comparison.png")

    fig, ax = plt.subplots()
    ax.plot(curve.step, curve["mean"], label="Fixed evaluation panel")
    if not phases.empty:
        by_mode = phases.groupby(["step", "mode"])[["episodes", "floor_sum"]].sum().reset_index()
        for mode, group in by_mode.groupby("mode"):
            ax.scatter(group.step, group.floor_sum / group.episodes, s=8, label=f"Training / {mode}")
    if not before_after.empty:
        ax.scatter(before_after.step, before_after.before, s=7, label="Before Q update")
    for policy, values in summaries.items():
        if policy != HYBRID:
            ax.axhline(values["mean"], linestyle="--", label=policy)
    ax.set(title="Hybrid learning curve", xlabel="Completed training episodes", ylabel="Mean furthest floor")
    ax.legend(fontsize=8)
    finish_figure(fig, output, "learning_curve.png")

    reward = detail["reward_context"]
    if not reward.empty:
        fig, ax = plt.subplots()
        reward[reward.axis.eq("overall")].set_index("reward").selection_rate.plot.bar(ax=ax)
        ax.set(title="Reward selection distribution", ylabel="Selection share", xlabel="Reward")
        finish_figure(fig, output, "reward_selection.png")
        hp = reward[reward.axis.eq("hp")].pivot(index="bucket", columns="reward", values="selection_rate").fillna(0)
        if not hp.empty:
            fig, ax = plt.subplots()
            hp.plot.bar(stacked=True, ax=ax)
            ax.set(title="Reward selection by HP at decision", xlabel="HP decile (0 = lowest)", ylabel="Selection share")
            finish_figure(fig, output, "conditional_reward.png")

    shop = detail["shop_visits"]
    if not shop.empty:
        stats = [column for column in ("attack", "defense", "hp", "speed") if column in shop]
        if stats:
            fig, ax = plt.subplots()
            shop[stats].boxplot(ax=ax, showfliers=False)
            ax.set(title="Shop exit base stats", ylabel="Base stat value")
            finish_figure(fig, output, "shop_stats.png")
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, field in zip(axes, ("used_mana", "remaining_mana")):
            ax.hist(shop[field])
            ax.set(xlabel=field.replace("_", " ").capitalize(), ylabel="Shop exits")
        fig.suptitle("Mana allocation at shop exit")
        finish_figure(fig, output, "shop_mana.png")
        skill = detail["shop_skills"].groupby("skill")[["learned", "equipped"]].sum()
        if not skill.empty:
            fig, ax = plt.subplots()
            skill.nlargest(15, "learned").sort_values("learned").plot.barh(ax=ax)
            ax.set(title="Most commonly learned skills at evaluated shop exits", xlabel="Shop exits")
            finish_figure(fig, output, "shop_skills.png")
    if not replay.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        occupancy = replay[replay.dimension.eq("count")]
        for (head, part), group in occupancy.groupby(["head", "partition"]):
            axes[0].plot(group.step, group["count"], label=f"{head} / {part}")
        if axes[0].lines:
            axes[0].legend(fontsize=6)
        axes[0].set(title="Replay occupancy", xlabel="Completed training episodes", ylabel="Records")
        errors = replay[replay.dimension.eq("absolute_error_sample")]
        if not errors.empty:
            for part, group in errors[errors.step.eq(errors.step.max())].groupby("partition"):
                ordered = group.assign(value=group.value.astype(float)).groupby("value")["count"].sum()
                axes[1].step(ordered.index, ordered, where="mid", label=part)
            axes[1].legend(fontsize=8)
        axes[1].set(title="Last available replay error sample", xlabel="Absolute error bin", ylabel="Records")
        finish_figure(fig, output, "replay.png")


def analyze(hybrid_path, ppo_path, output, *, step, ppo_step, episodes, draws, seed, reference_path=None):
    if output.resolve() in {p.parent.resolve() for p in (hybrid_path, ppo_path, reference_path) if p}:
        raise ValueError("Choose a separate report output directory")
    with read(hybrid_path) as hybrid, read(ppo_path) as ppo, read(reference_path or hybrid_path) as ref:
        panels = {
            RANDOM: panel(ppo, "random", ppo_step, episodes),
            PPO: panel(ppo, "eval", ppo_step, episodes),
            NO_EDIT: panel(ref, "reference_no_edit", 0, episodes),
            HYBRID: panel(hybrid, "eval", step, episodes),
        }
        curve = evaluation_curves(hybrid, episodes, step)
        phases = episodes_by_mode(hybrid, step)
        phases["floor_sum"] = phases.floor * phases.episodes
        before_after = q_updates(hybrid, episodes, step)
        replay, losses = update_metrics(hybrid, step)
        detail = policy_details(hybrid, step)

    rng = np.random.default_rng(seed)
    comparisons = []
    for reference, candidate in combinations(panels, 2):
        comparisons.append(dict(candidate=candidate, reference=reference,
                                **compare(panels[candidate], panels[reference], draws, rng)))
    paired = pd.DataFrame(comparisons)
    paired["holm_p"] = holm(paired.permutation_p)
    summaries = {policy: describe(frame) for policy, frame in panels.items()}
    reach = pd.DataFrame((policy, floor, frame.floor.ge(floor).mean())
                         for policy, frame in panels.items() for floor in FLOORS)
    reach.columns = ["policy", "floor", "probability"]
    tables = dict(summary=pd.DataFrame.from_dict(summaries, orient="index").rename_axis("policy").reset_index(),
                  paired=paired, floor_reach=reach, learning_curve=curve, training_by_mode=phases,
                  q_update_comparison=before_after, replay=replay, losses=losses, **detail)
    output.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    figures(output, summaries, paired, reach, curve, phases, before_after, detail, replay)

    lines = ["# Matched simulator evaluation", "",
             f"Hybrid checkpoint at {step:,} training episodes. Each policy used {episodes} matched seed pairs.",
             "", "| Policy | Mean floor | Median | Max | Clears | 95% clear interval | Timeout rate |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in summaries.items():
        lines.append(f"| {name} | {s['mean']:.3f} | {s['median']:g} | {s['maximum']} | "
                     f"{s['clears']} | {s['clear_ci_low']:.2%}–{s['clear_ci_high']:.2%} | {s['timeout_rate']:.2%} |")
    lines.extend(["", "## Paired differences", "",
                  "| Candidate | Reference | Win / tie / loss | Floor gain | Relative gain | 95% CI | Holm p |",
                  "|---|---|---:|---:|---:|---|---:|"])
    for r in paired.itertuples():
        lines.append(f"| {r.candidate} | {r.reference} | {r.win} / {r.tie} / {r.loss} | "
                     f"{r.delta:+.3f} | {r.relative_gain:+.1%} | [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.holm_p:.4g} |")
    lines.extend(["", f"Paired bootstrap and sign-flip tests used {draws:,} draws each, with RNG seed {seed}.",
                  "The fixed panel was reused throughout training. Confirm generalization on an independent panel.",
                  "Timeouts retain the furthest floor observed and count as episodes without a clear.",
                  "Shop associations condition on surviving to a shop exit. Q outcome bands group decisions by "
                  "logged predicted remaining utility and join to episode final floor within that episode.",
                  "", "## Tables and figures", ""])
    lines.extend(f"- [{name.replace('_', ' ').title()}]({name}.csv)" for name in tables)
    lines.extend(f"- [{p.stem.replace('_', ' ').title()}]({p.name})" for p in sorted(output.glob("*.png")))
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid-db", type=Path, required=True)
    parser.add_argument("--ppo-db", type=Path, required=True)
    parser.add_argument("--reference-db", type=Path, help="Optional separate database for the no-edit panel")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--step", type=int, default=1_000_000)
    parser.add_argument("--ppo-step", type=int, default=1_000_000)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--draws", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    if args.draws < 1 or args.episodes < 2:
        parser.error("Use at least two episodes and one resampling draw")
    analyze(args.hybrid_db, args.ppo_db, args.output, step=args.step, ppo_step=args.ppo_step,
            episodes=args.episodes, draws=args.draws, seed=args.seed, reference_path=args.reference_db)


if __name__ == "__main__":
    main()
