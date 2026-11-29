"""Render the README figures from the archived run databases."""

from contextlib import closing
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "docs" / "figures"
WINDOW = 25_000
INK = "#172a3a"
SLATE = "#496278"
GREEN = "#216843"
GOLD = "#795400"


def read(path):
    return closing(sqlite3.connect((DATA / path).as_uri() + "?mode=ro", uri=True))


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=220, facecolor="white")
    plt.close(fig)


def learning():
    with read("baseline_random_1m/baseline.sqlite3") as db:
        baseline, count = db.execute("SELECT avg(floor), count(*) FROM episodes").fetchone()
        assert count == 1_000_000
    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    ax.axhline(baseline, color="#637480", ls="--", lw=1.5, label="Phase 3A · Uniform random")
    for name, path, color in (
        ("Phase 3B · PPO", "combat_reward_rl_optimized/training.sqlite3", "#245f9c"),
        ("Phase 3C · Hybrid PPO and Q-value", "constrained_shop_rl_1m/training.sqlite3", GREEN),
    ):
        with read(path) as db:
            groups = db.execute("""
                SELECT (step-1)/?, count(*), avg(floor), count(DISTINCT step)
                FROM episodes WHERE split='train'
                GROUP BY 1 ORDER BY 1
            """, (WINDOW,)).fetchall()
            assert [(i,n,distinct) for i,n,_,distinct in groups] == [
                (i,WINDOW,WINDOW) for i in range(1_000_000//WINDOW)]
            clears = [s for (s,) in db.execute(
                "SELECT step FROM episodes WHERE split='train' AND outcome='cleared' ORDER BY step")]
            if "3B" in name:
                evaluation = db.execute("""
                    SELECT step,avg(floor) FROM episodes WHERE split='eval'
                    AND step BETWEEN 299998 AND 1000000 GROUP BY step ORDER BY step
                """).fetchall()
                print("Phase 3B evaluation from about 300,000:", evaluation[0], evaluation[-1],
                      "range", min(v for _,v in evaluation), max(v for _,v in evaluation))
        means = [mean for _,_,mean,_ in groups]
        edges = list(range(0,1_000_001,WINDOW))
        ax.stairs(means, edges, baseline=None, color=color, lw=2, label=name)
        print(name, "window ending 300,000:", means[11], "last window:", means[-1],
              "later window range:", min(means[11:]), max(means[11:]), "clears:", clears)
        if clears:
            ax.scatter(clears, [means[(s-1)//WINDOW] for s in clears], marker="D", s=30,
                       color="#8c450e", zorder=5, label="Phase 3C training clears")
            ax.annotate("592,084 and 594,304", (clears[-1], means[(clears[-1]-1)//WINDOW]),
                        xytext=(-142,-30), textcoords="offset points", color="#784014",
                        arrowprops={"arrowstyle":"-", "color":"#784014"}, fontsize=9)
    ax.set(xlim=(0,1_000_000), xlabel="Number of Episodes", ylabel="Mean Furthest Floor",
           title="Training performance across phases")
    ax.set_xticks(range(0,1_000_001,200_000))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color="#e1e9ef")
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1,.085), fontsize=8, framealpha=1, edgecolor="#dce5ec")
    save(fig, "training_curves_comparison.png")


def canvas(width,height):
    fig = plt.figure(figsize=(width,height), facecolor="white")
    ax = fig.add_axes([0,0,1,1], xlim=(0,width), ylim=(0,height))
    ax.axis("off")
    return fig,ax


def box(ax, x, y, w, h, lines, fill, edge):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2), w,h, boxstyle="round,pad=.025,rounding_size=.10",
                                facecolor=fill, edgecolor=edge, linewidth=1.15, zorder=2))
    dy=.215
    for i,(text,color,bold) in enumerate(lines):
        ax.text(x, y+((len(lines)-1)/2-i)*dy, text, ha="center", va="center",
                color=color, fontweight="bold" if bold else "normal", fontsize=10, zorder=3)


def arrow(ax,a,b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=11,
                                color=SLATE,linewidth=1.15,shrinkA=2,shrinkB=2))


def ella():
    fig,ax=canvas(8.8,3.7)
    neutral=("#eff3f6",SLATE)
    reward=("#fff2c4",GOLD)
    def center(y,title,palette,x=4.4,w=2.65):
        box(ax,x,y,w,.36,[(title,palette[1],True)],*palette)
    center(3.42,"99F: Gate Boss Defeated",neutral)
    center(2.88,"Victory Reward",reward)
    arrow(ax,(4.4,3.24),(4.4,3.06))
    box(ax,2.41,1.83,3.44,1.03,[
        ("A. Help Ella",SLATE,True),("Restore HP and skill uses",INK,False),
        ("Reset temporary ranks","#a12632",True),("Reconfigure build at shop",INK,False)],
        "#eaf1fa",SLATE)
    box(ax,6.39,1.83,3.44,1.03,[
        ("B. Pickpocket Ella",GREEN,True),("Fight Final Ella",INK,False),
        ("Carry over accumulated ranks",GREEN,True),("Consume HP and skill uses",INK,False)],
        "#eaf6ee",GREEN)
    for x in (2.41,6.39):
        arrow(ax,(4.4,2.70),(x,2.375))
    center(.93,"Additional Victory Reward",reward,x=6.39)
    arrow(ax,(6.39,1.315),(6.39,1.11))
    center(.30,"100F: Dragon",neutral)
    arrow(ax,(2.41,1.315),(3.85,.515))
    arrow(ax,(6.39,.75),(4.95,.515))
    save(fig,"ella_routes.png")


def roadmap():
    fig,ax=canvas(9.6,1.16)
    nodes=[
        ("Phase 4","ML-based Build Analysis"),
        ("Character Build","Optimization","Skill and Stat Synergies"),
        ("Reinforcement Learning","90%+ Simulator Clear Rate"),
        ("Steam Gameplay","Automation"),
    ]
    for i,node in enumerate(nodes):
        x=1.18+2.41*i
        box(ax,x,.58,2.16,.76,[(line,INK if j<len(node)-1 else SLATE,j<len(node)-1) for j,line in enumerate(node)],"#eff5fa",SLATE)
        if i:
            arrow(ax,(x-1.33,.58),(x-1.08,.58))
    save(fig,"future_work_roadmap.png")


if __name__ == "__main__":
    ella()
    roadmap()
    learning()
