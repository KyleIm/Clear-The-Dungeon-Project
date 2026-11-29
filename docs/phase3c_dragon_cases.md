# Phase 3C · Six episodes that reached Dragon

Three episodes cleared, and three training episodes reached floor 100 and died to Dragon. This is a case series selected on reaching the final floor. It can identify patterns and document a winning fight, but it cannot estimate which build would clear more often. [Million-episode results](constrained_shop_rl_1m/README.md)

## Evidence and recovery

Shop allocation tables and whole-game Reward totals come from SQLite payloads. Initial region, type and stats were reconstructed by resetting the simulator with each recorded game seed. Later ordinary regions depend on the shared game RNG after combat and rewards. For the five training cases, the logs retain aggregates, and training used stochastic Combat sampling in shared batches with updates between rollouts. Seed pairs and periodic checkpoints do not provide the original per-episode Combat decisions. No speculative replays were used to fill the gaps. The recorded shop rows are exit snapshots. They give the base HP allocation, not the live HP bar or entry stat allocations. Purchases are per-shop counts, with no purchase order or per-item price charged in this log. Rerolls record occurrence, not the resulting extra stats.

The 490,000 evaluation uses a deterministic Combat argmax. A read-only CPU replay from its archived checkpoint and seed pair matched all ten checked telemetry fields: floor, outcome, action count, Combat slot totals, Reward totals, shop exits, event choices, whole-game skill totals, loadout outcomes, and primitive action totals. An instrumented run recorded both actors around each Dragon action without changing the engine logic. Only this episode supports a turn trace and exact observations of the shop-entry and shop-exit states. The match is to the local simulator and its stored telemetry.

## Episode overview

| Episode | Outcome | Actions | Initial region / type | Floor 35 choice | Sacrifice choices, all floors | Game seed | Policy seed |
|---|---|---:|---|---|---:|---|---|
| eval 490,000 | Clear | 1482 | Party / Normal | pickpocket | 104 | `7567282233455977717` | `5154186430720321028` |
| train 214,779 | Defeat by Dragon | 1782 | Graveyard / Normal | help | 119 | `7774027230588800684` | `7425365903833518363` |
| train 434,935 | Defeat by Dragon | 1705 | Fort / Normal | help | 143 | `7440573505700603064` | `8183953938232903513` |
| train 592,084 | Clear | 1942 | Spiritland / Normal | help | 181 | `7376726779889037997` | `2805659358638279201` |
| train 594,304 | Clear | 1406 | Ruin / Normal | pickpocket | 53 | `6833583122814181263` | `2217730308565293698` |
| train 811,424 | Defeat by Dragon | 2001 | Highland / Normal | help | 214 | `4245457412605726973` | `3926692579589038984` |

All six started with base ACC/EVA/DR 0/0/0. The final region transitions are Gate at 91 and Lair at 100. Only the evaluation replay recovers the complete ordinary region order. All four Help cases exited the additional floor-99 shop, and both Pickpocket cases last exited at floor 90. The Help cases include one clear and three defeats. The two Pickpocket cases cleared. This small, selected sample cannot establish a route advantage. [Floor and event mechanics](game_mechanics.md)

## Growth comparison

- The three clears last left a shop with HP/DEF allocations of **176/174**, **252/130**, and **168/144**. Each had ATK below 80 and SPD at most 13. The defeated exits had HP/DEF **145/122**, **159/115**, and **164/129**. Two deaths had ATK above 100. These are base allocations, and the gaps do not isolate the effects of HP, DEF, SPD, type or temporary combat buffs. All six had fully spent their stat points at their recorded exits.
- Two training clears ended with **Regenerate + Defend**, but 811,424 also carried both and lost. Regenerate can restore HP over time, and Defend can preserve HP through its guard action. These skills may have helped progression. No Dragon turn log shows that either was used in the two training clears. The evaluation clear used **Dinolize** during the episode and entered Dragon with heavily raised current ATK and DEF. Its winning fight used only Sacrifice. Dinolize raises ATK and DEF from their base stats, but the Dragon-entry modifiers reflect the whole preceding run.
- All six selected Sacrifice during their runs. In the observed Dragon fight, **84 damage per full Sacrifice** came from the Rogue’s base HP of 168. The high live HP and low incoming Dragon damage let the Rogue absorb the recoil and execute four casts. Whole-game Sacrifice counts alone do not distinguish wins from losses, and the skill-specific counts do not reveal where the training cases chose it.
- The clears selected Stat **47, 45, and 48** times, compared with **2, 26, and 0** for the losses. The losses chose Potion **94, 69, and 90** times, versus **49, 52, and 50** for the clears. This co-occurs with the stronger last-shop HP/DEF allocations. Reward counts reflect the states encountered and the policies at different training stages. They are not a controlled comparison.

## Per-episode shop, reward and final-build records

Stats are base **HP/ATK/DEF/SPD**. Mana is **maximum / used / remaining** at exit. Slot notation is **cost × Memorize = mana**. Locked slots are omitted. Gold is **entry → exit**. The purchase strings are recorded action names. For the training cases, the last shop row is the last measured build, and the final loadout bucket indicates the ordered skills used in the last combat phase. Live HP, current buffs, remaining uses, Dragon turn sequence and terminal actor states are unavailable for these five cases. A bucket can contain turns from multiple floors.

### Evaluation checkpoint 490,000

Initial base HP/ATK/DEF/SPD **100/100/100/100**. Initial skills: wolf fang, elemental orb, shooting star, weakness.
Regions: Party (1) → Forest (11) → Temple (21) → Graveyard (31) → Mansion (41) → Ruin (51) → Fort (61) → Spiritland (71) → Highland (81) → Gate (91) → Lair (100).
Whole-episode Reward totals: Gold 1, Potion 50, Initialize 1, Stat 48, Exchange 0.

| Shop | HP/ATK/DEF/SPD | Mana max / used / left | Gold | Slots and mana allocation | Purchases |
|---:|---|---|---|---|---|
| 10 | 159/83/141/17 | 170 / 170 / 0 | 0 → 0 | kiss 4 × 29 = 116; regenerate 6 × 3 = 18; afterimage 3 × 6 = 18; magician hat 6 × 3 = 18 | None |
| 20 | 222/56/103/19 | 170 / 170 / 0 | 0 → 0 | dinolize 8 × 2 = 16; kiss 4 × 4 = 16; tiger claw 5 × 24 = 120; regenerate 6 × 3 = 18 | None |
| 30 | 213/75/110/2 | 170 / 169 / 1 | 0 → 0 | dinolize 8 × 7 = 56; regenerate 6 × 3 = 18; kiss 4 × 20 = 80; tornado 5 × 3 = 15 | None |
| 40 | 221/66/102/11 | 170 / 170 / 0 | 0 → 0 | dinolize 8 × 15 = 120; whisker needle 4 × 4 = 16; kiss 4 × 4 = 16; regenerate 6 × 3 = 18 | None |
| 50 | 157/91/150/2 | 170 / 169 / 1 | 0 → 0 | dinolize 8 × 15 = 120; firebird 5 × 3 = 15; bone spear 4 × 4 = 16; release 6 × 3 = 18 | None |
| 60 | 190/43/154/13 | 170 / 168 / 2 | 0 → 0 | blindfist 6 × 3 = 18; mimic 3 × 38 = 114; pumpkin seed 7 × 3 = 21; firebird 5 × 3 = 15 | None |
| 70 | 216/35/144/5 | 170 / 170 / 0 | 1000 → 0 | dinolize 8 × 15 = 120; whisker needle 4 × 4 = 16; kiss 4 × 4 = 16; pierce 3 × 6 = 18 | reduce_skill_cost pierce ×1 |
| 80 | 195/30/155/20 | 170 / 170 / 0 | 0 → 0 | dinolize 8 × 15 = 120; whisker needle 4 × 4 = 16; kiss 4 × 4 = 16; pierce 3 × 6 = 18 | None |
| 90 | 168/77/144/11 | 170 / 167 / 3 | 0 → 0 | dinolize 8 × 15 = 120; whisker needle 4 × 4 = 16; kiss 4 × 4 = 16; tornado 5 × 3 = 15 | None |

Final recorded loadout bucket: **dinolize / whisker needle / kiss / tornado** (45 Combat selections, 11 wins, 0 deaths in that bucket).
Whole-game Combat selections by skill: sacrifice 104, dinolize 90, kiss 68, mimic 38, tiger claw 26, wolf fang 21, whisker needle 16, shooting star 12, pierce 12, regenerate 9, afterimage 6, firebird 6, bone spear 4, magician hat 3, release 3, blindfist 3, pumpkin seed 3, tornado 3.

### Training episode 214,779

Initial base HP/ATK/DEF/SPD **100/100/100/100**. Initial skills: thunder, elemental orb, shooting star, acceleration.
Region evidence: Graveyard (1) → intervening order unavailable → Gate (91) → Lair (100).
Whole-episode Reward totals: Gold 0, Potion 94, Initialize 3, Stat 2, Exchange 0.

| Shop | HP/ATK/DEF/SPD | Mana max / used / left | Gold | Slots and mana allocation | Purchases |
|---:|---|---|---|---|---|
| 10 | 172/61/156/11 | 170 / 170 / 0 | 0 → 0 | fog 7 × 3 = 21; soul strike 4 × 29 = 116; weakness 3 × 5 = 15; thunder 3 × 6 = 18 | None |
| 20 | 237/37/124/2 | 170 / 169 / 1 | 0 → 0 | fog 7 × 3 = 21; thunder 3 × 38 = 114; double strike 4 × 4 = 16; jiujitsu 6 × 3 = 18 | None |
| 30 | 131/118/112/39 | 170 / 168 / 2 | 0 → 0 | undead missile 5 × 3 = 15; release 6 × 3 = 18; thunder 3 × 40 = 120; wolf fang 3 × 5 = 15 | None |
| 40 | 172/61/134/33 | 170 / 169 / 1 | 0 → 0 | undead missile 5 × 3 = 15; release 6 × 3 = 18; counter 4 × 4 = 16; drain 4 × 30 = 120 | None |
| 50 | 191/78/130/1 | 170 / 168 / 2 | 0 → 0 | regenerate 6 × 3 = 18; undead missile 5 × 3 = 15; thunder 3 × 40 = 120; wolf fang 3 × 5 = 15 | None |
| 60 | 214/68/117/1 | 170 / 168 / 2 | 0 → 0 | regenerate 6 × 3 = 18; thunder 3 × 39 = 117; undead missile 5 × 3 = 15; magician hat 6 × 3 = 18 | None |
| 70 | 148/90/159/3 | 170 / 169 / 1 | 0 → 0 | regenerate 6 × 3 = 18; magician hat 6 × 3 = 18; heal 5 × 23 = 115; thunder 3 × 6 = 18 | None |
| 80 | 196/105/83/16 | 170 / 168 / 2 | 0 → 0 | regenerate 6 × 19 = 114; thunder 3 × 5 = 15; earth castle 7 × 3 = 21; magician hat 6 × 3 = 18 | None |
| 90 | 142/144/92/22 | 170 / 168 / 2 | 0 → 0 | regenerate 6 × 3 = 18; magician hat 6 × 3 = 18; thunder 3 × 39 = 117; heal 5 × 3 = 15 | None |
| 99 | 145/105/122/28 | 170 / 169 / 1 | 0 → 0 | regenerate 6 × 3 = 18; magician hat 6 × 3 = 18; thunder 3 × 26 = 78; heal 5 × 11 = 55 | None |

Final recorded loadout bucket: **regenerate / magician hat / thunder / heal** (57 Combat selections, 9 wins, 1 deaths in that bucket).
Whole-game Combat selections by skill: thunder 202, sacrifice 119, drain 41, heal 37, regenerate 34, soul strike 31, magician hat 16, undead missile 12, wolf fang 10, elemental orb 8, release 7, fog 6, weakness 5, double strike 4, counter 4, earth castle 4, jiujitsu 3, acceleration 1.

Reward order and individual offers are unavailable. Shop HP at entry and exit and ACC/EVA/DR changes were not logged. The table captures recorded Reroll purchases and type changes. Dragon entry and end state are limited to the recorded final loadout and terminal outcome.

### Training episode 434,935

Initial base HP/ATK/DEF/SPD **100/100/100/100**. Initial skills: thunder, flesh explosion, elemental orb, power up.
Region evidence: Fort (1) → intervening order unavailable → Gate (91) → Lair (100).
Whole-episode Reward totals: Gold 0, Potion 69, Initialize 3, Stat 26, Exchange 1.

| Shop | HP/ATK/DEF/SPD | Mana max / used / left | Gold | Slots and mana allocation | Purchases |
|---:|---|---|---|---|---|
| 10 | 168/38/178/16 | 170 / 169 / 1 | 0 → 0 | sturdy kick 7 × 3 = 21; fog 7 × 3 = 21; elemental orb 4 × 28 = 112; weakness 3 × 5 = 15 | None |
| 20 | 124/99/151/26 | 170 / 168 / 2 | 0 → 0 | sturdy kick 7 × 3 = 21; drain 4 × 4 = 16; weakness 3 × 5 = 15; elemental orb 4 × 29 = 116 | None |
| 30 | 133/87/160/20 | 170 / 168 / 2 | 0 → 0 | sturdy kick 7 × 17 = 119; weakness 3 × 6 = 18; soul strike 4 × 4 = 16; skull dagger 3 × 5 = 15 | None |
| 40 | 139/140/116/5 | 170 / 169 / 1 | 0 → 0 | sturdy kick 7 × 17 = 119; kiss 4 × 4 = 16; soul strike 4 × 4 = 16; release 6 × 3 = 18 | None |
| 50 | 191/67/120/22 | 170 / 167 / 3 | 0 → 0 | sturdy kick 7 × 17 = 119; whisker needle 4 × 4 = 16; soul strike 4 × 4 = 16; drain 4 × 4 = 16 | None |
| 60 | 164/45/174/17 | 170 / 170 / 0 | 0 → 0 | sturdy kick 7 × 17 = 119; kiss 4 × 5 = 20; whisker needle 4 × 4 = 16; weakness 3 × 5 = 15 | None |
| 70 | 146/66/181/7 | 170 / 169 / 1 | 0 → 0 | sturdy kick 7 × 17 = 119; tornado 5 × 4 = 20; blood leech 5 × 3 = 15; weakness 3 × 5 = 15 | None |
| 80 | 178/87/108/27 | 170 / 168 / 2 | 0 → 0 | sturdy kick 7 × 17 = 119; will of wisp 5 × 3 = 15; soul strike 4 × 4 = 16; release 6 × 3 = 18 | None |
| 90 | 129/122/121/28 | 170 / 168 / 2 | 8800 → 300 | bone spear 4 × 4 = 16; sturdy kick 7 × 3 = 21; shield slam 5 × 3 = 15; tornado 4 × 29 = 116 | reduce_skill_cost shield slam ×1; reduce_skill_cost flesh explosion ×1; reduce_skill_cost trick or treat ×1; reduce_skill_cost tornado ×1; change_type Undead ×1; reduce_skill_cost fast claw ×1; reduce_skill_cost immune ×1; reduce_skill_cost veilguard ×1; reduce_skill_cost fireball ×1 |
| 99 | 159/114/115/12 | 170 / 170 / 0 | 300 → 300 | shield slam 5 × 3 = 15; bone spear 4 × 4 = 16; sturdy kick 7 × 17 = 119; wave 4 × 5 = 20 | None |

Final recorded loadout bucket: **shield slam / bone spear / sturdy kick / wave** (4 Combat selections, 0 wins, 1 deaths in that bucket).
Whole-game Combat selections by skill: sacrifice 143, sturdy kick 118, elemental orb 60, tornado 34, weakness 26, thunder 20, soul strike 16, kiss 9, drain 8, whisker needle 8, release 6, shield slam 6, skull dagger 5, bone spear 4, fog 3, blood leech 3, will of wisp 3.

Reward order and individual offers are unavailable. Shop HP at entry and exit and ACC/EVA/DR changes were not logged. The table captures recorded Reroll purchases and type changes. Dragon entry and end state are limited to the recorded final loadout and terminal outcome.

### Training episode 592,084

Initial base HP/ATK/DEF/SPD **100/100/100/100**. Initial skills: wolf fang, drain, elemental orb, curse.
Region evidence: Spiritland (1) → intervening order unavailable → Gate (91) → Lair (100).
Whole-episode Reward totals: Gold 0, Potion 49, Initialize 0, Stat 47, Exchange 3.

| Shop | HP/ATK/DEF/SPD | Mana max / used / left | Gold | Slots and mana allocation | Purchases |
|---:|---|---|---|---|---|
| 10 | 195/28/154/23 | 170 / 168 / 2 | 0 → 0 | defend 3 × 5 = 15; regenerate 6 × 3 = 18; veilguard 5 × 24 = 120; heal 5 × 3 = 15 | None |
| 20 | 221/83/94/2 | 170 / 169 / 1 | 0 → 0 | sap screw 6 × 3 = 18; regenerate 6 × 3 = 18; veilguard 5 × 23 = 115; meditation 3 × 6 = 18 | None |
| 30 | 152/127/118/3 | 170 / 170 / 0 | 0 → 0 | regenerate 6 × 3 = 18; battojutsu 7 × 3 = 21; defend 3 × 5 = 15; soul strike 4 × 29 = 116 | None |
| 40 | 133/72/187/8 | 170 / 168 / 2 | 0 → 0 | sap screw 6 × 3 = 18; regenerate 6 × 3 = 18; undead missile 5 × 3 = 15; wolf fang 3 × 39 = 117 | None |
| 50 | 229/68/102/1 | 170 / 169 / 1 | 0 → 0 | defend 3 × 5 = 15; sap screw 6 × 3 = 18; elemental orb 4 × 4 = 16; soul strike 4 × 30 = 120 | None |
| 60 | 172/80/145/3 | 170 / 169 / 1 | 5200 → 100 | defend 3 × 5 = 15; sap screw 6 × 3 = 18; elemental orb 4 × 4 = 16; regenerate 6 × 20 = 120 | reduce_skill_cost recoilless ×1; reduce_skill_cost aim ×1; reduce_skill_cost jiujitsu ×1; reduce_skill_cost flesh explosion ×1; reduce_skill_cost gold rush ×1; reroll ×1 |
| 70 | 176/41/179/4 | 170 / 168 / 2 | 100 → 0 | regenerate 6 × 3 = 18; defend 3 × 5 = 15; gold rush 3 × 5 = 15; undead missile 5 × 24 = 120 | reroll ×1 |
| 80 | 102/128/163/7 | 170 / 170 / 0 | 28400 → 300 | regenerate 5 × 23 = 115; defend 2 × 9 = 18; undead missile 4 × 4 = 16; sturdy kick 7 × 3 = 21 | reroll ×1; reduce_skill_cost shield slam ×1; reduce_skill_cost tornado ×1; reduce_skill_cost undead missile ×1; reduce_skill_cost spider web ×1; reduce_skill_cost flash beak ×1; reduce_skill_cost pierce ×1; reduce_skill_cost skull dagger ×1; reduce_skill_cost judgement ×1; reduce_skill_cost kiss ×1; reduce_skill_cost despair ×1; reduce_skill_cost defend ×1; reduce_skill_cost soul strike ×1; reduce_skill_cost elemental orb ×1; reduce_skill_cost regenerate ×1; reduce_skill_cost rage ×1; reduce_skill_cost heal ×1; reduce_skill_cost recovery ×1; reduce_skill_cost wave ×1; reduce_skill_cost drain ×1; reduce_skill_cost sap screw ×1; reduce_skill_cost blindfist ×1; reduce_skill_cost flame wheel ×1; reduce_skill_cost tiger claw ×1; reduce_skill_cost shooting star ×1; reduce_skill_cost bonemerang ×1; reduce_skill_cost weakness ×1; reduce_skill_cost rigid ×1; reduce_skill_cost immune ×1 |
| 90 | 128/151/119/2 | 170 / 170 / 0 | 300 → 200 | regenerate 5 × 24 = 120; defend 2 × 8 = 16; elemental orb 3 × 6 = 18; undead missile 4 × 4 = 16 | reroll ×1 |
| 99 | 176/37/174/13 | 170 / 170 / 0 | 200 → 100 | regenerate 5 × 24 = 120; defend 2 × 8 = 16; undead missile 4 × 4 = 16; elemental orb 3 × 6 = 18 | reroll ×1 |

Final recorded loadout bucket: **regenerate / defend / undead missile / elemental orb** (41 Combat selections, 1 wins, 0 deaths in that bucket).
Whole-game Combat selections by skill: sacrifice 181, regenerate 107, wolf fang 67, defend 50, veilguard 47, soul strike 47, undead missile 39, elemental orb 28, sap screw 12, meditation 6, gold rush 5, drain 3, heal 3, battojutsu 3, sturdy kick 3.

Reward order and individual offers are unavailable. Shop HP at entry and exit and ACC/EVA/DR changes were not logged. The table captures recorded Reroll purchases and type changes. Dragon entry and end state are limited to the recorded final loadout and terminal outcome.

### Training episode 594,304

Initial base HP/ATK/DEF/SPD **100/100/100/100**. Initial skills: skull dagger, elemental orb, drain, afterimage.
Region evidence: Ruin (1) → intervening order unavailable → Gate (91) → Lair (100).
Whole-episode Reward totals: Gold 0, Potion 52, Initialize 2, Stat 45, Exchange 1.

| Shop | HP/ATK/DEF/SPD | Mana max / used / left | Gold | Slots and mana allocation | Purchases |
|---:|---|---|---|---|---|
| 10 | 106/187/106/1 | 170 / 169 / 1 | 2400 → 300 | dinolize 7 × 3 = 21; tiger claw 5 × 23 = 115; thunder 3 × 6 = 18; drain 3 × 5 = 15 | reduce_skill_cost drain ×1; reduce_skill_cost dinolize ×1; reroll ×1 |
| 20 | 181/73/113/33 | 170 / 169 / 1 | 300 → 200 | dinolize 7 × 3 = 21; earth castle 7 × 16 = 112; whisker needle 4 × 4 = 16; tiger claw 5 × 4 = 20 | reroll ×1 |
| 30 | 115/167/117/1 | 170 / 169 / 1 | 200 → 100 | dinolize 7 × 17 = 119; whisker needle 4 × 5 = 20; undead missile 5 × 3 = 15; skull dagger 3 × 5 = 15 | reroll ×1 |
| 40 | 117/74/174/35 | 170 / 170 / 0 | 100 → 0 | dinolize 7 × 3 = 21; whisker needle 4 × 29 = 116; release 6 × 3 = 18; skull dagger 3 × 5 = 15 | reroll ×1 |
| 50 | 154/130/115/1 | 170 / 167 / 3 | 0 → 0 | dinolize 7 × 3 = 21; whisker needle 4 × 4 = 16; elemental orb 4 × 28 = 112; release 6 × 3 = 18 | None |
| 60 | 105/131/158/6 | 170 / 170 / 0 | 0 → 0 | dinolize 7 × 3 = 21; bone spear 4 × 4 = 16; release 6 × 3 = 18; tiger claw 5 × 23 = 115 | None |
| 70 | 83/187/119/11 | 170 / 168 / 2 | 0 → 0 | dinolize 7 × 3 = 21; bone spear 4 × 4 = 16; skull dagger 3 × 5 = 15; whisker needle 4 × 29 = 116 | None |
| 80 | 104/72/201/23 | 170 / 168 / 2 | 0 → 0 | dinolize 7 × 3 = 21; bone spear 4 × 4 = 16; whisker needle 4 × 29 = 116; skull dagger 3 × 5 = 15 | None |
| 90 | 252/14/130/4 | 170 / 169 / 1 | 0 → 0 | regenerate 6 × 3 = 18; defend 3 × 6 = 18; sturdy kick 7 × 3 = 21; sing 8 × 14 = 112 | None |

Final recorded loadout bucket: **regenerate / defend / sturdy kick / sing** (50 Combat selections, 11 wins, 0 deaths in that bucket).
Whole-game Combat selections by skill: whisker needle 67, sacrifice 53, skull dagger 38, dinolize 38, elemental orb 32, tiger claw 24, earth castle 19, drain 14, sing 14, bone spear 13, release 7, thunder 6, defend 6, afterimage 3, undead missile 3, regenerate 3, sturdy kick 3.

Reward order and individual offers are unavailable. Shop HP at entry and exit and ACC/EVA/DR changes were not logged. The table captures recorded Reroll purchases and type changes. Dragon entry and end state are limited to the recorded final loadout and terminal outcome.

### Training episode 811,424

Initial base HP/ATK/DEF/SPD **100/100/100/100**. Initial skills: skull dagger, flesh explosion, drain, acceleration.
Region evidence: Highland (1) → intervening order unavailable → Gate (91) → Lair (100).
Whole-episode Reward totals: Gold 8, Potion 90, Initialize 1, Stat 0, Exchange 0.

| Shop | HP/ATK/DEF/SPD | Mana max / used / left | Gold | Slots and mana allocation | Purchases |
|---:|---|---|---|---|---|
| 10 | 195/20/160/25 | 170 / 170 / 0 | 8000 → 0 | defend 2 × 8 = 16; acid stone 5 × 3 = 15; acceleration 3 × 30 = 90; afterimage 3 × 5 = 15; wolf fang 2 × 8 = 16; hybrid attack 6 × 3 = 18 | buy blue_key ×1; buy red_key ×1; reduce_skill_cost pierce ×1; reduce_skill_cost blessed horn ×1; reduce_skill_cost skull dagger ×1; reduce_skill_cost wolf fang ×1; reduce_skill_cost defend ×1 |
| 20 | 175/62/135/28 | 170 / 169 / 1 | 0 → 0 | defend 2 × 8 = 16; drain 4 × 4 = 16; acceleration 3 × 22 = 66; acid stone 5 × 8 = 40; wolf fang 2 × 8 = 16; power up 3 × 5 = 15 | None |
| 30 | 186/61/111/42 | 170 / 169 / 1 | 0 → 0 | regenerate 6 × 15 = 90; veilguard 5 × 3 = 15; blessed horn 5 × 3 = 15; discharge 6 × 3 = 18; defend 2 × 8 = 16; acceleration 3 × 5 = 15 | None |
| 40 | 178/109/104/9 | 170 / 170 / 0 | 0 → 0 | regenerate 6 × 15 = 90; veilguard 5 × 3 = 15; blessed horn 5 × 3 = 15; acceleration 3 × 6 = 18; defend 2 × 8 = 16; double strike 4 × 4 = 16 | None |
| 50 | 125/99/160/16 | 170 / 169 / 1 | 0 → 0 | regenerate 6 × 3 = 18; veilguard 5 × 16 = 80; fog 7 × 3 = 21; discharge 6 × 3 = 18; bone spear 4 × 4 = 16; defend 2 × 8 = 16 | None |
| 60 | 123/164/95/18 | 170 / 170 / 0 | 0 → 0 | regenerate 6 × 14 = 84; veilguard 5 × 3 = 15; fog 7 × 3 = 21; discharge 6 × 3 = 18; bone spear 4 × 4 = 16; kiss 4 × 4 = 16 | None |
| 70 | 147/28/223/2 | 170 / 168 / 2 | 6600 → 100 | regenerate 6 × 3 = 18; veilguard 5 × 15 = 75; sturdy kick 6 × 3 = 18; blessed horn 5 × 3 = 15; fog 7 × 3 = 21; tie up 7 × 3 = 21 | reduce_skill_cost sing ×1; reduce_skill_cost flesh explosion ×1; reduce_skill_cost firebird ×1; reduce_skill_cost sturdy kick ×1; reduce_skill_cost deathscythe ×1; reduce_skill_cost recoilless ×1; change_type Undead ×1 |
| 80 | 161/74/135/30 | 170 / 169 / 1 | 100 → 100 | regenerate 6 × 3 = 18; veilguard 5 × 4 = 20; blessed horn 5 × 3 = 15; sturdy kick 6 × 3 = 18; flash beak 7 × 11 = 77; fog 7 × 3 = 21 | None |
| 90 | 220/39/132/9 | 170 / 169 / 1 | 8400 → 400 | regenerate 6 × 13 = 78; sturdy kick 6 × 3 = 18; defend 2 × 8 = 16; flash beak 7 × 3 = 21; tie up 7 × 3 = 21; blessed horn 5 × 3 = 15 | reduce_skill_cost fracture ×1; reduce_skill_cost meditation ×1; reduce_skill_cost power up ×1; reduce_skill_cost recovery ×1; reduce_skill_cost bonemerang ×1; reduce_skill_cost release ×1; reduce_skill_cost afterimage ×1; reduce_skill_cost jiujitsu ×1 |
| 99 | 164/80/129/27 | 170 / 170 / 0 | 400 → 400 | regenerate 6 × 3 = 18; sturdy kick 6 × 3 = 18; blessed horn 5 × 4 = 20; flash beak 7 × 11 = 77; tie up 7 × 3 = 21; defend 2 × 8 = 16 | None |

Final recorded loadout bucket: **regenerate / sturdy kick / blessed horn / flash beak / tie up / defend** (11 Combat selections, 0 wins, 1 deaths in that bucket).
Whole-game Combat selections by skill: sacrifice 214, regenerate 69, acceleration 64, defend 50, veilguard 44, skull dagger 19, wolf fang 18, blessed horn 18, flash beak 14, acid stone 12, fog 12, sturdy kick 12, discharge 9, bone spear 8, drain 6, tie up 6, afterimage 5, power up 5, double strike 4, kiss 4, hybrid attack 3.

Reward order and individual offers are unavailable. Shop HP at entry and exit and ACC/EVA/DR changes were not logged. The table captures recorded Reroll purchases and type changes. Dragon entry and end state are limited to the recorded final loadout and terminal outcome.

## Evaluation replay · Shop stat changes

Current HP is shown as live/max. ATK/DEF/SPD and ACC/EVA/DR are live values. The separate base extra-stat column shows the change to the stored values across the shop.

| Shop | Live HP entry → exit | ATK/DEF/SPD entry → exit | Live ACC/EVA/DR entry → exit | Base ACC/EVA/DR entry → exit | Type entry → exit |
|---:|---|---|---|---|---|
| 10 | 200/200 → 318/318 | 100/100/100 → 83/141/17 | 4/0/2 → 4/0/2 | 4/0/2 → 4/0/2 | Normal → Normal |
| 20 | 318/318 → 444/444 | 83/141/17 → 56/103/19 | 4/4/5 → 4/4/5 | 4/4/5 → 4/4/5 | Normal → Normal |
| 30 | 444/444 → 426/426 | 56/103/19 → 75/110/2 | 5/8/9 → 5/8/9 | 5/8/9 → 5/8/9 | Normal → Normal |
| 40 | 426/426 → 442/442 | 75/110/2 → 66/102/11 | 7/11/13 → 7/11/13 | 7/11/13 → 7/11/13 | Elemental → Elemental |
| 50 | 442/442 → 314/314 | 66/102/11 → 91/150/2 | 10/13/17 → 10/13/17 | 10/13/17 → 10/13/17 | Elemental → Elemental |
| 60 | 314/314 → 380/380 | 91/150/2 → 43/154/13 | 11/14/17 → 11/14/17 | 11/14/17 → 11/14/17 | Elemental → Elemental |
| 70 | 380/380 → 432/432 | 43/154/13 → 35/144/5 | 11/14/19 → 11/14/19 | 11/14/19 → 11/14/19 | Elemental → Elemental |
| 80 | 432/432 → 390/390 | 35/144/5 → 30/155/20 | 13/15/20 → 13/15/20 | 13/15/20 → 13/15/20 | Elemental → Elemental |
| 90 | 390/390 → 336/336 | 30/155/20 → 77/144/11 | 13/15/20 → 13/15/20 | 13/15/20 → 13/15/20 | Elemental → Elemental |

## Evaluation replay · Dragon on floor 100

Rogue before turn 1: **336/336 HP, ATK/DEF/SPD 362/684/11, ACC/EVA/DR 13/-75/10, Elemental, status poison**. Base HP/ATK/DEF/SPD **168/77/144/11** and base ACC/EVA/DR **13/15/20**. Mana balance 170/170. Equipped skills and remaining uses: dinolize 0 (cost 8), whisker needle 0 (cost 4), kiss 0 (cost 4), tornado 0 (cost 5).
Dragon before turn 1: **300/300 HP, ATK/DEF/SPD 110/150/90, ACC/EVA/DR 0/0/0, Elemental, status none**.

| Turn | Dragon acts first | HP after Dragon acts (Rogue / Dragon) | Rogue action | End HP (Rogue / Dragon) |
|---:|---|---|---|---|
| 1 | tornado | 333 / 300 | sacrifice | 249 / 216 |
| 2 | tornado | 246 / 216 | sacrifice | 204 / 132 |
| 3 | breath | 193 / 132 | sacrifice | 151 / 48 |
| 4 | breath | 140 / 48 | sacrifice | 116 / 0 |

After the fourth cast the phase was **cleared**. Rogue: **116/336 HP, ATK/DEF/SPD 362/684/11, ACC/EVA/DR 13/-75/10, Elemental, status none**. Dragon: **0/300 HP, ATK/DEF/SPD 110/150/90, ACC/EVA/DR 0/0/0, Elemental, status none**. No substitute survived and both status lists were empty. Poison was present on the Rogue entering the fight and had cleared by the end of turn 1. Each Sacrifice cost the Rogue 42 HP for the first three turns and 24 on the last turn, when Dragon had 48 HP. No reward decision followed Dragon’s defeat.

## Evaluation replay · Complete Reward chronology

Rows follow decision order. A repeated floor is retained. Offered skill is shown when recorded by the replay before choosing the reward.

| # | Floor | Reward | Offered skill |
|---:|---:|---|---|
| 1 | 1 | Stat | distraction |
| 2 | 2 | Stat | thunder |
| 3 | 3 | Potion | typereverse |
| 4 | 4 | Stat | regenerate |
| 5 | 5 | Potion | flesh explosion |
| 6 | 6 | Stat | kiss |
| 7 | 7 | Potion | afterimage |
| 8 | 8 | Stat | power up |
| 9 | 9 | Stat | counter |
| 10 | 10 | Potion | magician hat |
| 11 | 11 | Potion | curse |
| 12 | 12 | Initialize | jiujitsu |
| 13 | 13 | Potion | dinolize |
| 14 | 14 | Stat | fast claw |
| 15 | 15 | Stat | spider web |
| 16 | 16 | Stat | whisker needle |
| 17 | 17 | Stat | bullseye |
| 18 | 18 | Stat | rage |
| 19 | 19 | Stat | pierce |
| 20 | 20 | Stat | tiger claw |
| 21 | 21 | Stat | will of wisp |
| 22 | 22 | Potion | meditation |
| 23 | 23 | Stat | firebird |
| 24 | 24 | Stat | rigid |
| 25 | 25 | Stat | double strike |
| 26 | 26 | Stat | shield slam |
| 27 | 27 | Stat | fireball |
| 28 | 28 | Stat | molt |
| 29 | 29 | Stat | defend |
| 30 | 30 | Stat | tornado |
| 31 | 31 | Potion | bonemerang |
| 32 | 32 | Stat | drain |
| 33 | 33 | Stat | bone spear |
| 34 | 34 | Stat | sticky |
| 35 | 35 | Stat | wave |
| 36 | 36 | Stat | earth castle |
| 37 | 37 | Stat | pumpkin seed |
| 38 | 38 | Stat | sap screw |
| 39 | 39 | Stat | fog |
| 40 | 40 | Stat | plague |
| 41 | 41 | Potion | tie up |
| 42 | 42 | Stat | bear hand |
| 43 | 43 | Stat | acceleration |
| 44 | 44 | Stat | — |
| 45 | 45 | Stat | — |
| 46 | 46 | Stat | mimic |
| 47 | 47 | Stat | — |
| 48 | 48 | Stat | — |
| 49 | 49 | Stat | release |
| 50 | 50 | Stat | undead missile |
| 51 | 51 | Potion | — |
| 52 | 52 | Stat | — |
| 53 | 53 | Potion | recoilless |
| 54 | 54 | Potion | trick or treat |
| 55 | 55 | Potion | terror |
| 56 | 56 | Potion | — |
| 57 | 57 | Potion | blindfist |
| 58 | 58 | Potion | — |
| 59 | 59 | Potion | — |
| 60 | 60 | Stat | judgement |
| 61 | 61 | Stat | soul strike |
| 62 | 62 | Potion | discharge |
| 63 | 63 | Potion | — |
| 64 | 64 | Potion | — |
| 65 | 65 | Potion | — |
| 66 | 66 | Potion | poison tail |
| 67 | 67 | Gold | battojutsu |
| 68 | 68 | Potion | — |
| 69 | 69 | Potion | — |
| 70 | 70 | Stat | deathscythe |
| 71 | 71 | Stat | — |
| 72 | 72 | Stat | — |
| 73 | 73 | Stat | — |
| 74 | 74 | Potion | heal |
| 75 | 75 | Potion | despair |
| 76 | 76 | Stat | — |
| 77 | 77 | Potion | flame wheel |
| 78 | 78 | Potion | immune |
| 79 | 79 | Potion | recovery |
| 80 | 80 | Potion | magic arrow |
| 81 | 81 | Potion | — |
| 82 | 82 | Potion | flash beak |
| 83 | 83 | Potion | — |
| 84 | 84 | Potion | blessed horn |
| 85 | 85 | Potion | — |
| 86 | 86 | Potion | — |
| 87 | 87 | Potion | hybrid attack |
| 88 | 88 | Potion | — |
| 89 | 89 | Potion | sturdy kick |
| 90 | 90 | Potion | acid stone |
| 91 | 91 | Potion | paralyze |
| 92 | 92 | Potion | heart of lion |
| 93 | 93 | Potion | shadowstar |
| 94 | 94 | Potion | revive |
| 95 | 95 | Potion | blood leech |
| 96 | 96 | Potion | — |
| 97 | 97 | Potion | — |
| 98 | 98 | Potion | veilguard |
| 99 | 99 | Potion | — |
| 100 | 99 | Potion | — |
