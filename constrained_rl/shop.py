"""Compile complete legal Shop configurations and enforce resource invariants."""

from types import SimpleNamespace

from simulator import shop as engine

from .features import ITEMS, TYPES, STATS, encode, names

HOLD, REROLL = 97, 96
MINIMUM_MANA = 15


class ActionLimit(Exception):
    pass


def minimum_uses(cost):
    if cost <= 0:
        raise ValueError('Minimum mana cannot be assigned to a nonpositive-cost skill')
    return (MINIMUM_MANA + cost - 1) // cost


def minimum_mana_bound(data):
    """Upper bound even if every positive-cost skill is learned and discounts are independent."""
    shop = data.config['shop']
    maxima = []
    for row in data.skills.values():
        cost = row['mana_cost']
        if cost <= 0:
            continue  # Sacrifice is the engine's fallback action.
        reduced = cost - shop['skill_cost_reduction_amount']
        choices = [cost]
        if reduced >= shop['minimum_reduced_skill_cost']:
            choices.append(reduced)
        maxima.append(max(c * minimum_uses(c) for c in choices))
    return sum(sorted(maxima, reverse=True)[:data.config['slots']['total']])


def apply(run, action, *, checked=False):
    # Non-exit Shop actions use the very same legality and mutation functions as Game.step.
    if run.actions >= run.action_cap:
        raise ActionLimit
    if not checked and action not in engine.legal_actions(run.game):
        raise ValueError(f'Illegal Shop action: {action}')
    engine.apply(run.game,action)
    run.actions += 1
    run.primitive[action[0]] += 1
    if action[0] in ('buy','reduce_skill_cost','change_type','reroll'):
        run.purchases[' '.join(action)] += 1


def gold_options(game, allow_reroll):
    _, ids = names(game.data)
    choices = {}
    for menu in ('costs','merchandise'):
        view = SimpleNamespace(data=game.data,player=game.player,gold=game.gold,
                               reroll_cost=game.reroll_cost,shop_menu=menu)
        for action in engine.legal_actions(view):
            kind, *arg = action
            if kind=='reduce_skill_cost':
                index = ids[arg[0]]
            elif kind=='buy':
                index = 88+ITEMS.index(arg[0])
            elif kind=='change_type':
                index = 93+TYPES.index(arg[0])
            elif kind=='reroll' and allow_reroll:
                index = REROLL
            else:
                continue
            choices[index] = menu,action
    return choices


def allocate_stats(total, rng):
    """Uniform weak composition of all freely allocatable points."""
    a,b,c = sorted(rng.sample(range(total+3),3))
    return a,b-a-1,c-b-1,total+2-c


def arrange(run, desired):
    """Realize a sequence via legal replacements, using an unequipped spare for cycles."""
    g, p = run.game, run.game.player
    if g.shop_menu!='skills':
        apply(run,('shop_menu','skills'))
    slots = [i for i,k in enumerate(p.current_skills) if k!='lock']
    for i, target in zip(slots, desired):
        current = p.current_skills[i]
        if current==target:
            continue
        if target in p.current_skills:
            spare = next((k for k in p.learned_skills if k!='lock' and k not in p.current_skills),None)
            if spare is None:
                raise ValueError('Engine cannot reorder fully equipped skills without an unequipped spare')
            apply(run,('replace_skill',target,spare))
        apply(run,('replace_skill',current,target))


def choose(run, scorer, head, x, options, random):
    values = None if random else scorer(head,x,options)
    index = run.policy_rng.randrange(len(options)) if values is None else int(values.argmax())
    action = options[index]
    run.observe_value(head,x,action,None if values is None else float(values[index]))
    return action


def configure(run, scorer, random):
    g,p = run.game,run.game.player
    old = list(p.current_skills)
    entry_gold = g.gold
    run.rerolled = False
    purchases = run.purchases.copy()
    while True:
        options = gold_options(g,not run.rerolled)
        x = encode(run,'gold')
        active = list(options)
        if random and active:
            action = choose(run,scorer,'gold',x,active,True)
        elif active:
            scored = list(scorer('gold',x,[*active,HOLD]))
            permitted = [(i,q) for i,q in zip(active,scored) if i!=REROLL or q>scored[-1]]
            if permitted:
                action,q = max(permitted,key=lambda v:v[1])
            else:
                action,q = HOLD,scored[-1]
            run.observe_value('gold',x,action,float(q))
        else:
            action = choose(run,scorer,'gold',x,[HOLD],random)
        if action==HOLD:
            break
        menu, move = options[action]
        apply(run,('shop_menu',menu))
        apply(run,move)
        apply(run,('shop_back',))
        if action==REROLL:
            run.rerolled = True

    apply(run,('shop_menu','stats'))
    apply(run,('reset_redistribution',))
    total = p.available_points
    candidates = list(dict.fromkeys(allocate_stats(total,run.policy_rng)
                                     for _ in range(1 if random else run.stat_candidates)))
    assigned = choose(run,scorer,'stat',encode(run,'stat'),candidates,random)
    for name, count in zip(STATS,assigned):
        tens, ones = divmod(count,10)
        for delta,n in ((10,tens),(1,ones)):
            for _ in range(n):
                apply(run,('adjust_stat',name,delta),checked=True)
    apply(run,('shop_back',))

    ordered, ids = names(g.data)
    learned = [k for k in ordered if k in p.learned_skills]
    equipped = [k for k in p.current_skills if k!='lock']
    prefix = []
    for i in range(len(equipped)):
        legal = [ids[k] for k in learned if k not in prefix] if len(learned)>len(equipped) else [ids[equipped[i]]]
        selection = choose(run,scorer,'skill',encode(run,'skill',prefix),legal,random)
        prefix.append(ordered[selection])
    arrange(run,prefix)
    for key in prefix:
        for _ in range(p.memorized_skills[key]):
            apply(run,('forget',key),checked=True)
    minimum = {key:minimum_uses(p.skill_costs[key]) for key in prefix}
    required = sum(p.skill_costs[key] * uses for key, uses in minimum.items())
    if required > p.current_mana:
        raise ValueError(f'Legal loadout at floor {g.floor} needs {required} minimum mana, '
                         f'but has {p.current_mana}: {tuple(prefix)}')
    for key, uses in minimum.items():
        for _ in range(uses):
            apply(run,('memorize',key),checked=True)
    while valid := [ids[key] for key in prefix if p.current_mana>=p.skill_costs[key]]:
        selection = choose(run,scorer,'mana',encode(run,'mana'),valid,random)
        apply(run,('memorize',ordered[selection]),checked=True)
    apply(run,('shop_back',))
    spendable = [i for i in gold_options(g,False)]
    slots = [dict(skill=k,uses=p.memorized_skills[k],mana_cost=p.skill_costs[k]) for k in prefix]
    minimum_violations = sum(s['uses'] * s['mana_cost'] < MINIMUM_MANA for s in slots)
    valid = (not p.available_points and not spendable and len(slots)==len(equipped)
             and not minimum_violations and p.current_mana<min((s['mana_cost'] for s in slots),default=1))
    if not valid:
        raise AssertionError('Completed shop configuration violates a resource constraint')
    return dict(floor=g.floor, entry_gold=entry_gold, exit_gold=g.gold, gold_spent=entry_gold-g.gold,
                stats=dict(zip(STATS,[getattr(p,'base_'+k) for k in STATS])),
                unused_stat_points=p.available_points, remaining_mana=p.current_mana,
                max_mana=p.max_mana, learned=learned, old_slots=old, slots=slots,
                spendable_gold=bool(spendable), rerolls=int(run.rerolled),
                purchases=dict(run.purchases-purchases), constraint_violations=0,
                minimum_mana_violations=minimum_violations)
