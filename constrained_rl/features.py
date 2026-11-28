"""Observable inputs for Reward and each constrained Shop decision."""

from functools import lru_cache

import numpy as np

from combat_rl.environment import CHARACTER_NUMBERS, character_features, scale

HEADS = ('reward', 'gold', 'stat', 'skill', 'mana')
SIZES = (5, 98, 1, 88, 88)
DIMENSION = 859
ITEMS = ('blue_key', 'red_key', 'blue_mana_potion', 'elemental_mana_potion', 'undead_mana_potion')
TYPES = ('Undead', 'Elemental', 'Beast')
STATS = ('attack', 'defense', 'hp', 'speed')
RANK_FIELDS = ('attack', 'defense', 'speed', 'ACC', 'EVA', 'DR')


@lru_cache(maxsize=4)
def names(data):
    ordered = tuple(sorted(data.skills, key=lambda key: data.skills[key]['id']))
    if len(ordered)!=88 or len(data.regions)!=11:
        raise ValueError('Unexpected simulator vocabulary')
    return ordered, {name:i for i,name in enumerate(ordered)}


def shop_distance(game):
    if game.floor <= 90:
        return (-game.floor) % 10
    return 99 - game.floor if game.floor <= 99 and game.ella_path != 1 and not game.ella_encounter else -1


def encode(run, head, chosen=()):
    game, p = run.game, run.game.player
    ordered, ids = names(game.data)
    known = set(p.learned_skills)
    character = {k:getattr(p,k) for k in (*CHARACTER_NUMBERS,'type','status_conditions')}
    # Shop encodings omit the incoming loadout and quantities. Only Mana sees the newly assigned uses.
    if head=='reward' or head=='mana':
        slots = [x for x in p.current_skills if x!='lock']
    else:
        slots = chosen
    count = sum(x!='lock' for x in p.current_skills)
    region = game.area if game.area in game.data.regions else run.shop_region
    data = [*character_features(character),
            *(scale(getattr(p,'base_'+k),100) for k in ('hp','ACC','EVA','DR')),
            *(scale(getattr(p,k)-getattr(p,'base_'+k),max(1,getattr(p,'base_'+k))) for k in RANK_FIELDS),
            game.floor/100, scale(game.gold,1000), shop_distance(game)/10, scale(p.available_points,100),
            scale(p.max_mana,100), scale(p.current_mana,100) if head=='mana' else 0.,
            count/6, scale(game.reroll_cost,1000) if head=='gold' else 0., float(run.rerolled) if head=='gold' else 0.,
            *(region==k for k in game.data.regions), *(k in known for k in ordered),
            *(scale(p.skill_costs[k],10) if k in known else 0. for k in ordered),
            *(item in p.purchases for item in ITEMS)]
    for slot in range(6):
        key = slots[slot] if slot<len(slots) else None
        identity = [0.]*88
        if key is not None:
            identity[ids[key]] = 1.
        data.extend(identity)
        data.append(scale(p.memorized_skills[key],10) if key and head in ('reward','mana') else 0.)
    offer = [0.]*88
    if head=='reward' and game.reward_skill in ids:
        offer[ids[game.reward_skill]] = 1.
    result = np.asarray(data+offer,dtype=np.float32)
    if result.shape!=(DIMENSION,):
        raise ValueError(f'Return-value input shape {result.shape}')
    return result
