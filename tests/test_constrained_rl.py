import unittest
from collections import deque
from random import Random

import numpy as np

from constrained_rl.environment import Run, utility
from constrained_rl.shop import configure, allocate_stats, arrange
from constrained_rl.features import encode
from constrained_rl.schedule import phase


class ConstrainedTests(unittest.TestCase):
    def shop(self, seed):
        r = Run(seed, seed+1, 10000, 'warmup')
        g = r.game
        g.floor = r.floor = 10
        g.phase = 'shop'
        g.gold = 2500
        g.player.learned_skills += [name for name in g.data.skills if name not in g.player.learned_skills][:5]
        r.state = g.get_state()
        return r

    def test_schedule_and_clear(self):
        self.assertEqual([phase(n,5000) for n in (0,4999,5000,10000,15000)],
                         ['warmup','warmup','explore','exploit','explore'])
        self.assertGreater(utility(100,'cleared'),utility(100,'game_over'))

    def test_resource_constraints_random_and_greedy(self):
        for seed in range(5):
            for random in (True,False):
                r = self.shop(seed)
                row = configure(r, lambda head, x, choices: np.zeros(len(choices)), random)
                self.assertEqual(row['unused_stat_points'],0)
                self.assertLess(row['remaining_mana'],min(s['mana_cost'] for s in row['slots']))
                self.assertFalse(row['spendable_gold'])
                self.assertLessEqual(row['rerolls'],1)
                self.assertEqual(r.game.shop_menu,'main')

    def test_skill_encoding_ignores_previous_loadout(self):
        r = self.shop(2)
        a = encode(r, 'skill', ())
        p = r.game.player
        p.current_skills[0],p.current_skills[1] = p.current_skills[1],p.current_skills[0]
        np.testing.assert_array_equal(a,encode(r,'skill',()))

    def test_reward_and_shop_skills_use_phase_3b_traits(self):
        from combat_rl.environment import scale, skill_features
        from constrained_rl.features import DIMENSION

        run = self.shop(2)
        game = run.game
        key = game.player.current_skills[0]
        game.reward_skill = key
        game.player.memorized_skills[key] = 7
        presence,*traits = skill_features(game,key,run.categories)
        expected = np.asarray([presence,scale(7,10),*traits],dtype=np.float32)
        observation = encode(run,'reward')
        self.assertEqual(observation.shape,(754,))
        self.assertEqual(DIMENSION,754)
        np.testing.assert_array_equal(observation[-517:-443],expected)
        np.testing.assert_array_equal(observation[-73:],np.asarray([presence,*traits],dtype=np.float32))
        np.testing.assert_array_equal(encode(run,'mana')[-517:-443],expected)
        expected[1] = 0.
        np.testing.assert_array_equal(encode(run,'skill',(key,))[-517:-443],expected)
        np.testing.assert_array_equal(encode(run,'skill')[-517:],0.)
        game.reward_skill = None
        np.testing.assert_array_equal(encode(run,'reward')[-73:],0.)

    def test_shop_candidate_trait_input_keeps_action_indices(self):
        import torch
        from constrained_rl.features import DIMENSION, INFERENCE_DIMENSION, skill_catalog
        from constrained_rl.models import ReturnValues, arrays
        from constrained_rl.workers import score

        run = self.shop(2)
        q = ReturnValues()
        self.assertEqual(INFERENCE_DIMENSION,827)
        self.assertEqual(q.encoder[0].in_features,827)
        candidates = np.array([0,17,50,87])
        x = encode(run,'skill')
        observed = torch.from_numpy(np.repeat(x[None,:],len(candidates),axis=0))
        with torch.inference_mode():
            for head,actions in [('skill',candidates),('mana',candidates),('gold',np.array([0,17,96,97]))]:
                ids = torch.as_tensor(actions)
                traits = skill_catalog(run.game.data)[np.minimum(actions,88)]
                conditioned = torch.cat((observed,torch.from_numpy(traits)),dim=-1)
                expected = q.heads[head](q.encoder(conditioned)).gather(1,ids[:,None]).squeeze(1)*10
                torch.testing.assert_close(q(head,observed,ids)*10,expected)
                np.testing.assert_allclose(score(arrays(q),head,x,list(actions)),expected.numpy(),atol=1e-5)
        self.assertEqual(DIMENSION,len(x))

    def test_full_reorder_without_losing_learned_skills(self):
        r = self.shop(4)
        p = r.game.player
        desired = tuple(reversed([x for x in p.current_skills if x!='lock']))
        arrange(r,desired)
        self.assertEqual([x for x in p.current_skills if x!='lock'],list(desired))
        self.assertTrue(set(desired)<=set(p.learned_skills))

    def test_stats_uniform_compositions_conserve_points(self):
        rng = Random(51)
        for total in (0,3,396,2000):
            for _ in range(30):
                allocation = allocate_stats(total,rng)
                self.assertEqual(sum(allocation),total)
                self.assertGreaterEqual(min(allocation),0)

    def test_every_q_head_updates_and_cpu_worker_matches_torch(self):
        import torch
        from constrained_rl.features import HEADS
        from constrained_rl.models import ReturnValues, arrays, train_values
        from constrained_rl.workers import score

        run = self.shop(9)
        configure(run,lambda *_: None,True)
        q = ReturnValues()
        buffer = {head:deque((x,a,4) for x,a,_ in run.experience[head]) for head in HEADS if head!='reward'}
        buffer['reward'] = deque([(encode(run,'reward').astype(np.float16),0,4)])
        before = arrays(q)
        losses = train_values(q,torch.optim.Adam(q.parameters()),buffer,Random(1),2,4)
        self.assertEqual(set(losses),{'loss_'+head for head in HEADS})
        weights = arrays(q)
        for head in HEADS:
            x,a,_ = buffer[head][0]
            x = x.astype(np.float32)
            with torch.no_grad():
                prediction = float(q(head,torch.tensor(x[None,:]),torch.tensor([a],
                                     dtype=torch.float32 if head=='stat' else torch.long))[0])*10
            self.assertAlmostEqual(float(score(weights,head,x,[a])[0]),prediction,places=5)
            prefix = 'stats.' if head=='stat' else f'heads.{head}.'
            self.assertTrue(any(not np.array_equal(v,before[k]) for k,v in weights.items() if k.startswith(prefix)))


if __name__ == '__main__':
    unittest.main()
