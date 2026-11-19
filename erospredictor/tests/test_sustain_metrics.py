import unittest
from services.sustain_metrics import sustain_scores
from services.champion_traits import display_candidates,team_summary
from services.composite_traits import combinations

class SustainTests(unittest.TestCase):
    def test_self_healing_excludes_allies_and_jungle_baseline(self):
        metrics=dict(healing_per_min=[30000,100],ally_heal_per_min=[10000,100],ally_shield_per_min=[10000,100])
        baselines={(1,'GOLD','self_sustain'):(20000,100),(0,'GOLD','self_sustain'):(6000,100)}
        jungle=sustain_scores(metrics,baselines,1,'GOLD')['self_sustain']
        lane=sustain_scores(metrics,baselines,0,'GOLD')['self_sustain']
        self.assertEqual(jungle['rate'],200)
        self.assertEqual(jungle['score'],3)
        self.assertGreater(lane['score'],jungle['score'])
        self.assertTrue(jungle['estimated'])
        metrics['self_heal_per_min']=[20000,100]
        self.assertFalse(sustain_scores(metrics,baselines,1,'GOLD')['self_sustain']['estimated'])

    def test_team_sustain_combos_and_individual_positive_only(self):
        for own,ally,key in [(4,4,'good_sustain'),(5,1,'good_sustain'),(1,5,'good_sustain'),(1,1,'weak_sustain')]:
            profiles=[dict(values={'self_sustain':own,'team_sustain':ally})]*5
            tags=combinations(team_summary(profiles),5)
            self.assertIn(key,[tag['key'] for tag in display_candidates(tags,profiles,team=True)])
        profiles=[dict(values={})]*5
        self.assertFalse(any(tag['key'] in ('good_sustain','weak_sustain') for tag in combinations(team_summary(profiles),5)))
        candidates=[dict(key=key,tone=tone,score=score) for key,tone,score in [('self_sustain','negative',1),('team_sustain','negative',1),('self_sustain','positive',5),('team_sustain','positive',5)]]
        self.assertEqual(display_candidates(candidates,[]),candidates[2:])
        self.assertEqual(display_candidates(candidates,[],team=True),[])

    def test_true_damage_eases_mild_deficits_and_map_presence_is_stricter(self):
        profiles=[dict(values={},damage_details={'true':{'dpm':200},'overall':{'dpm':1000}})]
        tags=[dict(key=k,tone='negative',score=s) for k,s in [('physical_damage',2.4),('magic_damage',1.2),('map_presence',2),('true_damage',1)]]
        self.assertEqual([t['key'] for t in display_candidates(tags,profiles,team=True)],['magic_damage'])


    def test_library_builds_separate_role_baselines_and_true_damage_is_meaningful(self):
        from services.champion_traits import TraitLibrary
        rows=[]
        for champ,role,heal in [(1,1,200),(1,0,200),(2,0,20)]:
            rows.append(dict(patch='16.22',tier='GOLD',champion=champ,role=role,metrics={
                'self_heal_per_min':[heal*100,100], 'true_damage_per_min':[20000,100],
                'damage_per_min':[100000,100]}))
        lib=TraitLibrary(basics={},observations={'patches':['16.22'],'rows':rows},overrides={})
        self.assertEqual(lib.profile(1,1,'GOLD')['values']['self_sustain'],3)
        self.assertGreater(lib.profile(1,0,'GOLD')['values']['self_sustain'],3)
        self.assertEqual(lib.profile(1,0,'GOLD')['evidence']['true_damage'],'measured')
        self.assertNotIn('true_damage',[tag['key'] for tag in display_candidates([dict(key='true_damage',tone='negative')],[])])
