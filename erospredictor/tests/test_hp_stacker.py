import unittest
from unittest.mock import patch
from services.hp_stacker import attach, extreme, selected, deficit, rating, relevant, filter_tags
from services.champion_traits import TraitLibrary

class HPStackerTests(unittest.TestCase):
    def test_time_level_role_and_missing_data(self):
        data={'trait_observations':[dict(champion=1,role=0,metrics={})]}
        info={'gameDuration':1800,'participants':[dict(participantId=7,championId=1,teamPosition='TOP')]}
        frame=dict(timestamp=1800012,participantFrames={'7':dict(participantId=7,level=16,championStats={'healthMax':5000})})
        early=dict(timestamp=1500000,participantFrames={'7':dict(participantId=7,level=16,championStats={'healthMax':2500})})
        attach(data,info,{'info':{'frames':[early,frame]}})
        metrics=data['trait_observations'][0]['metrics']
        self.assertEqual(metrics['hp_end_max'],[5000,1])
        self.assertEqual(metrics['hp_end_high'],[1,1])
        empty={'trait_observations':[dict(champion=1,role=0,metrics={})]}
        attach(empty,info,{'info':{'frames':[]}})
        self.assertEqual(empty['trait_observations'][0]['metrics'],{})

    def test_small_samples_do_not_trigger_and_only_enemy_context_triggers(self):
        self.assertFalse(extreme({'hp_end_max':[5000,1],'hp_end_bonus':[3000,1], 'hp_end_high':[1,1]}))
        metrics={'hp_end_max':[500000,100],'hp_end_bonus':[300000,100], 'hp_end_high':[100,100]}
        self.assertTrue(extreme(metrics))
        lib=TraitLibrary(basics={},observations={'patches':['16.22'],'rows':[dict(patch='16.22',tier='GOLD',champion=1,role=0,metrics=metrics)]},overrides={})
        profiles=[{'values':{'percent_health':1}}]*5
        self.assertEqual(deficit(lib,profiles,'GOLD'),[])
        self.assertEqual(len(deficit(lib.for_opponents(['1']),profiles,'GOLD')),1)
        self.assertEqual(deficit(lib.for_opponents(['2']),profiles,'GOLD'),[])
        self.assertEqual(deficit(lib.for_opponents(['1']),[{'values':{'percent_health':5}}]*5,'GOLD'),[])
        self.assertEqual(deficit(lib.for_opponents(['1']),[{'values':{}}]*5,'GOLD'),[])

    def test_sampler_reproducible_and_collection_uses_public_timeline_method(self):
        self.assertEqual(selected('EUW1_123'),selected('EUW1_123'))
        self.assertTrue(350 < sum(selected('EUW1_'+str(i)) for i in range(10000)) < 650)
        from model.riot import Riot
        from unittest.mock import MagicMock
        riot=object.__new__(Riot);riot.collect_hp=True;riot.cont='europe';riot.strict_errors=True
        riot.rate_limiter=MagicMock();riot.api=MagicMock()
        raw={'info':{'participants':[]}}
        riot._call=lambda *args:raw
        riot._clean_data=lambda *args:{'trait_observations':[]}
        riot.rate_limiter.call.return_value={'info':{'frames':[]}}
        with patch('services.hp_stacker.selected',return_value=True):
            self.assertIsNotNone(riot.get_match_data('EUW1_123'))
        riot.rate_limiter.call.assert_called_once()
        riot.rate_limiter.call.call_args.args[0]()
        riot.api.match.timeline_by_match.assert_called_once_with('europe','EUW1_123')
        riot.rate_limiter.call.side_effect=RuntimeError('timeline unavailable')
        with patch('services.hp_stacker.selected',return_value=True):
            self.assertIsNotNone(riot.get_match_data('EUW1_123'))


class HPBandTests(unittest.TestCase):
    def metrics(self, low=0, middle=0, high=0, n=100):
        return dict(hp_end_3500=[low,n], hp_end_4000=[middle,n], hp_end_high=[high,n])

    def test_lower_bands_are_capped_and_insufficient_data_unknown(self):
        self.assertEqual(rating(self.metrics(100)),2)
        self.assertEqual(rating(self.metrics(100,100)),3)
        self.assertEqual(rating(self.metrics(100,100,60)),4)
        self.assertEqual(rating(self.metrics(100,100,85)),5)
        self.assertEqual(rating(self.metrics(59)),1)
        self.assertIsNone(rating(self.metrics(99,99,99,n=99)))
        self.assertIsNone(rating({'hp_end_high':[0,100]}))
        self.assertEqual(rating({'hp_end_high':[100,100]}),5)

    def test_exact_enemy_combinations_include_higher_scores(self):
        for scores in ([4],[5],[3,3],[3,4],[2,2,2],[2,3,2]):
            self.assertTrue(relevant(scores),scores)
        for scores in ([],[1]*5,[2],[3],[2,2],[3,2],[3,1,1,1,1]):
            self.assertFalse(relevant(scores),scores)

    def library(self, enemies):
        rows=[dict(champion=i,role=0,tier='GOLD',patch='16.22',metrics=self.metrics(*bands))
              for i,bands in enumerate(enemies,1)]
        return TraitLibrary(basics={},observations={'patches':['16.22'],'rows':rows},overrides={}).for_opponents(range(1,len(rows)+1))

    def test_positive_requires_multiple_and_enough_damage_no_contradiction(self):
        strong=[{'values':{'percent_health':5}}]+[{'values':{'percent_health':1}}]*4
        weak=[{'values':{'percent_health':1}}]*5
        one=self.library([(100,100,100)])
        two=self.library([(100,100,0),(100,100,0)])
        self.assertEqual(deficit(one,strong,'GOLD'),[])
        tags=deficit(two,strong,'GOLD')
        self.assertEqual([t['tone'] for t in tags],['positive'])
        self.assertEqual([t['tone'] for t in deficit(two,weak,'GOLD')],['negative'])
        self.assertEqual(deficit(two,[{'values':{}}]*5,'GOLD'),[])
        self.assertEqual(deficit(self.library([(100,100,0),(100,0,0)]),weak,'GOLD'),[])
        raw=[dict(key='percent_health'),dict(key='tank_shred',parents=['percent_health','sustained'])]
        self.assertEqual(filter_tags(self.library([]),raw,'GOLD'),[])
        self.assertEqual(filter_tags(two,raw,'GOLD',team=True),raw[1:])
        self.assertEqual(filter_tags(two,tags,'GOLD',team=True),tags)


    def test_ui_tag_paths_do_not_bypass_enemy_gate(self):
        from services.champion_traits import recommendation_badges, composition_summary, recommendation_team_digest
        library=self.library([(100,100,0),(100,100,0)])
        library.basics={'champions':{'887':{'name':'Gwen','tags':['Fighter']}}}
        unknown=library.for_opponents([])
        for tag in recommendation_badges(unknown,'887',0,'GOLD'):
            self.assertNotEqual(tag['key'],'percent_health')
            self.assertNotIn('percent_health',tag.get('parents',[]))
        self.assertFalse(any(tag['key']=='percent_health' for tag in composition_summary(unknown,[('887',0)],'GOLD')['tags']))
        positive=composition_summary(library,[('887',0)],'GOLD')['tags']
        self.assertEqual([tag['tone'] for tag in positive if tag['key']=='percent_health'],['positive'])
        digest=recommendation_team_digest(library,[('887',0)],'GOLD')
        self.assertTrue(any(tag['key']=='percent_health' for tag in digest['character_tags']))
        self.assertFalse(any(tag['key']=='percent_health' for tag in digest['need_tags']))

    def test_collection_band_boundaries(self):
        for health, expected in [(3499,(0,0,0)),(3500,(1,0,0)),(3999,(1,0,0)),(4000,(1,1,0)),(4499,(1,1,0)),(4500,(1,1,1))]:
            data={'trait_observations':[dict(champion=1,role=0,metrics={})]}
            info={'participants':[dict(participantId=1,championId=1,teamPosition='TOP')]}
            frame=dict(timestamp=1000000,participantFrames={'1':dict(participantId=1,level=10,championStats={'healthMax':health})})
            attach(data,info,{'info':{'frames':[frame]}})
            metrics=data['trait_observations'][0]['metrics']
            self.assertEqual(tuple(metrics[key][0] for key in ('hp_end_3500','hp_end_4000','hp_end_high')),expected)
