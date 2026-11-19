import unittest
from unittest.mock import patch
from services.hp_stacker import attach, extreme, selected, deficit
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
