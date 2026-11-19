import unittest
from services.champion_traits import TraitLibrary,team_summary,composition_summary,recommendation_badges

class PokeEngageTests(unittest.TestCase):
    def test_roster_coverage_confirmed_corrections_and_unknown_is_not_class_guess(self):
        lib=TraitLibrary(observations={},overrides={})
        rows=lib.poke_engage['champions']
        self.assertEqual(set(rows),set(lib.basics['champions']))
        for riot,row in rows.items():
            self.assertEqual(row['name'],lib.basics['champions'][riot]['name'])
            self.assertEqual(set(row['spells']),set('QWER'))
            self.assertTrue(row['source'].startswith('https://ddragon.leagueoflegends.com/'))
            self.assertTrue(row['client_source'])
            for key in ('poke','engage'):
                self.assertTrue(1<=row['values'][key]<=5)
                self.assertEqual(lib.profile(riot,0)['values'][key],row['values'][key])
        for name,expected in [("Kai'Sa",(3.5,3.5)),('Aphelios',(3,2.5)),('Kayle',(2.5,1)),('Azir',(4,4)),('Aurora',(3,4)),('Locke',(1.5,3.5)),('Zaahen',(1.5,3.5))]:
            row=next(r for r in rows.values() if r['name']==name)
            self.assertEqual((row['values']['poke'],row['values']['engage']),expected)
        by_name={row['name']:row for row in rows.values()}
        self.assertEqual(by_name['Aatrox']['values']['poke'],1.5)
        self.assertEqual(by_name['Zed']['values']['poke'],3)
        self.assertEqual(by_name['Jayce']['values']['poke'],5)
        unknown=TraitLibrary(basics={'champions':{'99999':{'name':'Future Tank','tags':['Tank']}}},observations={},overrides={})
        self.assertNotIn('engage',unknown.profile('99999',0)['values'])
        self.assertNotIn('poke',unknown.profile('99999',0)['values'])

    def test_client_evidence_keeps_unit_collision_speed_and_cooldown_separate(self):
        lib=TraitLibrary(observations={},overrides={})
        for name,speed in [('Ezreal',2000),('Nidalee',1300)]:
            row=next(r for r in lib.poke_engage['champions'].values() if r['name']==name)
            variants=row['client_delivery']['Q']['variants']
            self.assertTrue(any(v['collision']=='stops_first_hit' for v in variants))
            self.assertTrue(any((v['missile_speed_fields'] or {}).get('mSpeed')==speed for v in variants))
            self.assertTrue(row['spells']['Q']['cooldown'])
        zed=lib.poke_engage['champions']['238']
        self.assertTrue(any(v['collision']=='piercing' for v in zed['client_delivery']['Q']['variants']))

    def test_requested_team_is_known_and_has_combo_even_with_low_observed_cc_use(self):
        lib=TraitLibrary(observations={},overrides={});picks=[]
        for name in ['Ornn','Amumu','Orianna','Miss Fortune','Neeko']:
            riot=next(r for r,c in lib.basics['champions'].items() if c['name']==name)
            picks.append((riot,len(picks)))
        summary=team_summary([lib.profile(r,role) for r,role in picks])
        self.assertEqual(summary['engage']['known'],5)
        self.assertGreater(summary['engage']['score'],4)
        self.assertIn('wombo_combo',[tag['key'] for tag in composition_summary(lib,picks)['tags']])
        self.assertNotIn('wombo_combo',[tag['key'] for tag in recommendation_badges(lib,picks[0][0],0,'MIXED')])
        lib.overrides={riot:{'all':{'engage':1}} for riot,role in picks}
        self.assertNotIn('wombo_combo',[tag['key'] for tag in composition_summary(lib,picks)['tags']])

    def test_local_overrides_stay_authoritative(self):
        lib=TraitLibrary(observations={},overrides={'516':{'0':{'poke':4,'engage':None}}})
        self.assertEqual(lib.profile('516',0)['values']['poke'],4)
        self.assertNotIn('engage',lib.profile('516',0)['values'])
