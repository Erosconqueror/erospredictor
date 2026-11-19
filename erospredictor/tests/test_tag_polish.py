import unittest
from services.champion_traits import display_candidates, team_summary, _balanced_tags
from services.composite_traits import combinations
from view.trait_summary import ordered_tags, short_hint

class TagPolishTests(unittest.TestCase):
    def profile(self,n=30):
        return dict(values={'cc':4,'cc_use':4,'team_sustain':4},metrics={'cc_seconds_per_min':[150,n]})

    def test_composites_are_team_only_and_sustain_never_negative(self):
        candidates=[dict(key='pick_potential',parents=['map_presence','burst'],tone='positive'),
                    dict(key='team_sustain',tone='negative'),dict(key='team_sustain',tone='positive'),
                    dict(key='cc_use',tone='positive')]
        self.assertEqual(display_candidates(candidates,[self.profile()]),candidates[2:3])
        self.assertEqual(display_candidates(candidates,[self.profile()],team=True),[candidates[0],candidates[2]])

    def test_cc_needs_observed_use_and_never_punishes_lack_of_opportunity(self):
        tags=[dict(key='cc',tone='positive'),dict(key='hard_cc',tone='negative')]
        self.assertEqual(display_candidates(tags,[self.profile(29)],team=True),[])
        low=self.profile();low['values']['cc_use']=2
        self.assertEqual(display_candidates(tags,[low],team=True),[])
        self.assertEqual(display_candidates(tags,[self.profile()],team=True),tags[:1])

    def test_good_peel_requires_cc_use_and_sustain_and_is_team_only(self):
        profiles=[self.profile()]
        tags=combinations(team_summary(profiles))
        peel=[tag for tag in tags if tag['key']=='good_peel']
        self.assertEqual(len(peel),1)
        self.assertEqual(display_candidates(peel,profiles),[])
        self.assertEqual(display_candidates(peel,profiles,team=True),peel)
        profiles[0]['values'].pop('cc_use')
        self.assertFalse(any(tag['key']=='good_peel' for tag in combinations(team_summary(profiles))))

    def test_display_order_only_reorders_selected_tags_and_hints_stay_short(self):
        tags=[dict(key='magic_damage',tone='negative',priority=99),dict(key='frontline',tone='positive',priority=1),
              dict(key='range',tone='descriptive',priority=0)]
        selected=_balanced_tags(tags)
        before=[tag['key'] for tag in selected]
        ordered=ordered_tags(selected)
        self.assertCountEqual(ordered,selected)
        self.assertEqual([tag['key'] for tag in selected],before)
        self.assertEqual(ordered[-1]['tone'],'negative')
        from services.localization import set_language
        set_language('en')
        for key in ('good_peel','pick_potential','wombo_combo','team_sustain','cc','early'):
            hint=short_hint({'key':key})
            self.assertLessEqual(len(hint.split()),6)
            self.assertNotIn('/5',hint)
            self.assertNotIn('%',hint)
        set_language('hu')
