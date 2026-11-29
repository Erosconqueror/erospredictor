import unittest
from unittest.mock import patch

from services.champion_traits import (
    TraitLibrary, composition_summary, display_candidates, recommendation_team_digest,
)


class PokeRangeContextTests(unittest.TestCase):
    def candidates(self):
        return [
            dict(key='range', score=2, direction='low', tone='descriptive'),
            dict(key='can_be_kited', score=2, direction='low', tone='negative'),
            dict(key='poke', score=5, direction='high', tone='positive'),
            dict(key='frontline', score=4, direction='high', tone='positive'),
        ]

    def test_long_range_poke_removes_only_conflicting_team_tags(self):
        tags = self.candidates()
        profiles = [dict(values=dict(poke=5, range=4))] + [dict(values=dict(poke=1, range=1))]*4
        self.assertEqual(display_candidates(tags, profiles, team=True), tags[2:])
        self.assertEqual(display_candidates(tags, profiles), tags)
        self.assertEqual(profiles[0]['values'], dict(poke=5, range=4))

    def test_unknown_melee_or_split_traits_do_not_establish_ranged_poke(self):
        tags = self.candidates()
        for profiles in ([dict(values={})], [dict(values=dict(poke=4, range=1))],
                         [dict(values=dict(poke=4, range=1)), dict(values=dict(poke=1, range=4))],
                         [dict(values=dict(poke=3, range=5))]):
            self.assertEqual(display_candidates(tags, profiles, team=True), tags)
        self.assertEqual(display_candidates(tags, [dict(values=dict(poke=4, reach=4))], team=True), tags[2:])

    def test_xerath_context_applies_to_prediction_and_recommendation_summary(self):
        library = TraitLibrary(observations={}, overrides={})
        picks = [('516', 0), ('32', 1), ('101', 2), ('122', 3), ('86', 4)]
        xerath = library.profile('101', 2)
        self.assertGreaterEqual(xerath['values']['poke'], 4)
        self.assertGreaterEqual(xerath['values']['range'], 4)
        tags = [dict(item, label=item['key'], descriptive=item['key']=='range',
                     mean=3, delta=item['score']-3, deviation=2, known=5)
                for item in self.candidates() if item['key'] != 'can_be_kited']
        with patch('services.champion_traits.composition_outliers', return_value=dict(tags=tags, picks=5, note='')):
            prediction = composition_summary(library, picks)
            digest = recommendation_team_digest(library, picks, 'MIXED')
        for selected in (prediction['tags'], digest['character_tags']+digest['need_tags']):
            self.assertNotIn('range', [item['key'] for item in selected])
            self.assertNotIn('can_be_kited', [item['key'] for item in selected])
            self.assertIn('poke', [item['key'] for item in selected])
