"""Measured end-of-match maximum HP, sampled from timelines; no winrate inputs."""
import hashlib


def selected(match_id):
    return int.from_bytes(hashlib.sha256(match_id.encode()).digest()[:4], 'big') % 20 == 0



def attach(data, match_info, timeline):
    frames = timeline.get('info', {}).get('frames', [])
    frame = frames[-1] if frames else None
    if not frame:
        return
    duration = match_info.get('gameDuration')
    if type(duration) in (int,float) and frame.get('timestamp',0) < duration*1000-90000:
        return  # Incomplete timeline is unknown, not low HP.
    participants = {p.get('participantId'): p for p in match_info.get('participants', [])}
    roles = {'TOP':0, 'JUNGLE':1, 'MIDDLE':2, 'BOTTOM':3, 'UTILITY':4}
    for f in frame.get('participantFrames', {}).values():
        player = participants.get(f.get('participantId'), {})
        health = f.get('championStats', {}).get('healthMax')
        level = f.get('level'); champion = player.get('championId'); role = roles.get(player.get('teamPosition'))
        if type(health) not in (int,float) or not 0 < health < 100000 or type(level) is not int or not 1 <= level <= 18 or role is None:
            continue
        for observation in data.get('trait_observations', []):
            if observation['champion'] == champion and observation['role'] == role:
                observation['metrics'].update(hp_end_max=[health,1], hp_end_high=[float(health >= 4500),1],
                                              hp_end_3500=[float(health >= 3500),1],
                                              hp_end_4000=[float(health >= 4000),1])
                break


def rating(metrics):
    """100 samples; frequent = 60%. Lower bands can never grant 4/5."""
    def frequency(key):
        total, n = metrics.get(key, (0, 0))
        return total/n if n >= 100 and 0 <= total <= n else None
    high = frequency('hp_end_high')
    if high is not None and high >= .6:
        return 5 if high >= .85 else 4
    middle, lower = frequency('hp_end_4000'), frequency('hp_end_3500')
    # Legacy exports with only 4500+ counts cannot establish lower-band scores.
    if high is None or middle is None or lower is None:
        return None
    return 3 if middle >= .6 else 2 if lower >= .6 else 1


def extreme(metrics):
    score = rating(metrics)
    return score is not None and score >= 4


def enemy_ratings(library, tier):
    from services.champion_traits import merge_metrics
    scores = []
    for enemy in set(getattr(library, "enemy_riots", ())):
        metrics = {}
        for role in range(5):
            metrics = merge_metrics(metrics, library.measured(enemy, role, tier))
        score = rating(metrics)
        if score is not None:
            scores.append(score)
    return scores


def relevant(scores):
    return (any(score >= 4 for score in scores) or sum(score >= 3 for score in scores) >= 2
            or sum(score >= 2 for score in scores) >= 3)


def filter_tags(library, candidates, tier, team=False):
    scores = enemy_ratings(library, tier)
    allowed = relevant(scores)
    multiple = sum(score >= 2 for score in scores) >= 2
    contextual = any(item.get("hp_context") for item in candidates)
    return [item for item in candidates if not (
        item.get('key') == 'percent_health' and ((team and not item.get('hp_context')) or not allowed)
        or 'percent_health' in item.get('parents', []) and (contextual or not (allowed and multiple)))]


def deficit(library, profiles, tier):
    """Contextual positive/negative team tag; generic HP badges are filtered first."""
    import math
    from services.champion_traits import team_summary
    scores = enemy_ratings(library, tier)
    if not relevant(scores):
        return []
    known = [p['values']['percent_health'] for p in profiles if 'percent_health' in p['values']]
    if not known or len(known) < math.ceil(len(profiles)*.6):
        return []
    score = team_summary(profiles)['percent_health']['score']
    low = max(known) <= 2.5
    high = sum(value >= 2 for value in scores) >= 2 and score >= 3.5
    if not (low or high):
        return []
    return [dict(key='percent_health', label='Low % HP damage' if low else 'High % HP damage',
        tone='negative' if low else 'positive', direction='low' if low else 'high', descriptive=False,
        score=2 if low else score, mean=3, delta=-1 if low else score-3, deviation=1, known=len(known),
        priority=20, extreme=False, hp_context=True,
        tooltip='Measured HP-stacking opponents + low direct % HP damage' if low else
                'Multiple measured HP stackers + strong direct % HP damage')]
