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
                observation['metrics'].update(hp_end_max=[health,1], hp_end_high=[float(health >= 4500),1])
                break


def extreme(metrics):
    high,n = metrics.get('hp_end_high',(0,0))
    return n >= 100 and high/n >= .6


def deficit(library, profiles, tier):
    from services.champion_traits import merge_metrics
    import math
    known = [p['values']['percent_health'] for p in profiles if 'percent_health' in p['values']]
    if not known or len(known) < math.ceil(len(profiles)*.6) or max(known) > 2.5:
        return []
    for enemy in library.enemy_riots:
        metrics = {}
        for role in range(5):
            metrics = merge_metrics(metrics, library.measured(enemy,role,tier))
        if extreme(metrics):
            return [dict(key='percent_health',label='Low % HP damage',tone='negative',direction='low',descriptive=False,
                score=2,mean=3,delta=-1,deviation=1,known=len(known),priority=20,extreme=False,
                tooltip='Measured high-HP opponent + low direct % HP damage')]
    return []
