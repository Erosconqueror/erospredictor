"""Short, known-only combinations of descriptive traits. No winrate changes."""

def combinations(summary, size=1):
    import math
    minimum = max(1, math.ceil(size*.6))
    def value(key):
        item = summary.get(key, {})
        return item.get('score') if item.get('known', 0) >= 1 else None
    def high(key, threshold):
        v = value(key)
        return v is not None and v >= threshold
    def low(key, threshold):
        v = value(key)
        # A known initiator can establish a positive presence. Calling a whole
        # team weak requires broader coverage; unknown teammates aren't weak.
        return summary.get(key, {}).get('known', 0) >= minimum and v is not None and v <= threshold
    strong_engage = high('engage', 3) and high('hard_cc', 4)
    rules = [
        ('wombo_combo', 'Wombo Combo', strong_engage and high('aoe_damage', 4), 'positive', ['engage', 'hard_cc', 'aoe_damage'], 'Engage + CC + AoE'),
        ('pick_potential', 'Good pick potential', high('map_presence', 3.5) and (high('burst', 4) or high('single_target_damage', 4)), 'positive', ['map_presence', 'burst' if high('burst', 4) else 'single_target_damage'], 'Map presence + focused damage'),
        ('front_to_back', 'Front-to-back', high('frontline', 3.5) and high('peel', 3.5) and high('sustained', 4), 'positive', ['frontline', 'peel', 'sustained'], 'Frontline + peel + sustained damage'),
        ('dive_threat', 'Dive threat', strong_engage and high('follow_up', 4) and high('burst', 4), 'positive', ['engage', 'hard_cc', 'follow_up', 'burst'], 'Engage + follow-up + burst'),
        ('tank_shred', 'Tank shred', high('percent_health', 4) and high('sustained', 4), 'positive', ['percent_health', 'sustained'], '% HP + sustained damage'),
        ('poke_pressure', 'Poke pressure', high('poke', 4) and high('reach', 4), 'positive', ['poke', 'reach'], 'Poke + long reach'),
        ('can_be_kited', 'Can be kited out', low('range', 2) and low('engage', 2.5), 'negative', ['range', 'engage'], 'Short range + low engage'),
        ('fragile_engage', 'Fragile engage', strong_engage and low('frontline', 2.5), 'negative', ['engage', 'hard_cc', 'frontline'], 'Engage + weak frontline'),
        ('low_follow_up', 'Low follow-up', strong_engage and low('follow_up', 2.5), 'negative', ['engage', 'hard_cc', 'follow_up'], 'Engage + low follow-up'),
    ]
    result = []
    for key, label, enabled, tone, parents, tooltip in rules:
        if not enabled:
            continue
        scores = [value(parent) for parent in parents]
        strength = sum(abs(score-3) for score in scores)/len(scores)
        result.append(dict(key=key, label=label, tone=tone, parents=parents, tooltip=tooltip,
            score=min(5, 3+strength) if tone == 'positive' else max(1, 3-strength),
            priority=10+strength, extreme=strength >= 1.5,
            measured=all(summary[parent].get('measured', False) for parent in parents),
            direction='high' if tone == 'positive' else 'low', descriptive=False,
            mean=3, delta=strength if tone == 'positive' else -strength,
            deviation=strength, known=min(summary[parent]['known'] for parent in parents)))
    return result
