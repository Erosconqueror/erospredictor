"""Experimental observed tanking proxy, never an inference input."""

def rates(metrics):
    result = {}
    for key in ('taken_per_min', 'mitigated_per_min', 'self_heal_per_min'):
        total, n = metrics.get(key, (0, 0))
        if n >= 30:
            result[key] = (total/n, n, False)
    if 'self_heal_per_min' not in result:
        heal, hn = metrics.get('healing_per_min', (0, 0))
        ally, an = metrics.get('ally_heal_per_min', (0, 0))
        if hn >= 30 and hn == an and heal >= ally:
            result['self_heal_per_min'] = ((heal-ally)/hn, hn, True)
    return result


def frontline(metrics, baselines, tier):
    observed = rates(metrics)
    keys = ('mitigated_per_min', 'taken_per_min', 'self_heal_per_min')
    if not all(key in observed and baselines.get((tier, key), (0, 0))[1] >= 100 for key in keys):
        return None
    ratios = []
    for key in keys:
        total, n = baselines[tier, key]
        if total <= 0:
            return None
        ratios.append(observed[key][0]/(total/n))
    mitigation, taken, healing = ratios
    score = min(5, 1+2*(.55*min(2, mitigation)+.25*min(1.5, taken)+.2*min(2, healing)))
    # Taking lots of damage without mitigation does not demonstrate durability.
    if mitigation < .75:
        score = min(score, 2.5)
    return dict(score=score, estimated=any(value[2] for value in observed.values()),
                samples=min(value[1] for value in observed.values()),
                rates={key: value[0] for key, value in observed.items()}, ratios=ratios)
