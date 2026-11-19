"""Role-relative sustain from existing observations; never model inputs."""
from services.frontline_metrics import rates


def sustain_rates(metrics):
    result={}
    own=rates(metrics).get('self_heal_per_min')
    if own: result['self_sustain']=own
    heal,hn=metrics.get('ally_heal_per_min',(0,0));shield,sn=metrics.get('ally_shield_per_min',(0,0))
    if hn>=30 and sn>=30:result['team_sustain']=(heal/hn+shield/sn,min(hn,sn),False)
    return result


def sustain_scores(metrics, baselines, role, tier):
    result={}
    for key,(rate,n,estimated) in sustain_rates(metrics).items():
        total,count=baselines.get((role,tier,key),(0,0))
        if count<100:continue
        baseline=max(25,total/count)
        score=min(5,1+2*rate/baseline)
        if rate<50:score=min(score,3)
        result[key]=dict(score=score,rate=rate,baseline=baseline,samples=n,estimated=estimated)
    return result
