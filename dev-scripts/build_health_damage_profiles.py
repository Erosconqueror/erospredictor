"""Rebuild reviewed descriptive HP-damage profiles from a saved Riot Data Dragon snapshot.
Usage: python dev-scripts/build_health_damage_profiles.py --source champion-abilities-16.22.1.json
No collection, inference or winrate changes. Review scores are independent 1-5 estimates.
"""
import argparse, hashlib, json, re
from pathlib import Path

# Only target-health scaling. Own-health scaling, heals and fixed execute thresholds excluded.
MAX = {
'Aatrox':(3,'P periodic empowered attack'), 'Ambessa':(3.5,'Q outer edge'),
'Amumu':(4,'W persistent aura'), 'Aurelion Sol':(4.5,'Q repeated burst, stacks dependent'),
'Aurora':(3.5,'P repeated spirit procs'), 'Brand':(4.5,'P burn and explosion'),
'Camille':(2.5,'W outer edge'), "Cho\'Gath":(3,'E empowered attacks'),
'Evelynn':(3.5,'E empowered strike'), 'Fiora':(5,'P vitals and R vitals, true damage'),
'Galio':(3,'Q tornado'), 'Gnar':(4,'Mini W third-hit procs'), 'Gragas':(3,'W empowered attack'),
'Gwen':(5,'P on-hit and Q/R applications'), 'Hwei':(3,'QQ explosion'), 'Illaoi':(3,'W attack'),
'Jax':(3,'E explosion'), 'Jayce':(3,'Hammer E'), 'Kalista':(2.5,'W ally-assisted mark'),
'Kayn':(4,'Darkin Q/R only; form dependent'), 'Kled':(3.5,'W fourth hit and R'),
"Kog\'Maw":(5,'W repeated attacks'), 'Lillia':(4.5,'P burn'), 'Malzahar':(4,'R zone'),
'Maokai':(3,'Q'), 'Mordekaiser':(4.5,'P persistent aura'), 'Nasus':(4,'R aura'),
'Ornn':(4.5,'W and Brittle'), 'Pantheon':(3,'W target max-health component'), 'Poppy':(3.5,'Q two hits'),
'Qiyana':(3,'R terrain explosion'), 'Rell':(2.5,'E empowered attack'), 'Renata Glasc':(3,'P ally-assisted marks'),
'Rumble':(4,'Q flamethrower'), 'Sett':(4,'Q empowered attacks'), 'Shen':(4,'Q empowered attacks'),
'Shyvana':(4.5,'Q/E target-health effects'), 'Singed':(3,'E fling'), 'Sion':(3.5,'W explosion; passive dead-state attacks'),
'Skarner':(4.5,'P and Q'), 'Smolder':(4.5,'Q evolved burn only; stack dependent'),
'Tahm Kench':(3,'R devour spit damage; P own-health scaling excluded'), 'Trundle':(4.5,'R drain'),
'Udyr':(4.5,'Q and awakened R'), 'Varus':(4.5,'W stacks'), 'Vayne':(5,'W repeated true-damage procs'),
'Vi':(4,'W third-hit procs'), 'Volibear':(3,'E'), 'Warwick':(4,'Q'), 'Wukong':(3.5,'R'),
'Yone':(3.5,'W mixed damage'), 'Yorick':(4,'R Maiden marks; Q/E not inferred from old versions'),
'Zaahen':(3.5,'E outer edge'), 'Zac':(4,'W')}
CURRENT = {'Camille':(3,'R empowered attacks'), 'Dr. Mundo':(4,'Q'),
'Elise':(3.5,'Human Q'), 'Fiddlesticks':(3,'Q'), 'Jarvan IV':(3,'P periodic attack'),
'Kindred':(3.5,'W'), 'Viego':(4.5,'Q passive repeated attacks'), 'Xin Zhao':(3,'R surrounding non-challenged targets')}
MISSING = {'Akali':(4,'R2 damage multiplier'), 'Akshan':(3,'R damage multiplier'),
'Aurora':(3,'Q2 damage multiplier'), "Bel\'Veth":(4,'E multiplier and R explosion'),
'Briar':(4,'W bite'), 'Ekko':(3,'W passive below health threshold'),
'Fiddlesticks':(4,'W last tick'), 'Garen':(4.5,'R true damage'), 'Hwei':(3,'QW conditional multiplier'),
'Jhin':(4,'Fourth attack and R shots'), 'Jinx':(4,'R missing-health component'),
'Kayle':(3.5,'E'), 'Kindred':(4,'E'), "Kog\'Maw":(3,'R capped low-health multiplier'),
'Lee Sin':(3.5,'Q2 multiplier'), 'Locke':(3.5,'P missing-health damage amplifier'),
'Morgana':(3.5,'W multiplier'), 'Naafiri':(3.5,'Second Q multiplier'),
'Riven':(4,'R2 multiplier'), 'Seraphine':(3,'Q multiplier'),
'Varus':(3.5,'W active Q'), 'Veigar':(4.5,'R multiplier'), 'Viego':(4,'R')}
PENDING = {
"Rek'Sai": {'max_health_damage':'Snapshot R says maximum health; confirm current kit/version and repeatability.', 'missing_health_damage':'Older versions used missing health; do not transfer old values.'},
'Zed': {'max_health_damage':'P short description omits the exact health basis; confirm on-hit amount and per-target cooldown.'},
'Elise': {'missing_health_damage':'Spider Q not explicitly described by the human-form tooltip; confirm current secondary-form values.'},
'Sett': {'max_health_damage':'Q confirmed; R scales with carried target bonus HP, not each victim max HP. Confirm separate treatment.'},
'Lee Sin': {'max_health_damage':'R secondary collision scales with kicked target bonus HP; confirm separate treatment.'},
'Yorick': {'max_health_damage':'Maiden mark confirmed; current E tooltip differs from historical current-health descriptions. Confirm E.'},
}

def build(source):
    direct_missing = {'Bel\'Veth','Briar','Ekko','Fiddlesticks','Garen','Jhin','Jinx','Kayle','Kindred','Varus','Viego'}
    missing = {name: item for name,item in MISSING.items() if name in direct_missing}
    missing["Kai'Sa"] = (4.5, 'P plasma detonation deals target missing-health damage')
    keys=('max_health_damage','current_health_damage','missing_health_damage')
    champions={}; pending=[]
    for cid, champ in source['data'].items():
        name=champ['name']; values={key:1 for key in keys}; reasons={key:'No target-health scaling identified in the reviewed base kit. Own-health costs/scaling, healing, fixed execute thresholds and item effects excluded.' for key in keys}
        for key, table in zip(keys,(MAX,CURRENT,missing)):
            if name in table: values[key], reasons[key]=table[name]
        for key, question in PENDING.get(name,{}).items():
            pending.append(dict(champion=name,riot_id=str(champ['key']),trait=key,question=question))
            if name not in (MAX if key==keys[0] else CURRENT if key==keys[1] else MISSING):
                values[key]=None; reasons[key]='Needs review: '+question
            else: reasons[key]+='; pending detail: '+question
        known=[v for v in values.values() if v is not None]
        values['percent_health']=max(known) if known and (max(known)>1 or all(v is not None for v in values.values())) else None
        active=[reason for key,reason in reasons.items() if values.get(key) is not None and values[key]>1]
        values={'percent_health':values['percent_health']}
        reasons={'percent_health':'; '.join(active) or 'No direct target-health damage identified; low-health damage multipliers and fixed execute thresholds excluded.'}
        evidence=[]
        for slot, spell in [('P',champ.get('passive',{}))]+list(zip('QWER',champ.get('spells',[]))):
            text=re.sub('<[^>]+>',' ',spell.get('description','')+' '+spell.get('tooltip',''))
            if re.search(r'health|execute',text,re.I): evidence.append(dict(slot=slot,text=text,cooldown=spell.get('cooldown',[])))
        champions[str(champ['key'])]=dict(name=name,values=values,reasons=reasons,
            status='needs_review' if name in PENDING else 'ability_review',
            source=f"https://ddragon.leagueoflegends.com/cdn/{source['version']}/data/en_US/champion/{cid}.json",
            evidence=evidence)
    champions[str(next(c['key'] for c in source['data'].values() if c['name']=='Gwen'))]['additional_source']='https://www.leagueoflegends.com/en-us/event/gwen-abilities-rundown/'
    return dict(version=1,patch=source['version'],method='experimental_reviewed_ability_potential',
        rubric={'1':'No identified target-health damage','2':'Limited or rare','3':'Meaningful secondary conditional source','4':'Strong or repeated source','5':'Exceptional core repeated source'},
        assumptions='One overall direct target-health damage score, not measured damage or winrate. Max/current/missing target HP are distinct. Damage multipliers that merely increase ordinary damage at low health are excluded. Own-health effects, items and fixed execute thresholds excluded. Unknown is null, not zero. Sylas/Viego own kit only.',
        champions=champions,pending_review=[dict(item,trait='percent_health') for item in pending])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);args=parser.parse_args()
    raw=args.source.read_bytes(); result=build(json.loads(raw));result['source_sha256']=hashlib.sha256(raw).hexdigest()
    out=Path(__file__).resolve().parents[1]/'erospredictor/data/champion_health_damage_profiles.json'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f"Reviewed {len(result['champions'])} champions; {len(result['pending_review'])} questions saved.")
