"""Reviewed ability estimates; rebuild from a Riot Data Dragon ability snapshot.
No inference or winrate changes. Scores are independent, not measured hit rates.
"""
import argparse,hashlib,json
from pathlib import Path
TABLE = r"""
Aatrox|2|3|Q edge harass; W pull and Q knockups need proximity
Ahri|3.5|3.5|Q repeatable ranged harass; E charm and R access
Akali|2|2.5|Short Q harass; E/R access without reliable initiation CC
Akshan|3|1.5|Q boomerang harass; E damage access without hard CC
Alistar|1|5|No meaningful safe ranged damage; W-Q reliable area initiation
Ambessa|2|3.5|Q edge harass; R targeted suppression initiates fights
Amumu|1|5|Melee damage; Q charges deliver area R lockdown
Anivia|3.5|3|Q/E ranged harass; wall and Q catch rather than fast access
Annie|2.5|4|Shorter Q/W harass; prepared stun with R initiation
Aphelios|3|2.5|Calibrum harass and Gravitum/R catch are weapon dependent
Ashe|4|4.5|Repeated W volleys; long-range R starts fights
Aurelion Sol|3|3|Q range constrained by channel; E/R area setup
Aurora|3|3.5|Q/E medium-range harass; R area initiation
Azir|4|3.5|Soldier Q/attacks harass; E-Q-R shuffle is risky
Bard|2.5|4|Q and meep harass; R stasis sets up initiation
Bel'Veth|1.5|2.5|Little safe ranged damage; Q access into W knockup
Blitzcrank|1.5|5|Q is mainly catch, not repeatable damage; hook initiates
Brand|4|2.5|W/E ranged damage; Q stun needs prior blaze
Braum|2.5|3.5|Q harass; Q/passive stacks and R setup
Briar|1|4|Short-range damage; long-range R impact and chase
Caitlyn|4|2|Long Q and attack reach; trap/net catch mostly conditional
Camille|2.5|4|W outer-edge harass; E stun and R lockdown
Cassiopeia|3|2.5|Q ranged harass; R direction and range constrain initiation
Cho'Gath|3|3.5|Q/W ranged chip; delayed Q knockup into W silence
Corki|4.5|1.5|R missiles and Q harass; no reliable initiation CC
Darius|1.5|3|Short Q edge; E pull requires close range
Diana|2.5|4.5|Q arc chip; E access into area R pull
Dr. Mundo|4|1.5|Repeated Q cleavers; slow without hard lockdown
Draven|2|2|Attacks need exposure; E displacement is short catch
Ekko|3|3|Q ranged harass; delayed W stun and E access
Elise|3|3.5|Human Q/W harass; E cocoon starts picks
Evelynn|1.5|3|Short Q harass; stealth access and delayed W charm
Ezreal|4.5|1|Repeated Q/W ranged damage; no initiation hard CC
Fiddlesticks|1.5|4.5|E chip; unseen R with fear initiates area fights
Fiora|1|1.5|Melee dueling; W stun depends on parrying control
Fizz|1.5|3.5|Little safe ranged harass; R catch and E access
Galio|3|4|Q tornado harass; E knockup into W taunt
Gangplank|3.5|2|Q/barrel harass; R slow creates soft initiation
Garen|1|2|Melee pressure; Q movement/silence needs proximity
Gnar|3.5|4|Mini Q and attack harass; Mega E/R initiation is rage dependent
Gragas|3.5|4.5|Q barrel chip; E stun and R displacement
Graves|2.5|1.5|Q and R chip; W soft control without hard catch
Gwen|1.5|2|Short Q; R slow and E access without hard lockdown
Hecarim|1|4.5|Melee damage; E displacement and R fear access
Heimerdinger|4|2.5|W rockets and turrets harass; E stun is projectile dependent
Hwei|4.5|3.5|Long Q variants harass; E control combinations and R slow
Illaoi|3|1.5|Q/E ranged pressure; no reliable hard initiation
Irelia|1.5|3.5|Mostly melee; E stun and R slow with Q access
Ivern|2|3|Q chip/root; ally follow-up access and Daisy knockups
Janna|2.5|2.5|W/Q harass; charged Q catch, primarily disengage kit
Jarvan IV|2.5|4.5|Q line chip; E-Q knockup and R zone lockdown
Jax|1|3|Melee trades; Q leap into E stun
Jayce|5|2|Accelerated Q poke; hammer displacement mostly close-range
Jhin|3.5|3.5|W and R ranged pressure; W catch usually needs prior mark
Jinx|4|2|W ranged harass; E traps are delayed and mostly setup
K'Sante|1.5|3.5|Short Q chip; Q3 knockup and W/R displacement
Kai'Sa|3|2|W poke depends strongly on evolution/build; R needs marks
Kalista|2.5|4|Q line harass; R ally throw provides initiation
Karma|4.5|3|Q/mantra harass; delayed W root and team movement
Karthus|3.5|1|Repeated Q harass; no hard initiation CC
Kassadin|1.5|2|Short Q poke; R access and E slow without hard CC
Katarina|1.5|1.5|Q chip; blink access is damage, not lockdown
Kayle|2.5|1|Q harass and scaling attack reach; no hard initiation
Kayn|2.5|3|W harass; form-dependent knockup and E flank access
Kennen|3|4|Q harass; E access into multi-stun R
Kha'Zix|3|2|W spikes harass, evolution helps; leap access without hard CC
Kindred|2|1.5|Attack exposure; Q/W/E do not provide hard initiation
Kled|2|4.5|Q chip; R charge and attached Q pull initiate
Kog'Maw|4.5|1.5|E/R artillery and W reach; no hard initiation
LeBlanc|3|3|Q/E chip; W access and delayed E chains catch
Lee Sin|2.5|4|Q line harass; ward-hop R displacement needs execution
Leona|1|5|No safe ranged damage loop; E/Q/R initiation
Lillia|3|4|E bowling harass; passive marks into R sleep
Lissandra|2.5|4.5|Q shard harass; E access into W/R lockdown
Locke|2.5|2|Q nails have reach; E/R mostly target-damage access
Lucian|2.5|1|Q/W chip; mobility alone does not lock targets
Lulu|2.5|2|Q harass; mostly protective control, conditional ally-R knockup
Lux|4.5|3.5|Long E/Q/R damage; Q root starts ranged catches
Malphite|3|5|Q chip is mana/range limited; R area knockup initiates
Malzahar|2.5|3|Q/E pressure; R suppression requires walking into range
Maokai|3.5|4.5|E sapling zones; W root and R advancing root wave
Master Yi|1|1.5|No safe poke; speed/access without hard lockdown
Mel|4|3|Q repeated projectiles; E root/slow starts ranged catches
Milio|2|2|Q ranged chip; primarily protective knockback and buffs
Miss Fortune|3.5|1.5|Q bounce and E chip; slow alone is soft initiation
Mordekaiser|2|3|Q edge chip; E pull and R isolation need range
Morgana|3.5|3.5|Q/W ranged pressure; Q root and delayed R control
Naafiri|3.5|2.5|Repeated Q daggers; W access without hard CC
Nami|3|3.5|W/Q harass; R wave and Q bubble setup
Nasus|2.5|2.5|E chip, ordinary non-AP profile; W single-target slow
Nautilus|1.5|5|E mostly melee; Q hook and R guaranteed knockup
Neeko|3.5|4.5|Q/E ranged harass; disguise/W access into R area control
Nidalee|4|1.5|Q spear stops at first hit, 1300 speed and 6-second base CD; long reach but blockable; no hard initiation
Nilah|1|2.5|Short-range kit; E access into R pull
Nocturne|2|4.5|Q line chip; R target access into E fear
Nunu & Willump|1.5|4.5|Limited ranged chip; W snowball initiates fights
Olaf|3|2|Q axes harass/slow; running access without hard CC
Orianna|3.5|3|Q/W ball harass; R pull needs ball delivery/positioning
Ornn|2.5|4.5|Q chip; long R knockup and terrain E initiation
Pantheon|3|4|Q spear harass; W point-target stun and R arrival
Poppy|1.5|3|Q short range; E wall stun is positional
Pyke|1.5|4|Q catch and E stun; damage harass needs commitment
Qiyana|2.5|3.5|Q chip is element/range dependent; E/R terrain initiation
Quinn|2.5|2|Q ranged harass; E displacement mostly close catch
Rakan|2|5|Q chip; W knockup and R charm access
Rammus|1|4|Melee damage; Q access into E taunt
Rek'Sai|2.5|3.5|Burrowed Q chip; tunnel access and W knockup
Rell|1|5|Short damage reach; W/Q and R area initiation
Renata Glasc|2.5|3.5|E ranged chip; Q catch and R berserk wave
Renekton|1|2.5|Melee trades; E access into W single-target stun
Rengar|1.5|3|E chip; R leap with empowered-E catch is conditional
Riven|1|3|Melee trades; Q3/W control needs close access
Rumble|3|2.5|E harpoon harass; R zone slow gives soft setup
Ryze|2.5|2.5|Q ranged chip; W root needs E application and proximity
Samira|1.5|1.5|Q chip; access relies heavily on prior setup
Sejuani|1.5|4.5|Short W chip; Q knockup and ranged R stun
Senna|4|2.5|Long Q/attack harass; W delayed root starts catches
Seraphine|4|3.5|Q/E ranged poke; R charm and empowered E setup
Sett|1|3.5|Melee trades; R delivery and E stun need target positioning
Shaco|2|2|E/boxes harass, setup dependent; box fear is positional
Shen|1|3.5|Melee damage; E taunt access, R primarily joins allies
Shyvana|3.5|2.5|Dragon E improves ranged harass; R displacement is conditional
Singed|1|3|Melee poison; movement access into E fling
Sion|2.5|4|E chip; long R charge and charged Q knockup
Sivir|3.5|2|Q boomerang harass; R gives soft team initiation
Skarner|2|4.5|Q throw chip; E transport and R suppression
Smolder|3|1.5|W ranged harass; ordinary Q range, no hard initiation
Sona|2.5|3|Q chip needs attack-range exposure; R stun initiates
Soraka|3|2|Q ranged harass; E root delayed, primarily defensive
Swain|3|3|W/E ranged pressure; E catch and R proximity control
Sylas|2.5|3.5|Q chip; E knockup starts catches, stolen R excluded
Syndra|3.5|3.5|Q/W ranged pressure; E stun needs ball positioning
Tahm Kench|2.5|3.5|Q tongue harass; W arrival knockup is telegraphed
Taliyah|4|3.5|Q ranged harass; W displacement into E and R terrain
Talon|2|2.5|W edge harass; wall access lacks hard initiation CC
Taric|1|2.5|Melee damage; E stun depends on alignment/ally delivery
Teemo|3|1|Q/attacks and mushrooms harass; no hard initiation
Thresh|2|4|E/attack chip; Q hook and E displacement start fights
Tristana|1.5|2.5|Short chip; W access and R displacement are risky initiation
Trundle|1|3|Melee damage; E pillar displacement/slow starts catches
Tryndamere|1|1.5|Melee trades; E access and directional W slow
Twisted Fate|3|3.5|Q ranged harass; W gold-card catch and R flank
Twitch|2.5|2|W chip and R reach; stealth damage access without hard CC
Udyr|1|3|Melee damage; movement access into E stun
Urgot|3|3|Q ranged chip; E flip needs proximity, R needs low target HP
Varus|4.5|4|Long Q/E poke; R root starts ranged initiation
Vayne|1|2|Ordinary attacks require exposure; E wall stun is positional
Veigar|3|3|Q/W ranged harass; E cage is delayed area setup
Vel'Koz|5|2.5|Long Q/W/R pressure; E knockup has limited reach
Vex|3.5|4|Q/E poke; fear preparation and R reset access
Vi|1.5|5|E chip limited; Q access and R target knockup
Viego|1.5|2.5|Short Q chip; W catch and R access, possessions excluded
Viktor|4|2.5|E laser harass; W delayed stun is primarily zoning
Vladimir|2|2|Short Q/E exposure; W access without hard initiation
Volibear|2|3.5|E ranged chip; Q stun and R gap-close
Warwick|1|3.5|Melee damage; R suppression and E fear access
Wukong|1.5|4|E chip needs commitment; E access into R area knockup
Xayah|2.5|2|Q feather harass; E root needs feather setup
Xerath|5|3|Long Q/W/R artillery; E single-target stun catches
Xin Zhao|1.5|3.5|W edge harass; E access into Q knockup and R zone
Yasuo|2.5|3|Q3 tornado harass; own E/Q setup, ally knockups conditional
Yone|2.5|4|Q3 chip and access; R area knockup initiation
Yorick|3|1.5|E and ghoul harass; W wall setup lacks hard initiation
Yunara|2.5|1.5|W chip; ultimate-form attacks/dash mostly sustained damage
Yuumi|3|1.5|Q ranged harass; dependent on carrier for initiation
Zaahen|2|3.5|W pull and E/R access into Q knockup, range placeholders uncertain
Zac|2|5|Q chip; long E knockup and Q/R area control
Zed|3|2|Q ranged harass; W/R damage access without hard lockdown
Zeri|3|1.5|W wall poke, ordinary build; movement without hard CC
Ziggs|5|2.5|Repeated Q/E and R pressure; W displacement mainly situational
Zilean|3|3|Q bombs harass; double-Q stun and E slow need setup
Zoe|5|3.5|Long Q and E bubble poke; sleep starts picks
Zyra|4|3.5|Q/plants ranged harass; E root and delayed R knockup
"""
PENDING=set()
USER_VALUES={"Kai'Sa":(3.5,3.5),"Aphelios":(3,2.5),"Kayle":(2.5,1),"Azir":(4,4),"Aurora":(3,4),"Locke":(1.5,3.5),"Zaahen":(1.5,3.5)}
POKE_OUTLIERS={'Zed','Jayce','Dr. Mundo','Nidalee','Shyvana','Gragas','Rumble',"Kha'Zix"}

DELIVERY_NOTES={'Ezreal': 'Q stops on the first unit; fast projectile and hit-based cooldown refund support repeated poke.', 'Nidalee': 'Q stops on the first unit; 1300 speed and 6-second base CD limit reliability through waves.', 'Zed': 'Q pierces units with reduced damage beyond the first hit; shadows add firing angles.', 'Jayce': 'Ranged Q stops at first hit but explodes; gate changes projectile reach/speed and splash threat.', 'Lux': 'Q can hit two units; E is an area zone and R a line beam, so first-unit blocking is not uniform across her kit.', 'Ashe': 'Each W arrow can be blocked; the wide volley covers several angles.', 'Varus': 'Q pierces but loses damage through units and needs charge time; E is area-targeted.', 'Zoe': 'Q first-hit explosion and E unit collision make angles/setup important; R extends the threat.', "Vel'Koz": 'Q is blockable but manual splitting changes its angle; W is a piercing line.', 'Ziggs': 'Q bounces before impact and explodes; W/E/R have separate area-delivery constraints.', 'Sivir': 'Q passes through units on outward and return paths; damage depends on the sequence of hits.', 'Caitlyn': 'Q pierces but damage is reduced beyond the first target; traps change the target interaction.', 'Miss Fortune': 'Q uses a targeted bounce; its second hit is positional. E is ground-targeted area harassment.', 'Karma': 'Q stops at impact but has an explosion; empowered Q leaves a further area threat.', "Kai'Sa": 'W stops on the first unit; evolution and champion-hit refund alter repeated-use potential.', 'Aphelios': 'Calibrum Q is unit-blocked; other weapons have different patterns, so range alone is insufficient.'}

def client_evidence(champ, data):
    result={}
    for slot, spell in zip('QWER', champ.get('spells',[])):
        target=spell.get('id','').lower()
        roots={path for path,row in data.items() if isinstance(row,dict) and target and
               target in (str(row.get('ObjectName','')).lower(),str(row.get('mScriptName','')).lower())}
        paths=set(roots)
        for row in data.values():
            if isinstance(row,dict) and row.get('__type')=='AbilityObject' and row.get('mRootSpell') in roots:
                paths.update(row.get('mChildSpells',[]))
        variants=[]
        for path in sorted(paths):
            row=data.get(path,{})
            ability=row.get('mSpell',{})
            if not ability:continue
            tags=ability.get('mSpellTags',[])
            movement=ability.get('mMissileSpec',{}).get('movementComponent',{})
            speeds={key:value for key,value in movement.items() if ('speed' in key.lower() or 'acceleration' in key.lower()) and isinstance(value,(int,float))}
            variants.append(dict(entry=path,spell_tags=tags,
                collision='stops_first_hit' if 'Trait_Ranged_StopsFirstHit' in tags else 'piercing' if 'Trait_Ranged_Piercing' in tags else 'not_exposed',
                movement_type=movement.get('__type'),missile_speed_fields=speeds or None,
                cast_time=ability.get('spellCastTime'),raw_cooldown=ability.get('cooldownTime'),
                raw_range=ability.get('castRange'),missile_width=ability.get('mMissileSpec',{}).get('mMissileWidth')))
        result[slot]=dict(match_status='matched' if variants else 'unresolved',variants=variants)
    return result


def build(source, client_dir=None):
    table={}
    for line in TABLE.strip().splitlines():
        name,poke,engage,reason=line.split('|',3)
        table[name]=(float(poke),float(engage),reason)
    champions={}
    for cid,champ in source['data'].items():
        name=champ['name'];poke,engage,reason=table.pop(name)
        melee=champ.get('stats',{}).get('attackrange',999)<=200 or name=='Lillia'
        if melee and name not in POKE_OUTLIERS and name not in USER_VALUES:
            poke=max(1,poke-.5)
            reason+='; user review: ordinary melee poke reduced by half a point'
        if name in USER_VALUES:
            poke,engage=USER_VALUES[name]
            reason+='; user-confirmed poke/engage correction'
        if name in DELIVERY_NOTES:reason+='; '+DELIVERY_NOTES[name]
        proposed=dict(poke=poke,engage=engage)
        client_path=client_dir/(cid+'.json') if client_dir is not None else None
        client=json.loads(client_path.read_text(encoding='utf-8')) if client_path and client_path.exists() else {}
        champions[str(champ['key'])]=dict(name=name,
            values={key:None for key in proposed} if name in PENDING else proposed,
            proposed_values=proposed if name in PENDING else {},
            status='pending_user' if name in PENDING else 'user_confirmed' if name in USER_VALUES else 'ability_review',reason=reason,
            client_source=f'https://raw.communitydragon.org/16.23/game/data/characters/{cid.lower()}/{cid.lower()}.bin.json' if client else None,
            client_delivery=client_evidence(champ,client),
            source=f"https://ddragon.leagueoflegends.com/cdn/{source['version']}/data/en_US/champion/{cid}.json",
            spells={slot:dict(name=s['name'],description=s['description'],cooldown=s.get('cooldown',[]),raw_cast_range=s.get('range',[]))
                    for slot,s in zip('QWER',champ.get('spells',[]))})
    if table:raise ValueError('Champions absent from source: '+str(sorted(table)))
    return dict(version=1,patch=source['version'],method='experimental_reviewed_ability_potential',
        rubric={'poke':'1 absent; 2 limited/short; 3 ordinary chip; 4 strong repeated safe harassment; 5 exceptional artillery. Reach, unit collision/piercing and damage falloff, missile/cast/impact delay, cooldown, costs and commitment jointly considered; no invented hit probability.',
                'engage':'1 absent; 2 soft/close setup; 3 conditional catch; 4 strong initiation; 5 premier reliable initiation'},
        delivery_limits='Client raw flags are not a complete collision simulator. AoE explosions, bounces, target caps and post-hit damage changes need ability descriptions; missing numeric speed remains unknown. Cast range is not width; raw cooldown arrays retain client indexing.',
        assumptions='Ordinary role/build, base kit, no Flash/item mobility. Cooldowns, reach, commitment and conditions considered. Raw range is not spell width. Unknown is null; 1 is reviewed absence. Not hit probability, measured damage or winrate.',champions=champions)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--client-spells',type=Path,required=True);args=parser.parse_args()
    raw=args.source.read_bytes();result=build(json.loads(raw),args.client_spells);result['source_sha256']=hashlib.sha256(raw).hexdigest()
    out=Path(__file__).resolve().parents[1]/'erospredictor/data/champion_poke_engage_profiles.json'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Reviewed',len(result['champions']),'pending',len(PENDING))
