"""Experimental descriptive profiles. Never imported by inference models.

Observed values are unweighted sums and valid sample counts, by patch/role/tier.
Gameplay presets are editable heuristics, not measured matchup evidence.
"""

import json
import math
from pathlib import Path
from services.update_progress import atomic_json
from services.trait_metrics import (DAMAGE_KEYS, POSITIVE_DAMAGE_KEYS, PHASE_PREFIX,
    damage_rate, phase_profiles, phase_status, tag_priority, balanced_damage_score)

from services.frontline_metrics import rates as frontline_rates, frontline
from services.composite_traits import combinations

DATA = Path(__file__).resolve().parents[1] / "data"
LABELS = {"frontline": "Frontline", "engage": "Engage",
          "peel": "Peel / disengage", "cc": "CC-erő", "cc_access": "CC alkalmazhatóság",
          "hard_cc": "Hard CC", "soft_cc": "Soft CC",
          "cc_use": "Mért CC-kihasználás",
          "burst": "Burst", "sustained": "Folyamatos sebzés", "percent_health": "% HP sebzés", "hp_stacking": "HP stacking",
          "waveclear": "Waveclear", "poke": "Poke", "mobility": "Harci mobilitás",
          "early": "Early WR", "mid": "Mid WR", "late": "Late WR",
          "range": "Harci távolság", "reach": "Elérési távolság", "spacing": "Távolságtartás",
          "team_sustain": "Ally sustain", "self_sustain": "Self sustain", "map_presence": "Map presence",
          "physical_damage": "Fizikai sebzés", "magic_damage": "Mágikus sebzés", "true_damage": "High True damage",
          "overall_damage": "Sok összsebzés", "balanced_damage": "Kiegyensúlyozott sebzés",
          "aoe_damage": "Területi sebzés", "single_target_damage": "Egycélpontos sebzés"}
# Reviewable starting points only. Empty fields remain unknown.
PRESETS = {
    "Tank": {"frontline": 4, "peel": 3, "range": 1},
    "Fighter": {"frontline": 3, "sustained": 4, "range": 1},
    "Assassin": {"burst": 4, "range": 2, "frontline": 1},
    "Mage": {"burst": 3, "waveclear": 4, "range": 4},
    "Marksman": {"sustained": 4, "range": 4, "frontline": 1},
    "Support": {"peel": 3},
}


def read_document(path, default=None):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else (default or {})
    except (OSError, ValueError):
        return default or {}


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def extract_observations(info):
    """Extract no identities, builds or timelines. Missing values have no sample."""
    observations = []
    roles = {"TOP": 0, "JUNGLE": 1, "MIDDLE": 2, "BOTTOM": 3, "UTILITY": 4}
    for player in info.get("participants", []):
        if not isinstance(player, dict) or player.get("teamPosition") not in roles:
            continue
        duration = player.get("timePlayed", info.get("gameDuration"))
        if not finite(duration) or duration < 300:
            continue
        minutes = duration / 60
        metrics = {}
        fields = {"cc_seconds_per_min": "timeCCingOthers", "damage_per_min": "totalDamageDealtToChampions",
                  "mitigated_per_min": "damageSelfMitigated", "taken_per_min": "totalDamageTaken",
                  "healing_per_min": "totalHeal", "ally_heal_per_min": "totalHealsOnTeammates",
                  "ally_shield_per_min": "totalDamageShieldedOnTeammates", "gold_per_min": "goldEarned"}
        fields.update({f"spell{slot}_casts_per_min": f"spell{slot}Casts" for slot in range(1, 5)})
        fields.update({kind+"_damage_per_min": kind+"DamageDealtToChampions" for kind in ("physical", "magic", "true")})
        for name, field in fields.items():
            if finite(player.get(field)):
                metrics[name] = player[field] / minutes
        heal, ally = player.get("totalHeal"), player.get("totalHealsOnTeammates")
        if finite(heal) and finite(ally) and heal >= ally:
            metrics["self_heal_per_min"] = (heal-ally)/minutes
        damage = player.get("totalDamageDealtToChampions")
        if finite(damage) and damage > 0:
            for name, field in (("physical_share", "physicalDamageDealtToChampions"),
                                ("magic_share", "magicDamageDealtToChampions"), ("true_share", "trueDamageDealtToChampions")):
                if finite(player.get(field)) and player[field] <= damage:
                    metrics[name] = player[field] / damage
        challenges = player.get("challenges") or {}
        if isinstance(challenges, dict) and finite(challenges.get("enemyChampionImmobilizations")):
            metrics["immobilizations_per_min"] = challenges["enemyChampionImmobilizations"] / minutes
        if isinstance(player.get("win"), bool):
            phase = "early" if minutes < 20 else "mid" if minutes < 30 else "late"
            metrics[f"observed_win_{phase}"] = float(player["win"])
            new_phase = "early" if minutes < 23 else "mid" if minutes < 34 else "late"
            metrics[PHASE_PREFIX+new_phase] = float(player["win"])
        champion = player.get("championId")
        if isinstance(champion, int) and not isinstance(champion, bool) and champion > 0 and metrics:
            observations.append({"champion": champion, "role": roles[player["teamPosition"]],
                                 "metrics": {name: [value, 1] for name, value in metrics.items()}})
    return observations


def merge_metrics(first, second):
    result = {key: list(value) for key, value in first.items()}
    for key, (total, count) in second.items():
        previous = result.get(key, [0, 0])
        result[key] = [previous[0] + total, previous[1] + count]
    return result


def export_observations(db, patches, path, tiers=None, region=None, report=None):
    query = getattr(db, "get_trait_aggregates", None)
    if not callable(query):
        return False
    patches = sorted(set(patches), key=lambda p: tuple(map(int, p.split("."))))[-5:]
    rows = query(patches, tiers=tiers, region=region)
    if report is not None:
        report.update(patches=patches, rows=len(rows), phase_samples=sum(
            value[1] for row in rows for key, value in row.get("metrics", {}).items() if key.startswith(PHASE_PREFIX)))
    atomic_json(path, {"version": 1, "patches": patches, "rows": rows,
                       "method": "unweighted_observation_sums", "region": region})
    return True


class TraitLibrary:
    def __init__(self, basics=None, observations=None, overrides=None, capabilities=None, control_profiles=None, damage_shapes=None, health_damage=None, poke_engage=None):
        self.basics = basics if basics is not None else read_document(DATA / "champion_trait_basics.json")
        self.observations = observations if observations is not None else read_document(DATA / "champion_trait_observations.json")
        if overrides is None:
            from services.client_settings import settings_path
            overrides = read_document(settings_path().with_name("champion_trait_profiles.json"))
        self.overrides = overrides
        self.capabilities = capabilities if capabilities is not None else read_document(DATA / "champion_mobility_profiles.json")
        self.control_profiles = control_profiles if control_profiles is not None else read_document(DATA / "champion_control_profiles.json")
        self.damage_shapes = damage_shapes if damage_shapes is not None else read_document(DATA / "champion_damage_shape_profiles.json")
        self.health_damage = health_damage if health_damage is not None else read_document(DATA / "champion_health_damage_profiles.json")
        self.poke_engage = poke_engage if poke_engage is not None else read_document(DATA / "champion_poke_engage_profiles.json")
        self.enemy_riots = ()
        self._reference_teams = {}
        self.patches = sorted(set(self.observations.get("patches", [])), key=lambda p: tuple(map(int, p.split("."))))[-5:]
        self._measured = {}
        for row in self.observations.get("rows", []):
            if row.get("patch") not in self.patches:
                continue
            for tier in set((row.get("tier"), "MIXED")):
                key = (str(row.get("champion")), row.get("role"), tier)
                self._measured[key] = merge_metrics(self._measured.get(key, {}), row.get("metrics", {}))
        self._frontline_baselines = {}
        for (_, _, tier), metrics in self._measured.items():
            for key, (rate, count, _) in frontline_rates(metrics).items():
                total, n = self._frontline_baselines.get((tier, key), (0, 0))
                self._frontline_baselines[tier, key] = (total+rate*count, n+count)
        from services.sustain_metrics import sustain_rates
        self._sustain_baselines = {}
        for (_, role, tier), metrics in self._measured.items():
            for key,(rate,n,_) in sustain_rates(metrics).items():
                total,count=self._sustain_baselines.get((role,tier,key),(0,0))
                self._sustain_baselines[role,tier,key]=(total+rate*n,count+n)
        self._damage_baselines = {}
        for (_, _, tier), metrics in self._measured.items():
            for kind in ("physical", "magic", "true", "overall"):
                value = damage_rate(metrics, kind)
                if value:
                    rate, count, _ = value
                    total, n = self._damage_baselines.get((tier, kind), (0, 0))
                    self._damage_baselines[tier, kind] = (total+rate*count, n+count)

    def measured(self, riot, role, tier):
        return self._measured.get((str(riot), role, tier), {})

    def for_opponents(self, riots):
        """Contextual descriptive copy; no inference model or shared mutation."""
        from copy import copy
        result = copy(self)
        result.enemy_riots = tuple(sorted(set(map(str, riots))))
        return result

    def profile(self, riot, role, tier="MIXED"):
        base = self.basics.get("champions", {}).get(str(riot), {})
        values, sources = {}, {}
        for tag in base.get("tags", []):
            for key, value in PRESETS.get(tag, {}).items():
                values[key] = max(values.get(key, 0), value)
                sources[key] = "osztályalapú kísérleti becslés"
        # Effective range is intentionally editable and distinct from attackrange.
        if base.get("name") in ("Zed", "Urgot"):
            values["range"] = 2
            sources["range"] = "kísérleti harcitáv-korrekció"
        name = base.get("name")
        review = self.capabilities.get("champions", {}).get(str(riot), {})
        if name and review.get("name") == name:
            for key in ("mobility", "map_presence"):
                score = review.get(key)
                if finite(score) and 1 <= score <= 5:
                    values[key] = score
                    sources[key] = (f"kísérleti képességprofil · {self.capabilities.get('patch', '?')} · "
                        f"{review.get(key+'_reason', '')} · {review.get('source', '')}")
            if name == "Sylas" and "map_presence" in values:
                ultimates = self.capabilities.get("champions", {})
                candidates = [(ultimates.get(enemy, {}).get("ultimate_map_presence", 1),
                               ultimates.get(enemy, {}).get("name", enemy)) for enemy in self.enemy_riots]
                score, enemy = max([(2, "alapkit")] + candidates)
                values["map_presence"] = score
                sources["map_presence"] += f" · aktuális ellopható R: {enemy}, {score}/5; lehetőség, nem ellopott/használatra kész ulti"
        control = self.control_profiles.get("champions", {}).get(str(riot), {})
        if name and control.get("name") == name:
            for key in ("cc", "hard_cc", "soft_cc", "cc_access"):
                value = control.get("values", {}).get(key)
                if value is None:
                    values.pop(key, None)
                    sources[key] = "Egyeztetésre váró képességprofil; nem mért érték."
                elif finite(value) and 1 <= value <= 5:
                    values[key] = value
                    sources[key] = (f"Kísérleti CC/follow-up profil · {self.control_profiles.get('patch', '?')} · "
                        f"{control.get('reason', '')} · {control.get('source', '')}")
        shape = self.damage_shapes.get("champions", {}).get(str(riot), {})
        if name and shape.get("name") == name:
            for key in ("aoe_damage", "single_target_damage"):
                value = shape.get("values", {}).get(key)
                if finite(value) and 1 <= value <= 5:
                    values[key] = value
                    sources[key] = (f"Kísérleti sebzéspotenciál · {self.damage_shapes.get('patch', '?')} · "
                        f"{shape.get('reason', '')} · {shape.get('source', '')}; nem mért AoE/ST arány")
        reviewed = self.poke_engage.get("champions", {}).get(str(riot), {})
        if name and reviewed.get("name") == name:
            for key in ("poke", "engage"):
                value = reviewed.get("values", {}).get(key)
                if value is None:
                    values.pop(key, None)
                    sources[key] = "Needs review"
                elif finite(value) and 1 <= value <= 5:
                    values[key] = value
                    sources[key] = reviewed.get("reason", "") + " · " + reviewed.get("source", "")
        health = self.health_damage.get("champions", {}).get(str(riot), {})
        if name and health.get("name") == name:
            for key, score in health.get("values", {}).items():
                if key in LABELS and finite(score) and 1 <= score <= 5:
                    values[key] = score
                    sources[key] = health.get("reasons", {}).get(key, health.get("reason", "Ability estimate")) + " · " + health.get("source", "")
        measured = self.measured(riot, role, tier)
        durability = frontline(measured, self._frontline_baselines, tier)
        if durability:
            values["frontline"] = durability["score"]
            sources["frontline"] = ("Experimental observed tanking proxy: mitigation 55%, damage taken 25%, self-healing 20%; "
                f"n={durability['samples']}; " + ("legacy healing estimate; " if durability["estimated"] else "measured rates; ")
                + "; ".join(f"{caption}: {durability['rates'][key]:.1f}/min" for key,caption in (("mitigated_per_min", "Mitigation"), ("taken_per_min", "Damage taken"), ("self_heal_per_min", "Self-healing")))
                + ". Not a direct survivability measurement.")
        from services.hp_stacker import rating
        hp_score = rating(measured)
        if hp_score is not None:
            values["hp_stacking"] = hp_score
            sources["hp_stacking"] = "Measured end-of-match HP bands: " + "; ".join(
                f"{caption}: {measured.get(key, [0,0])[0]:g}/{measured.get(key, [0,0])[1]}"
                for key,caption in (("hp_end_3500","3500+"),("hp_end_4000","4000+"),("hp_end_high","4500+")))
        damage_details = {}
        for key, kind in dict(DAMAGE_KEYS, overall_damage="overall").items():
            rate = damage_rate(measured, kind)
            total, n = self._damage_baselines.get((tier, kind), (0, 0))
            if rate and n >= 100 and total > 0:
                dpm, samples, estimated = rate
                baseline = total/n
                values[key] = max(1, min(5, 1+2*dpm/baseline))
                damage_details[kind] = dict(dpm=dpm, baseline=baseline, samples=samples, estimated=estimated)
                sources[key] = (f"{dpm:.1f}/perc; rangon belüli összes szerepkör átlaga {baseline:.1f}/perc; "
                    f"n={samples}; " + ("régi arány × DPM becslés" if estimated else "mért típusonkénti sebzés/perc"))
        if "true_damage" in values:
            true=damage_details.get("true",{}).get("dpm",0)
            overall=damage_details.get("overall",{}).get("dpm",0)
            if not overall or true<max(50,overall*.1):values["true_damage"]=min(3,values["true_damage"])
        balance = balanced_damage_score(damage_details)
        if balance is not None:
            values["balanced_damage"] = balance
            sources["balanced_damage"] = ("Fizikai és mágikus DPM is legalább saját átlagának 75%-a, "
                "mindkettő legalább az összsebzés 25%-a, össz-DPM legalább átlagos. "
                + " · ".join(sources[key] for key in ("physical_damage", "magic_damage", "overall_damage")))
        phases = phase_profiles(measured)
        for key, detail in phases.items():
            values[key] = detail["score"]
            sources[key] = (f"Meccsvégi {key} WR {detail['wr']:.1%}, saját alap-WR {detail['baseline']:.1%}, "
                f"eltérés {detail['delta']*100:+.1f}%; n={detail['samples']}/{detail['baseline_samples']}; "
                "23/34 perces időhatárok; nem játékon belüli erősségmérés")
        cc_total, cc_samples = measured.get("cc_seconds_per_min", (0, 0))
        if cc_samples >= 30:
            values["cc_use"] = 1 + 4 * min(1, cc_total / cc_samples / 6)
            sources["cc_use"] = f"megfigyelt kontroll/perc · n={cc_samples}; kísérleti 0–6 s/perc skála, nem CC-nehézség"
        from services.sustain_metrics import sustain_scores
        sustains=sustain_scores(measured,self._sustain_baselines,role,tier)
        for key,detail in sustains.items():
            values[key]=detail['score']
            sources[key]=f"{detail['rate']:.1f}/min; role baseline {detail['baseline']:.1f}/min; n={detail['samples']}; " + ("estimated self-healing" if detail['estimated'] else "measured sustain")
        manual = self.overrides.get(str(riot), {})
        for entry in (manual.get("all", {}), manual.get(str(role), {})):
            for key, value in entry.items():
                if key in LABELS and value is None:
                    phases.pop(key, None)
                    values.pop(key, None)
                    sources.pop(key, None)
                    continue
                if key in LABELS and finite(value) and 1 <= value <= 5:
                    phases.pop(key, None)
                    values[key], sources[key] = float(value), "kézzel megadott"
        # Observations stay descriptive: no CC 'difficulty' or HP-damage inference.
        evidence = {}
        kinds = dict(DAMAGE_KEYS, overall_damage="overall")
        for key in values:
            if sources.get(key) == "kézzel megadott":
                evidence[key] = "manual"
            elif key == "frontline" and durability:
                evidence[key] = "estimated" if durability["estimated"] else "measured"
            elif key in sustains:
                evidence[key] = "estimated" if sustains[key]["estimated"] else "measured"
            elif key in ("cc_use", "hp_stacking") or key in phases:
                evidence[key] = "measured"
            elif key in kinds:
                evidence[key] = "estimated" if damage_details.get(kinds[key], {}).get("estimated", True) else "measured"
            elif key == "balanced_damage":
                evidence[key] = "measured" if damage_details and not any(damage_details[kind]["estimated"] for kind in ("physical", "magic", "overall") if kind in damage_details) else "estimated"
            else:
                evidence[key] = "ability_estimate"
        return {"values": values, "sources": sources, "metrics": measured, "evidence": evidence,
                "damage_details": damage_details, "phase_details": phases, "phase_status": phase_status(measured),
                "samples": max((value[1] for value in measured.values()), default=0),
                "attack_range": base.get("stats", {}).get("attackrange"), "name": base.get("name", str(riot))}

    def accepts(self, riot, role, tier, tags, minimum=3, match_all=True):
        values = self.profile(riot, role, tier)["values"]
        results = [values.get(tag, 0) >= minimum for tag in tags if tag in LABELS]
        return (all(results) if match_all else any(results)) if results else True


def team_summary(profiles):
    result = {}
    for key in LABELS:
        values = sorted((p["values"][key] for p in profiles if key in p["values"]), reverse=True)
        if not values:
            result[key] = {"score": None, "known": 0}
            continue
        if key in ("frontline", "engage", "peel", "waveclear", "poke", "team_sustain", "self_sustain", "map_presence", "aoe_damage", "single_target_damage", "percent_health", "max_health_damage", "current_health_damage", "missing_health_damage"):
            score = values[0] if len(values) == 1 else .65 * values[0] + .35 * values[1]
        elif key == "cc":
            score = min(5, values[0] + .15 * sum(max(0, value - 1) for value in values[1:]))
        else:
            score = sum(values) / len(values)
        result[key] = {"score": score, "known": len(values)}
        result[key]["measured"] = all(p.get("evidence", {}).get(key) == "measured" for p in profiles if key in p["values"])
    result["range_mix"] = {"közel": 0, "közép": 0, "távol": 0, "ismeretlen": 0}
    for profile in profiles:
        value = profile["values"].get("range")
        result["range_mix"]["ismeretlen" if value is None else "közel" if value <= 2 else "közép" if value < 4 else "távol"] += 1
    damage, known = {key: 0 for key in ("physical", "magic", "true")}, 0
    for profile in profiles:
        metrics = profile.get("metrics", {})
        dpm, n = metrics.get("damage_per_min", (0, 0))
        if n < 20 or not all(metrics.get(key+"_share", (0, 0))[1] >= 20 for key in damage):
            continue
        known += 1
        for key in damage:
            total, count = metrics[key+"_share"]
            damage[key] += dpm/n * total/count
    total = sum(damage.values())
    result["damage_mix"] = {key: value/total for key, value in damage.items()} if total else {}
    result["damage_known"] = known
    result["damage_rates"] = {}
    for kind in ("physical", "magic", "true", "overall"):
        details = [p.get("damage_details", {}).get(kind) for p in profiles]
        details = [detail for detail in details if detail]
        if details:
            result["damage_rates"][kind] = dict(dpm=sum(d["dpm"] for d in details),
                baseline=sum(d["baseline"] for d in details), known=len(details),
                estimated=any(d["estimated"] for d in details))
            key = "overall_damage" if kind == "overall" else next(key for key, value in DAMAGE_KEYS.items() if value == kind)
            info = result["damage_rates"][kind]
            if kind in ("overall", "true"):
                result[key]["score"] = max(1, min(5, 1+2*info["dpm"]/info["baseline"]))
            result[key]["detail"] = (f"{info['dpm']:.1f}/perc; referencia {info['baseline']:.1f}/perc; "
                f"{len(details)}/{len(profiles)} ismert; " + ("részben régi arány × DPM becslés" if info['estimated'] else "mért DPM"))
    true_info=result['damage_rates'].get('true',{})
    total_info=result['damage_rates'].get('overall',{})
    if true_info and (not total_info or true_info['dpm'] < max(50,total_info['dpm']*.1)):
        result['true_damage']['score']=min(3,result['true_damage']['score'])
    # Balance is a team property: a physical carry plus a mage can satisfy it
    # even when neither champion has mixed damage individually. Use the same
    # fully-known cohort for all three rates, never unmatched partial sums.
    cohort = [p["damage_details"] for p in profiles
              if all(kind in p.get("damage_details", {}) for kind in ("physical", "magic", "overall"))]
    if cohort:
        combined = {kind: {field: sum(d[kind][field] for d in cohort) for field in ("dpm", "baseline")}
                    for kind in ("physical", "magic", "overall")}
        balance = balanced_damage_score(combined)
        result["balanced_damage"] = dict(score=balance, known=len(cohort),
            measured=not any(d[kind]["estimated"] for d in cohort for kind in ("physical", "magic", "overall")),
            status="Nem éri el a küszöböt" if balance is None else "",
            detail="Az ismert hősök összeadott DPM-je alapján: " + "; ".join(
                f"{kind}: {detail['dpm']:.1f}/perc, átlag {detail['baseline']:.1f}/perc" for kind, detail in combined.items())
                + ("; részben régi arány × DPM becslés" if any(d[kind]["estimated"] for d in cohort
                    for kind in ("physical", "magic", "overall")) else "; mért DPM"))
    for phase in ("early", "mid", "late"):
        details = [p.get("phase_details", {}).get(phase) for p in profiles]
        details = [detail for detail in details if detail]
        if not details:
            statuses = [p.get("phase_status", {}).get(phase) for p in profiles]
            statuses = [status for status in statuses if status]
            if statuses:
                texts = {status["text"] for status in statuses}
                result[phase]["status"] = next(iter(texts)) if len(texts) == 1 else "Eltérés nem igazolható"
                result[phase]["detail"] = "\n".join(status["detail"] for status in statuses)
        if details:
            delta = sum(detail["delta"] for detail in details)/len(details)
            result[phase]["score"] = max(1, min(5, 3+delta/.05))
            result[phase]["known"] = len(details)
            result[phase]["phase_delta"] = delta
            result[phase]["phase_known"] = len(details)
            result[phase]["detail"] = (f"Hősönkénti saját alap-WR-hez viszonyított meccsvégi WR-eltérés átlaga: "
                f"{delta*100:+.1f}%; {len(details)}/{len(profiles)} ismert. 23/34 perces időhatárok; nem csapat-winrate.")
    return result


def fit_notes(profile, allies):
    summary = team_summary(allies)
    additions = [LABELS[key] for key in ("frontline", "engage", "peel", "waveclear", "team_sustain")
                 if profile["values"].get(key, 0) >= 3 and
                 (summary[key]["score"] is None or summary[key]["score"] < 3)]
    return additions[:2]


def composition_outliers(library, picks, tier="MIXED", distributions=None, limit=3):
    """Compare the visible roles with reproducible, role-frequency-weighted teams.

    This is a descriptive profile reference, never a winrate model. Unknowns
    are excluded on both sides, with a minimum coverage and effect threshold.
    """
    import random
    from services.role_distribution import role_probabilities
    actual = [library.profile(riot, role, tier) for riot, role in picks]
    summary = team_summary(actual)
    if not picks:
        return {"tags": [], "picks": 0, "note": "Még nincs kiválasztott hős."}
    roles = tuple(sorted(role for _, role in picks))
    key = (tier, roles, id(distributions), library.enemy_riots)
    if not hasattr(library, "_reference_teams"):
        library._reference_teams = {}
    if key not in library._reference_teams:
        pools = {}
        riots = set(library.basics.get("champions", {})) | set(library.overrides)
        for role in roles:
            pool = []
            for riot in sorted(riots):
                probabilities, total = role_probabilities(distributions or {}, riot, tier)
                if total and probabilities[role] >= .05:
                    pool.append((riot, probabilities[role] * total))
            pools[role] = pool
        references = []
        rng = random.Random(1701)
        for _ in range(128):
            selected, profiles = set(), []
            for role in roles:
                choices = [(riot, weight) for riot, weight in pools[role] if riot not in selected]
                if not choices:
                    break
                riot = rng.choices([item[0] for item in choices], weights=[item[1] for item in choices])[0]
                selected.add(riot)
                profiles.append(library.profile(riot, role, tier))
            if len(profiles) == len(roles):
                references.append(team_summary(profiles))
        library._reference_teams[key] = references
    references = library._reference_teams[key]
    coverage = max(1, math.ceil(len(picks) * .6))
    tags = []
    eligible_metrics = 0
    descriptive = {"range": ("Hosszú harci táv", "Rövid harci táv"),
                   "reach": ("Nagy elérés", "Kis elérés"),
                   "spacing": ("Erős távolságtartás", "Kevés távolságtartás")}
    for metric, caption in LABELS.items():
        value = summary[metric]
        if metric in POSITIVE_DAMAGE_KEYS:
            if value["known"] >= coverage and value["score"] is not None and value["score"] >= 3.5:
                tags.append(dict(key=metric, label=caption, direction="high", descriptive=False,
                    score=value["score"], mean=3, delta=value["score"]-3, deviation=(value["score"]-3)/.5,
                    known=value["known"], tooltip=value.get("detail", ""), measured=value.get("measured", False)))
            continue
        if "phase_delta" in value:
            if value["phase_known"] < coverage:
                continue
            shift = value["phase_delta"]
            if abs(shift) >= .03:
                tags.append(dict(key=metric, label=caption, direction="high" if shift > 0 else "low",
                    descriptive=False, score=value["score"], mean=3, delta=value["score"]-3,
                    deviation=abs(shift)/.05, known=value["phase_known"], tooltip=value["detail"], measured=True))
            continue
        reference = [item[metric]["score"] for item in references
                     if item[metric]["known"] >= coverage and item[metric]["score"] is not None]
        if metric in DAMAGE_KEYS:
            # A common absolute-DPM baseline across all roles; no 100% split
            # and no support-only normalization that would inflate tank damage.
            reference = [3]*32
        if value["known"] < coverage or len(reference) < 32:
            continue
        eligible_metrics += 1
        mean = sum(reference) / len(reference)
        spread = math.sqrt(sum((score - mean)**2 for score in reference) / len(reference))
        delta = value["score"] - mean
        z = delta / max(.35, spread)
        mild = metric in ("map_presence", "physical_damage", "magic_damage") or (delta > 0 and metric in ("frontline", "engage", "peel", "waveclear", "team_sustain"))
        if abs(delta) < (.35 if mild else .5) or abs(z) < (.75 if mild else 1):
            continue
        direction = "high" if delta > 0 else "low"
        label = (descriptive[metric][0 if delta > 0 else 1] if metric in descriptive else
                 ("Erős " if delta > 0 else "Kevés ") + caption)
        if metric == "true_damage":
            label = caption
        if "phase_delta" in value:
            label = caption
        tags.append(dict(key=metric, label=label, direction=direction, descriptive=metric in descriptive,
                         score=value["score"], mean=mean, delta=delta, deviation=abs(z), known=value["known"],
                         tooltip=value.get("detail", ""), measured=value.get("measured", False)))
    tags = [tag for tag in tags if not (tag["key"] in {"percent_health", "hp_stacking", "true_damage", "max_health_damage", "current_health_damage", "missing_health_damage"} and tag["direction"] == "low")]
    tags.sort(key=lambda item: item["deviation"], reverse=True)
    return {"tags": tags if limit is None else tags[:max(0, min(8, limit))], "picks": len(picks), "references": len(references),
            "note": "Szerepkörhöz illesztett profilreferencia; kísérleti becslés." if tags else
                    "Kevés profiladat a megbízható összehasonlításhoz." if not eligible_metrics else
                    "Nincs nagy eltérés a profilreferenciától."}


def display_candidates(candidates, profiles, team=False):
    """Eligibility only: preserve the existing selection priority and budgets."""
    # Average combat range describes sustained fighting, but an artillery
    # champion can already provide the team's ranged harassment. Require both
    # traits on the same known champion; melee poke or unrelated range isn't
    # enough to establish that option. Keep individual champion tags intact.
    long_poke = team and any(
        profile["values"].get("poke", 0) >= 4
        and max(profile["values"].get("range", 0), profile["values"].get("reach", 0)) >= 4
        for profile in profiles)
    if long_poke:
        candidates = [item for item in candidates if not (
            item.get("key") == "can_be_kited"
            or item.get("key") == "range" and (
                item.get("direction") == "low" or item.get("score", 3) < 3))]
    candidates=[item for item in candidates if not (
        item.get("key")=="true_damage" and item.get("tone")=="negative"
        or item.get("key") in ("team_sustain","self_sustain") and (team or item.get("tone")=="negative" or item.get("score",5)<3.5)
        or item.get("key")=="map_presence" and item.get("tone")=="negative" and item.get("score",3)>1.5)]
    true=sum(p.get("damage_details",{}).get("true",{}).get("dpm",0) for p in profiles)
    overall=sum(p.get("damage_details",{}).get("overall",{}).get("dpm",0) for p in profiles)
    if team and overall and true/overall>=.1:
        candidates=[item for item in candidates if not (item.get("key") in ("physical_damage","magic_damage") and item.get("tone")=="negative" and item.get("score",3)>1.5)]
    cc_keys = {"cc", "hard_cc", "soft_cc", "cc_access"}
    observed_cc = any(p.get("metrics", {}).get("cc_seconds_per_min", [0,0])[1] >= 30
                      and p["values"].get("cc_use", 0) >= 3.5
                      and p["values"].get("cc", 0) >= 3.5 for p in profiles)
    return [item for item in candidates if not (
        item.get("key") == "cc_use"
        or item.get("key") == "team_sustain" and item.get("tone") == "negative"
        or not team and item.get("parents")
        or (item.get("key") in cc_keys or cc_keys.intersection(item.get("parents", [])))
           and item.get("key") != "wombo_combo" and (not observed_cc or item.get("tone") == "negative"))]


def _balanced_tags(candidates, team=False):
    """Hero cap 3/2 or 2/3; team cap 5/3, 3/5 or 4/4. No forced filling."""
    if team and any(item.get("key") in DAMAGE_KEYS and item.get("tone") == "negative" for item in candidates):
        # The mild type-deficit threshold can overlap the balance tolerance.
        # A concrete shortfall takes precedence, before applying display caps.
        candidates = [item for item in candidates if item.get("key") != "balanced_damage"]
    # Parent evidence and priorities are inherited, rather than a new arbitrary score.
    by_key = {item.get("key"): item for item in candidates}
    candidates = [dict(item, parent_tags=[by_key.get(key, next((parent for parent in item.get("parent_tags", []) if parent.get("key") == key), {"key": key})) for key in item.get("parents", [])]) if item.get("parents") else item for item in candidates]
    candidates = sorted(candidates, key=lambda item: (tag_priority(item), bool(item.get("parents")), item.get("priority", 0)), reverse=True)
    groups = {tone: [item for item in candidates if (item["tone"] == "negative") == (tone == "negative")]
              for tone in ("positive", "negative")}
    dominant = max(groups, key=lambda tone: (len(groups[tone]),
                   sum(item.get("priority", 0) for item in groups[tone][:5])))
    caps = {tone: 3 if tone == dominant else 2 for tone in groups}
    if team:
        caps = {tone: 5 if tone == dominant else 3 for tone in groups}
        other = "negative" if dominant == "positive" else "positive"
        dominant_items, other_items = groups[dominant], groups[other]
        if (len(other_items) >= 4 and other_items[3].get("extreme") and
                (len(dominant_items) < 5 or other_items[3]["priority"] > dominant_items[4]["priority"])):
            caps = {"positive": 4, "negative": 4}
    selected = []
    counts = {"positive": 0, "negative": 0}
    for item in candidates:
        if item.get("key") in {"percent_health", "max_health_damage", "current_health_damage", "missing_health_damage"} and any("percent_health" in chosen.get("parents", []) for chosen in selected):
            continue
        if any(item.get("key") in chosen.get("parents", []) or set(item.get("parents", [])) & ({chosen.get("key")} | set(chosen.get("parents", []))) for chosen in selected):
            continue
        tone = "negative" if item["tone"] == "negative" else "positive"
        if len(selected) >= (4 if team else 3) and not item.get("extreme"):
            continue
        if counts[tone] < caps[tone]:
            selected.append(item)
            counts[tone] += 1
    return selected


def composition_summary(library, picks, tier="MIXED", distributions=None):
    """Prediction-side team summary with the same sparse 5/3–4/4–3/5 budget."""
    result = composition_outliers(library, picks, tier, distributions, limit=None)
    candidates = [dict(tag,
                       tone="descriptive" if tag["descriptive"] else
                            "positive" if tag["direction"] == "high" else "negative",
                       priority=tag["deviation"],
                       extreme=abs(tag["delta"]) >= 1 and tag["deviation"] >= 1.5)
                  for tag in result["tags"]]
    profiles = [library.profile(riot, role, tier) for riot, role in picks]
    from services.hp_stacker import deficit, filter_tags
    candidates += deficit(library, profiles, tier)
    candidates += combinations(team_summary(profiles), len(picks))
    candidates = filter_tags(library, candidates, tier, team=True)
    return dict(result, tags=_balanced_tags(display_candidates(candidates, profiles, team=True), team=True))


def recommendation_badges(library, riot, role, tier, distributions=None):
    """Salient known traits only, with a 3/2 or 2/3 cap."""
    profile = library.profile(riot, role, tier)
    outliers = composition_outliers(library, [(riot, role)], tier, distributions, limit=None)["tags"]
    candidates, used = [], set()
    descriptive = {"range", "reach", "spacing"}
    for tag in outliers:
        key = tag["key"]
        if key in DAMAGE_KEYS and tag["direction"] == "low":
            continue
        label = (LABELS[key]
                 if key in profile.get("phase_details", {}) else tag["label"] if tag["descriptive"] else LABELS[key])
        candidates.append({"key": key, "label": label,
                           "tone": "descriptive" if tag["descriptive"] else
                                   "positive" if tag["direction"] == "high" else "negative",
                           "priority": 10 + tag["deviation"],
                           "extreme": abs(tag["delta"]) >= 1 and tag["deviation"] >= 1.5,
                           "score": tag["score"],
                           "measured": profile.get("evidence", {}).get(key) == "measured",
                           "tooltip": f"{tag['score']:.2f}/5 · szerepköri referencia: {tag['mean']:.2f}/5 · " + profile['sources'].get(key, '')})
        used.add(key)
    extreme = sorted(profile["values"].items(), key=lambda item: abs(item[1]-3), reverse=True)
    for key, value in extreme:
        if key in DAMAGE_KEYS and value < 3.5:
            continue
        if key in {"percent_health", "hp_stacking", "true_damage", "max_health_damage", "current_health_damage", "missing_health_damage"} and value < 4:
            continue
        if key in POSITIVE_DAMAGE_KEYS and value < 3.5:
            continue
        positive_min = 3.5 if key in POSITIVE_DAMAGE_KEYS or key in ("map_presence", "frontline", "engage", "peel", "waveclear", "team_sustain", "physical_damage", "magic_damage") else 4
        negative_max = 2.5 if key in ("map_presence", "physical_damage", "magic_damage") else 2
        if key in used or key in descriptive or negative_max < value < positive_min:
            continue
        label = (LABELS[key]
                 if key in profile.get("phase_details", {}) else LABELS[key])
        candidates.append({"key": key, "label": label, "tone": "positive" if value >= positive_min else "negative",
                           "priority": abs(value-3),
                           "extreme": value >= 4.5 or value <= 1.5,
                           "score": value,
                           "measured": profile.get("evidence", {}).get(key) == "measured",
                           "tooltip": f"{value:.2f}/5 · {profile['sources'].get(key, 'kísérleti profil')}"})
    from services.hp_stacker import filter_tags
    return _balanced_tags(display_candidates(filter_tags(library, candidates, tier), [profile]))


def recommendation_team_digest(library, picks, tier, distributions=None):
    result = composition_outliers(library, picks, tier, distributions, limit=None)
    if not picks:
        return {"character": [], "needs": [], "note": "Még nincs választott hős."}
    profiles = [library.profile(riot, role, tier) for riot, role in picks]
    summary = team_summary(profiles)
    candidates, used = [], set()
    for tag in result["tags"]:
        candidates.append({"key": tag["key"], "label": tag["label"] if tag["descriptive"] or tag["key"] in ("early", "mid", "late") else LABELS[tag["key"]],
                           "tone": "descriptive" if tag["descriptive"] else
                                   "negative" if tag["direction"] == "low" else "positive",
                           "priority": 10 + tag["deviation"],
                           "score": tag["score"],
                           "measured": tag.get("measured", False),
                           "tooltip": tag.get("tooltip", ""),
                           "extreme": abs(tag["delta"]) >= 1 and tag["deviation"] >= 1.5})
        used.add(tag["key"])
    coverage = max(1, math.ceil(len(picks)*.6))
    for key in ("frontline", "engage", "peel", "waveclear", "sustained", "team_sustain", "map_presence", "physical_damage", "magic_damage", "early", "mid", "late", "aoe_damage", "single_target_damage"):
        score = summary[key]["score"]
        if summary[key]["known"] < coverage or score is None:
            continue
        positive_min = 3.5 if key in ("map_presence", "frontline", "engage", "peel", "waveclear", "team_sustain", "physical_damage", "magic_damage") else 4
        negative_max = 2.5 if key in ("map_presence", "physical_damage", "magic_damage") else 2
        if key not in used and (score >= positive_min or score <= negative_max):
            label = LABELS[key] if "phase_delta" in summary[key] else LABELS[key]
            candidates.append({"key": key, "label": label, "tone": "positive" if score >= positive_min else "negative",
                               "tooltip": summary[key].get("detail", ""),
                               "measured": summary[key].get("measured", False),
                               "score": score, "priority": abs(score-3), "extreme": score >= 4.5 or score <= 1.5})
    from services.hp_stacker import deficit, filter_tags
    candidates += deficit(library, profiles, tier)
    candidates += combinations(summary, len(picks))
    candidates = filter_tags(library, candidates, tier, team=True)
    selected = _balanced_tags(display_candidates(candidates, profiles, team=True), team=True)
    return {"character": [tag["label"] for tag in selected if tag["tone"] != "negative"],
            "needs": [tag["label"] for tag in selected if tag["tone"] == "negative"],
            "character_tags": [tag for tag in selected if tag["tone"] != "negative"],
            "need_tags": [tag for tag in selected if tag["tone"] == "negative"], "note": result["note"]}
