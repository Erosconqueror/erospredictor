# Caedrel AI

A separate desktop application for competitive League of Legends drafts. Start
**`start_caedrel_ai.bat`** (or the console-free `start_caedrel_ai.vbs`) at the
repository root. The existing `install.bat` supplies its Python environment.
The regular Erospredictor application keeps its own launcher and settings.

The app preloads the existing trained models at startup. **ALL RANKS is the
default**; Settings also offers Diamond, Master, Grandmaster, Challenger and
the other individual tiers. It reads the shared catalog, role distribution,
statistical cache and model weights. It does not run the updater, change models,
connect to PostgreSQL or use a Riot API key.

## Using the planner

1. Import competitive history with **Import history**, then select the two teams
   and the tournament. Rosters default to each team's latest known players;
   **Roster** lets you change all five positions independently.
2. Settings controls best-of length, Standard/Full fearless, first picker,
   model tier, last X games **per player and role**, history cutoff and language.
   First picker is independent of blue/red map side. Series rules can change
   before its first action; use New series afterwards.
3. **Plan draft** ranks options for the team currently on turn. Apply a result
   or enter a champion manually. **Auto replan** recalculates after applied actions.
   Picks remain flexible; double-click a pick to lock or change its role.
4. **Details** shows the selected plan's complete continuation, likely final
   roles and the raw shared-model estimate. The main window stays compact.
5. Finish a completed draft by recording the winning team. You can swap map
   sides and choose the next first picker. Save/open an entire series as JSON.

Full fearless excludes **both teams' previous picks**, not previous bans.
Thus game five of a BO5 can have 40 previous picks plus 10 current bans
unavailable. Current picks become excluded for the following game. Winner
identity survives side swaps. The series stops at the required number of wins.
See [Riot's explanation](https://lolesports.com/en-US/news/lol-esports-in-2025).

## Competitive history import

For a ready-to-import public dataset, run **`dev-scripts/download_pro_data.bat`**.
It downloads the latest two calendar years of Leaguepedia scoreboards for the
major domestic leagues (including the 2025 LTA) and MSI, Worlds and First Stand.
It merges the result into Caedrel AI's local history cache (with a backup), and
installs the current roster reference. Restart Caedrel AI afterwards. Existing
settings, drafts and manual player selections are preserved. The standalone CSV
is also available at `caedrel_ai/local-data/tier1_YYYY_YYYY_history.csv`.
To choose years explicitly:

```powershell
.\dev-scripts\download_pro_data.bat --years 2025 2026
```

The downloader also saves `current_rosters.json` with current wiki roster entries
and explicitly listed public Riot ID candidates. When selecting a team, the app
uses its unambiguous current starters, falling back to the latest **played**
roster when no current reference is available. Roster → Current roster applies
the new reference to an existing manual selection. Ambiguous starter slots stay
empty, and historical cutoffs exclude later roster references.
Automatic starters must also have a matching role in the downloaded primary
league history; trainees and unconfirmed roster entries require manual choice.
This avoids automatically treating a content creator's old career role as a
current competitive slot. Wiki rosters remain source claims, not contract verification.
Account candidates are labelled unverified and never
receive guessed tags. This downloader does not fetch solo queue matches, use
Riot credentials, or merge solo queue games into competitive event statistics.
Current wiki data is credited to Leaguepedia contributors under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/); attribution,
coverage dates and rejected/incomplete games are recorded in `manifest.json`.
Source data is excluded from Git. Requests are sequential, with rate-limit
backoff (including MediaWiki's HTTP-200 rate-limit errors). A failed/interrupted
download keeps the previous published CSV and resumes the same frozen query
from `download_checkpoint.json` on the next run with the same years.
Each query groups the five participants of a team together, retrieving up to
2,500 participant records within the normal 500-result limit. Truncated or
ambiguous groups fall back to original participant rows. Complete 5v5 games
are validated before export.
Player identity uses the wiki's explicit title normalization and redirects,
so a spelling/capitalization change does not split one player's history.

Use the CSV files offered by [Oracle's Elixir](https://oracleselixir.com/tools/downloads),
or your own normalized CSV/JSON. Imports merge and deduplicate by
`game_id + side + role`. Oracle's Elixir team summary rows are skipped; invalid
participant rows are reported. Importing the same file again adds no duplicates.
No real pro data is bundled or synthesized. Without imported games, the app
uses shared ranked-role priors and clearly shows the missing history.

Oracle's Elixir columns supported:

`gameid, date, league, year, split, playoffs, side, position, playerid, playername, teamname, champion, result, patch`

`league + year + split + playoffs` identifies the event. Normalized input accepts
the following fields (JSON root is an array or an object with a `records` array):

```json
{
  "records": [
    {
      "game_id": "YOUR_UNIQUE_GAME_ID",
      "date": "2026-11-20T17:00:00Z",
      "event": "YOUR_EVENT",
      "patch": "16.23",
      "team": "YOUR_TEAM",
      "side": "blue",
      "role": "top",
      "player_id": "YOUR_STABLE_PLAYER_ID",
      "player_name": "YOUR_PLAYER",
      "champion": "Ornn",
      "win": true
    }
  ]
}
```

This is a format example, not an actual match. Add one participant record per
role per side for full games. Dates without a timezone are interpreted as UTC.
Roles accept top/jungle/mid/bot/support and their usual aliases, or 0–4.
Champions accept canonical names or **Riot IDs**, never internal model indices.
Use stable player IDs for transfers/name changes. Without an ID, names identify
players; ambiguous equal names cannot be disambiguated automatically.

The history cutoff filters every player, roster and tournament lookup. Current
event meta uses that event's available role samples. Until the selected team has
five games there, its preceding event supplies a gradually reduced fallback.
That fallback is team-specific and precedes its first current-event game.
Player last-X histories follow the player across teams and remain role-specific.
Counts and shrunk personal results guide pool preference; a tiny perfect record
does not become a certain win. Coverage and fallback source appear under teams.
The cutoff filters imported history, **not the dates used to train shared models**.

## Pro solo queue history

**Collect solo queue** launches a separate console using the **default** Riot
key from the project's ignored credentials. The app stays usable while it runs.
Alternatively run `dev-scripts/collect_pro_solo_queue.bat`. With no player limit,
every player/account in the installed public roster registry is considered.
Only explicitly listed supported-region Riot IDs are resolved; no tags or
private alternate accounts are guessed. Multiple professionals claiming the same
PUUID are excluded as ambiguous. A resolved account is still a public source
claim, not proof of ownership. Missing accounts and progress are recorded in
`solo_checkpoint.json`.

The default target is 30 recorded-role games per account, scanning at most 300
ranked solo games per account. UI launches use the saved Role games value as the
target. For larger pools use, for example:

```powershell
.\dev-scripts\collect_pro_solo_queue.bat --target 100 --scan-limit 1000
```

Each participant's recorded `teamPosition` determines role; champion popularity
never substitutes for a missing role. Remakes and other queues are excluded.
The collector respects the shared Riot application/method rate gates and server
Retry-After responses. Regions can run concurrently; no key rotation is used.
Ctrl+C saves progress. Restart with the same options to resume. Transient network
failures retry; an invalid default key stops with the checkpoint preserved.
SQLite caches minimal match fields, avoiding repeated detail requests. One
collector per storage directory is enforced by an OS lock. Public listings can
be incomplete/stale, and reaching the scan limit may yield fewer role games.

`solo_history.json.gz` is separate from tournament history. The personal pool
uses up to the last X pro games **and** the last X solo queue games per player
and role, across the collected accounts, respecting the history cutoff. Coverage
shows Pro/Solo sample counts. Solo queue never changes tournament meta or the
raw ensemble winrate; it influences the existing personal-pool plan preference.
New snapshots are picked up on the next analysis without restarting the app.
The independent console can keep collecting after the main window closes.

## Search and interpretation

The planner expands plausible player-pool/meta choices, performs adversarial
minimax search and completes the remaining snake draft at every horizon. The
shared ensemble is called only on complete, role-ordered 5v5 compositions.
Up to two plausible flex layouts per side are considered at each leaf. Opponent
best responses can overturn an immediate favorite; simulated bans remove
opponent options, and taking a contested pick can deny it to the other team.

The **plan score is not a pro winrate**. It combines the shared-model estimate
with at most three preference points for roster/meta fit and a small fearless
reserve term. The raw model percentage remains available separately in Details.
No shared model or original application's winrate is modified.

Live uses a 5-second budget, eight root candidates and three choices per deeper
node. Preparation offers 20 seconds (12 roots / 4 deeper choices), 1 minute
(16 / 5), 3 minutes (20 / 5) and 10 minutes (24 / 6). The minute-long modes
allow up to 19 deeper decision layers, so extra time can explore more options
and deeper responses. The selected mode is saved locally. Cancel remains
available; these are maximum time budgets and completed searches may finish early. These
are bounded, approximate searches, not an exhaustive solution of every champion
combination or every future game in a BO5. The complete current draft is rolled
out; subsequent fearless games influence reserve preservation, not an invented
future tournament outcome. Depth, candidate count and actual model evaluation
count are visible. After comparing root bans, the remaining first-phase bans
follow the pool policy, leaving branching budget for alternative first picks and
responses. Second-phase bans are branched normally. Depth counts searched
decision layers, followed by a complete policy rollout, rather than claiming
every intervening action was branched. An unfinished depth never replaces an equally searched ranking.
If no depth completes, the app asks for the longer budget; it does not display
partially compared candidates as a final ranking. Cancel/closing stops search
cooperatively. A single in-flight model call may finish before cancellation.

## Local files

Only this app's state is written under **`%LOCALAPPDATA%/CaedrelAI/`**:

- `settings.json`: language, pools/rosters and search preferences.
- `history.json.gz`: merged competitive participant history.
- `autosave.json`: current series, saved after each action.
- `previous-series.json`: backup before starting/opening another series.
- `app.log`: startup/background diagnostics; no CMD window is kept open.

Explicit Save series writes the selected JSON file. Closing waits for the
background job to cancel and exits the application's own Python process.

## Development checks

From the repository root:

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
$env:PYTHONPATH = 'erospredictor;erospredictor/tests'
.\env\Scripts\python.exe -m unittest test_caedrel_ai -q
```
