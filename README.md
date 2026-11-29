# erospredictor
League of Legends hősválasztási segédprogram Python/PyQt6 felülettel, három neurális
modellel és mérkőzésstatisztikával.

Az új funkciók fejlesztési ága: **`overfeatures`**. A szakdolgozat védéséig a többi
branch változatlan marad.

## Telepítés és indítás

Windows alatt először `install.bat`, majd `start_app_noupdate.bat`.
Az utóbbi megtartja a helyben tanított modelleket. A `start_app.bat` a korábbi,
publikus modellletöltőt is elindítja; az nem az alábbi tanítási folyamat.
Sikeres helyi tanítás után a létrejövő manifest miatt a publikus letöltő kihagyja
a modellcserét, így a következő indítás megőrzi a helyi eredményt.

Külön pro drafttervező: **`start_caedrel_ai.bat`**. A Caedrel AI saját alkalmazás,
felülettel, előzményimporttal és fearless sorozatmentéssel; alapja az ALL RANKS
modell. Használat és importformátum: [Caedrel AI](caedrel_ai/README.md).

## Egy indítás: adatgyűjtés, tanítás és kalibrálás

A projekt virtuális környezete, PostgreSQL adatbázis és érvényes Riot API-kulcs szükséges.
A Riot-kulcsokat a **gitignore-olt `secrets.local.json`** tárolja, a
`secrets.example.json` mintája szerint. A `riot.default` a rendes kulcs,
a `riot.development` a 24 órás fejlesztői kulcs. A konfigurációban nincs
beégetett Riot-kulcs. A `RIOT_API_KEY` és `RIOT_DEV_API_KEY` környezeti
változók elsőbbséget élveznek. Egyszerre egy kulcsprofil használatos;
429-nél nem vált kulcsot. A korábban commitolt kulcsot új kulcsra cseréld;
a régi Git-előzményt nem írjuk át.
A többi kapcsolódási adatot a `configs.py` vagy az alábbi környezeti változók adják meg:
`RIOT_API_KEY`, `DB_NAME`, `DB_USER`, `DB_PASS`, `DB_HOST`, `DB_PORT`.
Az alkalmazást a modellcsere idejére zárd be.

A becsléseket nem vágjuk mesterségesen 50% körüli tartományra. A tanítási
regularizáció mérséklésekor a GNN dropoutja 0,50-ről 0,40-re, a RoleAware
dropoutja 0,30-ról 0,25-re csökkent; ez csak újratanítás után hat a becslésekre,
és nem garantál nagyobb eltérést vagy jobb pontosságot. A blue/red 0,58/0,42
oldalkiegyensúlyozás változatlan. A korszakmentések a dropoutot is ellenőrzik;
korábbi beállítású tanítás folytatása helyett új futás szükséges (`--fresh`).

```powershell
# Alapértelmezés: az utolsó öt megjelent patch, minden rang + MIXED.
.\dev-scripts\update_models.bat

# Három legutóbbi patch.
.\dev-scripts\update_models.bat --last-patches 3

# Konkrét patchablak; a 26.x elnevezés 16.x belső verzióként is megadható.
.\dev-scripts\update_models.bat --patches 16.5 16.6 16.7

# Korábbi patchnél végződő ablak.
.\dev-scripts\update_models.bat --end-patch 16.7 --last-patches 3

# Terv ellenőrzése adatbázis és tanítás nélkül.
.\dev-scripts\update_models.bat --patches 16.5 16.6 16.7 --dry-run

# Meglévő adatbázisból, új scrape nélkül.
.\dev-scripts\update_models.bat --last-patches 3 --skip-scrape

# Az eddigi folytatási pont helyett tudatosan új futás indítása.
.\dev-scripts\update_models.bat --last-patches 3 --fresh
```

Parancssor nélkül, dupla kattintással is indítható a **`dev-scripts/train_models.bat`**:
a meglévő adatbázisból az utolsó öt patchre újraszámolja a statisztikai cache-t,
az off-meta és pozícióeloszlási listákat, interakciós mátrixokat és blindprofilokat,
majd tanít, QA-t futtat, kalibrál és együtt publikál. Nem gyűjt új meccseket.
A `dev-scripts/train_models.bat` **minden érvényes tárolt meccset** felhasznál a kijelölt
patchekből és rangokból, minden régióból: nincs rangkvóta vagy lefelé mintavételezés.
Ugyanebből a teljes pillanatképből készül minden statisztika és modell.
A minimumadat-ellenőrzés és a tanítás/validáció felosztása megmarad.
Az indító saját `.model_training_full_all/state.json`
mentést használ; a gyűjtő mentése megmarad. A közvetlen `--skip-scrape`
egyrégiós hívás továbbra is `.model_training/state.json` mentést használ.
A tanításhoz előbb állítsd le a gyűjtőt Ctrl+C-vel; a közös zár megakadályozza
az egyidejű futást. A gyűjtő később ugyanonnan folytatható.
A régi adatbázismeccsek törlésére külön a fejlesztői `dev-scripts/maintain_database.bat` szolgál;
a tanítás nem töröl adatbázisrekordokat.

Külön, csak adatgyűjtésre szolgáló mód:

A **`dev-scripts/scrape_continuous.bat`** egy kulcsprofil saját szervereit
indítja. Alapból EUW1 / KR / NA1 / VN2, a development profillal
EUN1 / JP1 / BR1 / SG2. A többi profil és a teljes, négykulcsos indító
kiosztását a 24 órás fejezet mutatja. A régi collector_script.py ugyanezt indítja.
A napi tervben minden kulcs routingonként egy szervert kap, ezért nincs
EUW/EUNE-felezés. Kézzel azonos profilon több azonos routingú szervert
is megadhatsz; ilyenkor az adott közös kereten belül rotál.

```powershell
.\dev-scripts\scrape_continuous.bat
.\dev-scripts\scrape_continuous.bat --key-profile development
.\dev-scripts\scrape_continuous.bat --patches 16.19 16.20 16.21 --dry-run
```

Minden régió saját `.scrape_regions/<region>/state.json` mentést és
`collector.log` naplót kap; a rangprofil 1/20-os körei régiónként érvényesek.
A vezérlő 15 másodpercenként összesítést ír ki. Ctrl+C leállítja az összes
gyűjtőt, váratlan workerhiba után ugyanonnan folytatja; a vezérlő elvesztésekor
a worker is leáll. A korábbi egy régiós `.scrape_only` mentés megmarad;
az új regionális gyűjtő a már adatbázisban lévő meccseket beszámítja.
Tanítás és gyűjtés közös zárral kizárja egymást.
A League-v4 játékoslista következő oldalát a worker külön HTTP-klienssel,
a Match-v5 feldolgozása közben tölti elő. Ugyanazt a kulcs- és routing-limitert
használja; nincs extra Match-v5-keret. Előtöltési hibánál a normál újrapróbálkozó
lekérés veszi át a helyét. Az előtöltő nem ír az adatbázisba vagy a kurzorba,
és leállításkor megszakítható. Az európai worker naplója a kiválasztott csoport
első régiójának `collector.log` fájlja; a régiós mentések külön maradnak.
A **`dev-scripts/train_models.bat` minden tárolt régió összes érvényes meccséből tanít**
(`--skip-scrape --all-regions --all-matches`), külön `.model_training_full_all`
mentéssel. A korábbi kvótás tanítás mentését nem veszi át. A régiók a nyers
adatokban megmaradnak; a kijelölt patchablak minden meccse bekerül a pillanatképbe.
A gyűjtési rangprofil nem korlátozza ezt a tanítóindítót.

Az alábbi közvetlen frissítőkapcsoló az eredeti, **egy régiós** módot indítja:

```powershell
.\dev-scripts\update_models.bat --scrape-only

# A terv ellenőrzése konkrét patchablakkal, hálózat és adatbázis nélkül.
.\dev-scripts\update_models.bat --scrape-only --patches 16.19 16.20 16.21 --dry-run
```

A `--scrape-only` a jóváhagyott rangprofil számait **arányként** használja,
és rangonként az alapmennyiség **1/20-át** gyűjti egy körben, majd vált:
Challenger 100, Grandmaster 225, Master 500, Diamond 400, Emerald 600,
Platinum 800, Gold 1100, Silver 900, Bronze 235, Iron 168 meccs.
Nincs rögzített teljes meccslimit. Dupla kattintásos indítója a `dev-scripts/scrape_continuous.bat`.
Újraindításkor a régebbi körméretet is átállítja, a mentett játékos-/meccspozíciót
megtartva; egy már futó régi folyamatot előbb Ctrl+C-vel állíts le.
A már meglévő adatokat is figyelembe veszi, először az alulreprezentált rangokat
tölti fel. Ha egy rang elérhető játékosai elfogynak, a többinél tovább keres;
emiatt az elérhető adatoktól függően az arány eltérhet a céltól. Az összes
elérhető játékos feldolgozása vagy kézi keresési korlát elérése után befejeződik.
Játékosonként alapból a legutóbbi 50 meccset kéri le; `--matches-per-player 100`
a kérésenként megengedett nagyobb előzménylistát használja.

Ebben a módban nincs tanítás, QA, kalibráció vagy modellcsere. A friss hőslistát
csak a gyűjtéshez használja, a telepített katalógust, ikonokat és konfigurációt
nem publikálja. A normál frissítő később fel tudja használni az elmentett meccseket.
A `--skip-scrape` és `--scrape-only` egymást kizárja; az arányt a `--tier-target`
kapcsolóval lehet módosítani, a `--matches-per-tier` ehhez a módhoz nem használható.

A gyűjtés külön `.scrape_only/state.json` folytatási pontot használ, így a normál
frissítés esetleges tanítási mentése megmarad. **Ctrl+C** után ugyanazzal a
paranccsal folytatható; kapcsolatbontásnál automatikusan újrapróbálkozik. Egyszerre
a két mód közül csak az egyik futhat. A befejezett gyűjtés összesítése a
`.scrape_only/last_collection.json` fájlba kerül; a következő kézi indítás új
gyűjtési menetet indít. A `--fresh` ebben a módban csak a külön gyűjtési mentését
kezdi újra, az adatbázisban tárolt meccsek megmaradnak.

Az automatikus patchlista a Riot Data Dragon megjelent verzióiból készül, így
évfordulón sem egyszerű sorszámcsökkentést használ. Explicit `--patches` mellett
a `--dry-run` hálózati kapcsolat nélkül is működik.

Az alapértelmezett, közelítő játékoseloszlást követő profil az utolsó öt patchből
összesen **100 540 használható, egyedi meccset** céloz. A táblázat rangonkénti,
az öt patchre együtt értendő célokat tartalmaz; Gold 22 000, Silver 18 000
meccset kap. Ez szándékosan választott mintavételi profil.

| Rang | Meccscél |
| --- | ---: |
| Challenger | 2 000 |
| Grandmaster | 4 500 |
| Master | 10 000 |
| Diamond | 8 000 |
| Emerald | 12 000 |
| Platinum | 16 000 |
| Gold | 22 000 |
| Silver | 18 000 |
| Bronze | 4 690 |
| Iron | 3 350 |

A már adatbázisban lévő, megfelelő régiójú, rangú és patchű, érvényes meccsek
beszámítanak: a frissítő a hiányzó mennyiséget gyűjti. A célig minden elérhető
oldalon továbbkeres, alapból nincs 200 játékosos vagy kétoldalas korlát. Ha minden
játékost végignézett, de még kevés a meccs, várakozás után újra keres. A kvóták
teljesüléséig nem indít kisebb mintával tanítást. A nagyobb korábbi rangadatokból
csak a profil szerinti mennyiséget használja; a rendelkezésre álló patchek között
közel egyenletesen mintáz, majd a meglévő frissességi súlyokat alkalmazza.

A neurális tanítás patchsúlyai a legfrissebbtől visszafelé:
**1,0; 1,0; 0,9; 0,8; 0,7; …**, legalább **0,1**.
A két legfrissebb patch teljes súlyt kap. Ezek a tanítási veszteség
mintasúlyai, a rangsúlyokkal szorozva. A következő tanítás alkalmazza őket;
a régi súlyozással készült tanítási mentések helyett új modellt készít.
Az oldalcsere mellett is azonos, pozíciónként egyező teljes draftokhoz a
`dev-scripts/sql/repeated_role_drafts.sql` ad lekérdezést; a patchlista a fájlban állítható.

A profil a `configs.py` `DATASET_TARGETS` beállításában szerepel. Egyedi cél például
`--tier-target GOLD=24000`; ismételhető több ranghoz. A külön megadott
`--matches-per-tier 2000` a régebbi, egységes újmeccs-kvótás működést választja.
Egy folyamatban lévő gyűjtésben a `--priority-tier IRON` előreveszi az Iront,
majd a többi kiválasztott ranggal folytatja. A sorrend az adott futásban
megmarad, a gyűjtési pozíciók és a már mentett meccsek megőrzésével.
A régi publikált modell meccskvótái nem írják felül az új alapbeállításokat.
A `--players-per-tier`, `--pages-per-division`, `--matches-per-player`, `--region`
és `--continent` kapcsolók is használhatók. Kézi keresési korlát vagy `--skip-scrape`
mellett a hiányos profil beavatkozást kér, és megtartja az adatokat.
További beállítások: `env\Scripts\python.exe erospredictor\update_pipeline.py --help`.

A kiválasztott patchekre szűrt adatokból készül a statisztika, az off-meta lista,
a rangonkénti GNN, Roleweighted és Roleaware modell, majd a Golden Dataset
ellenőrzése és az ensemble kalibrációja. A modellek külön ideiglenes mappában
készülnek; csak a teljes kért folyamat sikere után kerülnek a helyükre.
Hiba vagy elégtelen adatmennyiség esetén a korábbi modellek megmaradnak,
a már begyűjtött meccsek pedig felhasználhatók a következő indításkor.
Az eredmény és a kihagyott adatok száma a `data/update_manifest.json` fájlba kerül.
Egyszerre csak egy modellfrissítés futhat.

A frissítő automatikusan folytatja a félbemaradt futást. Az első, javított verziós
indítás a korábban már letöltött, a kiválasztott patchekhez és rangokhoz tartozó,
használható meccseket is beszámítja a gyűjtési kvótába. Ha például a CHALLENGER
2000 megfelelő meccse már megvan, továbblép a következő rangra.

A `.model_update/state.json` tartósan megjegyzi a patchablakot, a kész rangokat,
az aktuális oldalt, játékost és meccset. A meccs adatbázisba mentését újraindítás
után is biztonságosan lezárja, dupla beszúrás és dupla kvótaszámolás nélkül.
Az adatgyűjtés után rögzített tanítóadat-pillanatképet használ, így a már kész
modellek és a folytatott tanítás ugyanabból az adatból dolgoznak.

A tanítás minden lezárt korszak után atomikusan menti a modellt, az optimalizálót,
a legjobb súlyokat és a véletlengenerátor állapotát. Újraindítás után az utolsó
lezárt korszaktól folytatja; a félbeszakadt korszakot újrafuttatja. A teljesen kész,
QA-ellenőrzött modellek ellenőrzőösszegét is megvizsgálja, és ezeket nem tanítja újra.
A végső modellcsere megszakadása után a megőrzött forrásokból fejezi be a cserét.

Váratlan Python-folyamatleállásnál az indító tíz másodperc múlva újraindítja a
frissítést a mentett ponttal. Kapcsolati vagy adatbázis-hibánál a futó program
várakozás után magától újrapróbálkozik. **Ctrl+C** vagy az ablak bezárása leállítja;
felhasználói megszakítás után nem indítja újra magát. A következő kézi indítás
ugyanazokkal a paraméterekkel ismét folytatható. A `--fresh` szándékosan új futást
kezd, a már adatbázisba gyűjtött meccseket megtartva.

Hibás kulcs, hiányzó függőség, kézzel korlátozott elégtelen adat vagy sikertelen QA esetén
beavatkozást kér, és megtartja a folytatási pontot. Megváltoztatott futási/tanítási
paraméterekhez új futás szükséges, hogy ne keveredjenek eltérő adatok és modellek.
A gyűjtési profil, keresési korlátok vagy katalógusfrissítés megváltoztatása kivétel:
a korábbi patchablakot és gyűjtési kurzort átveszi, a kibővült rangcélokat újranyitja,
a tanításhoz pedig új, rögzített pillanatképet készít. A korábbi futás adatbázisba
mentett meccsei megmaradnak.

A Riot-kérések közös ütemezést kapnak: alapból legfeljebb 20 kérés/másodperc és
100 kérés/120 másodperc egy kulcs és route alatt, csak az első érvényes
szerverfejlécig. Ezután a szerver teljes alkalmazáskeretét használja, magasabb
limitet és eltérő időablakokat is elfogadva; a régi alapkorlát nem fogja vissza.
A tényleges alkalmazáskeretet kiírja a naplóba. Hibás vagy hiányzó fejlécnél
megtartja az utolsó ismert keretet. A metóduskereteket és a számlálókat is
figyeli. A magasabb metóduslimit nem
növeli meg az alkalmazás teljes keretét. A 429-es válasznál kivárja a teljes
`Retry-After` időt, majd ugyanazt a kérést újrapróbálja. Az egyindításos frissítő
kapcsolatbontás, timeout és átmeneti szerverhiba (pl. 502/503/504) esetén is
folyamatosan próbálkozik, 5 másodpercről legfeljebb 120 másodpercre növekvő szünettel;
hosszabb várakozáskor kiírja a hátralévő időt. Így egy nagyobb adatgyűjtésnél
a várakozás normális. A már nem elérhető meccset/játékost kihagyja, a hibás
hitelesítést nem próbálja hálózati hibaként újra és újra elküldeni.
A [Riot limitkezelési leírása](https://developer.riotgames.com/docs/portal#web-apis_rate-limiting)
részletezi az egymás mellett érvényes kereteket.

Az updater a patchablak legfrissebb patchéhez tartozó hivatalos
[Data Dragon hőslistát](https://developer.riotgames.com/docs/lol#data-dragon) is
frissíti. A meglévő belső azonosítók megmaradnak, az új hősök a lista végére
kerülnek; az Aatrox=0 index változatlan. A hiányzó portrékat is letölti.
A bővített katalógus, a hozzá illő méretű modellek és az új konfiguráció csak
a teljes tanítás, QA és kalibráció után kerülnek a helyükre, ugyanazzal a
helyreállítható cserefolyamattal. Új hős esetén minden rangot együtt kell frissíteni.
A `--no-catalog` megtartja a telepített listát, például korlátozott vagy helyi
újratanításhoz. A választott katalógusban ismeretlen hősök meccsei kimaradnak.

Sikeres frissítéskor a `data/runtime_config.json` tárolja a használt patchablakot,
a hőskatalógus verzióját és méretét, valamint az adatprofilt. Ezt a `configs.py`
a következő alkalmazásindításkor betölti; a tényleges hősszámot a publikált
hőslistából olvassa. Az API-kulcsot és adatbázis-beállításokat nem írja át.

## Hősök beolvasása a saját LoL-kliensből

Nyisd meg a LoL-kliens hősválasztását, majd az Erospredictorban kattints a
**LoL-kliens beolvasása** gombra. A már rögzített választások és a tiltások
a helyi kliensből érkeznek; nincs OCR, képernyőkép-feltöltés vagy folyamatos képfeldolgozás.
Ez a gomb csak olvas, nem választ és nem tilt hőst a kliensben.

A megjelenő ellenőrző ablakban az elérhető szerepkör-statisztika alapján előre
kitölti a javasolt pozíciókat; ezeket ellenőrizheted és javíthatod. Az ellenfél
listájának sorrendjét a program nem tekinti lane-sorrendnek. Ha az oldal sem biztos, válaszd ki a saját csapatod
Kék/Piros oldalát is. A **Draft kitöltése** gomb az ellenőrzött drafttal felváltja
a főablak korábbi választásait és tiltásait. A még nem véglegesített hover kimarad.

Az **Automatikus draft** kapcsoló első indításkor ki van kapcsolva, a későbbi
indításokkor a mentett választást tölti vissza. Bekapcsolva 1,5
másodpercenként, háttérben olvassa a helyi kliens rögzített pickjeit és banjait.
Változáskor frissíti a mezőket, hőscsere esetén is. Azonos állapotnál megtartja
a már elkészült ajánlást/predikciót; draftváltozás után a korábbi eredményt törli.
Az automatikus adatbetöltés nem indít ajánlási vagy magyarázó modellfuttatást.
Kikapcsolás után egy későn beérkező válasz sem írhatja át a mezőket.

Normal Draft (400), Ranked Solo/Duo (420), Ranked Flex (440) és 5v5 custom
ugyanazt a beolvasási utat használja. Kezeli a kliens explicit `team: 1/2`
oldalkódját és a platform `teamId: 100/200` formátumát. A már befejezett pick
akcióból akkor is kiolvassa a hőst, ha a névsor sora még nem frissült.
Customban csak a ténylegesen közölt hősökkel dolgozik; a hiányzó botokat nem
találja ki. A státusz a látható és a besorolt hősök számát külön mutatja.

A saját csapat kliens által közölt pozíciói elsőbbséget kapnak. Az ellenfélnél
az összes kiválasztott hőst együtt vizsgálja: legfeljebb 120 lehetséges kiosztás
közül keresi a szerepgyakoriságok szorzata alapján legjobb, ütközésmentes
felállást. Automatikus szerepkörhöz a hős saját megfigyeléseinek legalább **5%-a**
kell azon a pozíción. Részleges ellenfélcsapatnál ez alatti elhelyezést nem fogad
el az ütközés feloldásához. Csak mind az öt látható ellenfélnél engedi el a küszöböt,
ha nincs teljes megengedett kiosztás; ezt **⚠ kényszer** jelöléssel és magyarázattal
mutatja. Saját klienspozíció és kézi megerősítés továbbra is elsőbbséget kap.
Így például Braum Support mellett Xerath kerülhet Midre. A pozíció
alatti `~61%` a hős megfigyelt szerepgyakorisága; az egérmutatóval a teljes
ötpozíciós eloszlás és a mintaszám is látható. Ez becslés, nem biztos szerepkör
és nem győzelmi esély. Saját kliensadatnál `kliens`, jóváhagyott javításnál `kézi`
jelölés jelenik meg. Kis mintát külön jelez; megfigyelés nélküli szerepet nem
tölt ki kitalált százalékkal.

Az ellenfél hősén vagy pozíciónevén **jobb kattintással** közvetlenül javíthatod a
kiosztást: válassz egy célpozíciót. Foglalt helyen a két hős helyet cserél, üres
helyre áthelyezi a hőst. Mindkét érintett hős szerepköre `kézi` jelölést kap;
az automatikus követés az aktuális draftban megtartja a javítást. Új draftban
ismét a statisztikai kiosztást használja. Kézi vagy betöltött draftban mindkét
csapat szerkeszthető; aktív követésnél a saját csapat közölt klienspozíciói védettek.
A csere után kérj új ajánlást vagy predikciót.

Adathiánynál vagy bizonytalan oldalnál a **LoL-kliens beolvasása** gomb kézi
ellenőrző ablaka segít. Az oldal külön a **Beállítások / LoL-kliens** lapon is
megadható, a követés kikapcsolása nélkül. A kézzel megerősített pozíciót az aktuális draftban
megjegyzi; új sessionnél új kiosztást készít. A kliens későbbi egyértelmű saját
szerepköre felülírja a kézi korrekciót. Kézi ellenőrzés közben az automata követés
szünetel. Az **Új Draft** kikapcsolja a követést és törli a mezőket.

A szerepkör-statisztika a **`data/champion_roles.json`** fájlban található, stabil
Riot-hősazonosítókkal, rangonként és MIXED összesítéssel. Minden hőshöz megfigyelt
darabszám, öt gyakoriság és teljes mintaszám tartozik. Az adatbázisban szerepkör
szerint rendezett csapatlistákból készül; a kiválasztott rang adatai hiányában a
MIXED összesítést használja. A tanítás a rögzített tanítóadatokból újra elkészíti,
és a modellekkel együtt publikálja. Külön, csak olvasó adatbázis-export is elérhető,
így nem kell megvárni a teljes újratanítást:

```powershell
.\env\Scripts\python.exe .\erospredictor\export_role_distribution.py
# Opcionális konkrét patchablak:
.\env\Scripts\python.exe .\erospredictor\export_role_distribution.py --patches 16.17 16.18 16.19 16.20 16.21
```

Az export alapból a konfigurált patcheket és régiót használja. Nem módosítja az
adatbázist, nem indít scrape-et vagy tanítást, és nem kell hozzá Riot API-kulcs.
Az automatikus draftkövetés is csak a helyi LCU-t használja.

Ha az automatikus keresés nem találja a klienst, a **Beállítások / LoL-kliens**
lapon a **LoL lockfile…** gombbal
válaszd ki a League of Legends telepítési mappájának `lockfile` fájlját.
Példa: `C:\Riot Games\League of Legends\lockfile` vagy egy másik meghajtón a
megfelelő telepítési mappa. A fájl a futó klienshez tartozik; nem a kliens `.exe`
fájlját vagy a Riot API-kulcsot kell megadni. Nyisd meg a klienst és a hősválasztást.
Alternatív beállítás: `EROSPREDICTOR_LCU_LOCKFILE` környezeti változó.
A helyi hitelesítési token nem jelenik meg a hibaüzenetekben.

Az `install.bat` telepítéskor automatikusan megkeresi a kliens helyét, és elmenti
az adott gépen. Bezárt kliensnél a telepítési mappa `LeagueClient.exe` fájlja
alapján is felismeri a helyet. Ha a LoL még nincs telepítve, az alapértelmezés
`C:\Riot Games\League of Legends\lockfile`; a program később újra keres, ha ez
nem létezik. Az első sikeresen olvasott lockfile és a kézzel kiválasztott hely
is megmarad a következő alkalmazásindításokra.

Az útvonal a `%LOCALAPPDATA%\Erospredictor\settings.json` helyi beállításába kerül,
így más felhasználó gépéhez nem viszi át. Csak a helyét jegyzi meg: a lockfile
változó jelszavát és portját minden beolvasáskor újra kiolvassa. A fájlválasztó
is a megjegyzett vagy alapértelmezett útvonalról indul.

A [League Client API](https://developer.riotgames.com/docs/lol#league-client-api)
Riot által nem támogatott helyi interfész, ezért kliensfrissítés után élő ellenőrzést
igényelhet. Közvetítés, képernyőkép és profi draft felismerése egy következő fejlesztés.

## Draftok mentése és betöltése

A felső **Draftok** menüben a **Draft mentése…** (**Ctrl+S**) és
**Draft betöltése…** (**Ctrl+O**) műveletek érhetők el. A mentés alapértelmezett
helye `%LOCALAPPDATA%/Erospredictor/drafts/`; tetszőleges nevű `.json` fájlt
választhatsz, több külön draftot is tárolhatsz vagy átvihetsz másik gépre.

A fájl mindkét csapat öt pozícióját, mindkét tiltáslista öt helyét, a rangot és
a fókusz csapatát/pozícióját tárolja. Félkész és üres draft is menthető.
Stabil Riot-hősazonosítókat használ, így a katalógus belső sorrendjének változása
nem cseréli ki a hősöket. Meccselőzmény, fiókazonosító, API-kulcs és korábbi
predikció nem kerül a mentésbe.

Betöltéskor a teljes fájlt ellenőrzi: formátum, verzió, pozíciók, duplikált
pickek/tiltások, tiltott pickek, rang, fókusz és az aktuális katalógus hősei.
Hibás vagy ismeretlen hőst tartalmazó fájlnál a jelenlegi draft és eredményei
megmaradnak. Sikeres betöltéskor kikapcsolja az automatikus követést, eldobja
a korábbi elemzéseket, és kitölti a mentett draftot. Ezután külön kérj
ajánlást vagy predikciót. A mentett draft betöltése nem indít API-lekérést
vagy automatikus modellszámítást.

## Saját hősök, listák és a főablak

A főablakon a draft, a csapat/pozíció választása, a hőspool és a fő műveletek
maradnak. A **Beállítások / előzmények…** ablak külön lapokra rendezi az
ajánlási/elemzési kapcsolókat, a LoL-kliens beállításait és a személyes előzményeket.

A **Hőseim és listák…** szerkesztőben egy hős egyszerre kaphat **Játszom**,
**Komfort** és **Tanulnám** jelölést. Az **Összes saját hős** ezek uniója;
emellett több külön elnevezett saját lista is létrehozható. A **Listatag** oszlop
az éppen kiválasztott saját listát szerkeszti. Az előzményből hozzáadás gomb
csak a már betöltött saját meccseket használja, új lekérést nem indít.

A főablakon kiválasztható az aktív lista. A **Csak ebből ajánlj** kapcsoló
alapból kikapcsolt; bekapcsolva már a számítás előtt korlátozza a jelölteket.
A pickek, banok és off-meta szűrő továbbra is érvényesek. Üres listánál nem
vált át észrevétlenül az összes hősre. A címkék megjelennek az ajánlási listán,
a modell százalékait nem módosítják.

A listák a `%LOCALAPPDATA%/Erospredictor/champion_pools.json` fájlba kerülnek,
stabil Riot-hősazonosítókkal, így egy katalógus-átrendezés nem cseréli ki a hősöket.
Csak a **Mentés** írja felül a helyi listát; a Mégse eldobja a szerkesztést.

A kapcsolók és választások automatikusan a
`%LOCALAPPDATA%/Erospredictor/settings.json` `ui_preferences` részébe mentődnek:
automatikus draft, off-meta szűrés, egyszerű hőshatások, többkiosztásos elemzés,
előzményjelölések, régebbi Riot-előzményopció, listaszűrés és aktív lista,
előzménymélység, sajátoldal-beállítás, rang és kézzel választott szerepkör.
Változtatás után rövid késleltetéssel, kilépéskor azonnal ment. A követő
leállítása bezáráskor nem írja felül a bekapcsolt felhasználói választást.
A lockfile helye és más beállítások ugyanebben a fájlban megmaradnak.

A Játszom/Komfort/Tanulnám jelölések és saját listák helyiek; a betöltött
személyes meccsek külön, fiókonként a `%LOCALAPPDATA%/Erospredictor/history/`
könyvtárba kerülnek. Ezekből a játszott hősök listája újra előállítható,
nem kell ugyanazokat a részletes meccseket újra letölteni.

## Bansegéd a saját hőspoolhoz

Válassz saját listát, majd kattints a **Bansegéd** gombra. Az ablak saját
**Pozíció** választójában külön Top, Jungle, Mid, ADC és Support toplista érhető
el, legfeljebb öt ötlettel. A szerepkörváltás azonnali, a főablak fókuszát nem
módosítja; a legutóbb választott banpozíció helyben megmarad.

Az általános alaphoz párosításonként legalább **20 meccs** kell. A pool ismert
lane-párosításainak győzelmi arányát a `minta / (minta + 20)` megbízhatósági
súllyal átlagolja. Ha ugyanazon lane-ellenfél ellen, a kiválasztott pozícióban
és pool hőseivel legalább **10 különböző saját rangsorolt meccsed** van, az
összesített mutató **50% általános + 50% személyes győzelmi arány**.
A tíz meccs a pool hősei között összeadódhat, más szerepkörből nem.
Kisebb személyes mintánál 100% általános adat számít. Jó saját eredmény
hátrébb sorolhatja vagy elhagyhatja az általános countert; rossz saját eredmény
új személyes countert hozhat a listába, ha az általános alap is rendelkezésre áll.

A rangsorolás az 50%-hoz viszonyított összesített hátrányt, a megbízhatósággal
súlyozott pool-lefedettséget és az ellenfél mintabeli pozíciós gyakoriságát is
figyelembe veszi. A saját pool hősei, a már pickelt és bannolt hősök kimaradnak.
A részletek külön mutatják az általános, személyes és összesített értéket,
a súlyokat, mintaszámokat és az egyes poolhősök párosításait. Ezek leíró
mutatók, nem ban utáni győzelmi esélyek; a modellek predikcióját nem módosítják.

A banlistákhoz a helyi statisztikát és a már betöltött saját előzményeket
használja, új meccseket nem kér le. Személyes adatok előtt a helyi kliensben
ellenőrzi a fiókot; eltérő vagy nem ellenőrizhető fióknál jelzett általános
listára vált. Nincs neurális inferencia, fejlesztői Riot-kulcshasználat vagy
automatikus kliensbeli tiltás.

## Opcionális ajánlás több ellenfél-kiosztásra

A több felállás vizsgálata csak **sikeresen kliensből átvett draftnál** fut
automatikusan: kézi beolvasáskor az elfogadás, követéskor az adatok alkalmazása
után. A követés puszta bekapcsolása vagy egy elutasított beolvasás nem indítja el.
Kézi és fájlból betöltött draftnál a **Beállítások / Ajánlás és elemzés** lapon
a **Több felállás vizsgálata kézi / mentett draftnál is (első 5)** kapcsolóval
engedélyezhető. A kapcsoló alapból kikapcsolt, a kézi választása megmarad.
Az **Új Draft** és a fájlból betöltés törli a korábbi kliensátvétel állapotát;
kikapcsolt kézi kapcsoló mellett ilyenkor nincs extra számítás vagy kiosztásjelzés.
A normál ajánlás első öt jelöltjét legfeljebb három ütközésmentes ellenfél-kiosztásban
vizsgálja újra, az aktuális saját csapatot megtartva. A kézzel megerősített
ellenfélpozíciókat is tiszteletben tartja. A lehetséges automatikus pozícióknál
ugyanaz az 5%-os küszöb és teljes ellenfélcsapatnál jelölt kivétel érvényes.

Az első öt sorrendjét a legrosszabb vizsgált becslés, egyezéskor a súlyozott átlag
adja. A fő százalék az aktuális draft becslése marad; alatta külön látható a
vizsgált kiosztások minimuma és maximuma. Ez nem konfidenciaintervallum.
A kiosztáslinkre kattintva megnyithatók a konkrét felállások és relatív súlyaik.
Két különböző használható kiosztás hiányában normál sorrendet és magyarázatot ad.
Legfeljebb 15 extra kétoldali predikció készül. Kliensátvétel és kézi engedély
hiányában az ajánlás sem kiosztásgenerálást, sem extra inferenciát nem végez;
a bansegéd nem futtatja ezt az elemzést.

## Saját meccselőzmények

Az előzményvezérlők a **Beállítások / Saját előzmények** lapra kerültek.

Indításkor a program megpróbálja a bejelentkezett saját fiók előzményeit a helyi
LoL-kliensből beolvasni. Az **Előzmények frissítése** gombbal 100, 500 vagy 1000
legutóbbi meccset kérhetsz; a gomb betöltés közben megszakítja a beolvasást.
A statisztika csak Ranked Solo/Duo és Ranked Flex meccsekből számol, legalább
5 perces mérkőzésekkel. A kiválasztott szám az átnézendő összes játékmódot jelenti,
nem ennyi rangsorolt meccs garantált megtalálását.

Egyes kliensverziók minden lapozásra ugyanazt az első 20 meccset adják vissza.
Ezt felismeri és leállítja a program. Látható üzenetben jelzi például a
**20/1000** ténylegesen elérhető meccset; az előzményfelirat súgójában a forrás,
az átnézett meccsek, az azok között talált rangsorolt meccsek és a gyorsítótár
mérete külön olvasható. A 20 friss meccsből kapott nulla rangsorolt találat
nem állítás a fiók összes korábbi meccséről.

A **Régebbi meccsek (Riot)** kapcsoló első indításkor ki van kapcsolva,
a választás később megmarad. A külső lekérést mindig a kézi frissítés indítja:
induláskor a program mentett bekapcsolt állapot mellett is csak a helyi
előzményvégpontot használja.
Ez külső HTTPS-lekérést használ a telepített kliens saját régiójához beállított
Riot-szerverre, a bejelentkezési tokennel és a saját fiók PUUID-jával.
A token csak memóriában marad; más szolgáltatóhoz nem küldi, átirányítást nem követ.
A fejlesztői Riot API-kulcsot egyik előzményútvonal sem használja. A régebbi
adatok elérhetősége a Riot szolgáltatásától függ; az 1000 meccs itt is felső korlát.
A külső útvonal transportja mockokkal tesztelt; az élő, tokenes lekérés még
nem ellenőrzött. Az integráció mintája a
[LeagueAkari saját klienses előzménykezelése](https://github.com/LeagueAkari/LeagueAkari/blob/dev/src/shared/http-api-axios-helper/sgp/match-history-query.ts).

A hálózati hibákra korlátozott újrapróbálás van, 429 esetén tiszteletben tartja
a `Retry-After` várakozást. Az oldalanként mentett, fiókonként elkülönített helyi
gyorsítótár megmarad megszakításkor; a következő frissítés újrahasználja.
Más játékosok nevét és fiókazonosítóját nem tárolja. Fiókváltáskor nem keveri
össze a személyes statisztikákat.

A **Játszott hősök jelölése az előzményből** kapcsoló legalább 3 meccsnél mutat rendszeresen játszott
hőst, legalább 20 meccs és 55% győzelmi arány felett erősebb keretet kap.
A lane-párosítás és szinergia mintanagysággal együtt jelenik meg; 20 meccs alatt
kis mintát jelez. Ezek a jelölések a modellek százalékait és sorrendjét nem módosítják.
A `services/feature_flags.py` kapcsolójával a teljes funkció továbbra is
szüneteltethető. A helyi draftbeolvasás ettől függetlenül működik.

## Opcionális részletes elemzés

A **Miért?** gomb a legutóbbi sikeres művelethez igazodik. Predikcióhoz válaszd
ki lent a saját csapatot és a vizsgált pozíciót, töltsd ki ott a fókuszhőst,
majd kérj **PREDIKCIÓ**-t. Ezután a **Miért? – Predikció fókuszhőse** gomb
kizárólag ezt az egy hőst elemzi: nincs ajánlási rangsorolás vagy első öt jelölt.
Az aktuális teljes draftot a fókuszhős nélküli állapottal hasonlítja össze,
ugyanazokkal a modell-, társ-, ellenfél-, lane- és szinergiarészletekkel.
Üres fókuszpozíciónál a normál predikció lefut, a részletes gomb nem aktív.
Ez a funkció az egyszerű nyilas hőshatások kikapcsolása mellett is elérhető.

Ajánlási elemzéshez először kérj normál **AJÁNLÁS**-t. A **Miért? – Kijelölt hős + első 5**
gomb külön, második lépésként számol; kikapcsolt állapotban nincs extra inferencia.
A felület a hosszabb számítások alatt is reagál.

A részletes ablak elején külön **Kijelölt hős** szakaszban látható az ajánlási
listában kiválasztott hős. Utána az első öt ajánlás következik, az eredeti
helyezésükkel. Ha a kijelölt hős köztük van, csak egyszer jelenik meg; ha nincs,
összesen hat különböző hős elemzése látható. A kijelölt hős az egyszerű nyilas
hatások kikapcsolása mellett is bekerül a részletes elemzésbe.

A részletek megmutatják a modellek győzelmiesély-becslését és tényleges súlyát,
az ajánlott hős becsült többletét az üres pozícióhoz képest, valamint azt,
hogyan változik ez a többlet egy-egy ismert társ vagy ellenfél elhagyásakor.
Ez feltételes modellérzékenység, nem összeadható vagy okozati bizonyíték.
A lane-párosítás és ADC–Support szinergia történeti győzelmi aránya külön,
a mérkőzésszámmal együtt látható. A lane-statisztika teljes meccsek kimenetelét
méri, nem az ösvény megnyerésének esélyét. Hiányzó mintát nem pótol kitalált értékkel.
Draft-, rang-, fókusz- vagy szűrőváltás után új predikciót vagy ajánlást kell kérni.

## Egyszerű nyilas hőshatások a főablakon

A **Beállítások / Ajánlás és elemzés** lapon lévő **Egyszerű hőshatások**
kapcsoló alapból ki van kapcsolva, ilyenkor
nincs hozzáadott hatásszámítás. Bekapcsolva a hősök és szerepköreik mellett
zöld **▲**, piros **▼**, illetve semleges **→** jelzi a hatást. Az erősebb
szín nagyobb eltérést jelent, a **fehér keret** pedig a fókuszhős lane-ellenfelét
emeli ki. A **● Fókusz** felirat jelöli a kiválasztott pozíciót.

Predikcióhoz válaszd ki lent a csapatot és szerepkört, töltsd ki ott a vizsgált
hőst, majd nyomd meg a **PREDIKCIÓ** gombot. Az aktuális győzelmi becslés mellett
megjelennek az adott hőshöz viszonyított hatások. Üres fókuszpozíció mellett
a normál predikció továbbra is lefut, csak a nyilas elemzéshez kér hősválasztást.

Ajánlásnál először az első jelölt a fókusz. A listában bármelyik ajánlott hős
nevére kattintva átválthatsz rá, anélkül, hogy a draftba beírná. A kijelölt ajánlás
színes hátteret kap. Ez egyetlen hőst vizsgál, nem indítja el a részletes
elemzést. Teljes draftnál legfeljebb 20 gyors, kétoldali predikciót számol.

A szám **százalékpontban** mutatja, hogyan változik a fókuszhős becsült többlete
egy másik ismert hős jelenlétében. Pozitív: kedvező a kiválasztott csapat és hős
számára; negatív: kedvezőtlen. Ez modellérzékenység, nem biztos lane-győzelem vagy
összeadható magyarázat. Draft-, rang-, csapat- vagy szerepkörváltás törli a korábbi
nyilakat, így elavult eredmény nem marad a hősök mellett.

## Golden QA és ensemble minimum

Az ajánlási golden teszt részpontot ad. A legjobb elvárt jelölt Top 5-ben 1,
Top 10-ben 0,75, Top 20-ban 0,5 pontot ér; ezután 0-t. A legelőrébb álló
kerülendő jelölt Top 3-ban 0, a 4–8. helyen 0,5, azon kívül 1 pontot ér.
A meglévő kritériumok átlagát veszi; egy közeli hibás helyezés nem nullázza
az egész esetet. A tanítás QA-eredménye ezt a részpontot használja.
A predikciós golden teszt elfogadási tartományai és pontozása változatlanok.

A statisztikai modell alapminimuma **16%**. Az adott draftban **30%-ra** emelkedik,
ha minden ismert lane–ellenfél fő él és minden további alkalmazható ellenfél-
vagy szinergiaél eléri a küszöböt: **MIXED esetén 100 / 25 mérkőzés**,
az **egyes rangoknál 50 / 13 mérkőzés** (fő él / további él).
A következő tanítás interakciós fájlja már 13 meccstől megtartja a párokat;
a régi, 20 meccsnél ritkább párokat nem tartalmazó fájlban ezek hiányzó adatnak
számítanak. A blindpick saját 20 meccses mintaküszöbe változatlan.
Egyetlen hiányzó vagy küszöb alatti alkalmazható él is megtartja a 16%-os
minimumot. Az üres pozíciók nem élek; legalább egy konkrét lane–ellenfél pár
szükséges a 30%-hoz. A kiválasztott rang adatait vizsgálja; a régi lane-/bot
útvonalon az ott használt párokat ellenőrzi. A kalibráció 16%-os alapminimumot
ment, a 30%-os minimumot futás közben, jelöltenként ellenőrzi. Ha az új interakciós
statisztika az adott draftban ténylegesen használható, a GNN minimuma **16%**,
egyébként **24%**. A RoleWeighted és RoleAware minimuma **8–8%**.
A RoleWeighted felső korlátja **12%**, a kalibrációban, a betöltött régi
súlyoknál és a futás közbeni újranormalizálásnál is. Ha csak ez a modell
működik, a fennmaradó súly jelölt, semleges 50%-os becslésre kerül.
Ezek normalizálás utáni alsó korlátok,
nem rögzített súlyok. Predikciónál, ajánlásnál és magyarázatnál, a két oldal
összesítése után is érvényesek. Hiányzó vagy hibás komponens nem kap kitalált
hozzájárulást; a megmaradt komponensek újranormalizálódnak.
Mindkét kalibrációs út már a minimumot betartó súlyokat menti. A golden
adatfájl kézi eseteit a pontozás változtatása nem írja át.

Az ajánlási winrate melletti színkódolt, előjeles érték az adott pick és az üres
fókuszpozíció becsült győzelmi esélyének különbsége, százalékpontban.
Az alapbecslést ajánlásonként egyszer számolja, az aktuális csapattársakkal
és ellenfelekkel. Predikciónál a kijelölt csapat fókuszhőséhez is megjelenik.
A felületen például **+3,00%** szerepel; a különbség százalékpontban értendő.
A counterpick-jelzés közös fejlécet kap, a lane-érték félkövér, aláhúzott és háttérrel kiemelt.

Az off-meta szűrő szigorú listáján a küszöb **0,5% pickarány vagy
1500 előfordulás** szerepkörönként; All Ranks (MIXED) esetén az abszolút
határ **3000**. A laza lista küszöbe továbbra is **0,05%**.

## Kísérleti hősprofilok és csapatelemzés

A **Csapatelemzés → CC és follow-up lista** az összes telepített hőst mutatja,
rendezhető CC-erő / hard / soft / alkalmazhatóság / follow-up értékekkel.
A sor kiválasztásakor alul az indoklás, forrás, képességszintenkénti alap-CD
és a spell időparaméterei látszanak. A Data Dragon feloldatlan változóiból
nem gyártunk kitalált CC-másodperceket; a spell ideje lehet saját buff ideje is.
Dupla kattintás a meglévő helyi profil szerkesztőjére visz. A teljes alaplista
`data/champion_control_profiles.json`, 16.22.1 képességadatokkal és hashsel.
Az 1–5-ös pontok kézi, kísérleti képességértékelések; az összesített CC-erő
kezdőpontja a hard/soft pontokból készül, a felhasználói pontosítás elsőbbséget élvez.
Az alkalmazhatóság magas pontja könnyebb célba juttatást jelent. A follow-up
az elérhető kontroll mellé a társak kezdeményezése után kijuttatható sebzést
is figyelembe veszi, ezért CC nélküli hősnek is lehet magas follow-upja.
Formák, fegyverek, stackek, előkészítés és cooldown korlátozhatják a hozzáférést;
a lista nem állítja, hogy egy képesség éppen kész van. Sylas/Viego alapkit szerint
szerepel, Yasuo saját 3,5 follow-upja mellett az R feldobásfeltétele külön jelölt.
Sem az adatfájl, sem a lista nem igényel új scraper-kérést vagy modellinferen­ciát;
a winrate-et nem módosítja. Új, még nem értékelt hősnél nincs osztályból kitalált CC.

A külön 1–5-ös képességalapú AoE és egycélpontos sebzéspotenciál már szerepel
mind a 173 hősnél, a `data/champion_damage_shape_profiles.json` fájlban.
A **Csapatelemzés → AoE és célpontsebzés** fül a teljes rendezhető listát
és a kijelölt hős indoklását mutatja. Dupla kattintással szerkeszthető.
A két tengely független: lehet mindkettőben erős egy hős. A pontok a szokásos
szerep/build, sebzésmennyiség, ismételhetőség, elérhetőség és feltételek kézi,
kísérleti értékelései; nem mért AoE/ST arányok vagy pillanatnyi damage-előrejelzések.
Tárgyból kapott extra cleave, gyógyítás/pajzs és pusztán a CC-terület nem ad
magas AoE-sebzéspontot. Formák és késői fejlődés feltételei az indoklásban látszanak.
Locke 3,5/4,5, Yunara 4,5/4, Aphelios 4,5/4 a felhasználói pontosítás szerint.
Sylas/Viego saját alapkitjét értékeljük. Csapatszinten a két legerősebb ismert
pont 65/35 aránya számít. Hiányzó érték nem nulla; a címke- és lefedettségkorlátok maradnak.
A listában az alap-CD és nyers Data Dragon cast-range is megtekinthető.
A 0 / globális / helykitöltő adat külön jelölt; ez nem ellenőrzött lövedékszélesség,
sugár vagy sebzési effekt-távolság. Szélesség/sugár nincs ebben az adatforrásban,
nem találunk ki értéket és nem számolunk belőle automatikus találati esélyt.

A megjelenítési sorrendben a sebzéstípus-hiányok után a közvetlenül mért
jellemzők következnek (DPM, csapatfenntartás, CC-kihasználás, meccsvégi WR).
A régi arányból közelített DPM és a kézi felülírás nem kap mért-adat prioritást;
vegyes eredetű csapatjellemzőnél csak teljesen mért lefedettség kapja ezt a prioritást.
A többi képességalapú tag ezután jön, a meglévő darabszámkorlátokkal.
A fizikai/mágikus sebzés hiányát csak csapatösszegzés jelzi, egyéni hőscímke nem.
A címkék előjel nélkül, színnel különböztetik meg az erősséget és gyengeséget.

A **Beállítások → Ajánlás és elemzés → Kísérleti hősprofilok és csapatelemzés**
alapból kikapcsolt, gépenként megjegyzett kapcsoló. Bekapcsoláskor a felső
**Csapatelemzés** gomb nyitja a két csapat szegmentált, 1–5 skálájú sávjait,
a hősprofil-szerkesztőt és az ajánlási tagszűrőket. A szűrőkhöz minimumérték
és minden/bármelyik feltétel választható; saját hőslistával együtt metszetet képez.
A megmaradó ajánlások modellértéke és sorrendje változatlan; a kísérleti címkék
nem kerülnek be sem a winrate-modellbe, sem az ensemble-ba vagy kalibrációba.

A kezdő hősprofilok a Riot Data Dragon osztálycímkéiből származó, **nem hitelesített
heurisztikák**. A CC alkalmazhatósága, hard/soft CC, %-HP sebzés
és több összetett tulajdonság kezdetben ismeretlen; a szerkesztőben külön megadható.
A bizonytalan tulajdonság nem kap kitalált mérési értéket. A frontline profil
alatt látszanak a HP-, növekedési és ellenállási alapadatok. Az alaptámadás
hatótávja külön adat a tényleges harci távolságtól; Zed és Urgot rövid harcitávú
kísérleti korrekciót kapott. A kézi profilok és a tagszűrők helyi beállítások.

A frontline/engage/peel/poke/waveclear csapatszintű pontját a két legerősebb
ismert profil adja 65/35 arányban. A CC összegzése telítődik, a follow-upot
az ismert engage korlátozza. A többi profilátlag; minden sáv jelzi a lefedettséget.
Az ismeretlen nem nulla. A közel/közép/távol arány külön látszik.
A „Mért CC-kihasználás” legalább 30 érvényes megfigyeléstől számolható:
az átlagos kontrollidő/perc 0–6 s/perc tartományát vetíti 1–5 közé, felül telítve.
Ez kísérleti megjelenítési skála és nem CC-nehézség vagy megbízhatósági mérés.
A sebzéskijelzés abszolút fizikai/mágikus sebzés/percet és átlagreferenciát
mutat, lefedettséggel; az értékek nincsenek 100%-ra normalizálva.
Ezek kísérleti értelmezési szabályok, nem validált győzelmiesély-becslések.

A korábbi Mobilitás neve **Harci mobilitás**; a mentett `mobility` értékek
és szűrők megmaradnak. A külön **Map presence** tag a gyors rotációt,
rejtett érkezést és távoli beavatkozást fogja össze, nem csak a globális ultikat.
Az összes telepített hős két értéke a `data/champion_mobility_profiles.json`
fájlban szerepel, hősönként indoklással, Data Dragon 16.22.1 forráslinkkel és
a vizsgált képességadatok hashével. Ezek kézi, kísérleti képességprofilok,
nem mért roam-hatékonyságok vagy a Riot által kiadott pontszámok.
Az alapkit, tanult képességek és szokásos formák/resetek számítanak;
tárgyak, idézői varázslatok és társaktól kapott mozgás nem. A kizárólag
egységre célzott dash általában legfeljebb 2-es harci mobilitást jelent,
a felhasználó által pontosított resetes esetek külön értéket kapnak.
Például Viego 4/2, Locke 5/2, Yuumi 2/1, Yunara 3/1, Zaahen 3,5/2.
Sylas alap map presence-e 2; a látható ellenfelek ellopható **R** képessége
emelheti. A külön `ultimate_map_presence` érték gondoskodik arról, hogy
például Talon E-je vagy Twitch Q-ja ne számítson ellopható globális ultinak.
Ez képességlehetőség, nem annak állítása, hogy az ulti éppen ellopott vagy kész.
A helyi kézi felülírás elsőbbséget élvez. Új, még nem besorolt hős ismeretlen
marad; az Assassin osztályból már nem következtetünk automatikus mobilitásra.
Az összlista a **Csapatelemzés → Mobilitáslista** fülön rendezhető; a sorok
súgója mutatja az indoklást és forrást. Dupla kattintással szerkeszthető
a kiválasztott hős a Hősprofilok és adatok fülön. A lista a szerkesztőn
kiválasztott szerepkör helyi felülírásait és a fókuszcsapat ellenfeleit használja.
Csapatszinten a két legerősebb ismert érték számít 65/35 arányban;
a megszokott lefedettség- és címkekorlátok érvényesek. A meccsvégi Match-v5
statisztikából nem gyártunk mobilitás- vagy map presence-pontszámot.
A winrate és az ensemble változatlan.

A **Csapatfenntartás** kísérleti tag a társak gyógyításának és pajzsolásának
megfigyelt percenkénti átlagából készül. Mindkét mérőszámhoz külön legalább
30 érvényes minta szükséges az adott hős/szerepkör/rang utolsó öt patchéből;
hiányzó mező nem nulla. Az összeadott átlagok 0–600/perc tartományát
1–5-re vetíti, felül telítve. Ez egyelőre kísérleti megjelenítési skála,
nem képességerő vagy győzelmiesély-mérés. Az öngyógyítás nem számít bele.
Csapatszinten a két legerősebb ismert érték 65/35 arányú összesítése szerepel,
egyetlen ismert értéknél az az érték marad. A tag a meglévő kísérleti
szűrőkben, címkékben és csapatelemzésben is elérhető; a winrate változatlan.
Az adatokat minden scraper már a közös Match-v5 feldolgozásban gyűjti,
új API-kérés nem szükséges. A profil súgója mutatja a két külön mintaszámot.

Predikció után a százalékos kijelzés alatt két rövid címkecsoport mutatja a
csapatok legnagyobb profil-eltéréseit, ugyanazzal a ritkán kitöltött nyolcas
korláttal, mint az ajánló alatti csapatösszegzés. A referencia 128,
rögzített maggal mintázott, szerepkörhelyes csapat; a hősöket a mentett
szerepkörgyakoriságuk súlyozza (legalább 5%-os szerepelőfordulás).
Részleges draftnál azonos látható pozíciókkal készül a referencia.
Legalább 60%-os profil-lefedettség, 32 használható referenciaminta,
alapesetben legalább 0,5 pont eltérés és egy szórásnyi hatás szükséges a címkéhez;
map presence-nél és sebzéstípusoknál mindkét irányban, valamint frontline,
engage, peel, waveclear és csapatfenntartás pozitív irányában 0,35 pont és
0,75 szórás is elegendő. Referencia nélkül ezek pozitív küszöbe 3,5;
map presence és sebzés negatív küszöbe 2,5.
a szórás alsó korlátja 0,35. A harci táv / elérés címkéi leírók,
nem automatikusan erősségek vagy gyengeségek. A pontos pontszámok,
referenciaátlagok és lefedettség a súgóbuborékban látszanak.
Hiányzó adatból nem állít elő gyengeséget. Nincs extra modellinferencia,
és a funkció kikapcsolásakor az összefoglaló sem számolódik.

Az ajánlási sorban legfeljebb öt kísérleti címke szerepel: maximum 3/2 vagy
2/3 arányban az erősségek/jellemzők és gyengeségek között. A hiányzó
adat nem negatív tulajdonság. Elsőként a
szerepköri referencia nagy eltéréseit mutatja, ennek hiányában általában a profil 4–5-ös
és 1–2-es ismert jellemzői közül választ. A harci táv továbbra is leíró címke.
A lista alatt összesen legfeljebb nyolc csapatjellemző és lehetséges hiány
látszik, 5/3, 3/5 vagy 4/4 felső korláttal. Általában legfeljebb három hős- és
négy csapatcímkét mutatunk. A további helyekhez legalább egy pont és
1,5 szórásnyi profil-eltérés, vagy az ismert profilértéknél legalább 4,5 / legfeljebb
1,5 pont szükséges. A korlátokat nem tölti fel kötelezően;
a teljes tulajdonságlista kizárólag a külön elemző ablakban marad. A címkék
a betűszínükkel megegyező keretet kapnak; a pontszám erősségét a szín
élénksége követi, az 5/5-ös erősség és az 1/5-ös hiány vastagabb kerettel
és félkövér szöveggel is kiemelkedik. A pontos érték a súgóbuborékban látszik.

Minden gyűjtési indító közös adatútja a `model/riot.py` → `DataManager.save_match`:
`collector_script.py`, `regional_collector.py`, `collection_day.py`, valamint
a teljes updater és a scrape-only mód mind gyűjti az elérhető megfigyeléseket.
A már letöltött Match-v5 válaszból emeli ki a kontrollidőt, immobilizálást,
képességhasználatot, sebzésarányokat, sebzés/enyhítés/gyógyítás/pajzs/arany
időarányos értékeit. A rövid/közepes/hosszú meccsek eredményösszesítése is
megmarad későbbi vizsgálathoz; ez önmagában nem játékon belüli early/late erősségi pontszám.

Az új meccsekhez külön fizikai/mágikus/true sebzés/perc átlag készül. Legalább
30 mintánál a típusspecifikus DPM-et az adott rang összes szerepkört tartalmazó,
mintaszámmal súlyozott típusspecifikus DPM-átlagához viszonyítjuk (legalább 100
referenciaminta). Az 1–5 profilskála `1 + 2 × DPM / referencia`, felül telítve.
Ez megőrzi a különbséget egy alacsony sebzésű tank és egy hasonló mágikus
sebzésarányú mage között. Régi exportoknál a sebzés/perc × átlagos arány
közelítést használjuk, külön jelölve; legalább 30 új közvetlen mintánál az
új mérés kap elsőbbséget. A csapatsor a tényleges DPM-eket és a hozzájuk
tartozó referenciákat összeadja; a hiányzó profil nem számít nullának.

Az **Early WR / Mid WR / Late WR** címke a 23 perc előtt / 23–34 perc között /
34 perctől véget ért meccsek winrate-jét hasonlítja a hős saját, ugyanebből az
új mintából számolt alap-winrate-jéhez. Nem módosítja a predikciót. Legalább
300 teljes minta, 100 szakaszbeli és 100 szakaszon kívüli minta, legalább
3 százalékpont eltérés és egy konzervatív 1,96-os binomiális zajküszöb kell.
A pontszám `3 + eltérés / 0,05`, 1–5 közé korlátozva; a tag a tényleges
előjeles eltérést írja ki. Csapatszinten az ismert hősök saját alapjához
viszonyított eltérések átlaga szerepel, nem közös csapat-winrate, legalább
60%-os lefedettséggel. A régi 20/30 perces aggregátumot nem keverjük az új
`endwin_23_34_*` adatokkal. Ezekhez új gyűjtés és utána export vagy tanítás kell.

A címkék sorrendjében a fizikai/mágikus sebzés hiánya az első, utána a
közvetlen mérések, majd a becsült sebzéses erősségek és frontline/engage/peel/waveclear, végül a többi jellemző;
a map presence kisebb prioritású. Az 5/3–4/4–3/5 és 3/2–2/3 korlátok megmaradnak.

Pozitív címke lehet a **Sok összsebzés** is: a mért teljes hőssebzés/perc
(a true damage-et is beleértve) legalább a rangon belüli átlag 125%-a.
A **Kiegyensúlyozott sebzés** taghez a fizikai és mágikus DPM külön-külön
legalább a típusspecifikus átlag 75%-a, mindkettő az össz-DPM legalább 25%-a,
az össz-DPM pedig legalább átlagos kell legyen. Így a kevés, de 50/50 arányú
sebzés nem kap pozitív balanced címkét. Csapatszinten ugyanazon teljesen ismert
hősök DPM-jeit összeadva számolunk, így egy fizikai carry és egy mage együtt
is kiegyensúlyozott lehet. Mindkét címke csak pozitívként jelenik meg; a
sebzéstípus-hiányok prioritása továbbra is magasabb. Nem változtatnak winrate-et.
Csapatszinten a fizikai vagy mágikus sebzéshiány kizárja a kiegyensúlyozott
sebzés címkét, már a címkekeret alkalmazása előtt, mindkét összegző felületen.
A részletes csapatelemzés külön jelzi a hiányzó 23/34-es mérést, az elégtelen
mintát és a nagy WR-eltérés hiányát. Adatokkal rendelkező, de a balanced
feltételt nem teljesítő csapatnál „Nem éri el a küszöböt” látszik, nem „Nincs adat”.
Az önálló export alapból az adatbázis megfigyeléseinek legfrissebb öt patchét
választja, nem egy esetleg régi futás runtime-konfigurációját. A `--patches`
felülírja ezt. Az export kiírja a patchablakot és az új 23/34-es minták számát.
Nincs további Riot-kérés vagy timeline-letöltés. Hiányzó mező nem nulla minta.

Az additív `champion_trait_aggregates` táblában verzió, patch, régió, rang,
Riot-hősazonosító és szerepkör szerint csak összegek és érvényes mintaszámok
maradnak, játékosazonosító és teljes válasz nélkül. A meccs és az összesítés
egyetlen tranzakcióban íródik; a meglévő `match_id` elsődleges kulcsa biztosítja,
hogy párhuzamos vagy újraindított gyűjtés sem dupláz. Új meccsletöltésekből
épül, a korábbi minimális meccsrekordokból utólag nem nyerhetők ki ezek az adatok.
Az új séma automatikusan létrejön az új kóddal induló fejlesztői adatkapcsolatnál.
**A már futó gyűjtőket újra kell indítani; a meglévő folytatási pont használható.**

Az updater és a régi interaktív tanító exportálja a kijelölt időszak legutóbbi
öt patchének megfigyeléseit. Nincs patch-leértékelés: összegeket és mintaszámokat
egyesít, nem átlagok egyszerű átlagát. A kísérleti adatok külön fájlba kerülnek:
`data/champion_trait_observations.json`; a statikus alapadatok külön
`data/champion_trait_basics.json` fájlba, a katalógusfrissítéssel együtt.
Modelltanítás nélküli export: **`dev-scripts/export_champion_traits.bat`**;
opcionálisan `--patches 16.18 16.19 16.20 16.21 16.22`. Az elemző ablak újranyitása
vagy új ajánlás észleli a friss exportot. A meglévő modellek és winrate-adatok
az önálló export során változatlanok.

## Fejlesztői adatbázis-karbantartás

A normál alkalmazás nem takarítja az adatbázist. A fejlesztői eszköz a
legutóbbi **26 ténylegesen megjelent patch** adatait tartja meg, évváltáson át is;
nem a scrape időpontjából vagy egyszerű sorszámkivonásból számol. A kiadási
listát a Riot Data Dragon adja. Az ismeretlen vagy hibás patchjelölésű rekordok
megmaradnak, és a jelentés külön mutatja őket.

```powershell
# Csak előnézet, alapértelmezés szerint nincs törlés:
.\dev-scripts\maintain_database.bat
# Kért takarítás, a régi sorokról ellenőrzött mentéssel:
.\dev-scripts\maintain_database.bat --apply
# Opcionálisan csak egy adatbázis-régió:
.\dev-scripts\maintain_database.bat --apply --region euw1
```

Pythonból közvetlenül is fut: `python erospredictor/database_maintenance.py`.
Az interaktív fejlesztői tanítómenü 6. pontjában is elérhető az előnézet és a
kifejezetten jóváhagyott törlés. Az alapértelmezett megtartás `--keep-patches 26`.

Törlés előtt zárolja a kiválasztott régi sorokat, és visszaolvasható, ellenőrzött
gzip JSON-mentést készít az `erospredictor/.database_maintenance/backups/`
könyvtárba. Ezután kizárólag a mentett sorazonosítókat törli egy tranzakcióban.
Hiba, mentési probléma, eltérő sorszám vagy megszakítás esetén visszavonja a
nem véglegesített törlést. A mentés tartalmazza az eredeti oszlopokat és adatokat,
de adatbázisjelszót és Riot-kulcsot nem tartalmaz, Gitből kizárt.
Üres találatnál nincs törlés és nincs felesleges mentésfájl. A modelleket,
tanítási folytatási pontokat és személyes helyi listákat nem módosítja.

## Blindpick és szerepkör-interakciók

A modelltanítás előtt az adott időszak befagyasztott tanítómeccseiből készül:

- `data/interaction_stats.json`: rangonként és MIXED összesítéssel a hősök
  pozíciós alaparánya, pickgyakorisága, a counter- és szinergiapárok, valamint
  két 5×5 szereprelevancia-mátrix. A mátrixok százalékai a sor átlagához
  viszonyított relatív erősségek; a negatív érték kisebb relevanciát jelent.
- `data/blind_profiles.json`: alap blindprofilok stabil Riot-azonosítókkal,
  pickrate-súlyozott counterkitettséggel, lefedettséggel és mintazajjal
  korrigált matchup-/szinergiaszórással.

A páros hatást mindkét hős alaperejéhez viszonyítja, odds-térbeli várható
aránnyal; a kék oldal előnyét és az adott pár tényleges oldaleloszlását is
kezeli. Párosításonként legalább 20 megfigyelés kell; az eltérést
`n/(n+20)` súllyal csillapítja. A szereprelevancia alapja a mintazajjal
korrigált interakciók medián abszolút nagysága. Adathiánynál semleges
kezdősúlyokat használ. A megközelítés forrásai a MachineLoLing szerzőjének
[blindability](https://machineloling.com/2024/12/17/blindability/),
[szereprelevancia](https://machineloling.com/2024/08/25/solo-in-lane-match-ups/)
és [pickrate-súlyozás](https://machineloling.com/2026/04/28/champion-pool-designer/)
leírásai; a fájlok minden értéke a saját adatbázisból készül.

A statisztikai predikció legfeljebb 25 ellenfél- és a két csapatban összesen
20 szinergiaélt olvas a cache-ből. Az új éleken csak a nem off-meta
hős–pozíciók szerepelnek. Az eredeti lane-/botstatisztika megmarad az
off-meta választásokhoz és a régi adatfájlokhoz. A GNN már korábban is az
összes páros kapcsolatot használta; most a tanulható, pozitív szerepkörsúlyai
az adatból számolt relevanciából indulnak. A GNN-prior külön, kizárólag a
belső tanító részhalmaz eredményeiből készül, a validációs címkék nélkül.
Régi GNN-checkpoint a korábbi, semleges súlyozású útvonalon tölthető be.

Az ajánlási sorban, **a winrate alatt**, külön **Lane** és **Más role** jelzés
mutatja a hátralévő counterek pickrate-alapú kitettségét. Mindkét szöveg színe külön, folyamatosan
sárgából narancson át pirosba változik a kockázattal. Ha a becslés felső
értéke is 10% alatti, az adott részhez nincs felirat; teljes ellenfélcsapatnál sincs blindjelzés.
A saját lane és a többi pozíció lefedettségét külön ellenőrzi: ha a többi
szerephez kevés az adat, de a lane számítható, **csak lane (kevés adat)**
jelöléssel a saját lane becslését mutatja. Rangokat nem kever össze;
ha a lane-hez sincs elég adat, arra is szürke figyelmeztetés látszik.
A „Játszom” kék, „Komfort” zöld, „Tanulnám” lila keretet ad; több címkénél
a komfort, majd a tanulási jelölés kerete élvez elsőbbséget. A jó saját
winrate arany kerete megmarad. A sorok két szövegsora és kerethelye állandó,
a blindjelzés és a saját címkék együtt sem növelik a magasságukat.
A már választott és bannolt hősök kikerülnek a maradék poolból. A már
látható counterhez nem jelenik meg külön figyelmeztetés vagy ablak. Counternek
a legalább 3 százalékpontos, alaparánnyal/mintazajjal korrigált és
szereprelevanciával súlyozott hátrány számít. A hátralévő szerepkörök
közelítő összesítése `1 − ∏(1 − szerepköri_counter_pickrate)`.

Az ismeretlen párosításokat nem tekinti biztonságosnak: hiányos adatnál
tartományt mutat, 50% alatti szerepköri lefedettségnél szürke figyelmeztetést.
A felső érték azt is megengedi, hogy az összes ismeretlen párosítás counter
legyen; nem konfidenciaintervallum. Az alacsony kockázatú jelzés elrejtését
is ez a felső érték dönti el. Ez nem vereségi esély vagy az ellenfél
tényleges választásának előrejelzése, és a jelenlegi szerepkör-kiosztást követi.

A 2026-10-31-i helyi mérésben 69 270 érvényes, nyolc rangból származó,
16.17–16.21 közötti meccsnél az interakciós fájl 4,12 MiB, a blindprofil
0,62 MiB. A teljes statisztikai lépés kb. 0,04 ms-ról 0,10 ms-ra nőtt.
Ötven jelölt négykomponensű ajánlása, a blindjelzésekkel együtt,
CPU-n egy szállal kb. 130 ms helyett 170 ms lett. Ez futásidőmérés, nem
az újratanított modellek minőségének mérése.

Az updater a két új fájlt a modellekkel együtt, ellenőrzött publikálásban
adja át. Az új bizonyítékhoz nem illő GNN- és kalibrációs folytatási pontokat
újraszámolja, a megfelelő kész egységeket megtartja. Már futó régi updater
esetén **Ctrl+C**, majd ugyanannak az update parancsnak az újraindítása kell,
hogy az új előfeldolgozást használja; a gyűjtés mentett pontjáról folytatódik.

## Ellenőrzések

```powershell
Push-Location erospredictor
..\env\Scripts\python.exe -m unittest discover -s tests -t . -v
Pop-Location
```

Az automatizált tesztek helyi fixture-ökkel és mockokkal működnek; nem indítanak
éles adatgyűjtést, adatbázisírást vagy teljes modell-újratanítást.

## Négyprofilos, 24 órás gyűjtés

A fő konzol élőben jelzi, melyik kulcsprofil melyik régióban melyik rang
gyűjtését kezdi vagy folytatja, az aktuális kör céljával és bejárt játékosszámmal.
A részletes naplók továbbra is megmaradnak; korábbi futások sorait nem játssza vissza.
A workerek ritka, kulcsot és játékosazonosítót nem tartalmazó API-állapotjelzést
adnak. Három perc válaszhiány után figyelmeztetést, tartós esetben legfeljebb
ötpercenként emlékeztetőt ír ki. Az ismert rate-limit várakozást külön nevezi
meg; a hálózati újrapróbálkozás nem rejti el a válaszhiányt. A 401/403/429 és
5xx HTTP-válaszokat, illetve a válaszhiány utáni helyreállást is jelzi.
Ez megfigyelés: helyi feldolgozás is okozhat API-csendet; a figyelmeztetés
nem állítja le és nem indítja újra a gyűjtőt. Nincs új API-kérés, és a
kéréskorlátok változatlanok. A már futó gyűjtő szabályos újraindítással
veszi át a konzolfrissítést, a mentett pontok megmaradnak.

Az alkalmazásindítók és az install.bat maradnak a projekt gyökerében;
a fejlesztői indítók a dev-scripts mappába kerültek.
Dupla kattintás: **dev-scripts/collect_24h.bat**. Terv ellenőrzése kulcsok,
adatbázis és API-kérések nélkül, explicit patchablakkal:

```powershell
.\dev-scripts\collect_24h.bat --dry-run --patches 16.18 16.19 16.20 16.21 16.22
```

A secrets.local.json helyi, gitignore-olt fájlban töltsd ki a riot.default,
riot.development, riot.development2 és riot.development3 mezőket. Az utolsó két
profil környezeti változója RIOT_DEV_API_KEY_2 és RIOT_DEV_API_KEY_3.
Mindegyik profilhoz különböző, érvényes kulcs kell. Meglévő gyűjtők mellett
az indító még a folyamatindítás előtt jelez; előbb állítsd le őket Ctrl+C-vel.
A tervet JSON-fájllal felülírhatod (--plan), de egy szerver egyetlen profilhoz
kerülhet, és egy profilon belül nincs routingonkénti szerverfelezés.

| Profil | Europe | Asia | Americas | SEA |
| --- | --- | --- | --- | --- |
| default | EUW1 | KR | NA1 | VN2 |
| development | EUN1 | JP1 | BR1 | SG2 |
| development2 | TR1 | – | LA1 | TW2 |
| development3 | RU | – | LA2 | OC1 |

A további platformok több külön routingkeret kihasználását szolgálják;
a napló szerinti tényleges Riot-keretek mindenhol érvényesek. A külön
szerverkiosztás csökkenti az ismételt játékoskeresést, az SQL egyedi match_id
korlátja pedig megakadályozza a dupla mentést.
A gyűjtés alapból 24 óra után leáll és megtartja a folytatási pontokat;
rövidebb menet: --hours 6. A lejárt/hibás kulcsot jelzi, a többi profilt
hagyja dolgozni. Naplók: erospredictor/.scrape_regions/day-logs/.
A futásidő felső korlát; hálózati hibák, a Riot keretei és a kulcs lejárata
befolyásolják a begyűjtött meccsek számát.

A rangprofil Master 10k, Grandmaster 4.5k, Iron 3350 és Bronze 4690 célokkal
módosult (Iron/Bronze: -33%). Ezek gyűjtési arányok; a külön tanítóindító
továbbra is minden érvényes meccsből tanít a kijelölt patchekre.
Az új napi indító 100 azonosítót kér oldalanként, legfeljebb 10 oldalra
játékosonként; régi patchnél vagy ismételt oldalnál korábban megáll.
Az alapértelmezett patchablak Data Dragon alapján indul, 15 percenként
ellenőrzi az új megjelenést. Új patchnél leállítja a régi workereket és
új, patchlistával nevesített mentésre tér át. A régi SQL-adatok és mentések
megmaradnak. Explicit --patches vagy --end-patch esetén az ablak rögzített.
A Data Dragon kiadása késhet a játék frissítéséhez képest; ilyenkor
--patches kapcsolóval megadható a kívánt ablak.
