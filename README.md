# Moving Birds

Fehér gólyák (*Ciconia ciconia*) repülése valódi GPS-adatokból **tanult** modellel, Blenderben. A program a
Movebank nyílt adattárának API-járól letölti egy 2014-es, másodpercenként követett gólyaraj vonulását, megtanulja
belőle, hogyan repülnek a madarak – milyen sebességgel, hogyan fordulnak, emelkednek és süllyednek a széltől, a
napszaktól, a domborzattól (lejtők, gerincek, völgyek, előttük magasodó hegyek), a termikektől és egymástól függően –,
majd egy Blender-jelenetben a gólyák **oda repülnek, ahova a domborzaton kattintasz**, a tanult viselkedéssel.

```
Movebank (1 Hz GPS, 2014) ─┐
Open-Meteo ERA5 (óránként) ├─→ train-flock ─→ repülési modell ─┐
AWS Terrain Tiles          ┘                                    ├─→ journey ─→ journey_cache.json ─→ blender ⇄ journey-worker
                              terep + aznapi időjárás ─────────┘
```

## Telepítés

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linuxon / macOS-en: .venv/bin/python
```

Python 3.10+ és Blender 5.x kell (<https://www.blender.org/download/>). A program megkeresi a Blendert a szokásos
helyeken; ha máshol van, add meg a `BLENDER_PATH` környezeti változóval vagy a `--blender` kapcsolóval. Fiók és
API-kulcs nem kell.

## Használat

```bash
python -m movingbirds train-flock    # tanítás (első alkalommal ~233 MB letöltés; ~35 perc, ebből ~8 az ellenőrzés)
python -m movingbirds journey        # a jelenet előkészítése: terep, aznapi időjárás, pihenő gólyák
python -m movingbirds blender        # Blender: kattints a domborzatra, oda repülnek
python -m movingbirds serve          # REST API: /health, /api/journey, /api/model
python -m pytest                     # tesztek
```

**IntelliJ IDEA-ból** ugyanezek kész futtatási konfigurációként indíthatók (a `.idea/runConfigurations` mappában,
a futtatás-választóban felül): *1. Tanítás*, *2. Jelenet előkészítése*, *3. Blender*, *REST API*, *Tesztek*. Mindegyik a
projekt `.venv`-jével fut az IDE termináljában, ezért nem kell hozzá a Python-bővítmény – csak a fenti telepítés.

A tanítás kapcsolói: `--dagger-rounds N` (javító körök száma, alap 3; 0 = csak utánzás), `--skip-evaluation`
(a zárt hurkú ellenőrzés kihagyása, ekkor a mintavételi hőmérséklet a bevált alapérték), `--seed`.

Más hely, nap vagy létszám:

```bash
python -m movingbirds journey --lat 42.644 --lon 2.582 --date 2014-08-26 --time 13:00 --birds 40 --radius 30
```

Felület nélkül, videóba (a cél méterben a pihenőhelytől, kelet / észak):

```bash
python -m movingbirds blender --background --goal 9000 -6000 --journey-seconds 900 --render out/vandorlas.mp4
```

## 1. Adat

A program három nyílt, fiók nélkül elérhető API-t használ; minden letöltés a `cache` mappába kerül, ismételt futáskor
onnan dolgozik.

| Forrás | Végpont | Mit ad |
|---|---|---|
| [Movebank Data Repository](https://datarepository.movebank.org) | `/server/api/core/bitstreams/{uuid}/content` (DSpace REST) | a „Fall migration of white storks in 2014” adatcsomag GPS-fájlja (233 MB, CC0), MD5-ellenőrzéssel, megszakítás után folytatható letöltéssel |
| [Open-Meteo](https://open-meteo.com) ERA5-archívum | `archive-api.open-meteo.com/v1/archive` | óránkénti 100 m-es szél és határréteg-magasság, 1°-os cellákban |
| [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) | `elevation-tiles-prod/terrarium/{z}/{x}/{y}.png` | domborzat (SRTM / Copernicus / ETOPO1) |

**A raj.** 60 fiatal gólya 2014. augusztus–szeptemberi vonulása Délnyugat-Németországtól Spanyolországig. A jeladók
15 percenként, szinkronban 2 vagy 5 percig másodpercenként rögzítették a helyzetet. Előkészítés
(`movingbirds/ml/flock_data.py`): a hibásnak jelölt és 15 m-nél pontatlanabb fixek eldobása, másodpercre kerekítés,
legalább 60 mp-es sorozatok, simítás (vízszintesen 3, függőlegesen 5 mp), ellipszoid feletti magasság → tengerszint
felett (47 m-es geoid-eltérés). Eredmény: 35 261 sorozat, 6,7 millió madár-másodperc, ebből 3,2 millió repülés, 38 napról.

**Környezet minden másodpercre.** Szél és határréteg az ERA5-ből (34 cella, időben lineárisan), a talaj magassága a
9. nagyítású (~216 m-es) csempékből, és ebből a talaj feletti magasság.

**A légtérhez viszonyított mozgás.** A GPS a földhöz viszonyított sebességet méri; a gólya a levegőben repül, amelyet a
szél sodor. A program a körözések középpontjának sodródásából megméri, mennyit sodor a szél: a termikek a 100 m-es
ERA5-szél **0,57-szeresével** sodródnak (637 körözésből). A madár saját sebessége és iránya a GPS-sebesség mínusz
0,57 × szél. Így egy termikben körző madár a légtérben egyenletes kört ír le, és a szimulációban a raj a széllel együtt
sodródik.

**Körözés és termikek.** Körözés: a 9 mp-es átlagos fordulás legalább 5 °/s, legalább 20 mp-en át. Egy termik helye a
körözés középpontja (21 mp-es átlag). Minden madár csak a *többi* jeladós madár által az elmúlt 10 percben jelzett
termiket látja, a sajátját nem – így a saját körözése nem árulhatja el a célváltozót.

**A napi cél.** A madár aznapi utolsó ismert helye (≈ az esti pihenőhely); a modell a felé mutató irányt és a
távolságot kapja.

## 2. A repülési modell

Forrás: `movingbirds/ml/features.py`, `policy.py`, `flock_train.py`.

**Bemenetek (46)**, ugyanaz a függvény adja a tanításhoz és a szimulációhoz, minden irány a madár saját keretében
(előre / jobbra), így a modell nem tanulhatja meg, *merre* van Afrika, csak azt, hogyan reagál a környezetére:

| csoport | bemenetek |
|---|---|
| saját mozgás | sebesség, függőleges sebesség (most és 5 mp átlaga), fordulás (most, 3 és 10 mp átlaga), magasság a talaj felett |
| légkör | napidő, határréteg-magasság, talaj feletti magasság / határréteg, hátszél, oldalszél |
| cél | a cél iránya (sin, cos) és távolsága |
| **domborzat** | lejtés előre és jobbra (±300 m-ből); kiemelkedés (a hely mínusz az 1,5 km-es kör átlaga: gerincen +, völgyben −); mennyit emelkedik a terep 1 és 3 km-rel a madár előtt; a lejtőn felfelé fújó szél (szél · lejtés, m/s) |
| társak | jeladós társak száma 50 / 200 / 1000 m-en belül; a legközelebbi helyzete, iránya, emelkedése, fordulása; a 300 m-en belüliek középpontja és átlagos iránya; a raj (1 km) középpontja, fordulása, emelkedése |
| termik | a legközelebbi ismert termik helye, távolsága és kora |

A tengerszint feletti magasság szándékosan nincs a bemenetek között: a 2014-es útvonalon az inkább azt árulja el, *hol*
és *melyik napon* jár a raj, nem a terep alakját.

**Modell.** Három egymásra épülő `HistGradientBoostingClassifier` a következő másodpercre: fordulás (11 sáv,
±2,5 … ±28 °/s és azon túl) → függőleges sebesség (11 sáv, a sorsolt fordulással) → sebességváltozás (7 sáv, a sorsolt
fordulással és emelkedéssel). Erős regularizáció (`min_samples_leaf=500`, `l2_regularization=1`), korai leállítás, és
a tanítósorok fele bal–jobb tükrözve, hogy a modell szimmetrikus legyen. Minden negyedik másodperc egy tanítósor.

**Javító körök (DAgger-szerűen).** A pusztán utánzással tanult modell csak olyan helyzeteket látott, amelyekben a
valódi gólya volt; a szimulációban apró hibái összeadódnak, a madár kisodródik a rajból, és nem tudja, hogyan térjen
vissza (az első próbán a szimulált társak 60–85 m-re kerültek egymástól, a valódiak 12 m-re voltak). Ezért a modell a
tanítónapok 120 valódi rajhelyzetéből két percig maga repül, és minden szimulált helyzetből tanítósor lesz: a cél a
valódi madár akkori lépése, plusz egy korlátozott javítás a valódi útja felé (fordulás a néhány másodperccel későbbi
helye felé, emelkedés a valódi magassága felé, gyorsítás, ha lemaradt). Egy körön belüli eltérés (30 m) még nem hiba,
mert a körözés fázisa úgysem egyezik. A modell a valódi és a javító sorokon (kétszeres súllyal) újratanul; így a
rajjal maradást is megtanulja, mert a valódi út a társak közelében halad. Ez háromszor ismétlődik: minden körben az
addigi modell repül újabb 120 rajhelyzetből, és a javító sorok összegyűlnek. A körök számát a tanítónapok 40 másik
rajhelyzetén választottam (1, 2, 3 kör: eltérés a valódi rajtól 4,32, 3,93, 3,88). A második és a harmadik kör főleg a
fölösleges körözést fogta vissza: a modell olyan helyzetekben repül, ahol a szimulált társak össze-vissza néznek, és
megtanulja, hogy a valódi gólya ott siklott volna (lásd a korlátoknál).

**Mintavétel.** A modell valószínűséget ad minden sávra; a szimuláció egy kvantilis szerint választ sávot, azon belül
egy valódi tanítóértéket. A kvantilis időben korrelált (ρ = 0,5) és a raj tagjai között részben közös (20%), így a
mozgás sima marad; a valószínűségeket a hangolt mintavételi hőmérséklet élesíti (p^(1/T)), fejenként külön: a
fordulásé (ettől marad együtt a raj és köröz egy irányba) és a függőleges sebességé / sebességváltozásé.

**Kiértékelés.** A 38 napból 28-on volt elég repülés (legalább 20 000 madár-másodperc); ezek közül 7 nap kimarad a
tanításból (minden 4.), 21-en tanul a modell; minden alábbi szám a kihagyott napokról
való. A program valódi rajhelyzetekből (legalább 4 jeladós madár 1 km-en belül) indítja a szimulált rajt, minden madár
a valódi helyén, magasságában, sebességével és irányával, a valódi napi céljával, és 2–5 percig a modell repül. A
termikek közül azok, amelyekben a valódi raj abban az időszakban körözött, a helyükön vannak (a később használtak
rejtve, amíg egy szimulált madár bele nem repül) – így az ellenőrzés a repülési viselkedést méri, nem a termikkeresés
szerencséjét. A mintavételi hőmérsékletet a program a *tanítónapok* 40 rajhelyzetén választja: azt, amelyiknél a
szimulált raj a legkevésbé tér el a valóditól (társak távolsága, szóródás, egy irányba repülés, körözés, fordulás,
sebesség, haladás a cél felé, emelkedés körözve és süllyedés siklásban). Korábban 16 rajhelyzeten választott, de az
zajos volt: a hegyi légáramlással tanított modellnél a 0,35-ös és a 0,25-ös fordulási hőmérséklet szinte
holtversenyben állt (7,59 és 7,62); 40 rajjal egyértelmű a különbség (0,35: 4,53–4,75; 0,25: 3,87–3,96).

Adat: 60 gólya, 6 678 655 madár-másodperc; 580 788 tanítósor (21 nap), 252 987 ellenőrző sor (7 kihagyott nap: 2014-08-08, 2014-08-13, 2014-08-17, 2014-08-21, 2014-08-25, 2014-08-29, 2014-09-02).

**Egy lépés előre** (a kihagyott napokon; log loss, kisebb a jobb): a modell a következő másodpercet a puszta eloszlásnál és az „ugyanúgy folytatja” becslésnél is jobban jósolja.

| | modell | javító sorok nélkül | csak az eloszlás | ugyanúgy folytatja |
|---|---|---|---|---|
| fordulás | 0.692 | 0.590 | 2.022 | 0.932 |
| függőleges sebesség | 0.774 | 0.671 | 2.342 | 0.937 |
| sebességváltozás | 1.100 | 1.019 | 1.559 | – |

Javító körök: 3 kör, összesen 357 rajhelyzet és 244 583 javító sor (2-szoros súllyal; körönként 74 463, 84 637, 85 483). A javító sorok kissé rontják az egylépéses jóslást (a valódi lépéstől szándékosan eltérnek), de a zárt hurkú repülésen sokat javítanak.

**Zárt hurokban**: a kihagyott napok 40 valódi rajhelyzetéből indítva (47 411 madár-másodperc), a mintavételi hőmérséklet turn 0.25 / vz 1 / dspeed 1 (a tanítónapokon választva). Medián a rajhelyzetekre:

| | valódi raj | szimulált raj |
|---|---|---|
| legközelebbi társ (medián, m) | 11.73 | 27.47 |
| távolság a raj közepétől (m) | 18.96 | 39.77 |
| egy irányba repülés (0–1) | 0.78 | 0.58 |
| körözés aránya | 0.53 | 0.59 |
| függőleges körözve (m/s) | 0.69 | 0.42 |
| függőleges siklásban (m/s) | -0.57 | -0.63 |
| sebesség a légtérhez képest (m/s) | 10.28 | 9.97 |
| fordulási sebesség (medián, °/s) | 7.73 | 11.93 |
| fordulásirány-váltás / perc / madár | 0.80 | 2.23 |
| haladás a napi cél felé (m/s) | 4.01 | 4.38 |
| sík: egyenes emelkedés aránya | 0.05 | 0.06 |
| dombos: egyenes emelkedés aránya | 0.08 | 0.04 |
| sík: függőleges körözés nélkül (m/s) | -0.59 | -0.65 |
| dombos: függőleges körözés nélkül (m/s) | -0.67 | -0.58 |
| sík: körözés aránya | 0.52 | 0.62 |
| dombos: körözés aránya | 0.09 | 0.25 |

Fizikai korlátok működésbe lépése (a madár-másodpercek arányában): speed 8.0%, no_lift 26.5%, low 1.7%, search 1.7%, ahead_climb 0.7%, ahead_turn 2.1%, ahead_flap 0.1%, terrain 0.6%, separation 0.4%, cohesion 0.2%. A `no_lift` azt jelenti, hogy a modell erősebb emelkedést kért, mint amennyit az adott helyen a termik adott – ez várható, mert a modell nem látja, hol van pontosan a termik.

Termikek az adatból: körözve +0.74 m/s, siklás 12.9 m/s és -0.65 m/s, két termik között átlagosan 3.8 km (7738 termikbe lépésből), a termik legerősebb emelése 1.6 m/s, a termikek a 100 m-es szél 0.57-szeresével sodródnak. Tanítási idő: 35 perc.

## 3. Vándorlás kattintásra

```bash
python -m movingbirds journey     # egyszer, hálózattal: terep, csempék, aznapi időjárás
python -m movingbirds blender     # interaktív: N billentyű → „Gólyák” fül → Cél kijelölése → kattints a domborzatra
```

**A jelenet.** Alapból egy valódi 2014-es pihenőhely: *Flower* és *Pjotre* itt éjszakázott 2014. augusztus 25-én a Têt
völgyében (42,644° É, 2,582° K, ~290 m), a Canigou (2785 m) lábánál, mielőtt a Pireneusok keleti vége mentén
továbbmentek. A gólyák másnap reggel 11-kor indulnak, **aznapi** ERA5-széllel és határréteggel. Körülötte ± 25 km
domborzat 1 m = 1 egység valós léptékben (`--radius`, 5–60 km), a gólyák 2 m fesztávúak. A `--lat` / `--lon` / `--date`
bármilyen helyet és napot megad (az ERA5 1940-től érhető el), de a modell a 2014-es útvonal tájain tanult.

**Hogyan repülnek oda.** A Blender saját Pythonja nem tudja betölteni a scikit-learn modellt, ezért a szimuláció külön
folyamatban fut (`python -m movingbirds journey-worker`), és JSON-sorokkal beszél a Blenderrel: a Blender célt küld, a
folyamat 5 másodperces darabokban küldi vissza a madarak helyzetét, bedőlését (tan φ = v·ω / g) és azt, hogy állnak
vagy repülnek. Mindig ~30 mp-cel a lejátszás előtt jár, így egy új cél azonnal hat, és repülés közben is kijelölhető.

- **A levegőben a döntések a tanult modellé**: fordulás, emelkedés, sebesség, másodpercenként, a domborzati,
  szél-, termik- és társ-bemenetekkel. Kivétel a hegyek előtti előrenézés (lásd lent): a 2014-es adatban alig volt
  alacsonyan hegynek tartó gólya, ezért ezt a modell nem tanulhatta meg.
- **Virtuális cél.** A valódi gólyák csak a távoli célt követik határozottan, ezért a modell nem a kattintott pontot
  kapja célként, hanem egy 30 km-rel távolabbi pontot ugyanabban az irányban, másodpercenként frissítve.
- **Termikek.** Láthatatlan termikek születnek a raj körül (az adatból mért sűrűséggel: egy madár átlagosan
  ~3,8 km-t siklik két termik között), 15 percig élnek, és a széllel sodródnak. Egy termik 100 m sugarú, és az emelése
  harang alakú: a közepén a legerősebb, a szélén nulla, és a gólyák ~30 m-es körözési sugarán éppen akkora, mint a
  körözve mért erőssége – így a közepén körözni éri meg, egyenesen átsiklva csak rövid ideig emel. Mindegyiknek
  saját erőssége van, és az emelés a magassággal változik (Allen 2006 profilja: a talaj közelében gyenge, a határréteg
  negyedénél a legerősebb, 300 m-rel a határréteg fölött megszűnik); a legerősebb emelés mediánja 1,6 m/s, ebből a
  madár saját, bedőlt süllyedésével együtt adódik a valódi gólyák körözve mért 0,74 m/s-os emelkedése a valódi körözési
  magasságokon. Fent a termik elgyengül, és a madarak – ahogy a valódiak – kiszállnak belőle. Az emelés hozzáadódik a
  madár saját süllyedéséhez: a termiken átsikló madár emelkedni kezd, ezt érzi, és – ahogy a valódi gólyáktól
  tanulta – körözni kezd benne; emelés nélkül körözve süllyed, és továbbáll. Induláskor egy már ismert termik van a
  pihenőhely közelében (150–500 m-re): a gólyák akkor kelnek fel, amikor a közelben már van termik, és abban köröznek
  fel (a mért sűrűség mellett véletlenül csak ~8% eséllyel lenne egy elérhető közelségben). Ha egy madár belerepül, a termik ismertté válik, és a többiek is látják – ahogy a tanítóadatban is a
  társak körözése jelezte. A termikek gerinceken, csúcsokon és napsütötte lejtőkön gyakrabban születnek (200 m
  kiemelkedés e-szeres esély, a napos lejtővel együtt legfeljebb 6-szoros), völgyben és árnyékos lejtőn ritkábban (a
  völgy legfeljebb 0,6-szoros); átlagosan ugyanannyi van, csak máshol sűrűsödnek.
- **Hegyi légáramlás.** A lejtők közelében két emelés adódik a termikekhez: a széllel szembeni lejtőn a szél
  felfelé terelődik (szél · lejtés, a lejtőtől 400 m-en e-ad részére gyengül), nappal pedig a napsütötte lejtőn a
  felmelegedett levegő a lejtő mentén felfelé áramlik (anabatikus lejtőszél, merőleges napsütésben 2 m/s, egy
  ~150 m vastag rétegben; árnyékban gyengébb, éjjel nincs). A lejtést a jelenet domborzatából számolja (±100 m),
  ugyanabból, amit a Blender mutat. Egy 20°-os, délre néző lejtő fölött délben 20 m-en ~0,6 m/s, 150 m-en
  ~0,3 m/s – a madár siklását lassítja, de önmagában nem emeli fel.
- **Előrenézés a hegyek előtt (szabály).** A madár 2 km-re előre nézi a terepet a repülési irányában. Ha siklással
  nem jutna át az előtte emelkedő terep fölött legalább 150 m-rel (a cél előtti utolsó 1 km-en ez 45 m-ig
  csökken), akkor: ha elérhető (legfeljebb 1,5 km-re lévő, ismert) termik van, abban felkörözik, amíg a cél felé
  5 km-en át 100 m tartalékkal át nem siklik, vagy amíg a termik ki nem fogy (ahol kifogyott, oda 5 percig nem
  tér vissza); különben a cél irányához legközelebbi szabad irányba fordul (a völgy mentén), és ha egyik sem
  szabad, arra, amerre a legmesszebbre szabad az út – ilyenkor, ha 150 m-nél alacsonyabban van, csapkodva
  emelkedik (1,5 m/s). Ha mégis 300 m-en belül 60 m-nél közelebb kerülne a lejtőhöz, csapkodva emelkedik. Aki
  800 m-nél messzebb került a raj fő csoportjától, és felé szabad az út, hozzá fordul (nem kerül meg egyedül egy
  hegyet). A fő csoport a 800 m-nél közelebbi társakon át összefüggő csoportok közül a legnagyobb (egyenlőségnél a
  célhoz közelebbi), a közepe az ő mediánjuk. Korábban ez az egész raj mediánja volt; ha a raj kettévált, az a két
  rész közötti üres pontra esett, a madarak fele oda fordult, és közben nem körözhetett fel, így a Canigou-próbán a
  raj a cél előtt órákig nem jutott elég magasra a beszálláshoz.
  Emelkedő terepnek az számít, ami legalább 50 m-rel és a távolság 5%-ával magasabb a mostani talajnál: síkon és
  a völgyek enyhe emelkedésén a modell dönt, milyen magasan repül. 50 m alatt a madár csapkodva szintben repül,
  ezért ott a szabály szintben, nem siklással számol.
- **Útvonal a hegyek között (szabály).** A kattintott cél felé a raj nem egyenesen tart, hanem egy tervezett
  útvonalon, a völgyeken és a hágókon át (`movingbirds/ml/route.py`). A tervező a terep 200 m-es rácsán keresi a
  legolcsóbb utat (Dijkstra): minden méter út 1-et ér, és ehhez jön az emelkedés azon része, amely meredekebb annál,
  amit a raj termikről termikre tartani tud – ennek minden métere 10 m kerülővel ér fel (körözve ~0,7 m/s-mal
  emelkedik, a cél felé ~4 m/s-mal halad, és a túl meredek lejtőn fel sem jut). Hogy mennyi a tartható emelkedés, azt
  a határréteg adja: egy átlagos termikben körözve meddig jut (1000 m-es határrétegben ~960 m-re, 300 m-esben
  ~440 m-re a talaj fölé), és onnan a következő termikig (a 2014-es adatban átlagosan 3,8 km) siklva megmarad-e
  150 m-rel a terep fölött. Így 1000 m-es határrétegben ~16%-os, a délutáni 300 m-esben ~2,5%-os emelkedés még
  ingyen van. Ami a raj mostani magasságából siklással is átrepülhető, az nem számít emelkedésnek. A domborzatot
  500 m-rel simítja: a raj jellemzően 400–500 m-rel a terep fölött repül, az 1 km-nél keskenyebb bordák és vízmosások
  nem szabnak neki irányt (simítás nélkül a tervező a dombvidéken is kerülőket tett, amelyekre nem volt szükség). A
  termikszegény terep métere drágább: a tervező a termikek születési súlyából (a gerinc és a napos lejtő több, a völgy
  alja és az árnyékos lejtő kevesebb termiket ad, lásd fent) a tervezési terület átlagához méri, hol mennyi termik
  várható, ezt 500 m-rel simítja, és ahol az átlagnál kevesebb, ott egy méter 1/√(relatív sűrűség)-et ér (négyszer
  ritkább termik: kétszer drágább méter); a nap járása miatt negyedóránként újraszámolja. Így a völgyben is a napos
  oldal és a gerincek fölött halad, ahogy a valódi gólyák, nem a völgy alján, ahol kevés a termik, és a raj könnyen
  alacsonyan ragad. A rácson talált utat kiegyenesíti (sík és dombos terepen így többnyire egyetlen egyenes a
  célhoz), percenként újratervezi a raj közepétől, és a modell a célirány helyett az útvonalon 1,5 km-rel előrébb
  lévő pont irányát kapja; az utolsó, egyenesen a célba vezető szakaszon (és ha az egész út egyenes) magát a célt,
  ahogy útvonal nélkül.
- **Társak.** A tanítóadatban csak a jeladós társak látszottak (egy repülő madár 1 km-es körzetében a 90. percentilis
  20 jeladós társ), ezért a szimulált rajból is legfeljebb ennyi madár „látható” a többiek számára.
- **Fel- és leszállás: egyszerű szabályok, nem tanult viselkedés.** A gólyák széllel szemben állnak a földön, az első
  azonnal indul, a többiek néhány másodperccel később (medián 9 mp). Felszálláskor 8 mp alatt felgyorsulnak 10 m/s-ra és
  csapkodva emelkednek, aztán a közeli termikhez repülnek, és a közepe körül egy irányba körözve 250 m-re emelkednek (a termik
  alján gyenge emelést csapkodással segítik); innen – még a termikben körözve – a modell repül tovább. Erre azért van
  szabály, mert a jeladós gólyák ritkán voltak 50 m-nél alacsonyabban, így a modell ezt a szakaszt alig látta. Mindegyik saját leszállóhelyet kap a kattintott
  pont 25 m-es körzetében; 1 km-en belül a helye felé fordul, ereszkedik (legfeljebb 3,5 m/s), lassít, és leszáll.

**Próbák** a betanított modellel, ugyanazzal a folyamattal, amelyet a Blender indít (Blender nélkül), 30 gólyával,
más-más véletlen termikekkel (a 10 km-es próba 4, a másik kettő 12 futásban):

- **10 km-re nyugat-délnyugatra**, egy 718 m-es lejtőre a Têt völgye fölött: 57–98 perc alatt értek oda, és mind a
  30 a kattintott pont 39–44 m-es körzetében szállt le. Kétszer termikről termikre haladtak (a talaj fölött medián
  437–484 m-en), kétszer kevés termiket találtak, és az út nagy részét alacsonyabban, sokszor csapkodva tették meg
  (medián 99 és 188 m). A madarak medián távolsága a raj közepétől 46–72 m volt. Az útvonal itt egyenes, a raj
  ugyanúgy repül, mint útvonaltervezés nélkül.
- **18 km-re délre, egy völgybe** (670 m), egy 1450 m-es gerinc mögé: a gerinc 1000 m-es határrétegben átrepülhető,
  ezért az útvonal nagyjából egyenes, csak a termikszegény völgyaljak elől tér ki néha 1–6 km-rel. 12 futásból
  kétszer mind a 30 odaért (155 és 229 perc), hatszor a raj zöme (25–29 madár) 2,3–3,7 óra alatt leszállt, a
  lemaradók pedig még 4–17 km-re repültek, amikor letelt a 4 óra; négyszer csak 0–23 madár szállt le. A 360
  madárból 290 ért célba. Útvonal nélkül (4 futás) egyszer mind a 30 odaért (115 perc), háromszor a zöme 2–3 óra
  alatt.
- **A Canigou tömbjén túlra, 23 km-re** (a cél 2074 m-en, egy meredek hegyoldalon, egy 2480 m-es gerinc mögött):
  útvonallal a raj – ahogy a valódi gólyák aznap – nyugatra, a Têt völgyén indul felfelé, és onnan fordul dél felé a
  cél irányába, a völgy napos oldalai és a gerincek fölött. 12 futásból háromszor szálltak le madarak a célnál (16,
  25 és 26 madár, 3,3–4 óra alatt), a többi kilencben 4 óra alatt 3,0–6,9 km-re jutottak. A raj közepét korábban az
  egész raj mediánja adta (lásd fent); azzal ugyanezen a 12 futáson csak kétszer szálltak le madarak (23 és 4),
  összesen 27 a 67 helyett. A tervező korábbi, a völgy alját követő változatával egy futásban 30-ból 19 madár
  leszállt a célnál (3,3–3,7 óra alatt), a többi háromban 5,5–8,3 km-re jutottak, de a völgy alján sokat repültek
  alacsonyan (a táblázatban). Útvonal nélkül (ugyanezzel a fizikával) a gerincnek indultak, előtte termikről termikre
  kerülgették, és 2,0–13 km-re maradtak; egyik futásban sem szállt le madár. Hegyi légáramlás és előrenézés nélkül
  1,4 óra alatt odaértek, de csak úgy, hogy 20 m-rel a lejtő fölött felcsúsztak rajta (ezt a programnak egy korlátja
  tolta fel).

A valódi gólyák (Flower és Pjotre) aznap innen indulva nem a Canigou-n át mentek, hanem nyugatra, a Têt völgyén
felfelé, és ott keltek át a fő gerincen 3300–3600 m-en, ~900 m-rel a talaj fölött. Egy szimulált másodperc 30
madárral ugyanezen a gépen 14–15 ms volt (az útvonal percenkénti újratervezése ~10 ms, a termiksűrűség negyedórás
újraszámolása ~20 ms), így a 10×-es lejátszás tartható; ha akadozik, a panelen kisebb sebesség választható.

**Mennyire tartják a távolságot a hegytől** (a talaj feletti magasság a 10°-nál meredekebb lejtők fölött, a fel- és
leszállóhely 1,2 km-es körzete nélkül; a madár-másodpercek 5. percentilise / mediánja, és hány százalékuk 50 m alatt):

| | 5% | medián | 50 m alatt |
|---|---|---|---|
| valódi gólyák (2014, minden repülő mp) | 187 m | 529 m | 0,2% |
| szimuláció, Canigou, hegyi légáramlás nélkül (minden repülő mp) | 17 m | 20 m | 65% |
| szimuláció, Canigou, útvonal nélkül (4 futás) | 103–136 m | 218–494 m | 0,0–0,3% |
| szimuláció, Canigou, útvonallal (12 futás) | 75–263 m | 464–595 m | 0,0–1,5% |
| szimuláció, Canigou, a völgy alját követő korábbi útvonallal (4 futás) | 44–144 m | 241–527 m | 1,1–7,5% |

Ahol a terep 1 km-en belül 100 m-nél többet emelkedik a madár előtt: a valódiak 172 m / 584 m / 0,5%, a szimuláció
hegyi légáramlás nélkül 18 m / 20 m / 59%, útvonal nélkül 111–147 m / 275–561 m / 0,0–0,8%, útvonallal (12 futás)
82–251 m / 528–665 m / 0,1–2,4%. A völgy alját követő korábbi útvonallal 49–149 m / 364–589 m / 0,2–5,9% volt: a raj
a völgyön felfelé haladva egy futásban közel egy órára elakadt a völgy alján, 50–60 m-en csapkodva, mert ott
ritkábban születik termik; ezért drágább most a termikszegény terep. A 10 km-es próbákban a lejtők fölött az idő
0,0–1,3%-ában repültek 50 m alatt; a fel- és leszállóhely közelében több, mert ott a fel- és leszállás egyszerű
szabálya repül (mindkét hely lejtő mellett van).

**Fizikai korlátok** (nem tanult viselkedés; a program számolja, hányszor léptek működésbe): sebesség 5–22 m/s,
fordulás ≤ 45 °/s, függőlegesen −4 … +5 m/s; a függőleges sebesség legfeljebb a madár saját süllyedése (a 2014-es
siklásokban mért −0,65 m/s, bedőlve 1/cos^1,5 φ-szer erősebb) plusz a termik és a hegyi légáramlás emelése –
gyorsabban süllyedni tud, emelkedni csak emeléssel; a határréteg teteje fölött 300 m-rel nincs emelés;
50 m alatt csapkodva tartja a magasságát, és ha ott nincs emelés, egyenesen a cél felé repül, amíg termiket nem talál
(helyben körözve sosem találna); a hegyek előtt az előrenézés szabálya (fent); végső korlátként, ha a következő
másodpercben 20 m-nél közelebb kerülne a talajhoz, emelkedik; legalább 4 m távolság a társaktól; aki 800 m-nél
messzebb került a raj fő csoportjától, visszafordul hozzá.

**A Blender-panel** (jobb oldali sáv, „Gólyák” fül): állapot (eltelt idő, a cél távolsága, ki van a levegőben és milyen
magasan), lejátszás / szünet, sebesség (alap 10×), kamera (egy madár vagy a raj mögött, vagy szabad nézet), rajjelölő,
létszám és indulási idő (indulás előtt), „Vissza a földre”. A már kiszámolt rész visszatekerhető; leszállás után egy új
cél kijelölésével a raj onnan indul tovább.

## Korlátok, őszintén

- Minden tanítóadat **őszi, fiatal gólyáktól, Európa nyugati részéről** (2014) származik. A raj a Pireneusok keleti,
  alacsony végén kelt át; a repülési idő kis része esett igazán magas hegyek fölé, ezért magashegységben (pl. a Canigou
  gerincein) a modell a tanult tartományon kívül is dolgozik.
- A modell a raj *viselkedését* utánozza, nem egy konkrét madár útját. A zárt hurkú ellenőrzés szerint a szimulált raj
  együtt marad, a valódi sebességgel repül, és a célja felé is hasonló ütemben halad (4,4 m/s a 4,0 mellett).
  Siklásban a valódihoz hasonlóan süllyed (−0,63 m/s a −0,57 helyett), körözve viszont lassabban emelkedik (+0,42 m/s
  a +0,70 helyett). **Valamivel többet köröz** (59% az 53% helyett; dombok fölött 25% a 9% helyett), élesebben fordul,
  többször vált irányt (2,2-szer percenként a 0,8 helyett), kevésbé repül egy irányba (0,58 a 0,78 helyett), és a
  társak kétszer messzebb vannak egymástól (27 m a 12 m helyett). Ezek a számok a hegyi légáramlással tanított modellé; mivel a
  hőmérséklet-választás 40 rajra nőtt, a 40 ellenőrző rajhelyzet is újra sorsolódott, ezért a korábbi modell
  számaival csak nagyjából vethetők össze (a korábbi sorsoláson az előző modell 60%-ban körözött az 52% helyett). A javító körök nélkül a raj szétszéledt (60–85 m); egy javító körrel együtt
  maradt, de 71%-ban körözött, három körrel 60%-ban (az előző, hegyi légáramlás nélküli fizikában).
- A túl sok körözés nem a termikekből jött. Az egy javító körös modellel, ugyanazokon a rajhelyzeteken kipróbáltam a
  termik sugarát (200, 100, 60 m) és alakját (egyenletes vagy harang), a véletlen termikek sűrűségét (az ellenőrzésben
  nullától a mért értékig), a mintavételi hőmérsékletet, és azt, hogy elég-e átsiklani egy termiken, hogy ismertté
  váljon, vagy körözni is kell benne. A körözés aránya mindegyik esetben 65–76% maradt. A szimulált körözések nem
  voltak hosszabbak a valódiaknál (medián 8–9 mp a 12 helyett), csak sokkal gyakrabban kezdődtek (1,4–3,7-szer
  annyiszor).
- A fölösleges körözést a társak **iránya** gerjesztette. Ezt zárt hurokban, a társak bemeneteinek átírásával
  mértem (még a hegyi légáramlás előtt), az egy, illetve a három javító körös modellel (körözés aránya a kihagyott napok 40 rajhelyzetén):

  | | 1 javító kör | 3 javító kör |
  |---|---|---|
  | valódi raj | 52% | 52% |
  | modell, változtatás nélkül | 71% | 60% |
  | a társakat a saját irányában repülőnek látja | 29% | 33% |
  | nem látja a társait | 59% | 63% |
  | a társak nem fordulnak és nem emelkednek | 69% | 60% |
  | a társak a valódi raj sűrűségében látszanak | 78% | 41% |
  | a mintavételi zajnak nincs közös része | 69% | 39% |

  A tanítóadatban a más irányba repülő társak azt jelzik, hogy a raj termikben körözik: ha a közeli jeladós társak
  iránya alig tér el (koszinusz ≥ 0,9), a madár 6%-ban köröz, ha nagyon eltér (< 0,3), 60%-ban. Az egy körös modellel
  repülő szimulált raj kevésbé repült egy irányba (0,52 a valódi 0,81 helyett), ezért a madarak egymásról „körözést
  láttak”, köröztek, és ettől a raj még kevésbé lett egy irányú: a társak nélkül kevesebbet köröztek. Egy lépésre
  nézve a hatás kicsi volt (a valódi helyzetekben a társak nélkül a modell erős fordulásra vonatkozó valószínűsége
  siklásban 0,269-ről 0,266-ra változott), zárt hurokban adódott össze. A további javító körökben a modell épp ilyen
  helyzetekből repült, és megtanulta, hogy ott a valódi gólya siklott volna; a három körös modellnél a társak látása
  már nem növeli a körözést (60% a 63%-hoz képest). Az irány-jelzés nélkül viszont a termikekben sem köröznek
  (körözve süllyednek), tehát egyszerűen kivenni nem megoldás. A három körös modellnél a mintavételi zaj közös része
  és a raj sűrűsége is számít; a közös zaj nélkül a kihagyott napokon jobb lett az egyezés, a tanítónapokon viszont
  rosszabb, ezért maradt.
- A termik 100 m-es sugara és harang alakja feltevés: Allen (2006) képlete a gólyák repülési magasságain ~50–100 m-es
  sugarat ad, az adatból viszont csak a körözések középpontja látszik. A korábbi 200 m-es, egyenletes mag mellett a
  szimulált madarak egyenesen siklva is emelkedtek (+0,24 m/s a valódi −0,59 helyett).
- A termikek pontos helye nem ismert, csak a sűrűségük, az erősségük és a sodródásuk jön az adatból; hogy a
  gerinceken és a napos lejtőkön gyakoribbak, az szakirodalmi tapasztalat, a súlyozás mértéke (200 m kiemelkedés
  e-szeres esély, a völgyben legfeljebb 0,6-szoros, a napsütés aránya a négyzeten) feltevés. Az emelés magassági profilja is szakirodalmi (Allen 2006),
  és a helyi talajhoz igazodik: egy magas lejtő fölött a termik is magasabbra visz. Az ellenőrzésben a valódi raj
  által használt termikek a helyükön vannak, a Blender-jelenetben viszont minden termik véletlen.
- A hegyi légáramlás egyszerűsített: a lejtőszél erőssége és rétegvastagsága jellemző szakirodalmi érték, nem mért;
  a hátszél felőli (lee) oldal leáramlásával, a völgyszéllel és a gerinceken összefutó lejtőszelek külön
  emelésével nem számol (ez utóbbit részben a gerincekre sűrűsödő termikek pótolják).
- A fel- és leszállás – a termikben való felkörözéssel együtt –, az alacsonyan, emelés nélkül repülő madár
  egyenes keresőrepülése, a hegyek előtti előrenézés és az útvonaltervezés kézzel írt szabály (lásd fent).
- Az útvonaltervezés a Canigou-próbán a valódi gólyák irányát választja (a Têt völgyén felfelé), és a völgy napos
  oldalai és gerincei fölött a raj ritkán repül 50 m alatt, de **12 futásból csak háromszor szálltak le madarak a
  célnál** 4 óra alatt, a többiben a raj 3,0–6,9 km-re maradt (útvonal nélkül, 4 futásban 2,0–13 km-re). A raj
  csak a harmadik–negyedik órában ér a cél közelébe, amikor a délutáni határréteg már alacsonyabb (~850 m), a
  2074 m-es célhoz pedig – egy 2105 m-es púp mögött – 2–3 km-ről ~2300–2400 m-ről siklana be; ilyen magasra csak a
  cél előtti lejtők termikjei viszik, a völgyek fölött nem. Hogy hol sűrűbb a termik, azt a tervező a szimuláció
  saját, kézzel választott szabályából veszi (kiemelkedés és napsütés), nem mért adatból. A szimulált raj a lejtők
  fölött medián 460–600 m-en repül, a valódi gólyák a Têt völgyében ~900 m-rel a talaj fölött. Ha a raj alacsonyan
  termik nélkül marad, és előtte emelkedik a terep, az előrenézés szabálya csak oldalra fordítja, és csapkodva
  tartja 50–150 m-en, amíg egy termikbe bele nem repül (útvonallal és nélküle is előfordul, ritkábban). Az útvonal
  percenkénti újratervezése a raj magasságától függően néha másik utat választ, így a raj a cél előtt oda-vissza is
  repülhet. A tervezőt csak ezen a jeleneten próbáltam ki.

## Tervezett

A korábbi tervekből még nincs megvalósítva: több év GPS-nyomvonalából tanult napi útvonal-jóslás (a LifeTrack
adatcsomagokból, a `movingbirds/sources/movebank.py` már ismeri őket), és a fel- és leszállás tanulása a 2014-es raj
valódi fel- és leszállásaiból. A Blender-jelenet (`movingbirds/blender/scene.py`) az áttekintő térképet és a rögzített
repülést is meg tudja jeleníteni, de ezekhez most nincs adatot előállító parancs.

## Tesztek

```bash
python -m pytest
```

A tesztek hálózat és tanított modell nélkül futnak: vetület és napállás, a társ-, termik- és domborzati bemenetek
(lejtőn, dombtetőn, völgyben), tükrözés, adat-előkészítés (sorozatok, sebességek, körözés, a termiksodródás mérése, a
napi cél, csak a társak termikjei), a modellfejek mintavétele, a szimuláció (föld–levegő–föld ciklus, korlátok,
sodródás, termikek, lejtőszél és napsütötte lejtő, gerincre sűrűsödő termikek, kitérés egy gerinc elől, felkörözés
előtte, csapkodás a lejtő előtt, a kettévált raj visszatérése a fő csoportjához), az útvonaltervezés (egyenes sík
terepen, hágón át egy fal mögé, egy lankás gerincen erős termikekkel át, gyengékkel körbe, a raj magasából átsiklás,
a völgyben a napos, termikdús oldal fölött, és egy raj, amely a hágón át repül a célhoz), a szimulációs folyamat
üzenetei, a parancssor és a REST API. Ha van telepített Blender, a tesztek
háttérmódban a jelenetet is felépítik és lerenderelik, a vándorlást egy hamis szimulációs folyamattal élőben töltve fel.

## Adatforrás és hivatkozás

Weinzierl R, Bohrer G, Kranstauber B, Fiedler W, Schaefle W, Wikelski M, Flack A (2017) Data from: Wind estimation
based on thermal soaring of birds. Movebank Data Repository. doi:10.5441/001/1.bj96m274 (CC0). Kapcsolódó cikk:
Flack A és mtsai. (2018) From local collective behavior to global migratory patterns in white storks. *Science*
360(6391):911–914.
