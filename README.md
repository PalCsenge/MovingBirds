# Moving Birds

Az európai **fehér gólya** (*Ciconia ciconia*) vándorlásának **gépi tanulásos** előrejelzése és
valós léptékű 3D megjelenítése. Minden viselkedés valódi gólyák GPS-nyomvonalaiból tanult
modellből jön, kézzel írt mozgásszabály nincs benne.

1. **Napi útvonal-modell** (`train`, `predict`): jeladós gólyák két évnyi útvonalából és
   időjárásából megjósolja, merre vándoroltak ugyanezek a madarak a harmadik évben, és összeveti
   a jóslatot a valódi évvel.
2. **Rajmozgás-modell** (`train-flock`): egy 2014-ben másodpercenként követett gólyarajból
   megtanulja, hogyan fordul, emelkedik és gyorsul egy madár a társai, a cél, a szél és a
   termikek függvényében.
3. **Valós léptékű repülés** (`fly`, `blender --flight`): a jósolt év egy napjának néhány perce,
   ahol a raj mozgását a tanult modell adja. Valós méretű gólyák (2 m fesztáv), torzítás nélküli
   domborzat, követő kamera.
4. **Vándorlás kattintásra** (`train-transitions`, `journey`, `blender --journey`): a gólyák egy
   jósolt pihenőhelyen állnak a földön, és oda repülnek, ahova a domborzaton kattintasz – tanult
   felszállással, a tanult rajmodellel és tanult leszállással, élőben szimulálva.
5. **Áttekintő térkép** (`blender --prediction`): az egész jósolt év Európa és Afrika fölött.

```
LifeTrack (5 perces GPS, 2013–2023) + ERA5 napi ─→ train ─→ napi modell ─→ predict ─→ prediction_cache.json ─→ blender --prediction
2014-es raj (1 Hz) + ERA5 óránként + domborzat + becsült termikek ─→ train-flock ─→ rajmodell
2014-es raj: felszállások és leszállások ─→ train-transitions ─→ fel- és leszállási modell
prediction_cache + rajmodell + a 2. év időjárása + részletes domborzat ─→ fly ─→ flight_cache.json ─→ blender --flight
prediction_cache (pihenőhely) + a 2. év óránkénti időjárása + domborzat ─→ journey ─→ journey_cache.json ─→ blender --journey ⇄ journey-worker (rajmodell, fel- és leszállás)
```

## Telepítés

```bash
python -m pip install -r requirements.txt
```

Python 3.10+ és Blender 5.x kell (<https://www.blender.org/download/>). A program megkeresi a
Blendert a szokásos helyeken; ha máshol van, add meg a `BLENDER_PATH` környezeti változóval vagy
a `--blender` kapcsolóval. Fiók és API-kulcs nem kell.

## Használat

```bash
python -m movingbirds train          # napi útvonal-modell (első alkalommal ~770 MB letöltés)
python -m movingbirds predict        # a 3. év jóslása és kiértékelése
python -m movingbirds train-flock    # rajmozgás-modell (első alkalommal ~230 MB letöltés)
python -m movingbirds fly            # egy jósolt nap 3 perce másodpercenként
python -m movingbirds blender --flight                       # valós léptékű repülés, követő kamera
python -m movingbirds train-transitions   # fel- és leszállás a 2014-es rajból (a train-flock után)
python -m movingbirds journey        # vándorlás kattintásra: pihenőhely, domborzat, időjárás
python -m movingbirds blender --journey                      # kattints a domborzatra, oda repülnek
python -m movingbirds blender --prediction --show-actual     # áttekintő térkép a jósolt évről
python -m movingbirds serve          # REST API: /health, /api/prediction, /api/flight
```

A Blender a kész jelenettel nyílik meg (Szóköz: lejátszás). Felület nélkül:
`python -m movingbirds blender --flight --background --render out/repules.mp4`.

### Futtatás IntelliJ IDEA-ból

A `.run` mappában kész futtatási konfigurációk vannak, az IDEA a projekt megnyitásakor
betölti őket (jobb felül a futtatási listában, „Moving Birds” csoport). Ugyanazokat a
parancsokat indítják, mint fent, a sorrend is ugyanaz:

1. `train` → 2. `predict` → 3. `train-flock` → 4. `fly` → 5. Blender – valós léptékű repülés,
   illetve 6. Blender – áttekintő térkép; 7. `train-transitions` → 8. `journey` → 9. Blender –
   vándorlás kattintásra;
   továbbá `REST API (serve)` és `Tesztek (pytest)`.

A konfigurációk a projekt `.venv` értelmezőjét használják (*File → Project Structure → SDK*),
munkakönyvtáruk a projekt gyökere, így a `cache` mappa ugyanott van, mint parancssorból. Más
kapcsolókat a konfiguráció *Edit Configurations… → Parameters* mezőjében lehet megadni (pl.
`fly --date 2017-08-27 --time 11:00`).

## 1. Napi útvonal-modell

Kapcsolók: `train --dataset sw-germany,bavaria,oberschwaben --train-years 2015 2016`;
`predict --year 2017 --members 20 --seed 0`.

**Adat.** Három nyílt (CC0, fiók nélküli) adatcsomag a Movebank Data Repositoryból, mind a
„LifeTrack White Stork” vizsgálatból: SW Germany, Bavaria, Oberschwaben. Együtt 176 jeladós
gólya 5 perces GPS-fixei 2013–2023 között. A program ezekből madaranként napi egy pozíciót
képez (a nap utolsó fixe ≈ esti pihenőhely), kiszűri a hibásnak jelölt fixeket, és levágja az
elpusztult vagy leesett jeladók mozdulatlan végét. Eredmény: ~71 ezer madárnap.

**Évek.** Kevés madarat követtek több évig (mindet fiókaként jelölték, a nyomvonalak fele
~120 napnál rövidebb). A program ezért azt a „két év → harmadik év” hármast választja, ahol a
fiatal (≤2 éves) és a tapasztalt (≥3 éves) madarak száma a legkiegyensúlyozottabb: ez a
**2015 + 2016 → 2017** (7 + 7 értékelhető madár). A `--train-years` és a `--year` felülírja.

**Környezet.** A tanítóévek időjárása az Open-Meteo ERA5-archívumából jön: a madarak által
leginkább használt 60 darab 3°-os cellára napi értékek (100 m-es szél, határréteg-magasság,
hőmérséklet, csapadék; helyi idő szerint 8–17 óra). A letöltés cellánként mentődik, megszakítás
után folytatható, és kíméli a kvótát (~1600 egység két évre az óránkénti 5000-ből).
**A jósolt év a második tanítóév időjárását használja**, a naptári nap szerint.

**Modell.** Napi lépésmodell három scikit-learn-fejjel (`HistGradientBoosting…`), amelyekből a
program sorsol: (1) vonul-e aznap a madár (> 30 km), (2) melyik 30°-os irányba, (3) milyen
messzire. A jellemzők: az év napja, a hely, a kor, az elmúlt napok vonulása, távolság a kelési,
az utolsó nyári és az utolsó téli helytől, távolság a madár egy évvel korábbi helyétől, és az
időjárás. A jóslás 365-ször egymás után alkalmazza a modellt, madaranként 20 véletlen
változatban. Egy lépés csak olyan helyre vihet, amely szárazföld, és 150 km-en belül volt már
gólya a tanítóadatban.

**Kiértékelés.** A fő mérőszám az *energy score* (km / madárnap, kisebb a jobb): a változatok
átlagos távolsága a valódi helytől, levonva a változatok egymás közti szórásának felét. Egyetlen
útvonalnál a napi távolsághibával egyenlő, így a viszonyítási alapokkal igazságosan vethető
össze. Az egység a madár (nem a madárnap); a modell csak akkor „jobb”, ha a madaronkénti páros
különbség 90%-os bootstrap-intervalluma nem tartalmazza a 0-t.

A 2015 + 2016 → 2017 futás eredménye (14 értékelhető madár, 20 változat, `--seed 0`):

| | Modell | Helyben marad | Megismétli a tavalyit | Azonos korú tanítómadarak |
|---|---|---|---|---|
| minden madár (14) | **270 km** | 704 km | 546 km | 400 km |
| fiatal, ≤2 éves (7) | **264 km** | 656 km | 859 km | 326 km |
| tapasztalt, ≥3 éves (7) | 275 km | 752 km | **233 km** | 504 km |

- A modell mindhárom viszonyítási alapnál kimutathatóan jobb, **kivéve egyet**: a tapasztalt
  madaraknál a „megismétli a tavalyi útvonalát” szabály 7-ből 6 madárnál pontosabb (a különbség
  ennyi madáron nem kimutatható). A tapasztalt gólyák évről évre szinte ugyanazt csinálják.
- A fiatal madaraknál a tavalyi év ismétlése rossz jóslat (az első út más, mint a későbbiek),
  itt a modell sokat javít.
- Az őszi indulást a modell ~9 nap, a tavaszi visszatérést ~25 nap medián hibával találja el.
- Az időjárás keveset számít: a „vonul-e” és a „távolság” fejet kissé javítja, az „irány” fejet
  nem. A `train` kiírja az összevetést időjárással és nélküle.

**Korlátok.**
- 14 madár kevés, a számok egyetlen évre vonatkoznak, és évről évre változhatnak.
- Az adatokban szinte mindenki a nyugati útvonalon megy (123 madár nyugaton, 9 keleten jutott a
  42. szélességi fok alá), a keleti (boszporuszi) vonulás ezekből nem tanulható meg megbízhatóan.
- A nyílt adatok 2023-ig tartanak; frissebb évekhez Movebank-fiók kellene.
- A modell napi felbontású: a napon belüli repülést (termik, siklás) nem jósolja.

Kimenetek: `cache/ml/model.joblib` + `model.json` (a modell és a tanítás adatai),
`cache/ml/daily_*.csv`, `cache/ml/weather_<év>.npz`, `cache/prediction_cache.json` (a jósolt
változatok, a valódi útvonal és a kiértékelés; a Blender ezt olvassa).

Adatforrás: Fiedler W és mtsai. (2024) Data from: Study "LifeTrack White Stork SW Germany" /
"Bavaria" / "Oberschwaben" (2013/2014–2023). Movebank Data Repository.
doi:10.5441/001/1.ck04mn78_2, doi:10.5441/001/1.v1cs4nn0_2, doi:10.5441/001/1.c42j3js7_2 (CC0).
Kapcsolódó cikk: Aikens EO és mtsai. (2024) Learning shapes the development of migratory
behavior. *PNAS* 121(12):e2306389121.

## 2. Rajmozgás-modell

```bash
python -m movingbirds train-flock                    # első alkalommal ~230 MB letöltés, egy futás ~1 óra
python -m movingbirds train-flock --dagger-rounds 0  # DAgger nélkül, gyorsabb
```

**Adat.** A Movebank Data Repository „Fall migration of white storks in 2014” adatcsomagja (CC0):
60 fiatal gólya 2014-es őszi vonulása SW-Németországtól Afrikáig. A jeladók 15 percenként
szinkronban 2 vagy 5 perces, másodpercenkénti GPS-sorozatot rögzítettek; ezekből a program
1452 sorozatot és ~750 ezer tanítósort képez (minden 4. másodperc). Előkészítés: a hibásnak
jelölt és 15 m-nél pontatlanabb fixek eldobása, kerekített időbélyegek, simítás (vízszintesen
3, függőlegesen 5 mp), csak repülő madarak; a talaj feletti magassághoz AWS-domborzat (~216 m,
állandó 45 m-es geoid-eltéréssel), óránkénti ERA5-szél és határréteg minden madárnak a saját
helyén (3°-os cellákból). Egy 15 perces sorozatba az összes akkor mérő madár bekerül, és ezek
gyakran messze vannak egymástól (medián 40 km, minden tizedik 300 km-nél is messzebb); egy korábbi
változat mindegyiküknek a sorozat középpontjának időjárását adta.

**Termikek.** A körözve emelkedő madarak körpályájának középpontja (egy teljes kör átlaga), az
egyidejű, 300 m-en belüli középpontok egy termiknek számítanak, mért sodródással. Minden madár
csak a *többiek* által jelzett termiket kapja bemenetként, hogy a saját körözése ne áruljon el
semmit. A szimulációhoz az adatból becsült értékek: 3632 termik, mért emelkedés 0,98 m/s, egy termikben ~450 m magasság-nyereség, ebből ~11 perces élettartam és ~6,7 km-es termiktávolság (13,2 m/s siklás, 0,88 m/s süllyedés mellett), sodródás a 100 m-es szél ~0,48-szorosa (a madarak saját helyén mért széllel; a sorozat középpontjának szelével ~0,37 volt).

**Jellemzők** (55, ugyanaz a függvény adja a tanításhoz és a szimulációhoz): saját sebesség,
függőleges sebesség, fordulás (most, 3 és 10 mp átlaga), magasság a talaj felett; napidő, a napi
cél iránya és távolsága, szél a madár keretében, határréteg; a jeladós szomszédok száma 50 / 200 /
1000 m-en belül, a legközelebbi szomszéd helyzete, iránya, emelkedése, fordulása, a 300 m-en
belüliek középpontja és átlagos iránya; a raj (1000 m) középpontjához képesti helyzet, a rajhoz
képesti irány, a raj fordulása, emelkedése, mérete és kiterjedése; a legközelebbi termik helye
és kora; a **domborzat** (lásd lent).

**Domborzat.** Hat jellemző, mind a ~216 m-es AWS-domborzatból, tanításkor és szimulációban
ugyanabból a forrásból (a `fly` jelenetének finomabb domborzata csak a talaj feletti magassághoz
és a képhez kell): a lejtés a madár keretében (előre és jobbra, ±300 m-es különbségből); a
kiemelkedés (a hely magassága mínusz az 1,5 km-es kör átlaga: gerincen pozitív, völgyben
negatív); mennyit emelkedik a terep 1 és 3 km-rel a madár előtt; és a lejtőn felfelé fújó szél
becsült függőleges sebessége (szél · lejtés). Mind a terep helyi alakját írja le; a tengerszint
feletti magasság szándékosan nincs köztük (lásd „Ami nem működött”). Az értékeléshez dombosnak
számít, ahol a lejtés legalább 5° vagy a talaj legalább 800 m magas.

**Modell.** Három egymásra épülő `HistGradientBoostingClassifier` a következő másodpercre:
fordulás (11 sáv, ±3 … ±40 °/s) → függőleges sebesség (11 sáv, a sorsolt fordulással) →
sebességváltozás (7 sáv, a sorsolt fordulással és emelkedéssel). Erős regularizáció
(`min_samples_leaf=500`, `l2_regularization=1`), bal–jobb tükrözéssel bővített tanítóadat. A
szimulációban egy kvantilis választja ki a sávot és azon belül egy valódi tanítóértéket; a
kvantilis időben korrelált (ρ = 0,5), és a raj tagjai között részben közös (0,2); a sávok
valószínűségét a hangolt mintavételi hőmérséklet élesíti (lásd lent). A
szimulációhoz a fákat egy saját, vektorizált kiértékelő futtatja (ugyanazt adja, mint a
scikit-learn, kis kötegekre ~7× gyorsabban).

**DAgger.** A magára hagyott raj a hibák halmozódásától lassan szétszéled. Ezért a modell
két körben a saját hibáiból is tanul (DAgger): körönként 3000 alkalommal egy madár 10–30 mp-ig a
modell szerint repül a visszajátszott valódi társai között. Minden elsodródott állapotához a
címke a valódi madár akkori fordulása / gyorsulása, plusz a valódi útvonalra visszavezető mozgás
**negyede** (fordulásnál legfeljebb ±10 °/s, sebességnél ±0,5 m/s). A visszavezető mozgás a valódi
madár következő sebessége plusz egy szelíd húzás a valódi helye felé (vízszintesen 8 mp,
függőlegesen 30 mp időállandóval). Ezek a sorok 3× súllyal kerülnek a tanítóadatba.

**Mintavételi hőmérséklet.** A szimulációban a modell valószínűségeit élesíteni lehet
(p^(1/T), majd újranormálás; T = 1 a nyers modell). Kisebb T-nél a madár a valószínűbb
viselkedést választja, így kevésbé halmozódnak a véletlen kilengések. A `train-flock` a
tanítónapok 16 valódi sorozatán kipróbálja a T = 1; 0,5; 0,35; 0,25; 0,15 értékeket, és azt
választja, amelyiknél a szimulált raj a legközelebb van a valódihoz (szomszédtávolság, egy irányba
repülés, körözés aránya, fordulási sebesség, irányváltások – az arányok logaritmusának összege).
Az egylépéses log loss a nyers modellé, ezt a hőmérséklet nem érinti.

**Ami nem működött (mérve, a kihagyott napokon).** Egy korábbi változatban a DAgger-címke egyetlen
másodperc alatt fordította vissza a teljes irányhibát (akár 45 °/s-mal). Ez a valódi madár rejtett
helyzetétől függött, amit a modell nem lát: a raj együtt maradt, de a modell túllövő, oda-vissza
forduló szabályozót tanult. A madarak cikcakkban repültek (medián 33 °/s-os fordulás és percenként
~16 irányváltás a valódi 7–8 °/s és 0,4–0,5 helyett); élesebb mintavétellel még rosszabb lett
(20/perc), vagyis a hiba a megtanult viselkedésben volt, nem a sorsolásban. Az elfogadási szabály
ezt nem vette észre, ezért most az irányváltások számát is méri. További kipróbált változatok:
a visszatérítés fele (jobban összetart, de 3–6 irányváltás/perc marad), illetve a madár saját
fordulásából korlátozott szöggyorsulással (sima, de 75%-ban köröz).

A domborzat első változatában a **tengerszint feletti magasság** is bemenet volt. Egy lépésre ez sem
rontott, de magára hagyva a raj a kihagyott napokon siklásban −0,92 m/s-mal süllyedt (a valódi
−0,56, a domborzat nélküli modell −0,68), és körözve alig emelkedett (+0,17 m/s). Ha a
szimulációban ezt az egy bemenetet rögzítettem, a süllyedés −0,77-re, az emelkedés +0,31-re
javult. A magasság a 2014-es útvonalon főleg azt árulja el, *hol* és *melyik napon* jár a raj (pl.
a spanyol fennsík), és ez más napokra rosszul általánosít; a lejtés, a kiemelkedés és az előttük
lévő terep viszont a hely alakját írja le. Ezért a magasság kikerült a bemenetek közül.

**Fizikai korlátok:** sebesség 5–22 m/s, fordulás ≤ 45 °/s, függőleges −4 … +5 m/s, legalább 4 m
távolság, legalább 50 m a talaj felett; végső tartalékként a raj középpontjától 400 m-nél
messzebbre került madár visszafordul. A `fly` kiírja, hányszor léptek működésbe.

**Kiértékelés.** A 38 napból 8 napot a tanítás nem lát; minden szám ezeken a napokon mért.

Egylépéses log loss (kisebb a jobb):

| | modell (DAgger után) | modell (DAgger nélkül) | „ugyanúgy folytatja” | csak az eloszlás |
|---|---|---|---|---|
| fordulás | 0,82 | 0,62 | 0,96 | 1,99 |
| függőleges sebesség | 0,84 | 0,61 | 0,92 | 2,22 |
| sebességváltozás | 1,16 | 1,04 | 1,38 | 1,87 |

A DAgger rontja az egylépéses pontosságot: a modell ekkor már részben azt is jósolja, hogyan
térjen vissza, nem csak azt, amit a valódi madár tett. Cserébe magára hagyva együtt marad. A
szomszédok kimutathatóan számítanak (fordulás 0,62 → 0,63 nélkülük), az óránkénti időjárás, a
termikek és a domborzat egy lépésre alig (a madár saját előző mozgása szinte mindent elárul);
a domborzat még a dombos kihagyott sorokon is csak a függőleges sebességnél javít, ott is csak
0,574 → 0,573-ra.

Szimuláció 40 kihagyott valódi sorozat első 14 másodpercéből indítva, minden madár együtt
(a hangolt, 0,25-ös mintavételi hőmérséklettel):

| | valódi | szimulált, 284 mp | szimulált, 600 mp vége | korábbi DAgger (cikcakk), 284 mp | DAgger nélkül, 284 mp |
|---|---|---|---|---|---|
| legközelebbi társ (medián) | 16 m | 43 m | 43 m | 27 m | 108 m |
| egy irányba repülés (0–1) | 0,72 | 0,71 | 0,90 | 0,59 | 0,25 |
| a raj kiterjedése | 121 m | 167 m | 146 m | 66 m | 274 m |
| körözés aránya | 33% | 32% | 9% | 56% | 65% |
| emelkedés körözve | +0,57 m/s | +0,25 m/s | +0,05 m/s | −0,45 m/s | +0,20 m/s |
| függőleges siklásban | −0,56 m/s | −0,68 m/s | −0,71 m/s | −0,67 m/s | −0,29 m/s |
| sebesség | 10,3 m/s | 10,9 m/s | 10,9 m/s | 11,6 m/s | 11,4 m/s |
| fordulási sebesség (medián) | 7,9 °/s | 7,0 °/s | 2,6 °/s | ~33 °/s | ~16 °/s |
| fordulásirány-váltás / perc / madár | 0,49 | 0,65 | 0,62 | ~16 | ~1,3 |
| 3 m-nél közelebbi párok | 0,016 | 0 | 0 | 0 | 0 |

(A „~” értékek 12 kihagyott sorozat 180 mp-es szimulációjából, a többi a teljes kiértékelésből.)

**Előre rögzített elfogadási szabály** (szomszédtávolság medián 10–30 m, egy irányba repülés ≥ 0,45,
kiterjedés ≤ 1,5× a valódi, irányváltás ≤ 2 / perc / madár, 284 és 600 mp-nél): **nem teljesül** –
a szomszédtávolság 43, illetve 43 m. Minden más feltétel teljesül. Az irányváltás-feltételt
utólag, a cikcakk felfedezése után vettem fel; a korábbi modell ezen elbukna (~16 / perc).

**Domborzat a szimulációban.** A kihagyott napokon csak 3 dombos raj van (egy napról), ezért ez az
ellenőrzés az összes nap közül választ: 30 dombos (lejtés ≥ 5° vagy talaj ≥ 800 m) és 30 sík
kiinduló rajt (legalább 4 madár), 9 napról – a tanítónapok is köztük vannak, ez tehát nem
független ellenőrzés. Minden raj 284 mp-ig repül; a madár-másodperceket a saját helyük
domborzata szerint soroltam sík és dombos csoportba. Mindhárom modell ugyanezen a 60 rajon:

| | valódi | domborzattal (jelenlegi) | domborzat nélkül (korábbi) | első változat (tengerszint feletti magassággal) |
|---|---|---|---|---|
| körözés, sík / dombos | 37% / 39% | 26% / 32% | 26% / 28% | 27% / 34% |
| egyenes emelkedés, sík / dombos | 9,0% / 11,8% | 10,5% / 12,1% | 12,6% / 13,6% | 11,0% / 12,1% |
| függőleges körözés nélkül, sík / dombos | −0,60 / −0,48 m/s | −0,75 / −0,68 m/s | −0,73 / −0,72 m/s | −0,80 / −0,70 m/s |
| **különbség dombon:** egyenes emelkedés | +2,8 pont | +1,6 pont | +1,0 pont | +1,1 pont |
| **különbség dombon:** süllyedés kisebb | +0,12 m/s | +0,07 m/s | +0,01 m/s | +0,10 m/s |

A valódi raj dombok fölött nem köröz kevesebbet, de többet emelkedik egyenesen, és egyenes
repülésben kevésbé süllyed. A jelenlegi modell mindkettőt a valódi eltérés felénél nagyobb
mértékben adja vissza; a domborzatot nem látó modell alig (a süllyedésben szinte semmit).
Mellékhatás: dombon a körözés is nő (+6 pont, a valódi +2 helyett).

**Domborzati elfogadás** (dombok fölött a szimulált raj ugyanabba az irányba, és a valódi eltérés
legalább felével térjen el a síktól, az egyenes emelkedésben és a körözés nélküli süllyedésben):
**teljesül**. A szabályt eredetileg csak az irányra írtam fel; ezen a domborzatot nem látó modell
is átment (+1,0 pont, +0,01 m/s), ezért utólag szigorítottam a „legalább felére”.

Amit a domborzatból **nem** sikerült megtanulni, mert a 2014-es adatban nem látszik:
- a lejtőn felfelé fújó szél emelését: a szél 3°-os cellákból jön, a domborzat ~216 m-es, és a
  mintáknak kevesebb mint 1%-ában fúj erősen a lejtőnek; az egyenes emelkedés aránya ettől
  nem nő (8–10% minden sávban);
- a termikek helyét: a 3632 becsült termik közepe alatt ugyanolyan a terep (gerinc, lejtés, napos
  oldal), mint bárhol az útvonalon, ezért a termikeket továbbra is a terep figyelembe vétele
  nélkül sorsolja;
- a magashegységet: a repülési idő 3%-a esik 800 m, 0,5%-a 1200 m fölé (8 nap, 23 madár-nap).

**Korlátok, őszintén:**
- A raj **lazább** a valódinál: a legközelebbi társ ~43 m-re van a 16 m helyett, bár egy irányba
  repülnek, és a raj kiterjedése a valódi 1,2–1,4-szerese. A szorosabb rajt adó változatok
  (erősebb DAgger-visszatérítés) mind cikcakkoztak; most a nyugodt, valószerű mozgás az elsődleges.
- Az alacsony mintavételi hőmérséklet miatt a modell ritkán **kezd** magától új körözést: 284 mp
  alatt a körözés aránya valószerű (32%), 600 mp után már csak 9%, és a raj inkább egyenesen
  siklik. Hogy körözik-e, nagyrészt a kiinduló valódi sorozaton múlik.
- Körözés közben emelkedik (+0,25 m/s), de lassabban a valódinál (+0,57 m/s). A termik-jellemzők
  egy lépésre továbbra is alig javítanak.
- A raj középpontját 284 mp után ~1,1 km hibával találja el, valamivel jobban az egyenes vonalú
  továbbrepülésnél (1,4 km). A modell a raj *viselkedését* utánozza, nem a pontos útját.
- Minden tanítóadat **őszi, fiatal madaraktól, Európa nyugati részéről** (2014) származik.

## 3. Valós léptékű repülés

```bash
python -m movingbirds fly                                   # alapnap, 13:30, 180 mp, 40 madár
python -m movingbirds fly --bird Wildwuchs --date 2017-08-02 --time 11:00 --duration 300
python -m movingbirds blender --flight                      # követő kamera, valós idő
python -m movingbirds blender --flight --camera side --start 60 --speed 2
```

A `fly` a jósolt év egy napjának néhány percét szimulálja másodpercenként, a rajmozgás-modellel:

- **Melyik nap és hol:** alapból az a jósolt madár és nap, amelyik ősszel elsőként vonul (a
  legjellemzőbb jósolt változaton > 30 km-t tesz meg). A raj az előző és az aznapi jósolt
  pihenőhely közötti szakaszon van, a napidő arányában (09:00 és 17:00 között halad végig rajta);
  a célja az aznapi pihenőhely. `--bird` (a név része), `--date`, `--time` (helyi napidő),
  `--duration` (mp), `--birds` (létszám), `--seed` felülírja.
- **Kiinduló raj:** egy valódi, 2014-es repülési sorozat (a megadott napidőhöz legközelebbi
  időpontból): a jeladós madarak helyzete, sebessége és talaj feletti magassága, a cél felé
  fordítva. A raj többi tagja ezek közelében indul. A jeladós madarak „láthatók” a többiek
  számára, a többiek nem, mert a tanítóadatban is csak a jeladós társak látszottak.
- **Környezet:** a szél és a határréteg a **második tanítóév** óránkénti ERA5-adata azon a napon
  és helyen; a termikek az adatból becsült távolságban és élettartammal, ezzel a széllel
  sodródva. A kiinduló sorozat saját termikjei is átkerülnek.
- **Domborzat:** az útvonal ± 25 km-es környezete AWS-csempékből, a 12. nagyításig (~27 m), alapból
  1024 × 1024-es rácson (`--terrain-resolution`).
- A modell a domborzati jellemzőket ugyanabból a ~216 m-es AWS-domborzatból kapja, mint
  tanításkor; a finomabb jelenet-domborzat a talaj feletti magassághoz és a képhez kell.
- A parancs kiírja a szimulált raj statisztikáit a valódi 2014-es raj mellett, a sík és a dombos
  terep fölötti viselkedést külön is, és azt, hányszor kellett közbelépnie egy-egy fizikai korlátnak. Ha a nap nem őszi, vagy a hely kívül esik a
  2014-es raj útvonalán, figyelmeztet.

A `blender --flight` **valós léptékben** építi fel a jelenetet: 1 egység = 1 m, a domborzat
torzítás nélküli, a gólya 2 m fesztávú, csőrtől farokig ~1,1 m (hátranyújtott piros lábával 1,34 m),
fekete evezőtollakkal. A madarak két mért másodperc között folyamatosan mozognak, orruk a repülés
irányába mutat, fordulásban a valódi bedőlési szöggel dőlnek be (tan φ = v·ω / g). Az irányt
irányszög → bólintás → bedőlés sorrendben számolja (Euler-szögek), így a madár semmilyen irányban
nem fordul a hátára; egy korábbi, „vektorhoz igazító” változat nyugat felé emelkedve vagy
süllyedve 180°-kal átfordította a gólyákat. A kamera
egy, a raj közepéhez legközelebbi madarat követ (`--camera chase` 25 m-rel mögötte, `side` 30 m-re
oldalt, `orbit` 40 m-es körön); a `top` felülről mutatja az egész rajt. `--speed 1` a valós idő,
`--start` a lejátszás kezdete másodpercben. A nap a dátum, a napidő és a hely szerinti állásban
süt, az égbolt fizikai égbolt-modell, a távolabbi táj párába vész, a látóhatárig pedig egy
durvább, kiterjesztett domborzat tölti ki a képet. A dátum és a napidő a renderképen is látszik.

Valós arányoknál a madarak a tájhoz képest aprók: 100 m-ről egy gólya néhány képpont, a hegyek
kilométeresek. Ezért van követő kamera, és ezért nem az áttekintő térképen látszanak a madarak.

Az alapnap a 2017-es jóslatban: *Wildwuchs* (Bavaria) 2017. augusztus 2-án, a Pireneusokban
(42,7° É, 0,9° Ny), helyi idő szerint 13:30-kor, a 2016-os időjárással (határréteg ~900 m,
gyenge szél). A raj itt egy ~1000 m magas, enyhe lejtésű völgyben repül (medián lejtés 3°), így
a terep magassága miatt „dombosnak” számít, de a modell domborzati jellemzői – amelyek a terep
alakját nézik – alig térnek el a síkságétól. Ebben a klipben a madarak 59%-ban köröznek
(+0,39 m/s-mal emelkedve), közben siklanak is, így a raj 3 perc alatt nagyjából tartja a
magasságát; medián bedőlés 15°, percenként 0,8 irányváltás. Hogy egy klipben mennyit köröznek,
főleg a kiinduló valódi rajon múlik: ugyanez a jelenet 6 különböző `--seed`-del 0–89%
körözést ad, a domborzatot látó és nem látó modellnél hasonló átlaggal (40%, illetve 38%).
Ugyanez a nap 11:00-kor (`fly --time 11:00`, határréteg ~660 m) a másik jellemző módot mutatja:
a 40 madár végig egy irányba siklik (0,98), alig fordul (medián bedőlés 2°), és 3 perc alatt
~270 m-t süllyed.

## 4. Vándorlás kattintásra

```bash
python -m movingbirds train-transitions           # egyszer: fel- és leszállás tanítása (~25 perc)
python -m movingbirds journey                     # első őszi vonulási nap, jósolt reggeli pihenőhely, 11:00
python -m movingbirds journey --bird Wildwuchs --date 2017-08-02 --time 13:00 --birds 40
python -m movingbirds journey --lat 43.03 --lon -0.12 --radius 30
python -m movingbirds blender --journey           # interaktív: kattints a domborzatra
```

A `journey` előkészíti a jelenetet (`journey_cache.json`): a kiindulás alapból az első őszi
vonulási nap jósolt **reggeli pihenőhelye** (`--bird`, `--date` mást választ, `--lat` / `--lon`
tetszőleges helyet ad meg), körülötte ± 25 km domborzat (`--radius`, 5–60 km), a modell ~216 m-es
domborzati csempéi, és a második tanítóév óránkénti időjárása azon a napon. Hálózat csak ehhez
kell, a Blender utána a gyorsítótárból dolgozik.

A `blender --journey` megnyitja a jelenetet: a gólyák a pihenőhelyen állnak a földön (zöld
jelölő), egymástól olyan távolságra, mint a valódi pihenő gólyák; a sárga kör az aznapi jósolt
esti pihenőhely, ha belefér a terepbe. A jobb oldali sávban
(N billentyű, „Gólyák” fül) a **Cél kijelölése** után a domborzatra kattintva indul a raj (Esc
vagy jobb gomb: mégse); repülés közben új cél is kijelölhető, a raj ekkor megfordul. A panelen:

- **Állapot:** eltelt idő, a cél távolsága, hány gólya van a levegőben (milyen magasan a talaj
  felett, és közülük hány van leszállóban) és hány a földön.
- **Lejátszás / szünet** és **Sebesség** (alap 10×, 1 = valós idő).
- **Kamera követi a rajt:** bekapcsolva a kamerából nézünk, kikapcsolva szabadon forgatható a nézet.
- **Kamera:** *Egy madár mögött* (alap: 24 m-rel az elsőként felszálló madár mögött) vagy
  *A raj mögött* (a raj sűrű magját követi, és távolodik, ha a raj szétterül).
- **Rajjelölő:** narancs gyűrű és oszlop jelzi a raj helyét, hogy messziről is látsszon; a sárga
  sáv a talajon a megtett út. A jelölők (a pihenőhely, a cél és a raj gyűrűje, a megtett út) csak a
  nézetben látszanak, a renderképen nem.
- **Gólyák** (4–80) és **Indulás (napidő)**: indulás előtt állítható.
- **Vissza a földre:** új indulás a pihenőhelyről; a leszállás után új cél kijelölésével a raj
  onnan indul tovább.

Hogyan működik:

- A szimuláció **külön Python-folyamatban** fut (`python -m movingbirds journey-worker`), mert a
  Blender saját Pythonja nem tudja betölteni a scikit-learn modellt. A Blender JSON-sorokkal beszél
  vele a szabványos bemeneten és kimeneten: célt küld, a folyamat 5 másodperces darabokban küldi
  vissza a madarak helyzetét, irányát és azt, hogy állnak vagy repülnek. A földön álló elrendezést
  is a folyamat adja, így indulás előtt pontosan ugyanott állnak, ahonnan felszállnak. Legfeljebb
  ~30 mp-cel (gyors lejátszásnál a sebesség négyszeresével) jár a lejátszás előtt, így az új cél
  azonnal hat. 30 madárral ~40 szimulált másodpercet számol valós másodpercenként (a 10×-es
  alapsebességhez bőven elég), egy indulás legfeljebb 4 óra szimulált idő.
- Az idővonal kötött: **1 mp = 24 képkocka**, az 1. kocka az indulás. A már kiszámolt rész
  visszatekerhető, a kamera kulcskockái az adatok érkezésével bővülnek. Videó háttérmódban:
  `python -m movingbirds blender --journey --background --goal -10500 -5800 --journey-seconds 600 --render out/vandorlas.mp4`
  (a `--goal` méterben a terep közepétől, kelet / észak; `--still` egy képet ment). Egy mentett
  `.blend` megtartja a lefutott utat, de a kattintós vezérléshez a `blender --journey` kell.

Mi tanult és mi nem:

- **A repülés tanult:** a fordulást, az emelkedést és a sebességet ugyanaz a rajmozgás-modell adja,
  mint a `fly`-nál, a domborzati, szél- és termikjellemzőkkel. Hegy és síkság fölött nincs külön
  szabály: ami eltér, azt a modell a domborzatból és a termikekből tanulta.
- **Virtuális cél:** a valódi 2014-es gólyák csak a 10 km-nél távolabbi célt követik határozottan,
  a közelebbi célhoz képest szinte véletlen irányba siklanak:

  | a cél távolsága | siklás iránya a célhoz képest (medián) | 45°-on belül |
  |---|---|---|
  | 0–0,5 km | 50° | 48% |
  | 0,5–2 km | 71–73° | 36–38% |
  | 2–10 km | 47–58° | 44–48% |
  | 10–50 km | 22–23° | 73–74% |
  | 50–100 km | 19° | 83% |
  | > 100 km | 18° | 84% |

  Ezért a modell nem a kattintott pontot kapja célként, hanem egy 30 km-rel távolabbi pontot
  ugyanabban az irányban, és ezt másodpercenként frissíti. Ez a cél megadásának módja, nem
  mozgásszabály. A leszállásnál a madár már a saját leszállóhelyét kapja (lásd lent).
- **Termikek:** becsült, láthatatlan termikek, de nem egy előre ismert útvonal mentén, hanem a raj
  körül bármerre: 2 km-es cellánként sorsolt helyeken, olyan sűrűséggel, hogy bármely útvonal
  mentén az adatból mért távolságra legyenek egymástól. A raj 4 km-es körzetében „kapcsolnak be”,
  élettartamuk és sodródásuk a széllel az adatból becsült. Ez feltevés: a termikek valódi helye
  (napos lejtők, gerincek) nem ismert, a domborzatot a modell csak a saját jellemzőin át látja.
- **A fel- és leszállás tanult** (`train-transitions`, a `train-flock` után). A 2014-es 1 Hz-es
  sorozatokban a gólyák néha a földön pihennek: ahol egy legalább 15 mp-es pihenőt (1 m/s alatt)
  30 mp-en belül legalább 15 mp-es repülés (4 m/s felett) követ, az felszállás, fordítva leszállás –
  összesen **552 felszállás és 1561 leszállás**. Ezekből tanul:
  - **Ki mikor indul:** a csoport első felszállása után a 300 m-en belül pihenő társak valódi
    késései közül sorsol (medián 9 mp, a középső fele 2–33 mp, n = 69). Mind elindul – ez a
    felhasználó választása, a valódi adatban a társak egy része a földön marad.
  - **Az első lépés:** irányát a célhoz képest egy kis modell adja (szél, napállás, a már repülő
    társak iránya és helye, lejtő), sebességét a valódi első lépések közül sorsolja (medián 1,8 m/s).
  - **Felszállás (az első 20 mp):** fordulás, függőleges sebesség és gyorsulás – ugyanolyan
    láncolt fejek, mint a rajmodellben, a felszállások ~8 500 másodpercéből. A valódi gólyák
    ennyi idő alatt csak néhány métert emelkednek; utána a rajmodell repül tovább, és amíg a madár
    50 m alatt van, a rajmodell meglévő talajközeli korlátja legalább 0,5 m/s emelkedést ír elő.
  - **Leszállás:** minden madár saját leszállóhelyet kap a kattintott pont körül. Ha ~1 km-re ér
    hozzá, és nincs a helye alatt (a valódi leszállások 90%-a ennél közelebbről indul, és 90%-uk
    legfeljebb 1,4 m-rel a hely alól), a leszállási modell veszi át: a hely iránya, távolsága, a
    magasságkülönbség, a szél, a lejtő és a társak alapján fordul, süllyed, lassít (~83 000
    másodperc). A rajmodellhez hasonlóan a saját hibáiból is tanult (DAgger, 2 kör):
    enélkül a szimulált madár gyakran túlfutott a helyén, és sokáig csúszott a talaj fölött.
  - **A földi elrendezés:** a csoport kiterjedése a valódi pihenő csoportokéból (a madarak
    mediánban 16 m-re vannak a csoport közepétől); induláskor és a leszállóhelyeknél is ez.
    A jeladós madarak egymás közti távolsága nem használható, mert a csoportnak csak egy része
    visel jeladót.
- **A fel- és leszállás korlátai** (fizikai korlátok, nem tanult viselkedés, a program számolja
  őket): fordulás legfeljebb 45°/s, függőlegesen −4…+5 m/s, legfeljebb 22 m/s; leszálláskor 10 m
  felett legalább 4 m/s (nem állhat meg a levegőben), megállni csak 3 m-en belül a talajhoz lehet;
  a talaj alá nem süllyedhet. A madár akkor szállt le, ha 3 m-en belül van a talajhoz és 1 m/s-nál
  lassabb. Ha egy leszálló madár a megközelítési távolság másfélszeresénél messzebb kerül a
  helyétől, vagy ~10 m-nél mélyebbre kerül a helyénél (a valódi leszállási másodpercek 99%-a e
  fölött van), átstartol: újra a rajmodell repül vele, és a domborzati korlát felemeli. Így a
  modellt csak abban a tartományban használja, amelyet a valódi leszállások lefednek – különben egy
  meredek lejtő alján, a helye alatt repülő madár a lejtő aljára szállna le. A raj akkor érkezett
  meg, ha mind leszállt.
- **Domborzati korlát:** ha egy madár a következő másodpercben 20 m-nél közelebb kerülne a
  talajhoz, legalább annyit emelkedik (legfeljebb 5 m/s-mal), és 3 m-nél sosem megy közelebb. Ez
  fizikai korlát, nem tanult viselkedés; a modell maga is emelkedik a lejtők előtt, de nem mindig
  elég meredeken. A program számolja, hányszor lépett közbe.

A fel- és leszállási modell ellenőrzése a kihagyott napok valódi eseményein (a `train-transitions`
kiírja és a `transitions_model.json`-ba menti; a szimulált madár a valódi helyzetből indul, a
társai a valódi útjukat járják):

| | valódi | szimulált |
|---|---|---|
| felszállás: sebesség 3 / 10 mp után (medián) | 6,3 / 10,4 m/s | 6,0 / 9,3 m/s |
| felszállás: emelkedés 20 mp alatt (medián) | 2,6 m | 4,6 m |
| felszállás: eltérés a cél irányától (medián) | 88° | 83° |
| felszállás széllel szemben | 68% | 55% |
| leszállás 10 percen belül | 100% | 100% |
| földet ér a valódi helytől 50 m-en belül | – | 88% (DAgger nélkül 47%) |
| idő a leszállásig (medián) | 49 mp | 69 mp (DAgger nélkül 107 mp) |
| sebesség az utolsó 5 mp-ben (medián) | 5,3 m/s | 3,9 m/s |
| süllyedés az utolsó 30 mp-ben (medián) | 0,7 m/s | 0,15 m/s |
| földet érés széllel szemben | 76% | 51% |
| 300 m-rel magasabbról indítva: leszállás 15 percen belül | – | 100% (medián 4 perc) |

Egy lépésre a felszállási fejek jobbak a „csak az eloszlás” és az „ugyanúgy folytatja” alapnál
(fordulás 0,93 vs 1,75 és 1,14; függőleges 0,67 vs 1,52 és 0,88; sebesség 1,09 vs 2,05 és 1,44),
az indulási irány modellje kicsit jobb az eloszlásnál (2,43 vs 2,51). A leszállási fejek a DAgger
után a valódi állapotokon egy lépésre rosszabbak lettek (fordulás 1,29, függőleges 1,15 – ez
rosszabb az „ugyanúgy folytatja” alapnál: 1,11 és 0,92; DAgger előtt 0,76 és 0,61 volt), cserébe
zárt hurokban sokkal pontosabban és gyorsabban szállnak le. Ugyanez a csere a rajmodellnél is
megvan, de ott az egylépéses érték az alap alatt maradt. A szimulált leszállás lassabb és
laposabb a valódinál, és ritkábban ér földet széllel szemben.

Mérés: *Wildwuchs* jósolt reggeli pihenőhelye a Pireneusok előterében (43,03° É, 0,12° Ny,
~625 m), 2017. augusztus 2., a 2016-os időjárással, 30 gólya a földről indulva, 10 km-es cél négy
irányban, irányonként két maggal, 1 óra szimulált idő:

| | 11:00 | 13:00 |
|---|---|---|
| mind a levegőben az első felszállás után | 3–4 percen belül | 3–4 percen belül |
| emelkedés az első 20 mp-ben (medián) | 5–16 m | 5–9 m |
| mind leszállt 1 órán belül | 2 / 8 (32 és 46 perc) | 3 / 8 (49–59 perc) |
| 1 óránál épp leszállnak | 2 / 8 (24, ill. 28 már a földön) | 2 / 8 (26 a földön; 30 a leszállás elején) |
| a többi raj távolsága a céltól 1 óránál | 2,3–3,4 km | 2,7–4,4 km |
| az első és az utolsó leszállás között | 2–3 perc | 4–5 perc |
| leszállóhely a kattintott ponttól: medián / legtávolabbi | 25–40 m / 150–230 m | 34–42 m / 130–225 m |
| átstartolás futásonként | 0 | 0–3 |
| körözés aránya, amíg mind repül | 26–46% | 28–45% |
| 50 m-es talajközeli korlát | 4–9% | 3–8% |
| domborzati korlát | 3–5% | 2–3% |
| talajkorlát fel- és leszálláskor | < 1% | < 1% |

(A korlátok aránya a madár-másodpercekhez képest.) Hogy egy raj egy órán belül célba ér-e,
futásonként erősen szór, a két időpont közti különbség ezen belül van. A lassú haladás a rajmodellé:
a valódi 2014-es rajok átlagosan **5,8 m/s**-mal haladnak a céljuk felé, a szimulált raj ennek
körülbelül a felével; lassabban emelkedik a termikekben, és siklás közben pontatlanabbul tartja az
irányt (60 km-es célnál sík terepen a siklás iránya mediánban 32°-ra tér el a cél irányától, 66%
van 45°-on belül; a valódi gólyáknál 19° és 83%). A raj lazább a valódinál (a madarak mediánban
~200–300 m-re vannak a középponttól), ezért követi alapból a kamera egyetlen madarat. Sík terepen
(a domborzat kikapcsolva, csak ellenőrzésként) egy korábbi mérésben a raj egy órán át körözve
~9 km-re emelkedett: magassági korlát nincs, és a modell a határréteg tetejét sem tartja mindig.

Egy meredek lejtőre (1,5 km-re, ~535 m-rel a pihenőhely fölött) kijelölt célnál a 30 gólya
18 perc alatt szállt le, a legtávolabbi ~200 m-re a ponttól; a leszállási tartomány nélkül 6 madár
a lejtő alján, 500–650 m-rel a cél előtt ért földet.

Közelebbi célokkal (0,4–10 km, völgyben, lejtőn és 1700 m-es gerincen is, 11:00, 30 gólya, 19 futás)
minden raj leszállt, amely odaért; egyet (5,8 km, gerinc) a raj 1 óra alatt nem ért el. Ha a raj
közepe 1 km-en belülre ér a céltól, az utolsó leszállásig még **3–25 perc** telik el (10 futás,
medián ~5 perc; 10×-es lejátszásnál 20 mp – 2,5 perc), ezalatt a raj a cél fölött köröz. Ennek okai:
a madarak gyakran több száz méterrel a helyük fölött érkeznek (a valódi leszállások 90%-a legfeljebb
125 m-ről indul), és a leszállási modell 2–3 m/s-mal ereszkedik; ha a hely magasabban van, mint a
madár (pl. dombtetőn), előbb fölé kell kerülnie; egy átstartolt madár pedig egyedül, a rajmodellel
még sokáig körözhet (egy futásban 20 percig, a többiek már a földön voltak).

## 5. Áttekintő térkép

```bash
python -m movingbirds blender --prediction --from 2017-08-01 --to 2017-10-31 --show-actual
```

Felülnézeti térkép a jósolt évről: minden jósolt madarat egy kis gömb jelöl a legjellemzőbb jósolt
útvonalán (sárga vonal), a többi változat halvány narancs nyomvonal, a `--show-actual` kék vonala
a valódi útvonal. A gömb **térképjel, nem méretarányos madár** (egy valós méretű gólya ekkora
térképen láthatatlan lenne); vonuláskor a gömb a talaj fölé emelkedik. Ha már van
`flight_cache.json`, zöld kör jelzi, hol játszódik a valós léptékű repülés. A térképen a
domborzat a jobb láthatóság kedvéért 20-szorosan túlzott (`--vertical-exaggeration`). Kapcsolók:
`--frames-per-day 4`, `--from`, `--to`, `--show-actual`, valamint `--background`, `--render`,
`--still`, `--save`, `--resolution`, `--engine`.

## Adatforrások

| Forrás | Mit ad |
|---|---|
| [Movebank Data Repository](https://datarepository.movebank.org) | GPS-nyomvonalak (CC0, fiók nélkül): LifeTrack White Stork SW Germany, Bavaria, Oberschwaben (napi modell); Fall migration of white storks in 2014 (rajmodell) |
| [Open-Meteo](https://open-meteo.com) – ERA5 archívum | 100 m-es szél, határréteg-magasság, hőmérséklet, csapadék (napi és óránkénti) |
| [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) | domborzat (SRTM / Copernicus / ETOPO1) |
| [OpenTopography](https://opentopography.org) | opcionális részletesebb domborzat (`OPENTOPOGRAPHY_API_KEY`) |

A gyorsítótár helye a `MOVINGBIRDS_CACHE_DIR` változóval vagy a `--cache-dir` kapcsolóval
állítható. A korábbi, észlelésekből induló szabályalapú szimuláció (GBIF / iNaturalist / eBird,
boids) kikerült; ha a `cache` mappában még megvan a `simulation_cache.json`,
`observations.geojson` vagy `behavior_profile.json`, ezek nyugodtan törölhetők.

## Tesztek

```bash
python -m pytest
```

A tesztek hálózat nélkül futnak (napi nyomvonalak, időjárás- és csempeletöltés hamis
kapcsolattal, rajadat-előkészítés, madaranként mért időjárás, termikbecslés, jellemzők – köztük
a domborzatiak síkon, lejtőn és dombtetőn –, tanítás és szimuláció szintetikus adaton, kiértékelés
(a domborzati ellenőrzés is), fel- és leszállás – események keresése, tanítósorok, társak
késése, földi elrendezés, korlátok, a saját hibákból tanulás címkéi, teljes föld–levegő–föld
ciklus –, vándorlás – termikmező, virtuális cél, leszállás a célnál, újraindulás, új cél,
domborzati korlát, a szimulációs folyamat üzenetei –, parancsok, REST API). Ha van telepített
Blender, a tesztek háttérmódban fel is építik és lerenderelik az áttekintő térképet és a valós
léptékű repülést, a vándorlás-jelenetet pedig egy hamis szimulációs folyamattal élőben töltik fel
(a földön álló és a már repülő gólyákat is ellenőrizve).
