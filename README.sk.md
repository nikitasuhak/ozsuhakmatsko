# Zhlukovanie — Tabular Playground Series, July 2022

**Balík na odovzdanie OZ:** [odovzdanie_OZ](odovzdanie_OZ/README.md). Finálny hierarchický GMM 37 → 7 bol vybraný pomocou BIC. Priečinok obsahuje správu, zdrojový kód, výsledky a kontrolovaný CSV.

**Balík na odovzdanie OZ:** [odovzdanie_OZ](odovzdanie_OZ/README.md). Finálny hierarchický GMM 37 → 7 bol vybraný pomocou BIC. Priečinok obsahuje správu, zdrojový kód, výsledky a kontrolovaný CSV.

[Українська версія](README.md)

## Čo projekt robí

Máme tabuľku s 98 000 záznamami. Každý záznam opisuje 29 číselných atribútov `f_00`–`f_28`. `id` identifikuje riadok. Význam atribútov nie je vysvetlený a referenčné zhluky účastníci nepoznajú. Kaggle zadáva úlohu obnoviť skryté skupiny podľa atribútov.

Projekt skontroluje tabuľku, štandardizuje atribúty, porovná K-Means, Gaussian Mixture a Bayesian Gaussian Mixture a každému ID priradí číslo zhluku. Modely dostávajú iba atribúty. Na ich spustenie netreba slovník významov atribútov ani trénovacie triedy.

## 1. Pochopenie problému a cieľa — Business understanding

**Výskumný cieľ.** Preskúmať, aké skupiny nájdu tri metódy zhlukovania v súťažných dátach a ako výsledok závisí od metódy, počtu zhlukov a počiatočných podmienok.

**Analytický cieľ, alebo cieľ KDD.** Podľa 29 atribútov rozdeliť záznamy do skupín, porovnať K-Means, Gaussian Mixture a Bayesian Gaussian Mixture pre `k=2…10`, vybrať konfiguráciu každej metódy, posúdiť oddelenosť a stabilitu a opísať profily zhlukov.

**Kritériá splnenia.** Všetky tri metódy úspešne dokončia učenie, každý ID má priradený zhluk, konfigurácie sú porovnané podľa vopred určených metrík a výsledky možno zopakovať spustením kódu. Hranicu „dobrého“ silhouette neurčujeme vopred.

**Ekonomický kontext.** Dáta nemajú definovaný podnikový proces, cenu chýb ani zisk. Náklady a úspory v eurách preto nevyčíslujeme. Zadanie predmetu pripúšťa vedecký problém. Súlad zhlukovania s povinnými klasifikačnými bodmi hodnotenia treba dohodnúť s vyučujúcim.

## 2. Pochopenie dát — Data understanding

Túto fázu vykonáva `src/eda.py`.

1. Načíta `data/data.csv`.
2. Spočíta záznamy, atribúty, chýbajúce hodnoty, opakované ID, opakované riadky bez ID a konštantné atribúty.
3. Pre každý atribút uvedie typ, počet jedinečných hodnôt, minimum, priemer, smerodajnú odchýlku, medián a maximum.
4. Vypíše päť najsilnejších absolútnych Pearsonových korelácií.
5. Zapíše jediný výstupný prehľad `reports/eda.md`.

Overený CSV obsahuje 98 000 riadkov a 30 stĺpcov. Chýbajúce hodnoty a opakované riadky atribútov sa nevyskytujú. EDA dáta skúma; riadky v tomto skripte zostávajú zachované.

`f_07`–`f_13` obsahujú celé čísla. Považujeme ich za číselné atribúty. Je to predpoklad, pretože význam atribútov je neznámy. Anonymné názvy obmedzujú interpretáciu skupín na štatistické vlastnosti.

## 3. Príprava dát — Data preparation

Túto fázu vykonáva `src/preprocessing.py`.

1. Overí jedinečnosť a vyplnenie ID.
2. Oddelí `id`, čím vznikne matica 29 atribútov.
3. Overí číselné typy, konečnosť hodnôt a neprítomnosť konštantných atribútov. Problém spôsobí zrozumiteľnú chybu a vyžaduje rozhodnutie o spracovaní.
4. Použije `StandardScaler` samostatne pre každý atribút.
5. Uloží maticu, ID, poradie atribútov, priemery, mierky a kontrolný súčet CSV do `outputs/prepared.npz`.
6. Zapíše jeden prehľad `reports/preprocessing.md`.

Vzorec štandardizácie je `z = (x − mean) / std`. Ak je priemer 100, smerodajná odchýlka 20 a hodnota 140, výsledkom je 2. Dvojka znamená dve smerodajné odchýlky nad priemerom. Štandardizácia zjednocuje mierky, aby boli pri výpočte vzdialeností porovnateľné.

Žiadny riadok sa neodstraňuje. Rovnaké vektory atribútov môžu patriť rôznym záznamom s rôznymi ID. Extrémne hodnoty zostávajú zachované, pretože nemáme dôkaz o chybe merania. Nové atribúty s vecným významom nevytvárame.

Scaler sa učí na všetkých riadkoch na účely opisu tohto súboru. Hodnotenie prenosu na nové dáta by vyžadovalo osobitné rozdelenie a učenie scaler iba na trénovacej časti.

## 4. Modelovanie — Modeling

Túto fázu vykonáva `src/modeling.py`. Všetky tri metódy sú implementované.

### K-Means

`k` určuje počet zhlukov. Algoritmus zvolí počiatočné centrá, priradí každý záznam k najbližšiemu centru, posunie centrá na priemery ich skupín a opakuje kroky do zastavenia. Minimalizuje súčet štvorcov vzdialeností k centrám.

Napríklad záznamy (1, 1) a (1.1, 1.2) môžu vytvoriť jednu skupinu a (8, 8) a (8.2, 8.1) druhú. V projekte má každý bod 29 súradníc. Výsledkom je číslo zhluku pre každý záznam.

`n_init` určuje počet pokusov s rôznymi počiatočnými centrami. Počas výberu používame 5 pokusov, pri finálnom učení 10. Maximum iterácií je 300. `random_state` nastavuje počiatočný stav generátora náhodných čísel kvôli opakovateľnosti.

### Gaussian Mixture Model — GMM

Model opisuje dáta zmesou `k` viacrozmerných normálnych rozdelení. Každá komponenta má centrum, rozptyl a váhu. Nastavenie `covariance_type='full'` umožňuje každej komponente vlastný pretiahnutý tvar a orientáciu v priestore atribútov.

Učenie strieda odhad pravdepodobností príslušnosti záznamov ku komponentom a aktualizáciu parametrov komponentov s využitím týchto pravdepodobností. Konečnou skupinou je komponenta s najvyššou pravdepodobnosťou. Napríklad vektor (0.1, 0.8, 0.1) dá skupinu 1, keďže číslovanie sa začína nulou. Ide o odhady samotného modelu.

Používame najviac 200 iterácií, jednu inicializáciu pri výbere a dve pri finálnom učení. Kontrolujeme konvergenciu, teda ukončenie učenia podľa kritéria zastavenia. Konfigurácie s problémami učenia sa z výberu vyradia.

### Bayesian Gaussian Mixture — bayesovská zmes

`BayesianGaussianMixture` odhaduje zmes normálnych rozdelení s apriórnymi rozdeleniami parametrov. Používame `covariance_type='full'`, apriórny Dirichletov proces a `weight_concentration_prior=0.1`. `k` určuje maximálny počet komponentov. Niektoré môžu dostať malú váhu, preto uvádzame aj počet skupín s priradenými záznamami a váhy finálnych komponentov.

Skúšame `k=2…10` a volíme najväčší silhouette spomedzi konvergentných konfigurácií s aspoň dvoma skupinami. Pri rovnakých hodnotách volíme menší limit komponentov. Maximum iterácií je 500, jedna inicializácia pri výbere a dve pri finálnom učení.

### Postup experimentu

1. Overiť súlad pripravenej matice s aktuálnym CSV a zhodu ID šablóny s ID dát.
2. Vybrať 20 000 riadkov bez opakovania, `SEED=42`. Výber urýchľuje skúšanie konfigurácií.
3. Na rovnakých riadkoch natrénovať tri metódy pre každé `k` od 2 do 10.
4. Vypočítať silhouette na spoločnej podvzorke 2 000 riadkov.
5. Pre K-Means a Bayesian Gaussian Mixture zvoliť najväčší silhouette, pre GMM najmenší BIC.
6. Na vyhľadávacej vzorke zopakovať vybrané konfigurácie so seeds 42, 43, 44 a porovnať rozdelenia.
7. Vybrané konfigurácie natrénovať na všetkých 98 000 riadkoch. Silhouette vypočítať na novej spoločnej podvzorke 2 000 riadkov.
8. Porovnať finálne rozdelenia párovým ARI. Uložiť priradenia zhlukov, prehľad výsledkov, spoločnú vizualizáciu a tri súbory pre Kaggle.

`SEARCH_ROWS`, `SCORE_ROWS`, `CLUSTER_COUNTS` a `SEED` sú definované na začiatku `modeling.py`. Podvzorky pre silhouette sa medzi výberom a finálnou fázou líšia, preto rozdiel ich hodnôt nepredstavuje priamo zlepšenie kvality.

## 5. Vyhodnotenie — Evaluation

**Silhouette** porovnáva blízkosť záznamu k vlastnej skupine a najbližšej inej skupine. Hodnota bližšia k 1 znamená výraznejšie oddelenie pri zvolenej vzdialenosti, hodnota okolo 0 prekrývanie a záporná hodnota možné nevhodné priradenie. Používame euklidovskú vzdialenosť. Pre jedinú skupinu metrika nie je definovaná.

**BIC** hodnotí zhodu GMM s dátami a penalizuje počet parametrov. Menšia hodnota je lepšia medzi porovnávanými GMM na rovnakých dátach. Pre K-Means BIC nepočítame.

**ARI medzi seeds** porovnáva dve rozdelenia rovnakých záznamov pri ľubovoľnom číslovaní skupín. Hodnota 1 znamená totožné rozdelenie. V našom prehľade ide o kontrolu citlivosti na inicializáciu. Lokálny CSV referenčné zhluky neobsahuje. Kaggle používa ARI na porovnanie odoslanej odpovede so skrytými referenčnými skupinami.

**PCA** prevádza 29 atribútov na dve osi pre obrázok. Percentá na osiach označujú zachovanú časť rozptylu. Modely sa učia na všetkých 29 atribútoch. Obrázok zobrazuje 10 000 spoločných záznamov.

**Profil zhluku** tvorí počet záznamov a priemerné štandardizované hodnoty atribútov. Kladný priemer znamená hodnoty nad celkovým priemerom. Skupiny možno opisovať cez `f_XX`; pomenovania ako „zákazníci“ či „porucha“ by vyžadovali vecný kontext.

`reports/modeling.md` obsahuje výber parametrov, čas učenia a priradenia skupín, finálne metriky, stabilitu, párový ARI medzi metódami, váhy bayesovských komponentov a profily. ARI medzi metódami vyjadruje zhodu rozdelení. `reports/clustering.png` spája výber parametrov, skutočný počet skupín a tri projekcie PCA. Závery sa píšu po rozbore výsledkov. Absolútne čísla zhlukov rôznych metód sú ľubovoľné.

## 6. Nasadenie — Deployment

Výsledkom vzdelávacieho projektu je reprodukovateľný postup a priradenie skupín všetkým záznamom. Zavedenie do výrobného procesu sa pri tomto čelenži neplánuje.

`data/sample_submission.csv` určuje formát odpovede Kaggle a požadované ID. Stĺpce sa volajú `Id,Predicted`. Počiatočné nuly v `Predicted` sú zástupné hodnoty. Skript doplní čísla zhlukov a zachová poradie ID zo šablóny.

Vzniknú `outputs/submission_KMeans.csv`, `outputs/submission_GaussianMixture.csv` a `outputs/submission_BayesianGaussianMixture.csv`. Výber a odoslanie vykoná používateľ po zhodnotení výsledkov, ak Kaggle prijíma oneskorené odpovede. Program ukladá súbory lokálne. Automatické odoslanie nie je implementované.

## Štruktúra a spustenie

| Cesta | Účel |
|---|---|
| `README.md`, `README.sk.md` | Rovnaká dokumentácia v ukrajinčine a slovenčine |
| `run.py` | Postupné spustenie troch fáz |
| `src/eda.py` | Preskúmanie tabuľky |
| `src/preprocessing.py` | Oddelenie ID a štandardizácia |
| `src/modeling.py` | Tri modely, výber k, hodnotenie a export |
| `data/data.csv` | Jediná kópia datasetu |
| `data/sample_submission.csv` | Šablóna odpovede |
| `reports/eda.md` | Jeden prehľad EDA |
| `reports/preprocessing.md` | Jeden prehľad prípravy |
| `reports/modeling.md`, `reports/clustering.png` | Súhrn experimentu |
| `outputs/prepared.npz` | Matica a parametre scaler |
| `outputs/cluster_assignments.csv` | ID a skupina podľa každej metódy |
| `outputs/submission_*.csv` | Tri súbory vo formáte Kaggle |

Python 3.11 alebo novší. V termináli PyCharm z koreňa projektu spustite

```powershell
python -m pip install -r requirements.txt
python -X utf8 run.py
```

Fázy možno spustiť aj samostatne

```powershell
python -X utf8 src/eda.py
python -X utf8 src/preprocessing.py
python -X utf8 src/modeling.py
```

`-X utf8` zapína UTF-8 na Windows. Spustenie z iného pracovného priečinka je možné cez absolútnu cestu ku skriptu, pretože dátové cesty sa odvodzujú od umiestnenia programu.

Päť priamych závislostí tvorí pandas pre tabuľky, NumPy pre polia, Matplotlib pre obrázok, scikit-learn pre modely a metriky a threadpoolctl na obmedzenie výpočtu na dve vlákna. Pip nainštaluje aj závislosti týchto balíkov.

Prehľady a vypočítané výsledky vznikajú pri spustení a sú vylúčené z Git. Opakované spustenie ich prepíše. Dva vstupné CSV sa v tomto repozitári už sledujú. Dokumentáciu číta človek; skripty ju nevykonávajú. Komentáre označujú logické bloky kódu.

## Rozšírené ladenie GMM

```powershell
python -X utf8 run.py --tune
```

Tento režim skúša tri varianty atribútov pre GMM s plnými kovariančnými maticami a `k=2…25`.

- `selected14` — štandardizované `f_07`–`f_13` a `f_22`–`f_28`.
- `sqrt14` — rovnaké atribúty, pričom sa na `f_07`–`f_13` pred štandardizáciou použije druhá odmocnina.
- `last7` — iba štandardizované `f_22`–`f_28`.

Výber overuje hypotézu o šume v `f_00`–`f_06` a `f_14`–`f_21`. Každý variant používa rovnakých 20 000 riadkov. Tri najlepšie hodnoty `k` podľa BIC sa opakujú so seeds 42, 43, 44. Zvolí sa najmenší priemerný BIC medzi konfiguráciami, ktoré konvergovali vo všetkých opakovaniach. BIC sa porovnáva iba v rámci rovnakých atribútov a transformácie.

Finálne učenie používa všetky riadky a tri inicializácie. Kontrolný variant opakuje pôvodný GMM s 29 atribútmi a štyrmi skupinami. Silhouette sa porovnáva na spoločných riadkoch v dvoch pevných priestoroch so 14 a 29 atribútmi. Stabilita skúma zmenu inicializácie na rovnakých vyhľadávacích riadkoch.

Výsledky sú v `reports/gmm_tuning.md`, `reports/gmm_tuning.png` a troch pomocných CSV v `reports`. Spoločné priradenia sú v `outputs/gmm_tuned_assignments.csv`. Pre Kaggle vzniknú tri nové súbory `outputs/submission_GMM_<variant>_k<number>.csv`. Presné názvy obsahuje prehľad. Pôvodné tri súbory `submission_*.csv` zostávajú samostatné.

Hodnota `k` na hornej hranici vyžaduje overenie širšieho rozsahu. Nové skóre Kaggle sa získa po ručnom nahratí. Lepšie vnútorné metriky samy osebe nepotvrdzujú zlepšenie ARI voči skrytým triedam.

## Ward a spektrálne zhlukovanie

```powershell
python -X utf8 run.py --alternatives
```

Režim `src/alternatives.py` porovnáva aglomeratívne zhlukovanie Ward a spektrálne zhlukovanie pre `k=2…10` na všetkých riadkoch. Skúša dva varianty: `sqrt14` s druhými odmocninami `f_07`–`f_13` a atribútmi `f_22`–`f_28`, a `counts7` iba s transformovanými `f_07`–`f_13`. Všetky atribúty sa štandardizujú.

Obe metódy používajú rovnaký symetrický graf 30 najbližších susedov pre daný variant. Graf obmedzuje povolené spojenia vo Wardovej metóde. Spektrálna metóda používa vlastné vektory normalizovaného laplaciánu a K-Means s 20 inicializáciami. Kontrola stability opakuje priradenie skupín v pevnom spektrálnom priestore.

Na prvé ručné overenie na Kaggle vzniknú štyri súbory `outputs/submission_Ward_<variant>_k4.csv` a `outputs/submission_Spectral_<variant>_k4.csv`. Počet skupín je pevne štyri. Všetky rozdelenia pre `k=2…10` obsahuje `outputs/alternative_assignments.csv`. Porovnanie, nastavenia grafov, varovania a obrázok sú v `reports/alternatives.md`, `reports/alternatives_comparison.csv` a `reports/alternatives.png`.

Redukcia atribútov aj voľba inej metódy sú experimentálne predpoklady. Skóre Kaggle sa získa po ručnom nahratí CSV.

## Overenie záverov a DBSCAN

```powershell
python -X utf8 run.py --density
```

Režim `src/density.py` porovnáva desať predchádzajúcich odpovedí so skóre Kaggle poskytnutým používateľom. Silhouette sa prepočíta na rovnakých riadkoch v spoločnom priestore atribútov. Zhoda rozdelení sa meria párovým ARI, keďže číselné označenia zhlukov sú ľubovoľné. Pearsonove a Spearmanove korelácie pôvodných atribútov sa ukladajú osobitne.

DBSCAN používa všetky riadky po PowerTransformer pre 14 atribútov a po PCA so siedmimi vybielenými komponentmi. Hodnoty `eps` vychádzajú z kvantilov vzdialenosti k 30. susedovi a `min_samples` je 10, 30 alebo 60. Rádiusové grafy sa tvoria po častiach s limitom 16 miliónov záznamov. Vynechané polomery sú zaznamenané. Šum má označenie `-1`. Silhouette sa počíta na priradených bodoch a hodnotí spolu s podielom šumu a veľkosťami skupín.

Ďalšia hypotéza inšpirovaná [publikovaným riešením](https://github.com/Eason0227/Kaggle-competition-tabular-playground-series-jul-2022) používa PowerTransformer a Bayesian Gaussian Mixture so siedmimi komponentmi, plnými kovarianciami a konečným Dirichletovým apriórnym rozdelením. Tri modely sa učia na vzorkách po 40 000 riadkov. Stĺpce pravdepodobností sa pred priemerovaním zarovnajú Hungarian algoritmom. Sedem komponentov je experimentálna hypotéza.

Druhý variant učí HistGradientBoostingClassifier na predikciách zmesi s istotou aspoň 0.90 a upravuje iba neisté záznamy. Trénovacie triedy sú pseudooznačenia. Istota a stabilita modelu nepredstavujú presnosť voči skutočným triedam.

Pre ručné overenie vzniknú `outputs/submission_PowerBGMM7_ensemble.csv` a `outputs/submission_PowerBGMM7_refined.csv`. Rozdelenia DBSCAN vrátane šumu obsahuje `outputs/density_assignments.csv`. Prehľad je v `reports/density.md`, DBSCAN v `reports/dbscan_search.csv`, pozorované skóre v `reports/kaggle_evidence.csv` a zhoda predikcií v `reports/prediction_agreement.csv`. Ďalšie korelačné tabuľky a diagnostický obrázok sa ukladajú v `reports`.

## Plán a aktuálny stav

| Fáza CRISP-DM | Hotové | Zostáva |
|---|---|---|
| Pochopenie cieľa | Výskumná otázka, analytický cieľ, kritériá | Dohodnúť použitie zhlukovania vzhľadom na hodnotenie predmetu |
| Pochopenie dát | Kontrola CSV a stručný profil | Vysvetliť pozorovania v záverečnej práci |
| Príprava | Oddelené ID, kontroly, StandardScaler | Podľa potreby porovnať iné škálovanie |
| Modelovanie | K-Means, GMM a Bayesian Gaussian Mixture, k=2…10, výber a finálne učenie | Preskúmať covariance_type a ďalšie varianty atribútov |
| Vyhodnotenie | Silhouette, BIC, ARI medzi seeds, PCA, profily | Interpretovať skupiny a stabilitu na iných vzorkách |
| Nasadenie | Tri súbory odpovedí pre Kaggle | Vybrať konfiguráciu, prípadne odoslať odpoveď, dokončiť závery |

Výber je obmedzený na k=2…10. Ak vyjde 10, treba preskúmať väčšie k. Pre GMM možno pridať k=1 a porovnať BIC. Silhouette pri k=1 nie je definované. Žiadny počet skupín neoznačujeme za známu referenčnú odpoveď.

## Zdroje

- [Kaggle — zadanie a hodnotenie](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022)
- [IBM — CRISP-DM](https://www.ibm.com/docs/en/spss-modeler/saas?topic=dm-crisp-help-overview)
- [scikit-learn — K-Means a hodnotenie zhlukov](https://scikit-learn.org/stable/modules/clustering.html)
- [scikit-learn — Gaussian Mixture](https://scikit-learn.org/stable/modules/mixture.html)
- [scikit-learn — Bayesian Gaussian Mixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.BayesianGaussianMixture.html)
