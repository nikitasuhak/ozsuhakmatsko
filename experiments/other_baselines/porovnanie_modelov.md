# Porovnanie doplnkových modelov pre Kaggle

Starší kontrolný model GMM sqrt14, k = 21, dosiahol na Kaggle ARI 0,35009 private a 0,34890 public. Jeho lokálna reprodukcia má Silhouette −0,00644. Tabuľka zachytáva poradie pripravovaných podaní a ich vtedajšie interné výsledky. Neskôr zaznamenané skóre sú v [kaggle_scores.csv](../kaggle_scores.csv).

| Poradie | CSV | Skupiny | Silhouette | ARI medzi tréningami | Min. / max. veľkosť |
|---:|---|---:|---:|---:|---:|
| 1 | `submission_hierarchical_gmm_42_to_7.csv` | 7 | 0.02892 | 0.9999 | 10914 / 16935 |
| 2 | `submission_power_bgmm_k7.csv` | 7 | 0.03512 | 0.8724 | 10730 / 17500 |
| 3 | `submission_categorical_gaussian_k12.csv` | 12 | 0.03659 | 0.9947 | 3700 / 14396 |
| 4 | `submission_poisson_gaussian_k12.csv` | 12 | 0.04489 | 0.9998 | 1431 / 14503 |
| 5 | `submission_categorical_gaussian_k7.csv` | 7 | 0.04506 | 0.5894 | 10203 / 22558 |
| 6 | `submission_poisson_gaussian_k7.csv` | 7 | 0.05482 | 0.6658 | 8519 / 21392 |

## Overené modely

- **Hierarchická GMM.** Experiment zoskupuje 42 latentných gaussovských komponentov spojitých príznakov do siedmich stavov. Šesť komponentov v každom stave zdieľa rozdelenie transformovaných celočíselných príznakov. Parametre sme odhadli z dát bez pevných centier a bez prevzatia cudzích predikcií. Dva plné tréningy sme porovnali podľa vierohodnosti a ARI. Štruktúra vychádza z [riešenia Youriho Matiounina](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022/writeups/youri-matiounine-1-solution).
- **Power BGMM.** Na 14 príznakoch sme použili transformáciu Yeo–Johnson a trénovali na troch vzorkách po 40 000 riadkoch. Pred spriemerovaním pravdepodobností sme zladili poradie skupín.
- **Kategorická a Poissonova zmes.** Spojitý blok má plnú gaussovskú kovarianciu; celočíselné príznaky majú v každom komponente samostatné kategorické alebo Poissonove rozdelenia. Overili sme k = 5, 7, 9 a 12 s dvomi inicializáciami na 14 000 tréningových a 10 000 validačných riadkoch. V oboch rodinách dosiahlo k = 12 najvyššiu validačnú vierohodnosť v skúšanom rozsahu. Finálne varianty k = 7 a k = 12 sme natrénovali na všetkých riadkoch.

Pre všetky uložené rozdelenia sme počítali Silhouette na rovnakých 2 000 riadkoch v priestore sqrt14. ARI pri zmiešaných modeloch porovnáva validačné priradenia dvoch tréningov na tej istej vzorke. Pri ostatných kandidátoch porovnáva priradenia na celých dátach. Power BGMM používa priemer párových ARI troch modelov s odlišnými podvzorkami a inicializáciami. Kaggle ARI meria zhodu so skrytými triedami.

## Reprodukcia

```bash
python run.py reference-gmm
python run.py mixed
python run.py hgmm-fixed
```

Posledné dva príkazy používajú kontrolný súbor `results/runs/gmm21/submission.csv`. Vstupy sú v `data/`. Formát podania opisuje [stránka súťaže](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022).
