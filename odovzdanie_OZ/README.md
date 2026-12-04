# OZ 2026 – balík na odovzdanie

Otvorte **Sprava_OZ.pdf** alebo editovateľnú **Sprava_OZ.docx**. Hlavná metóda je hierarchický GMM **37 → 7**. Obe úrovne sme vybrali podľa tréningového BIC. Kaggle zobrazil pre tento súbor ARI **0,81737 a 0,81886**. Uvádzame poradie zaznamenané tímom, pretože pri nových podaniach nemáme spoľahlivo potvrdenú hlavičku public/private.

| Položka | Čo obsahuje |
|---|---|
| `Sprava_OZ.pdf`, `Sprava_OZ.docx` | Správa podľa CRISP-DM v slovenčine. |
| `src/`, `run.py`, `predict.py`, `predict_hierarchical.py`, `report_analysis.py` | Úplný zdrojový kód bez notebookov. |
| `results/final/` | Finálny CSV, uložený hierarchický model, obe tabuľky BIC a mapa komponentov. |
| `results/analysis/` | EDA, metriky na rovnakom tréningu, validácii a teste, prekryv priradení, profily skupín, odľahlé záznamy, obrázky. |
| `experiments/` | Referenčné modely, 112 nastavení DBSCAN, doplnkové GMM pokusy, skóre a samostatný experiment 42 → 7. |

## Reprodukcia

Odporúčaná je samostatná virtuálna inštalácia Pythonu 3.11 alebo 3.12. Verzie knižníc pre súbor modelu sú v `requirements-reproducible.txt`. Na overenie stačia zdrojové tabuľky, uložený model a CSV z tohto balíka.

1. Získajte `data.csv` a `sample_submission.csv` podľa `data/README.md` a vložte ich do `data/`.
2. Z priečinka `odovzdanie_OZ` spustite:

```bash
python -m pip install -r requirements-reproducible.txt
python -m src.hierarchical_bic --output results/final_repeat
python report_analysis.py --final results/final_repeat --output results/analysis_repeat
python predict_hierarchical.py --input data/data.csv --output results/predictions_repeat.csv
```

Posledný príkaz implicitne použije už zabalený model. Ak chcete použiť model z nového tréningu, pridajte `--model results/final_repeat/hierarchical_model.joblib`. Používajte iba modelové súbory, ktorým dôverujete. Rozdielne verzie numerických knižníc alebo platforma môžu zmeniť malé numerické detaily. Existujúce výstupné adresáre sa pri opakovaní neprepisujú.

Doplnkové experimenty:

```bash
python run.py --independent --fresh-search --output results/independent_repeat
python -m src.dbscan_probe --output results/dbscan_repeat
python -m src.entropy_gmm --output results/entropy_repeat
```

Pre reprodukciu staršieho experimentu 42 → 7 najskôr vytvorte referenčný GMM-21 cez `python run.py --finalize` do predvoleného `outputs/final/`. Potom použite `python -m src.hierarchical_baseline --output results/hierarchy_reference_repeat`. Štruktúra 42 → 7 je inšpirovaná [publikovaným opisom víťaza](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022/writeups/youri-matiounine-1-solution) a je samostatnou prílohou.

## Rozsah hodnotenia

Skutočné triedy nie sú súčasťou zdrojových dát. ARI na Kaggle porovnáva skupiny so skrytými priradeniami organizátora. ARI medzi našimi modelmi porovnáva iba ich zhodu. Nie sú k dispozícii údaje na výpočet presnosti, senzitivity, špecificity, ROC/AUC ani matice chýb voči správnym triedam. Súbor `test_partition_crosstab.csv` je tabuľka prekryvu dvoch modelov, bez etalónových odpovedí. Uznanie náhradných metrík pre klasifikačnú rubriku treba potvrdiť s vyučujúcim.
