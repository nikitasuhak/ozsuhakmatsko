# OZ 2026 – zhlukovanie stavov výrobného procesu

Projekt zoskupuje 98 000 neoznačených záznamov z Kaggle Tabular Playground Series – júl 2022. Finálna hierarchická GMM vybrala pomocou BIC 37 komponentov a 7 stavov. Na Kaggle dosiahla ARI 0,81737 a 0,81886. Výsledky ďalších podaní sú v [kaggle_scores.csv](experiments/kaggle_scores.csv).

[Správa PDF](Sprava_OZ.pdf) · [Editovateľná správa](Sprava_OZ.docx) · [Finálne podanie 37 → 7](results/final/submission_hierarchical_bic_37_to_7.csv)

## Inštalácia a vstupy

Príkazy spúšťajte z koreňa repozitára. Použite Python 3.11 alebo 3.12. Verzie pre prácu s uloženým finálnym modelom sú v súbore `requirements-reproducible.txt`. Súbor `requirements.txt` uvádza rozsahy verzií knižníc.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-reproducible.txt
.\.venv\Scripts\Activate.ps1
```

Priečinok `data/` obsahuje dva súbory zo [súťaže Kaggle](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022/data). `data.csv` má identifikátor `id` a 29 príznakov `f_00` až `f_28`. `sample_submission.csv` určuje poradie identifikátorov a formát podania `Id,Predicted`. SHA-256 pôvodného `data.csv` s koncami riadkov LF je `549a4d597814360932bcc76ef5f876c02944d0d508d709fe617b893ccda654eb`.

## Finálny model

```powershell
python run.py predict --input data/data.csv --output results/runs/submissions/hgmm_predictions.csv
python run.py hgmm --output results/runs/hgmm_repeat
python run.py analysis --final results/runs/hgmm_repeat --output results/runs/reports/hgmm_analysis
```

- `predict` použije model uložený v [results/final](results/final). Ak chcete použiť model z nového tréningu, pridajte `--model results/runs/hgmm_repeat/hierarchical_model.joblib`.
- `hgmm` natrénuje novú hierarchickú GMM. Do výstupu zapíše podanie, model, `summary.json` a štyri pracovné tabuľky v `process/`.
- `analysis` z hotových priradení prepočíta interné metriky, profily skupín a výstupy Isolation Forest a PCA. Pribalený výsledok analyzujete príkazom `python run.py analysis`.

## Experimenty

Prvé tri etapy postupne porovnávajú základné modely a ďalšie metódy. Niektoré neskoršie skripty preberajú funkcie alebo prípravu dát z prvých etáp. Finálny hierarchický model sa trénuje priamo zo zdrojových CSV.

| Etapa | Príkaz | Súbor a úloha |
|---|---|---|
| Príprava | `python run.py prepare` | `src/eda_prep.py` spája kontrolu dát, prieskumnú analýzu a štandardizáciu. Ukladá maticu do `src/prepared.npz`. |
| 1 | `python run.py baseline` | `src/modeling_baseline.py` porovná K-Means, GMM a bayesovskú GMM. Spustí aj prípravu dát. |
| 1 | `python run.py tune-gmm` | `src/tuning_gmm.py` skúša počet skupín a rôzne príznaky pre GMM. |
| 2 | `python run.py ward-spectral` | `src/modeling_ward_spectral.py` skúša Wardovu a spektrálnu metódu. |
| 3 | `python run.py dbscan-bgmm` | `src/modeling_dbscan_bgmm.py` skúša DBSCAN a priemer pravdepodobností troch bayesovských GMM. Zvlášť uloží variant s úpravou neistých priradení. |
| Vyhodnotenie | `python run.py kaggle-eval` | `src/kaggle_eval.py` porovná existujúce lokálne podania so zaznamenanými skóre. |
| Rozšírený DBSCAN | `python run.py dbscan-validation` | `src/modeling_dbscan_validation.py` skúša 112 nastavení na tréningu a validácii. |
| Referenčný výber | `python run.py reference --fresh-search` | `src/modeling_reference.py` vyberie základný model podľa validačných metrík a stability. |
| Kontrolná GMM | `python run.py reference-gmm` | `src/modeling_gmm21.py` zopakuje skoršiu GMM s 21 skupinami. |
| Zlučovanie podľa entropie | `python run.py entropy-gmm` | `src/modeling_entropy_gmm.py` overí zlučovanie komponentov GMM. |
| Zmiešané rozdelenia | `python run.py mixed` | `src/modeling_mixed.py` skúša rozdielne rozdelenia pre celočíselné a spojité príznaky. |
| Pevná hierarchia | `python run.py hgmm-fixed` | `src/modeling_hgmm_fixed.py` zopakuje experiment 42 → 7 podľa publikovanej hypotézy. |
| Finálny model | `python run.py hgmm` | `src/modeling_hgmm.py` vyberie počet komponentov a skupín podľa BIC. |

`python run.py` spustí prvý základný experiment. Pred `mixed` a `hgmm-fixed` spustite `reference-gmm` s predvoleným výstupom v `results/runs/gmm21/`. Tieto dva experimenty používajú jeho CSV ako kontrolu. Ďalšie možnosti zobrazuje `python run.py --help`.

## Kde nájdete výsledky

- `results/final/` obsahuje uložený finálny model, podanie a súhrn. Tabuľky k výberu modelu sú v `results/final/process/`.
- `results/analysis/` obsahuje hotové podklady pre správu vrátane profilov siedmich stavov.
- `results/runs/` obsahuje lokálne výstupy a Git ho ignoruje. V `submissions/` sú CSV pre Kaggle, v `reports/` tabuľky, priradenia skupín a grafy. Samostatné experimenty majú vlastné podpriečinky.
- `experiments/` obsahuje archivované výsledky ostatných skúšok.

Pravé triedy drží Kaggle. Skóre Kaggle meria zhodu so skrytými skupinami, kým interné metriky posudzujú rozdelenie podľa našich údajov.
