# Doplnkový experiment: hierarchický GMM 42 → 7

Hlavný experiment projektu porovnáva K-Means, GMM a Bayesian GMM. Vyberá model podľa vopred uvedených pravidiel pre validačné metriky a stabilitu. Štruktúra 42 → 7 a výsledky Kaggle sa pri tomto výbere nepoužívajú.

V samostatnom experimente sme vyskúšali hypotézu 42 podzhlukov zoskupených do 7 stavov. Hypotéza vychádza z [verejného opisu víťaza súťaže](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022/writeups/youri-matiounine-1-solution). Použili sme vlastnú implementáciu a parametre sme odhadli z dát. Počty 42 a 7 sme v tomto experimente zadali vopred.

Kaggle pri dodatočnom podaní zobrazil **0.83370 a 0.83551 ARI**. Zaznamenaný výsledok pochádza zo snímky obrazovky. Poradie public/private treba potvrdiť podľa hlavičky tabuľky. Skoršie podanie GMM s 21 komponentmi malo 0.35009 private a 0.34890 public. Tento výsledok z doplnkového experimentu prezentujeme osobitne, bez tvrdenia, že sme počty 42 a 7 určili samostatne.

Kód experimentu je v `src/hierarchical_baseline.py`, výsledky v `outputs/hierarchical_baseline/`. Hlavný experiment spustíte príkazom `python run.py --independent`.
