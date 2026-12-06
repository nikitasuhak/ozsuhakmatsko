# Výber referenčného modelu podľa validačných dát

Tréning / validácia / test: 58 800 / 19 600 / 19 600. Posúdili sme 60 konfigurácií. Zdroj konfigurácií: `reused_screen`. Porovnali sme po jednom kandidátovi z metód K-Means, GMM a bayesovskej GMM. Skúšali sme rôzne hodnoty k. Súprava 14 príznakov vychádza z predchádzajúceho posúdenia potenciálne šumových príznakov. Výber prebehol bez historických skóre Kaggle a bez modelu 42 → 7.

Pre všetkých kandidátov počítame Silhouette na rovnakých 2 000 validačných riadkoch v priestore 29 štandardizovaných príznakov. Kandidát musí konvergovať pri hlavnom tréningu aj v dvoch opakovaniach na 80 % tréningových riadkov. Minimálna zhoda hlavného tréningu s opakovaniami na celej validácii je ARI 0,90 a najmenšia skupina musí tvoriť aspoň 1 % riadkov. Zo spôsobilých kandidátov vyberáme model s najvyššou validačnou hodnotou Silhouette.

## Výber podľa validácie

```text
                           trial  validation_silhouette  min_resample_ari  eligible  selected
   GaussianMixture_all29_k2_full                 0.0363            0.9485      True     False
            KMeans_selected14_k2                 0.0405            0.9589      True      True
BayesianGaussianMixture_all29_k2                 0.0347            0.9734      True     False
```

## Kontrola po výbere

```text
                           trial  rows  groups  silhouette      ch     db
   GaussianMixture_all29_k2_full  2000       2      0.0347 71.8851 5.0441
            KMeans_selected14_k2  2000       2      0.0392 82.1479 4.7430
BayesianGaussianMixture_all29_k2  2000       2      0.0339 71.5490 5.1451
```

Odložené testovacie riadky sme pri tomto výbere nepoužili. Rovnaké rozdelenie už bolo použité v starších správach. Stabilitu meriame pomocou ARI medzi priradeniami dvoch modelov. Silhouette hodnotí geometriu zhlukov a môže uprednostniť jednoduchšie rozdelenie.

Vybrali sme `KMeans_selected14_k2`. Po vyhodnotení sme ho natrénovali na všetkých 98 000 riadkoch a získali 2 skupiny. Súbor `submission.csv` pochádza z tohto tréningu. Skóre Kaggle pre tento súbor sme v tomto experimente nemali overené. Priradenia, profily skupín, PCA a odľahlé pozorovania opisuje `descriptive.md`.
