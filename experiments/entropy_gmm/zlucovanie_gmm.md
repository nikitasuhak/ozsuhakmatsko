# GMM – zlučovanie komponentov podľa entropie

BIC vybral 34 komponentov na 12 000 tréningových riadkoch. Strom zlučovania vychádza z pravdepodobností príslušnosti na tréningových dátach. V každom kroku spájame dvojicu komponentov, ktorá najviac zníži entropiu. Bod zlomu krivky na 19 600 validačných riadkoch určil 20 skupín. Počet skupín aj ich zloženie vyplynuli z dát. Ide o variant [metódy Baudryho a spoluautorov](https://pmc.ncbi.nlm.nih.gov/articles/PMC2953822/).

Oba súbory CSV vytvoril model natrénovaný na tréningovej časti. Testovacie riadky sme pri výbere počtu komponentov ani skupín nepoužili. Silhouette sme porovnali na rovnakých 2 000 testovacích riadkoch v priestore 29 štandardizovaných príznakov. Opakovania používajú podvzorky tréningovej časti a začínajú od vybraného modelu. Skóre Kaggle pre tieto súbory sme v tomto experimente nemali overené.

```text
 variant  groups  smallest  largest  test_silhouette_29
unmerged      34      1403     7607             -0.0145
  merged      20      1350    54788             -0.0389
```


```text
 seed  converged  chosen_groups  ari_same_k  ari_independent_elbow
   43       True             20      0.8841                 0.8841
   44       True             20      0.8853                 0.8853
```
