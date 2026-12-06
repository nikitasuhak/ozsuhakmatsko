# DBSCAN – rozšírené overenie parametrov

Overili sme 112 nastavení na 8 500 tréningových riadkoch. Každý z 19 600 validačných riadkov sme priradili podľa najbližšieho jadrového bodu vo vzdialenosti najviac `eps`. Ak taký bod neexistoval, riadok sme označili ako šum. Pre každú reprezentáciu dát sme volili `eps` podľa kvantilov vzdialeností k `min_samples`-tému susedovi. Skúšali sme sqrt14, sedem celočíselných príznakov a dva varianty PCA. Silhouette počítaná len pre priradené body závisí od pokrytia.

Kandidát musí pokryť aspoň 65 % riadkov a vytvoriť aspoň dve skupiny. Najväčšia môže zahŕňať najviac 90 % priradených riadkov a každá musí zahŕňať aspoň 1 % všetkých riadkov. Kritériá splnilo 0 nastavení. Opakovaním prešlo 0. Označenie `-1` ponechávame pre šum.

```text
       view    eps  min_samples  groups  coverage  largest_share  second_share  silhouette_assigned
sqrt_counts 1.1345            8      19    0.8599         0.9320        0.0111              -0.1178
sqrt_counts 0.9931            8      13    0.7087         0.9550        0.0090              -0.0809
sqrt_counts 1.1114           15       6    0.7630         0.9618        0.0112              -0.0323
       pca5 0.5335            8      31    0.1149         0.7714        0.0062              -0.1551
sqrt_counts 0.8827            8      11    0.5146         0.9577        0.0064              -0.0617
 pca5_white 0.4584            8      33    0.1183         0.8210        0.0066              -0.1516
       pca5 0.5925            8      28    0.2731         0.9284        0.0035              -0.1704
sqrt_counts 0.8019            8      22    0.3133         0.9528        0.0030              -0.1258
```
