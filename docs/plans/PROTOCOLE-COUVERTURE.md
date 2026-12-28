# Protocole de l'étape 5 : backtest de couverture

Rédigé et validé le 26 décembre 2026 ; pas encore gelé. Il complète la section « Couverture » du [plan](PLAN.md). Une fois validé puis commité, ce texte s'applique sans changement à 2019 puis à 2020–2023. Tout écart décidé après lecture de ces années sera signalé comme exploratoire.

## 1. Question et hypothèse principale

Question : un delta issu de Heston réduit-il l'erreur de couverture d'options SPX courtes par rapport au delta Black-Scholes calculé avec la volatilité du smile, une fois les coûts payés ?

Hypothèse principale, fixée à l'avance pour éviter de chercher le meilleur résultat parmi de nombreux essais :

> Sur le straddle vendu, le delta Heston à variance minimale (M4) donne une erreur quadratique moyenne de couverture, nette des coûts, plus faible que le delta Black-Scholes du smile (M2).

Les autres comparaisons sont secondaires et présentées comme telles.

## 2. Données utilisées

- Chaînes filtrées de `data/processed/YYYY/chains.parquet` pour choisir les contrats et calibrer les modèles.
- Cotations brutes du contrat détenu pour l'évaluer chaque jour, qu'il passe ou non les filtres ce jour-là. Sinon, on ne garderait que les jours faciles, ce qui créerait un biais de sélection.
- Calendrier complet des séances. Les séances écourtées et la fermeture du 5 décembre 2018 ne donnent pas de rééquilibrage : le résultat est reporté à la séance suivante.
- Taux sans risque : courbe quotidienne des taux du Trésor américain (*Daily Treasury Par Yield Curve Rates*), téléchargée par `python -m options_lab.rates 2015 2016 2017 2018 2019`. Œuvre du gouvernement fédéral, donc dans le domaine public. On garde les échéances d'un an au plus : 1, 2, 3, 4 et 6 mois et 1 an selon les années.
  - Interpolation linéaire en jours calendaires à la maturité de chaque option, taux tenu constant hors des échéances cotées.
  - Les taux des bons sont des rendements équivalents obligataires : actualisation D = 1 / (1 + y × τ). Le taux continu qui en découle sert aussi aux intérêts de la trésorerie.
  - Un jour sans courbe (marché obligataire fermé, la Bourse ouverte) prend la dernière courbe connue, au plus 5 jours plus tôt.
- Relevé à 16 h : l'indice clôture à 16 h, mais les options SPX se négocient jusqu'à 16 h 15. Ce petit décalage horaire est une limite à écrire, pas à corriger.

## 3. Positions

Chaque séance de la période, on ouvre trois positions vendeuses d'un contrat :

| Position | Contrat |
|---|---|
| Put vendu | Put dont le strike est le plus proche de 0,95 × F |
| Straddle vendu | Call et put au strike le plus proche de F |
| Call vendu | Call dont le strike est le plus proche de 1,03 × F |

- **F** est le forward de l'échéance, déduit de la parité call-put par le pipeline existant, le jour de l'entrée.
- **Échéance** : la plus proche de 30 jours calendaires, entre 25 et 35 jours. Sans échéance dans cet intervalle, aucune position n'est ouverte ce jour-là, et ce cas est compté.
- **Entrée** : le contrat doit passer les filtres du pipeline le jour de l'entrée.
- **Strike** : le plus proche de la cible ; à égalité, le plus bas. Si aucun strike ne tombe à moins de 0,5 % de la cible, la position n'est pas ouverte, et ce cas est compté.
- **Fin de période** : une position n'est ouverte que si sa sortie prévue et les 3 séances d'attente de la section 4 tombent dans la période étudiée. Le développement ne lit donc jamais 2019, ni 2019 la période de test.
- **Sortie** : à la première séance où il reste au plus 7 jours calendaires. Aucune position n'atteint donc l'échéance, et le règlement AM/PM ne joue jamais.
- Une position dure environ 16 séances. Les positions ouvertes des jours voisins se chevauchent, ce que la méthode statistique prend en compte (section 7).

## 4. Couverture

- **Instrument** : un contrat forward synthétique sur l'indice, de même échéance que l'option. Son gain sur une séance vaut Δ × (F(t+1) − F(t)), sans dividende à estimer. C'est une approximation des futures sur l'indice, faute de données de futures.
- **Forward quotidien** (`options_lab/forwards.py`) : la tranche détenue ne passe pas toujours les filtres, et la parité du pipeline n'a alors pas de forward. Chaque séance, F = K + (C − P) / D est calculé sur les cotations brutes, avec D tiré de la courbe du Trésor. On prend la médiane sur les 6 strikes les plus proches de l'indice dont le call et le put ont un bid positif, un ask au moins égal au bid et une fourchette d'au plus 20 % du milieu. Il faut au moins 3 strikes, sinon le calcul s'arrête. Près de la monnaie, C − P est petit : une erreur sur D change à peine F.
- **Rééquilibrage** : chaque séance, au relevé de 16 h. En sensibilité : toutes les 5 séances.
- **Coût du forward** : 1 point de base du nominal échangé, |variation de Δ| × F. En sensibilité : 0 et 5 points de base.
- **Coût de l'option** : vente au bid à l'entrée, rachat au ask à la sortie. Un calcul au milieu de fourchette (mid) est aussi publié, pour séparer l'erreur du modèle du coût de la fourchette.
- **Option non cotée** : si le contrat n'a pas de bid ou d'ask valides un jour, sa valeur est calculée avec la surface SVI du jour et la journée est marquée. À la sortie, on attend au plus 3 séances une cotation valide. Sans cotation, la position est fermée à la valeur du modèle plus la moitié de la fourchette relative d'entrée, puis marquée. Tous ces cas sont comptés et publiés.

## 5. Modèles comparés

Chaque modèle est calibré au jour t avec les seules données du jour t.

| Code | Delta utilisé |
|---|---|
| M0 | Aucune couverture (référence) |
| M1 | Black-Scholes, une seule volatilité par jour : volatilité implicite à la monnaie interpolée à 30 jours |
| M2 | Black-Scholes avec la volatilité du smile SVI au strike de l'option, à strike fixe : référence des praticiens |
| M3 | Heston, dérivée du prix par rapport à F, variance tenue constante |
| M4 | Heston à variance minimale : M3 + (ρ ξ / F) × ∂C/∂v |

M4 tient compte du fait que la variance bouge quand l'indice bouge : sous Heston, la corrélation ρ et la volatilité de la variance ξ donnent ce terme supplémentaire.

**Volatilités de M1 et M2** (`options_lab/deltas.py`) : elles viennent des smiles SVI du jour. Si la tranche détenue n'a pas passé les filtres, sa variance totale est interpolée linéairement en maturité entre les deux smiles voisins, au même log-moneyness ; hors des maturités du jour, on garde la volatilité du smile le plus proche. Une séance sans chaîne filtrée ne donne aucun delta : la couverture n'est pas rééquilibrée ce jour-là. Ces cas sont comptés.

**Calibration quotidienne de Heston** : le calibrateur existant part des paramètres de la veille et des deux points de départ fixes. Si l'optimisation échoue, rate le contrôle d'intégration ou dépasse 15 points de base d'erreur (proche du 99e centile de 2015–2018, 14 points de base), on garde les paramètres de la dernière calibration valide, et le jour est marqué. Échecs et reprises sont publiés par année.

Une calibration qui touche une borne reste utilisée : les bornes font partie du modèle (vitesse de retour au plus 12, volatilité de la variance au plus 1,5), et c'est le meilleur ajustement possible dans ces limites. Ces jours sont comptés et publiés. Règle modifiée le 27 décembre 2026, avant tout résultat de couverture : sur 2015–2018, 42 % des jours touchent une borne, et l'ancienne règle aurait fait tourner Heston avec des paramètres périmés près d'un jour sur deux. Les bornes ne sont pas élargies : Heston irait chercher une dynamique encore plus extrême.

## 6. Mesures

Par position, du jour d'entrée au jour de sortie :
- **Erreur de couverture** : résultat de l'option vendue et de sa couverture, en points de base de F à l'entrée.
- **Mesure principale** : racine de l'erreur quadratique moyenne de cette erreur, nette des coûts.
- **Mesures secondaires** : moyenne, quantiles à 5 % et 1 %, Expected Shortfall à 97,5 %, coût total et volume échangé.
- Chaque mesure est donnée en net des coûts et au mid.

Les séries quotidiennes de résultat, de delta, de gamma et de vega de chaque position sont enregistrées. L'étape 6 les reprend pour la VaR et l'Expected Shortfall.

**Valorisation hors échantillon**, mesurée en même temps : avec les paramètres du jour t et l'indice des jours t+1 et t+5, on calcule l'erreur de prix de chaque modèle sur les contrats filtrés, en points de base de F.

## 7. Statistique

- Comparaisons par paires sur les mêmes positions : M4 contre M2 (hypothèse principale), puis M3 contre M2 et M1 contre M2.
- Intervalles de confiance à 95 % par bootstrap par blocs de séances d'entrée, 10 000 tirages. La longueur des blocs (20 séances) couvre la durée d'une position.
- Résultats donnés pour chaque année et pour la période entière.
- Un écart n'est dit significatif que si son intervalle exclut zéro. La décision sur l'hypothèse principale ne dépend que de M4 contre M2 sur le straddle, net des coûts.

## 8. Utilisation des périodes

| Période | Usage |
|---|---|
| 2015–2018 | Mise au point du moteur, tests et réglages numériques : seuil d'échec de Heston, nombre de points d'intégration |
| 2019 | Exécution complète du protocole avec les réglages figés ; corrections de bugs seulement, chacune notée |
| Gel | Commit de ce protocole et du code, avec son empreinte ; ouverture des données 2020–2023 seulement après |
| 2020–2023 | Une seule exécution, résultats par année |

Les positions, coûts, modèles et mesures ci-dessus ne changent pas entre 2015 et 2023. Seuls les réglages numériques de la ligne 2015–2018 peuvent bouger avant le gel.

**Corrections faites sur 2019** (bugs seulement, aucun réglage changé) :
1. 28 décembre 2026 — erreur de date du fournisseur. Du 4 au 16 avril 2019, toutes les échéances postérieures au Vendredi saint (19 avril) sont datées un jour trop tôt, sauf les mensuelles du troisième vendredi. Le même contrat changeait donc d'étiquette en cours de position, et 109 couples date-échéance détenus n'avaient plus de cotation. Preuves : les prix sont réguliers dans les dates corrigées, et chaque date corrigée existe hors de la fenêtre. Correction dans `ingest.py` (`EXPIRY_SHIFTS`) : 31 719 lignes redatées ; 7 989 doublons qui tombaient sur une mensuelle du troisième vendredi sont retirés, ces échéances étant de toute façon exclues de l'étude. Les années 2015–2018 ne sont pas touchées.

## 9. Tests du moteur, avant toute donnée réelle

1. **Volatilité constante** : si l'indice suit Black-Scholes, la couverture M1 quotidienne doit ramener l'erreur près de zéro, et elle doit diminuer avec un rééquilibrage plus fréquent.
2. **Monde Heston** : sur des trajectoires simulées par le moteur C++ avec des paramètres connus, M4 doit faire au moins aussi bien que M3, à l'erreur Monte-Carlo près. Si ce n'est pas le cas, le calcul du delta est faux.
3. **Comptabilité** : sans coût et sans couverture, le résultat doit égaler la variation du prix de l'option.
4. **Calendrier** : une séance écourtée ou une fermeture ne doit ni perdre ni doubler un jour de résultat.

## 10. Limites à écrire

- Le forward synthétique remplace des futures réels. Le coût du forward est une hypothèse, testée en sensibilité.
- Le taux du Trésor est en dessous du taux implicite de la parité des options SPX (écart médian de 81 points de base sur 2015–2018). L'effet sur le forward est minime ; sur les intérêts de la trésorerie, il reste petit sur un mois.
- Un relevé par jour : le moteur ne voit pas les mouvements pendant la séance.
- Une seule taille de position : l'impact de marché des grosses positions n'est pas étudié.
- Le résultat peut être un « non » : c'est ce que montrent plusieurs travaux connus, comme Bakshi, Cao et Chen (1997).

## 11. Choix à valider par Marc

1. Les trois positions : put à 0,95, straddle, call à 1,03, sur environ 30 jours.
2. Le coût du forward : 1 point de base, avec 0 et 5 en sensibilité.
3. L'hypothèse principale : M4 contre M2 sur le straddle, net des coûts.
4. La sortie à 7 jours calendaires de l'échéance.
