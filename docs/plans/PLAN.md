# Plan : valorisation, couverture et risque d'options SPX

Rédigé le 17 décembre 2026. Les douze fichiers mensuels de 2017 sont disponibles en local pour l’audit initial.

## 1. Question de recherche

Un modèle à volatilité stochastique (Heston) réduit-il l'erreur de valorisation et de couverture hors échantillon par rapport à Black-Scholes, une fois les coûts de transaction payés ?

Un « non » bien démontré est un résultat valable. Des travaux connus vont dans ce sens pour la couverture (Bakshi, Cao et Chen, 1997) ; à relire avant de commencer.

## 2. Ce qui est vérifié

| Élément | État |
|---|---|
| MSVC 19.44, Windows SDK, CMake 4.4.4, Ninja 1.13.2 | Installés |
| Python 3.12, uv, DuckDB en ligne de commande, Docker, Git | Installés |
| MiKTeX (rapport LaTeX) | Installé |
| SPX sur OptionsDX, 2010 à 2023, fichiers CSV mensuels | Confirmé |
| Prix de la fréquence journalière | 0 $ affiché pour chaque année de 2015 à 2023 |
| Bid, ask, volatilité implicite, grecques, volume | Annoncés par le fournisseur |
| Open interest | Non indiqué dans le dictionnaire des champs |
| Distinction SPX / SPXW, règlement AM / PM | À vérifier dans les fichiers |
| Heure exacte du relevé journalier | Non documentée |
| Droit de publier les résultats | Les conditions, la FAQ et l'avertissement n'en disent rien |

## 3. Choix de méthode

### Données
- Période utilisée : 2015 à 2023.
- Filtre de liquidité : volume et écart bid/ask, puisque l'open interest manque.
- Prix forward déduit de la parité call-put : évite d'estimer les dividendes. Taux d'actualisation : taux publics du Trésor américain.
- Volatilités implicites recalculées par nous ; celles du fournisseur servent seulement de contrôle.
- Contrôles d'arbitrage : bornes de prix, monotonie et convexité en strike, variance totale croissante en maturité.

### Règlement AM / PM
Les positions sont fermées au prix de marché quelques jours avant l'échéance. Le résultat ne dépend donc jamais du prix de règlement. Les échéances du 3e vendredi, où SPX et SPXW peuvent coexister, sont repérées ; les doublons ambigus sont exclus et comptés.

### Modèles comparés
1. Black-Scholes à volatilité unique par jour.
2. Black-Scholes avec surface SVI, convention de delta écrite à l'avance (strike fixe).
3. Heston, calibré par formule semi-analytique (fonction caractéristique), pas par Monte-Carlo.

Pour Heston, deux deltas sont testés : le delta simple et le delta à variance minimale, qui tient compte de la corrélation entre indice et volatilité. Sans cela, la comparaison serait injuste.

### Valorisation hors échantillon
La surface SVI s'ajuste presque parfaitement le jour même : cet ajustement ne prouve rien. On calibre au jour t, puis on valorise à t+1 et t+5 avec le nouveau niveau de l'indice et les anciens paramètres.

### Couverture
- Instrument principal : forward synthétique sur l'indice, avec un coût en points de base.
- Analyse de sensibilité : plusieurs niveaux de coût et fréquences de rééquilibrage. SPY en complément, seulement si une source de prix convient.
- Les options sont achetées au ask et vendues au bid.

### Risque
- Portefeuilles simples, fixés à l'avance : par exemple put vendu couvert et straddle vendu couvert.
- VaR à 95 % et 99 %, Expected Shortfall à 97,5 %, par simulation historique filtrée puis Monte-Carlo.
- Chocs conjoints sur l'indice et sur la surface de volatilité.
- Approximation delta-gamma-vega comparée à la revalorisation complète.
- Tests de Kupiec et de Christoffersen ; un test dédié pour l'Expected Shortfall.
- Limite à écrire : sur quatre ans (environ 1 000 jours), une VaR 99 % ne produit qu'une dizaine de dépassements attendus. Le test est peu puissant.

### Séparation temporelle

| Période | Usage |
|---|---|
| 2015 à 2018 | Développement |
| 2019 | Choix des réglages, puis gel écrit et commité |
| 2020 à 2023 | Test, lu une seule fois, présenté par année (Covid 2020, hausse des taux 2022) |

Avant d’ouvrir 2020–2023, figer les règles de valorisation, de couverture et de risque, y compris les scénarios, les fenêtres et les métriques. La calibration quotidienne continue pendant le test, avec les seules données connues à chaque date. Tout changement fait après lecture du test est signalé comme exploratoire.

### Incertitude
Les couvertures se chevauchent dans le temps : les écarts entre modèles sont donnés avec des intervalles par bootstrap par blocs, pas avec un simple test t.

## 4. Étapes et critères de sortie

| # | Étape | Terminé quand |
|---|---|---|
| 0 | Audit d'un an de données | Décision écrite : continuer, adapter ou changer de source |
| 1 | Pipeline DuckDB / Parquet, nettoyage, arbitrage | Nombre de lignes exclues par règle publié |
| 2 | Black-Scholes, grecques, volatilité implicite | Écarts avec QuantLib sous une tolérance fixée |
| 3 | SVI puis Heston | Calibration stable sur 2015-2018, échecs comptés |
| 4 | Monte-Carlo C++20 (schéma QE), lié à Python par pybind11 | Accord avec le prix semi-analytique dans l'erreur Monte-Carlo, vitesse mesurée |
| 5 | Backtest de couverture | Moteurs de couverture et de risque validés sur le développement, puis gel et exécution commune sur 2020–2023 |
| 6 | VaR, Expected Shortfall, stress tests | Analyse des prévisions enregistrées à l’étape 5 avec leurs limites |
| 7 | Rapport de recherche, rapport de validation, démo Streamlit | Chaque chiffre reproductible par une commande |

Version minimale présentable sur le CV : étapes 0 à 5. Les étapes 6 et 7 complètent le positionnement risque.

## 5. Hors périmètre

React, réseaux de neurones, LLM, options américaines ou exotiques, couverture delta-gamma, trading en direct.

## 6. Risques

| Risque | Réponse |
|---|---|
| Données inutilisables ou payantes | Étape 0 avant tout code ; autre source ou indice à étudier |
| Droits de publication flous | Demander au fournisseur ; aucune donnée brute sur GitHub ; dépôt privé en attendant |
| Calibration Heston instable | Bornes, plusieurs points de départ, échecs publiés |
| Projet trop large | S'arrêter proprement à l'étape 5 |
| Questions d'entretien | Après chaque étape, Marc refait les démonstrations clés sans aide |

## 7. Prochaines décisions

1. Décider si la qualité de 2017 justifie d’étendre la collecte. Conserver les résultats détaillés de l’audit en local.
2. Clarifier avec le fournisseur le droit de publier des résultats agrégés avant de rendre le dépôt public.
