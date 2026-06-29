## ***Réponses:***



**PROBLÈME 1 : RÉGRESSION LINÉAIRE (Dataset Synthétiqu**e)



=== EXERCICE 1 : RÉGRESSION AVEC KERAS ===



2-a) Architecture du Réseau

2-a-2) Inputs : Le réseau a 2 entrées parce qu'on a deux variables X1 et X2.

2-a-3) Output layer : Il y a 1 seul neurone en sortie parce qu'on veut prédire une seule valeur y (problème de régression).

2-a-4) Fonction d'activation : On utilise une activation linéaire (Linear) car c'est de la régression et la sortie peut être n'importe quel nombre.



2-e) Rôle de la fonction fit

La fonction fit sert à entraîner le modèle. Elle fait passer les données plusieurs fois (époques) pour calculer les erreurs et corriger les poids (W) et le biais (b) pour que le modèle devienne plus précis.



2-f) Nombre de paramètres et Calcul à la main

Total des paramètres : On a 2 entrées, donc 2 poids (w1, w2) et 1 biais (b), ce qui fait 3 paramètres au total.

Calcul simple :

1\. Somme pondérée : z = w1 \* x1 + w2 \* x2 + b

2\. Sortie : yhat = z (car l'activation est linéaire)

3\. Erreur (Loss) : Loss = (yhat - y)^2



2-i) Quand faire des régulations (tuning) ?

Il faut faire du tuning quand le modèle fait des erreurs :

1\. Overfitting : Le modèle est très bon sur le train mais mauvais sur le test.

2\. Underfitting : Le modèle est mauvais partout (trop simple).



4-a) Interprétation du graphique des résidus

Les points sur le graphique sont éparpillés partout de façon aléatoire autour de la ligne 0. Cela veut dire que le modèle est bon et qu'il n'a pas oublié de logique importante dans les données.



4-c) Évaluer sur Train et Test en même temps

Ça sert à vérifier si le modèle a bien appris sans faire de surapprentissage (overfitting). On compare les deux erreurs pour voir si le modèle reste stable sur les nouvelles données.





=== EXERCICE 2 : RÉGRESSION LINÉAIRE FROM SCRATCH ===



1\) Calculs élémentaires à la main (1ère itération)



Données :

X1 = \[1, 3, 5, 7]

X2 = \[2, 4, 6, 8]

Y = \[10, 20, 30, 40]

W = \[0.2, 0.3]

b = 0.1



A. Prédiction (yhat = X1 \* w1 + X2 \* w2 + b)

yhat\_1 = (1 \* 0.2) + (2 \* 0.3) + 0.1 = 0.9

yhat\_2 = (3 \* 0.2) + (4 \* 0.3) + 0.1 = 1.9

yhat\_3 = (5 \* 0.2) + (6 \* 0.3) + 0.1 = 2.9

yhat\_4 = (7 \* 0.2) + (8 \* 0.3) + 0.1 = 3.9

Vecteur des prédictions yhat = \[0.9, 1.9, 2.9, 3.9]



B. Erreur (Error = yhat - Y)

E1 = 0.9 - 10 = -9.1

E2 = 1.9 - 20 = -18.1

E3 = 2.9 - 30 = -27.1

E4 = 3.9 - 40 = -36.1

Vecteur Error = \[-9.1, -18.1, -27.1, -36.1]



C. Gradients (dW et db) avec n = 4

db = (-9.1 - 18.1 - 27.1 - 36.1) / 4 = -90.4 / 4 = -22.6

dW1 = (1 \* (-9.1) + 3 \* (-18.1) + 5 \* (-27.1) + 7 \* (-36.1)) / 4 = -112.85

dW2 = (2 \* (-9.1) + 4 \* (-18.1) + 6 \* (-27.1) + 8 \* (-36.1)) / 4 = -133.1



2\) Questions de réflexion



Pourquoi développer des modèles sans librairies ?

Pour comprendre la logique mathématique derrière les algorithmes et savoir comment ça fonctionne à l'intérieur (les matrices et les dérivés).



Quelles sont les principales étapes à suivre ?

1\. Initialiser les poids et le biais.

2\. Faire une boucle (époques).

3\. Calculer les prédictions et l'erreur.

4\. Calculer les gradients et mettre à jour les poids.



Comment les dérivées participent à la mise à jour ?

Les dérivées (gradients) nous montrent si on doit augmenter ou diminuer les poids pour réduire l'erreur. Elles guident le modèle vers la meilleure solution.





**PROBLÈME 2 : CLASSIFICATION BINAIRE (Diabetes Dataset)**



=== EXERCICE 1 : CLASSIFICATION AVEC KERAS ===



1-a à 1-c) Préparation de données

L'importance de la division en training set et test set est de pouvoir entraîner le modèle sur une partie des données (80%) et de tester sa capacité à généraliser sur des données nouvelles qu'il n'a jamais vues (20%).



2-a) Architecture du Réseau

2-a-1) Inputs : Le nombre d'entrées du réseau correspond au nombre de caractéristiques (features) présentes dans le dataset de diabetes.csv.

2-a-2) Output layer : Il y a 1 seul neurone en sortie car c'est un problème de classification binaire (soit la personne a le diabète, soit elle ne l'a pas).

2-a-3) Fonction d'activation : On utilise la fonction d'activation Sigmoid pour la couche de sortie car elle permet de transformer la valeur en une probabilité entre 0 et 1.



2-e) Rôle de la fonction fit

La fonction fit permet d'entraîner le réseau de neurones sur le training set en mettant à jour les poids et le biais à chaque époque pour minimiser l'erreur de classification.



2-f) Nombre de paramètres et Calcul à la main

Le nombre total de paramètres dépend du nombre de features d'entrée (X). Si on a M entrées, le total est de M poids + 1 biais (donc M + 1 paramètres).

Calcul simple pour une itération :

1\. Somme pondérée : z = w1\*x1 + w2\*x2 + ... + wm\*xm + b

2\. Activation : probabilité = 1 / (1 + exp(-z))

3\. Fonction de coût : Binary Cross-Entropy pour évaluer l'erreur.



2-i) Quand faire des régulations (tuning) ?

Il faut faire du tuning lorsque le modèle fait du surapprentissage (overfitting) ou s'il n'arrive pas à apprendre correctement (underfitting) à cause d'un mauvais choix de learning rate ou du nombre d'époques.



4-a) Évaluation et Interprétation

On évalue la classification en utilisant l'Accuracy (le taux de bonnes prédictions) et la Précision pour voir si le modèle est performant sur le diagnostic.



4-c) Évaluer sur Train et Test en même temps

Cela permet de vérifier si l'écart entre la performance de train et celle de test reste faible, garantissant que le modèle ne fait pas de surapprentissage.





=== EXERCICE 2 : CLASSIFICATION (RÉGRESSION LOGISTIQUE) FROM SCRATCH ===



Pourquoi développer des modèles sans utilisation de librairies ?

Pour bien assimiler les concepts mathématiques sous-jacents comme la descente de gradient, la fonction d'activation sigmoid et le calcul matriciel.



Quelles sont les principales étapes à suivre ?

1\. Initialiser les poids et le biais à zéro ou de manière aléatoire.

2\. Faire une boucle sur plusieurs époques.

3\. Calculer la combinaison linéaire puis appliquer la fonction Sigmoid (Forward).

4\. Calculer l'erreur avec la Binary Cross-Entropy.

5\. Calculer les dérivées (Gradients).

6\. Mettre à jour les poids et le biais.



Comment les dérivées de cost function par rapport aux paramètres peuvent participer à la mise à jour du modèle ?

Les dérivées indiquent la pente de l'erreur. En soustrayant cette valeur (multipliée par le learning rate) des anciens paramètres, on ajuste le modèle pour qu'il réduise l'erreur à la prochaine itération.

