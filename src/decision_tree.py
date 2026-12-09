"""Arbre de décision — À COMPLÉTER.

Arbre binaire : chaque nœud interne pose la question  x[feature] <= threshold ?
(oui -> "left", non -> "right"), choisie pour maximiser le gain d'information IG.

Un arbre est un dictionnaire imbriqué :

    feuille :       {"leaf": True,  "label": classe prédite, "counts": effectifs}
    nœud interne :  {"leaf": False, "feature": j, "threshold": t,
                     "counts": effectifs, "left": sous-arbre, "right": sous-arbre}

"counts" : tableau (n_classes,), nombre d'exemples de chaque classe au nœud.

Seul NumPy est permis. Ne changez ni les noms ni les paramètres des fonctions.
"""

import numpy as np


def candidate_thresholds(colonne, max_seuils=32):
    """FOURNIE — seuils à essayer pour une colonne, en ordre croissant
    (tableau vide si la colonne ne contient qu'une seule valeur)."""
    valeurs = np.unique(colonne)
    if valeurs.size < 2:
        return np.array([])
    milieux = (valeurs[:-1] + valeurs[1:]) / 2.0
    if milieux.size > max_seuils:
        positions = np.linspace(0, milieux.size - 1, max_seuils).round().astype(int)
        milieux = milieux[positions]
    return milieux


def entropy(y, n_classes):
    """Entropie en bits des étiquettes y. Renvoie un float.

      I(y) = - somme_c  p_c * log2(p_c)        p_c = proportion de la classe c

    Une classe absente ne contribue pas ; l'entropie d'un tableau vide vaut 0.0.
    """
    # Cas de base
    if len(y) == 0:
        return 0.0
    # Nombre d'exemples de chaque classe, puis proportions p_c
    counts = np.bincount(y, minlength=n_classes) # cmb de fois chaque entier apparait
    proportions = counts / len(y)
    # Une classe absente ne contribue pas (évite log2(0) = -inf)
    proportions = proportions[proportions > 0]
    # 0.0 - ... plutôt que -... : évite d'afficher -0.0 pour un noeud pur
    return float(0.0 - np.sum(proportions * np.log2(proportions)))


def information_gain(y, mask, n_classes):
    """Gain d'information d'une coupure. Renvoie un float.

    mask : booléens, True = l'exemple va à gauche, False = à droite.

      Remainder = n_gauche / n * I(y_gauche) + n_droite / n * I(y_droite)
      IG        = I(y) - Remainder

    Si un des deux côtés est vide, le gain vaut 0.0.
    """
    # Un des cotes vide?
    y_left, y_right = y[mask], y[~mask]
    if len(y_left) == 0 or len(y_right) == 0: # Si oui return 0.0
        return 0.0
    n = len(y)
    # Entropie restante : moyenne des deux côtés, pondérée par leur taille
    remainder = (len(y_left) / n) * entropy(y_left, n_classes) + (len(y_right) / n) * entropy(y_right, n_classes)
    return float(entropy(y, n_classes) - remainder) # gain = doute avant - apres


def best_split(X, y, n_classes):
    """Coupure  X[:, j] <= t  de plus grand IG, parmi toutes les colonnes j et
    les seuils candidate_thresholds(X[:, j]).

    Renvoie (feature, threshold, gain) : un int et deux float.
    À gain égal (à 1e-12 près), la première dans l'ordre des colonnes puis des
    seuils. Si aucun gain ne dépasse 1e-12 : (None, None, 0.0).
    """
    best_feature, best_threshold, best_gain = None, None, 0.0
    for feature in range(X.shape[1]):
        column = X[:, feature]
        for threshold in candidate_thresholds(column):
            gain = information_gain(y, column <= threshold, n_classes)
            # Strictement meilleur (à 1e-12 près) : à égalité, la première est gardée
            if gain > best_gain + 1e-12:
                best_feature, best_threshold, best_gain = feature, float(threshold), gain
    return best_feature, best_threshold, best_gain


def build_tree(X, y, n_classes, max_depth, min_samples_split=2, depth=0):
    """Arbre appris sur les exemples (X, y). Renvoie son nœud racine.

    depth : profondeur du nœud courant (0 pour la racine).

    Le nœud est une feuille si :
      * depth >= max_depth ;
      * il reste moins de min_samples_split exemples ;
      * tous les exemples sont de la même classe ;
      * aucune coupure n'apporte de gain.

    "label" d'une feuille : la classe majoritaire (à égalité, le plus petit
    numéro). Sinon, "left" reçoit les exemples où X[:, feature] <= threshold.
    """
    # compte dossiers de chaque classe : ex. [3, 1]
    counts = np.bincount(y, minlength=n_classes)
    # Prepare la feuille: réponse est la classe la plus fréquente
    leaf = {"leaf": True, "label": int(np.argmax(counts)), "counts": counts}

    # Conditions d'arrêt : profondeur max, pas assez d'exemples, nœud pur
    if depth >= max_depth or len(y) < min_samples_split or np.count_nonzero(counts) <= 1:
        return leaf

    feature, threshold, _ = best_split(X, y, n_classes)
    if feature is None:  # aucune coupure n'apporte de gain
        return leaf

    # Construction récursive des deux sous-arbres
    goes_left = X[:, feature] <= threshold
    return {
        "leaf": False,
        "feature": feature,
        "threshold": threshold,
        "counts": counts,
        "left": build_tree(X[goes_left], y[goes_left], n_classes,
                           max_depth, min_samples_split, depth + 1),
        "right": build_tree(X[~goes_left], y[~goes_left], n_classes,
                            max_depth, min_samples_split, depth + 1),
    }


def predict(tree, X):
    """Classe prédite pour chaque ligne de X : le "label" de la feuille
    atteinte. Renvoie un tableau (n,) d'entiers."""
    predictions = np.empty(len(X), dtype=int)
    for i, x in enumerate(X):
        # Descendre de la racine jusqu'à une feuille en répondant aux questions
        node = tree
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        predictions[i] = node["label"]
    return predictions
