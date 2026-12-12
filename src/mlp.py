"""Perceptron multicouche (MLP) — À COMPLÉTER.

Couches cachées ReLU, sortie softmax, perte d'entropie croisée, descente de
gradient stochastique par mini-lots.

Conventions :

  * params : liste de couples (W, b), un par couche.
    W a la forme (n_entrees, n_sorties), b la forme (n_sorties,).
  * Une couche calcule  Z = A @ W + b,  où A est la sortie de la couche
    précédente (X pour la première). Chaque ligne est un exemple.

Seul NumPy est permis. Ne changez ni les noms ni les paramètres des fonctions.
"""

import numpy as np


def init_params(layer_sizes, rng):
    """FOURNIE — poids initiaux aléatoires, biais nuls.

    layer_sizes : p. ex. [6, 64, 64, 3] = 6 attributs, deux couches cachées
                  de 64 neurones, 3 classes.
    """
    params = []
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        b = np.zeros(n_out)
        params.append((W, b))
    return params


def relu(Z):
    """Activation des couches cachées : max(0, z) pour chaque élément de Z."""
    return np.maximum(0.0, Z)


def softmax(Z):
    """Activation de la sortie : chaque ligne de Z (n, K) devient des probabilités.

      softmax(z)_k = exp(z_k) / somme_m exp(z_m)

    ATTENTION : le résultat doit rester juste pour des valeurs de l'ordre de
    1000, où np.exp déborde.
    """
    z_k = Z - np.max(Z, axis=1, keepdims=True)
    return np.exp(z_k) / np.sum(np.exp(z_k), axis=1, keepdims=True)


def forward(params, X):
    """Propagation avant. Renvoie (probs, cache).

      probs : sortie du réseau, forme (n, n_classes).
      cache : {"A": [...], "Z": [...]}, réutilisé par backward.
          cache["A"][0] = X ;  cache["A"][i + 1] = sortie de la couche i
          cache["Z"][i] = Z de la couche i, avant activation
    """
    A = [X]      # garde la sortie de chaque couche
    Zs = []       # garde le Z de chaque couche avant activation
    nb_couches = len(params)
    
    for i, (W, b) in enumerate(params):
        z = A[-1] @ W + b # Calcul du Z de la couche i Z = A @ W + b,
        Zs.append(z)

        if i < nb_couches - 1:
            a = relu(z)
        else:
            a = softmax(z) # dernière couche : softmax
        A.append(a)

    cache = {"A": A, "Z": Zs}  #  {"A": [...], "Z": [...]} pour backward
    return A[-1], cache # probs = A[-1]


def cross_entropy(probs, y):
    """Entropie croisée moyenne sur le lot. Renvoie un float.

      perte = - moyenne_i  log( probs[i, y[i]] )

    y : vraie classe de chaque exemple, tableau (n,) d'entiers.
    Une probabilité inférieure à 1e-12 compte comme 1e-12 (jamais de log(0)).
    """
    n = probs.shape[0]
    probss = np.maximum(probs, 1e-12)  # éviter log(0)
    perte = -np.mean(np.log(probss[np.arange(n), y]))
    return perte


def backward(params, cache, y):
    """Rétropropagation : gradient de la perte moyenne par rapport à chaque
    paramètre. Renvoie une liste de couples (dW, db), de mêmes formes que params.

    Point de départ, à la couche de sortie :  delta = (probs - Y) / n
    (n : taille du lot, Y : encodage « one-hot » de y).

    Ne modifie ni cache ni params.
    """
        # valeurs de forward nécessaires pour backward
    A = cache["A"]
    Zs = cache["Z"]
    n = len(y)
    nb_couches = len(params)
    probs = A[-1]

    #encodage « one-hot » de y
    Y = np.zeros_like(probs)
    Y[np.arange(n), y] = 1

    # Calcul de delta pour la couche de sortie
    delta = (probs - Y) / n
    dparams = []

    for i in range(nb_couches - 1, -1, -1):  # de la dernière à la première couche
        
        W, b = params[i] # on recupere les poids et bias de la couche

        dW = A[i].T @ delta # par rapport à W
        db = np.sum(delta, axis=0) # par rapport à b

        dparams.append((dW, db))  # inserer le gradient 

        if i > 0:  # pas de delta pour la premiere couche
            delta = (delta @ W.T) * (Zs[i-1] > 0)  

    dparams.reverse()  # remettre dans l'ordre des couches
    return dparams


def train(params, X, y, lr, epochs, batch_size, rng, X_val=None, y_val=None):
    """Entraînement par descente de gradient stochastique : à chaque époque,
    une mise à jour des paramètres par lot. Ne modifie pas la liste params reçue.

    Lots imposés, pour des résultats comparables à ceux des tests :
      * ordre = rng.permutation(n), une fois par époque (seul usage de rng) ;
      * les lots sont les tranches successives de batch_size indices de ordre.

    Renvoie (params, history) :
      history["train_loss"] : perte sur tout (X, y) à la fin de chaque époque
      history["val_loss"]   : idem sur (X_val, y_val) ; vide si X_val est None
    """
    n = X.shape[0]
    # copie : on ne modifie jamais la liste params recue
    params = [(W.copy(), b.copy()) for W, b in params]
    history = {"train_loss": [], "val_loss": []}

    for _ in range(epochs):
        ordre = rng.permutation(n)
        for debut in range(0, n, batch_size):
            idx = ordre[debut:debut + batch_size]
            _, cache = forward(params, X[idx])
            grads = backward(params, cache, y[idx])
            params = [(W - lr * dW, b - lr * db) for (W, b), (dW, db) in zip(params, grads)]

        history["train_loss"].append(float(cross_entropy(forward(params, X)[0], y)))
        if X_val is not None:
            history["val_loss"].append(float(cross_entropy(forward(params, X_val)[0], y_val)))

    return params, history


def predict(params, X):
    """Classe la plus probable pour chaque ligne de X. Tableau (n,) d'entiers."""
    probs, _ = forward(params, X)
    return np.argmax(probs, axis=1)
