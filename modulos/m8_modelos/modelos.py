"""Módulo 8 — Modelos de aprendizaje automático (examen final, frente C).

Consigna del final: "creación de 2 modelos de clasificación distintos que utilicen distintos
tipos de técnicas de AA". Anteproyecto del final: metodología 4 (selección y reducción),
5 (clasificación) y 6 (evaluación); hipótesis 2 y 3.

Qué recibe : la tabla de características (una fila por imagen, con "conjunto" y "sospechosa"),
             ya con la columna D de herramientas/procesamiento_completo.completar_d.
Qué hace   :
    columnas_descriptores(tabla)       qué columnas entran al modelo (nunca las del dermatólogo)
    FiltroCorrelacion                  descarta uno de cada par con |r| > 0,9 (dentro del pipeline)
    armar_pipeline(modelo, reduccion)  escalado -> correlación o PCA -> SVM RBF o Random Forest
    entrenar(...)                      búsqueda en grilla con validación cruzada estratificada (5)
                                       SÓLO con entrenamiento
    puntaje(...)                       puntaje continuo de "sospechosa" (para el AUC)
    umbral_entrenamiento(...)          umbral de Youden con predicciones fuera de la partición
    evaluar_en_prueba(...)             matriz de confusión, sensibilidad, especificidad, F1 y AUC
                                       con intervalo por bootstrap (usa las funciones de M7)
    validacion_cruzada_repetida(...)   AUC del modelo y del TDS en 5 × 10 particiones de las 200
    importancia(...)                   importancia por permutación sobre prueba

Regla de oro: todo lo que se ajusta (escalado, selección, PCA, hiperparámetros, umbral) se
ajusta con entrenamiento. Prueba se usa una sola vez, al final.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from modulos.m7_clasificacion_resultados import clasificacion_resultados as m7

SEMILLA = 0
UMBRAL_CORRELACION = 0.9
VARIANZA_PCA = 0.95
PARTICIONES = 5

# Columnas que NO pueden entrar al modelo: identificación, la verdad, y todo lo que viene del
# dermatólogo o de la máscara manual (en una imagen nueva no existen: sería hacer trampa).
NO_DESCRIPTORES = {"nombre", "conjunto", "diagnostico", "sospechosa", "dice",
                   "A_derm", "C_derm", "D_derm", "colores_derm", "colores"}
# derm_*: anotaciones del dermatólogo. detectada_*: decisiones 0/1 que ya están resumidas en D
# (al modelo entran las respuestas continuas estr_* de cada detector).
PREFIJOS_EXCLUIDOS = ("derm_", "detectada_")

GRILLAS = {
    "svm": {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.001, 0.01, 0.1]},
    "rf": {"clf__n_estimators": [200], "clf__max_depth": [None, 3, 5, 8],
           "clf__min_samples_leaf": [1, 3, 5], "clf__max_features": ["sqrt", 0.5]},
}


def columnas_descriptores(tabla, excluir_prefijos=()):
    """Columnas numéricas que pueden entrar al modelo.

    Entra: tabla             DataFrame de características
           excluir_prefijos  prefijos extra a sacar (p. ej. ("wav_",) para la hipótesis 3)
    Sale : lista de nombres de columna
    """
    excluidos = PREFIJOS_EXCLUIDOS + tuple(excluir_prefijos)
    return [c for c in tabla.columns
            if c not in NO_DESCRIPTORES and not c.startswith(excluidos)
            and pd.api.types.is_numeric_dtype(tabla[c]) and not pd.api.types.is_bool_dtype(tabla[c])]


class FiltroCorrelacion(BaseEstimator, TransformerMixin):
    """Descarta uno de cada par de descriptores con |correlación| > umbral.

    Recorre las columnas en orden y conserva cada una si no está muy correlacionada con ninguna
    de las ya conservadas. Va dentro del pipeline, así que se ajusta sólo con los datos de
    entrenamiento de cada partición (sin fuga de información).
    """

    def __init__(self, umbral=UMBRAL_CORRELACION):
        self.umbral = umbral

    def fit(self, X, y=None):
        r = np.nan_to_num(np.abs(np.corrcoef(np.asarray(X, float), rowvar=False)))
        elegidas = []
        for j in range(r.shape[0]):
            if all(r[j, k] <= self.umbral for k in elegidas):
                elegidas.append(j)
        self.columnas_ = np.array(elegidas)
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, self.columnas_]


def armar_pipeline(modelo, reduccion):
    """Escalado -> selección por correlación o PCA (95 % de la varianza) -> clasificador.

    Las clases se ponderan por su frecuencia (120 sospechosas y 80 comunes).

    Entra: modelo     "svm" o "rf"
           reduccion  "correlacion" o "pca"
    Sale : sklearn.pipeline.Pipeline sin entrenar
    """
    if reduccion == "correlacion":
        reductor = FiltroCorrelacion()
    elif reduccion == "pca":
        reductor = PCA(n_components=VARIANZA_PCA, random_state=SEMILLA)
    else:
        raise ValueError("reduccion tiene que ser 'correlacion' o 'pca'")
    if modelo == "svm":
        clf = SVC(kernel="rbf", class_weight="balanced", random_state=SEMILLA)
    elif modelo == "rf":
        clf = RandomForestClassifier(class_weight="balanced", random_state=SEMILLA, n_jobs=-1)
    else:
        raise ValueError("modelo tiene que ser 'svm' o 'rf'")
    return Pipeline([("escalado", StandardScaler()), ("reduccion", reductor), ("clf", clf)])


def _particiones():
    return StratifiedKFold(n_splits=PARTICIONES, shuffle=True, random_state=SEMILLA)


def _xy(tabla, columnas):
    return tabla[columnas].to_numpy(float), tabla["sospechosa"].to_numpy(bool)


def entrenar(tabla, modelo, reduccion, columnas):
    """Búsqueda en grilla con validación cruzada estratificada de 5 particiones, sólo con entrenamiento.

    Entra: tabla (con "conjunto"), modelo, reduccion, columnas
    Sale : GridSearchCV ajustado. best_estimator_ queda reentrenado con las 140 de entrenamiento
           y best_score_ es el AUC medio de validación cruzada (con eso se comparan las variantes).
    """
    X, y = _xy(tabla[tabla["conjunto"] == "entrenamiento"], columnas)
    busqueda = GridSearchCV(armar_pipeline(modelo, reduccion), GRILLAS[modelo], scoring="roc_auc",
                            cv=_particiones(), n_jobs=-1)
    return busqueda.fit(X, y)


def puntaje(estimador, X):
    """Puntaje continuo de "sospechosa": distancia a la frontera (SVM) o fracción de árboles (RF)."""
    if isinstance(estimador[-1], SVC):
        return estimador.decision_function(X)
    return estimador.predict_proba(X)[:, 1]


def umbral_entrenamiento(estimador, X, y):
    """Umbral de Youden elegido con predicciones fuera de la partición sobre entrenamiento.

    Así el umbral no se elige con imágenes que el modelo ya vio al entrenarse.
    """
    metodo = "decision_function" if isinstance(estimador[-1], SVC) else "predict_proba"
    oof = cross_val_predict(clone(estimador), X, y, cv=_particiones(), method=metodo)
    return m7.umbral_youden(oof if oof.ndim == 1 else oof[:, 1], y)


def evaluar_en_prueba(nombre, puntaje_prueba, umbral, real):
    """Métricas en prueba: matriz de confusión, sensibilidad, especificidad, F1 y AUC con IC 95 %.

    Entra: nombre, puntaje_prueba (array), umbral (float, elegido con entrenamiento), real (array bool)
    Sale : dict (una fila de la tabla de resultados)
    """
    real = np.asarray(real, bool)
    predicho = np.asarray(puntaje_prueba) > umbral
    vn, fp, fn, vp = confusion_matrix(real, predicho, labels=[False, True]).ravel()
    met = m7.metricas(predicho, real)
    valor, inferior, superior = m7.intervalo_auc(puntaje_prueba, real)
    return {"clasificador": nombre, "umbral": umbral, "VP": vp, "FN": fn, "FP": fp, "VN": vn,
            "sensibilidad": met["sensibilidad"], "especificidad": met["especificidad"],
            "F1": f1_score(real, predicho), "AUC": valor, "AUC inf.": inferior, "AUC sup.": superior}


def validacion_cruzada_repetida(tabla, estimador, columnas, repeticiones=10):
    """AUC del modelo y del TDS en 5 particiones × `repeticiones` sobre las 200 imágenes.

    Usa los hiperparámetros ya elegidos (no repite la búsqueda en cada partición): estima la
    variabilidad del resultado, no es una evaluación anidada.

    Sale : DataFrame con una fila por partición: AUC del modelo, AUC del TDS y la diferencia
    """
    X, y = _xy(tabla, columnas)
    tds = np.asarray(m7.tds(tabla["A"], tabla["B"], tabla["C"], tabla["D"]), float)
    cv = RepeatedStratifiedKFold(n_splits=PARTICIONES, n_repeats=repeticiones, random_state=SEMILLA)
    filas = []
    for i, (ent, val) in enumerate(cv.split(X, y)):
        modelo = clone(estimador).fit(X[ent], y[ent])
        a_mod, a_tds = m7.auc(puntaje(modelo, X[val]), y[val]), m7.auc(tds[val], y[val])
        filas.append({"particion": i, "AUC modelo": a_mod, "AUC TDS": a_tds, "diferencia": a_mod - a_tds})
    return pd.DataFrame(filas)


def importancia(estimador, X_prueba, y_prueba, columnas, repeticiones=50):
    """Importancia por permutación sobre prueba: cuánto baja el AUC al mezclar cada descriptor."""
    r = permutation_importance(estimador, X_prueba, y_prueba, scoring="roc_auc",
                               n_repeats=repeticiones, random_state=SEMILLA, n_jobs=-1)
    return (pd.DataFrame({"descriptor": columnas, "importancia": r.importances_mean, "desvio": r.importances_std})
            .sort_values("importancia", ascending=False, ignore_index=True))


def comparar_variantes(tabla, variantes, repeticiones=10):
    """Compara varias variantes de modelo en las MISMAS particiones (comparación pareada).

    Sirve para decidir durante el desarrollo SIN mirar prueba: se le pasa sólo la tabla de
    entrenamiento. En cada partición se entrenan todas las variantes con la misma parte de
    entrenamiento y se mide el AUC en la misma parte de validación; también el del TDS.

    Entra: tabla       DataFrame (normalmente las 140 de entrenamiento)
           variantes   dict {nombre: (estimador_sin_entrenar, lista_de_columnas)}
           repeticiones cantidad de repeticiones de la validación cruzada de 5 particiones
    Sale : DataFrame con una fila por partición y una columna de AUC por variante (+ "TDS")
    """
    y = tabla["sospechosa"].to_numpy(bool)
    tds = np.asarray(m7.tds(tabla["A"], tabla["B"], tabla["C"], tabla["D"]), float)
    cv = RepeatedStratifiedKFold(n_splits=PARTICIONES, n_repeats=repeticiones, random_state=SEMILLA)
    filas = []
    for ent, val in cv.split(np.zeros(len(y)), y):
        fila = {"TDS": m7.auc(tds[val], y[val])}
        for nombre, (estimador, columnas) in variantes.items():
            X = tabla[columnas].to_numpy(float)
            modelo = clone(estimador).fit(X[ent], y[ent])
            fila[nombre] = m7.auc(puntaje(modelo, X[val]), y[val])
        filas.append(fila)
    return pd.DataFrame(filas)
