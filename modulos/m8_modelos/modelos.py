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

# INTEGRACIÓN: columna de A con la que se calcula el TDS. El frente B mostró en entrenamiento que
# contar un eje como asimétrico si lo es en forma O en color mejora el acuerdo con el dermatólogo
# (κ 0,44 → 0,55) y el AUC del TDS (0,83 → 0,86), así que el TDS de referencia usa esa A
# ("asim_A_con_pigmento", que agrega procesamiento_completo). Si la tabla no la tiene (por ejemplo
# la de la cursada), se usa la A de sólo forma.
COLUMNA_A_TDS = "asim_A_con_pigmento"


def columna_a(tabla):
    """La columna de A que usa el TDS: COLUMNA_A_TDS si está en la tabla; si no, "A"."""
    return COLUMNA_A_TDS if COLUMNA_A_TDS in tabla.columns else "A"


def tds_de(tabla, a=None):
    """TDS de cada fila de la tabla, con la columna de A indicada (por defecto, columna_a(tabla))."""
    a = columna_a(tabla) if a is None else a
    return np.asarray(m7.tds(tabla[a], tabla["B"], tabla["C"], tabla["D"]), float)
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
    tds = tds_de(tabla)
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
    tds = tds_de(tabla)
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


# =============================== CORRIDA FINAL (C5, C6, C7) ===============================
# Todo lo de la evaluación final en una sola función, para que el día de la corrida sea
# correr una celda. Primero se elige todo con entrenamiento (reducción, hiperparámetros,
# umbrales) y recién al final se mira prueba, UNA vez.

from dataclasses import dataclass, field as _campo

NOMBRES = {"svm": "SVM", "rf": "Random Forest"}
CRITERIOS_ABCD = ("A", "B", "C", "D")

# Grupos de descriptores para la importancia por grupo: (nombre, prefijos o nombres exactos)
GRUPOS = (
    ("criterios ABCD", ("A", "B", "C", "D")),
    ("forma (circularidad y borde)", ("circularidad", "forma_")),
    ("asimetría del pigmento", ("asim_",)),
    ("GLCM", ("glcm_",)),
    ("detectores de estructuras", ("estr_",)),
    ("red por crestas", ("red_",)),
    ("wavelet", ("wav_",)),
    ("zonas", ("zona_",)),
    ("superpíxeles", ("sp_",)),
)


def grupos_de_descriptores(columnas):
    """Reparte las columnas en los GRUPOS (los que queden sin grupo van a "otros").

    Sale : dict {nombre del grupo: lista de columnas}, sólo con los grupos que tienen columnas
    """
    grupos, usadas = {}, set()
    for nombre, claves in GRUPOS:
        cols = [c for c in columnas if c in claves or any(c.startswith(k) for k in claves if k.endswith("_"))]
        if cols:
            grupos[nombre] = cols
            usadas |= set(cols)
    resto = [c for c in columnas if c not in usadas]
    if resto:
        grupos["otros"] = resto
    return grupos


def importancia_por_grupo(estimador, X_prueba, y_prueba, columnas, repeticiones=50):
    """Importancia por permutación de GRUPOS de descriptores sobre prueba.

    Igual que importancia(), pero se mezclan a la vez todas las columnas de un grupo, con la
    MISMA permutación de filas (cada imagen recibe todos los valores del grupo de otra imagen).
    Así el modelo no puede "reemplazar" un descriptor por otro parecido del mismo grupo, y la
    caída del AUC mide cuánto aporta ese tipo de información en total.

    Sale : DataFrame con grupo, cantidad de columnas, importancia media y desvío, ordenado
    """
    X = np.asarray(X_prueba, float)
    y = np.asarray(y_prueba, bool)
    base = m7.auc(puntaje(estimador, X), y)
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for nombre, cols in grupos_de_descriptores(columnas).items():
        idx = [columnas.index(c) for c in cols]
        caidas = []
        for _ in range(repeticiones):
            Xm = X.copy()
            Xm[:, idx] = X[rng.permutation(len(X))][:, idx]
            caidas.append(base - m7.auc(puntaje(estimador, Xm), y))
        filas.append({"grupo": nombre, "columnas": len(cols), "importancia": float(np.mean(caidas)),
                      "desvio": float(np.std(caidas))})
    return pd.DataFrame(filas).sort_values("importancia", ascending=False, ignore_index=True)


@dataclass
class ResultadosFinales:
    """Lo que devuelve corrida_final(). Cada tabla va al informe tal cual."""
    metricas: pd.DataFrame                    # C5: una fila por clasificador (TDS y modelos)
    hipotesis: pd.DataFrame                   # C6: diferencias de AUC con su intervalo (H2 y H3)
    cv_repetida: pd.DataFrame                 # C5: AUC por partición sobre las 200 (modelos y TDS)
    importancias: dict                        # C7: {modelo: DataFrame de importancia por permutación}
    importancias_grupo: dict                  # C7: {modelo: DataFrame de importancia por grupo}
    seleccion: pd.DataFrame                   # qué reducción e hiperparámetros se eligieron (con entrenamiento)
    puntajes: dict = _campo(default_factory=dict)   # {clasificador: puntaje de prueba}, para las ROC
    real: np.ndarray = None                   # verdad de prueba


def corrida_final(tabla, repeticiones_cv=10, repeticiones_importancia=50, repeticiones_bootstrap=2000):
    """C5 a C7 completos sobre la tabla final.

    Pasos:
      1. Para cada modelo (SVM y RF), con TODOS los descriptores: búsqueda en grilla con correlación
         y con PCA, y se queda con la reducción de mejor AUC de validación cruzada (entrenamiento).
      2. La misma búsqueda SIN los descriptores wavelet (misma reducción), para la hipótesis 3.
      3. Umbral de Youden de cada modelo con predicciones fuera de la partición (entrenamiento).
         El TDS se evalúa con el umbral clínico (4,75) y con el de Youden de entrenamiento.
      4. Prueba, UNA vez: métricas de cada clasificador (C5), diferencias de AUC con el mismo
         bootstrap (C6: H2 modelo − TDS; H3 con − sin wavelet), importancia por permutación de
         cada descriptor y de cada grupo de descriptores (C7).
      5. Validación cruzada repetida sobre las 200, como complemento (60 imágenes son pocas).

    Entra: tabla   DataFrame con "conjunto", "sospechosa", A, B, C, D y los descriptores
           repeticiones_*  se pueden bajar para un ensayo rápido
    Sale : ResultadosFinales
    """
    e = tabla[tabla["conjunto"] == "entrenamiento"].reset_index(drop=True)
    p = tabla[tabla["conjunto"] == "prueba"].reset_index(drop=True)
    ye, yp = e["sospechosa"].to_numpy(bool), p["sospechosa"].to_numpy(bool)
    columnas = columnas_descriptores(tabla)
    columnas_sin_wav = columnas_descriptores(tabla, excluir_prefijos=("wav_",))
    hay_wavelet = len(columnas_sin_wav) < len(columnas)

    a = columna_a(tabla)
    tds_e, tds_p = tds_de(e, a), tds_de(p, a)
    puntajes = {"TDS": tds_p}
    filas = [evaluar_en_prueba("TDS (umbral clínico 4,75)", tds_p, m7.UMBRAL_SOSPECHOSA, yp),
             evaluar_en_prueba("TDS (umbral de Youden)", tds_p, m7.umbral_youden(tds_e, ye), yp)]
    if a != "A":     # como referencia, también el TDS con la A de sólo forma (la de la cursada)
        filas.append(evaluar_en_prueba("TDS con A sólo de forma (Youden)", tds_de(p, "A"),
                                       m7.umbral_youden(tds_de(e, "A"), ye), yp))
    seleccion, hipotesis, importancias, importancias_grupo, finales = [], [], {}, {}, {}

    for modelo, nombre in NOMBRES.items():
        busquedas = {r: entrenar(tabla, modelo, r, columnas) for r in ("correlacion", "pca")}
        reduccion = max(busquedas, key=lambda r: busquedas[r].best_score_)
        est = busquedas[reduccion].best_estimator_
        finales[nombre] = (est, columnas)
        seleccion.append({"modelo": nombre, "descriptores": len(columnas), "reducción": reduccion,
                          "AUC CV correlación": busquedas["correlacion"].best_score_,
                          "AUC CV PCA": busquedas["pca"].best_score_,
                          "hiperparámetros": {k.replace("clf__", ""): v for k, v in busquedas[reduccion].best_params_.items()}})
        Xe, Xp = e[columnas].to_numpy(float), p[columnas].to_numpy(float)
        umbral = umbral_entrenamiento(est, Xe, ye)
        s = puntaje(est, Xp)
        puntajes[nombre] = s
        filas.append(evaluar_en_prueba(nombre, s, umbral, yp))
        d = m7.diferencia_auc(s, tds_p, yp, repeticiones=repeticiones_bootstrap)
        hipotesis.append({"hipótesis": "H2", "comparación": f"{nombre} − TDS", "diferencia de AUC": d[0],
                          "IC inf.": d[1], "IC sup.": d[2], "significativa": not (d[1] <= 0 <= d[2])})
        if hay_wavelet:
            sin = entrenar(tabla, modelo, reduccion, columnas_sin_wav).best_estimator_
            s_sin = puntaje(sin, p[columnas_sin_wav].to_numpy(float))
            d = m7.diferencia_auc(s, s_sin, yp, repeticiones=repeticiones_bootstrap)
            hipotesis.append({"hipótesis": "H3", "comparación": f"{nombre}: con − sin wavelet", "diferencia de AUC": d[0],
                              "IC inf.": d[1], "IC sup.": d[2], "significativa": not (d[1] <= 0 <= d[2])})
        importancias[nombre] = importancia(est, Xp, yp, columnas, repeticiones=repeticiones_importancia)
        importancias_grupo[nombre] = importancia_por_grupo(est, Xp, yp, columnas, repeticiones=repeticiones_importancia)

    cv = comparar_variantes(tabla, finales, repeticiones=repeticiones_cv)
    return ResultadosFinales(metricas=pd.DataFrame(filas), hipotesis=pd.DataFrame(hipotesis), cv_repetida=cv,
                             importancias=importancias, importancias_grupo=importancias_grupo,
                             seleccion=pd.DataFrame(seleccion), puntajes=puntajes, real=yp)


def resumen_cv(res):
    """Media y desvío del AUC por clasificador en la validación cruzada repetida, y cuántas veces le gana al TDS."""
    cv = res.cv_repetida
    r = cv.agg(["mean", "std"]).T
    r["le gana al TDS en"] = [f"{(cv[c] > cv['TDS']).sum()} de {len(cv)}" if c != "TDS" else "—" for c in r.index]
    return r


def figura_roc(res, ax=None):
    """Curvas ROC de prueba del TDS y de los dos modelos, con su AUC en la leyenda."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    if ax is None:
        _, ax = plt.subplots(figsize=(8 / 2.54, 8 / 2.54))
    estilos = {"TDS": ("0.4", "--"), "SVM": ("#2a78d6", "-"), "Random Forest": ("#eb6834", "-")}
    for nombre, s in res.puntajes.items():
        fpr, tpr, _ = roc_curve(res.real, s)
        color, linea = estilos.get(nombre, ("k", "-"))
        ax.plot(fpr, tpr, linea, color=color, lw=1.6, label=f"{nombre} (AUC {m7.auc(s, res.real):.2f})".replace(".", ","))
    ax.plot([0, 1], [0, 1], ":", color="0.7", lw=0.8)
    ax.set_xlabel("1 − especificidad")
    ax.set_ylabel("sensibilidad")
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    return ax.figure


def figura_importancia(res, cuantos=12):
    """Los descriptores más importantes de cada modelo; los criterios de la regla ABCD, destacados."""
    import matplotlib.pyplot as plt
    fig, ejes = plt.subplots(1, len(res.importancias), figsize=(16 / 2.54, 7 / 2.54))
    for ax, (nombre, imp) in zip(np.atleast_1d(ejes), res.importancias.items()):
        top = imp.head(cuantos).iloc[::-1]
        colores = ["#eb6834" if d in CRITERIOS_ABCD else "#2a78d6" for d in top["descriptor"]]
        ax.barh(top["descriptor"], top["importancia"], xerr=top["desvio"], color=colores, error_kw={"lw": 0.6})
        ax.set_title(nombre)
        ax.set_xlabel("caída del AUC al permutar")
        ax.tick_params(axis="y", labelsize=6.5)
    fig.tight_layout()
    return fig


def figura_importancia_grupos(res):
    """Importancia por grupo de cada modelo; el grupo de los criterios ABCD, destacado."""
    import matplotlib.pyplot as plt
    fig, ejes = plt.subplots(1, len(res.importancias_grupo), figsize=(16 / 2.54, 6 / 2.54), sharex=True)
    for ax, (nombre, imp) in zip(np.atleast_1d(ejes), res.importancias_grupo.items()):
        datos = imp.iloc[::-1]
        colores = ["#eb6834" if g == "criterios ABCD" else "#2a78d6" for g in datos["grupo"]]
        ax.barh([f"{g} ({n})" for g, n in zip(datos["grupo"], datos["columnas"])], datos["importancia"],
                xerr=datos["desvio"], color=colores, error_kw={"lw": 0.6})
        ax.set_title(nombre)
        ax.set_xlabel("caída del AUC al permutar el grupo")
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    return fig
