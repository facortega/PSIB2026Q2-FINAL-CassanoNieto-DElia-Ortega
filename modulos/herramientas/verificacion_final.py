"""Comprueba las funciones NUEVAS del final, tarea por tarea (mismo criterio que verificacion.py).

    LISTO   cumple con lo acordado
    FALTA   todavía no está programada (o falta el dato, como la etiqueta de pelos)
    ERROR   está programada pero no cumple; se muestra qué falló

Usa lesiones inventadas (lesion_de_prueba.py), así que cada tarea se puede verificar sola,
sin PH2 y sin esperar a los otros frentes. Son pruebas de sentido común: no reemplazan la
evaluación con PH2.
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from modulos.herramientas.lesion_de_prueba import generar_lesion, mascara_forma
from modulos.m0_carga_de_datos import carga_de_datos
from modulos.m1_mejoramiento import mejoramiento
from modulos.m3_segmentacion import segmentacion
from modulos.m4_criterios_abc import criterios_abc
from modulos.m5_textura_criterio_d import textura_criterio_d
from modulos.m8_modelos import modelos


def _es_mascara(x, forma, nombre):
    assert isinstance(x, np.ndarray) and x.dtype == bool, f"{nombre} tiene que ser un array bool"
    assert x.shape == forma, f"{nombre} tiene forma {x.shape} y tendría que ser {forma}"


def _es_imagen(x, forma, nombre):
    assert isinstance(x, np.ndarray) and x.shape == forma, f"{nombre} tiene que tener forma {forma}"
    assert np.all(np.isfinite(x)) and x.min() >= -1e-6 and x.max() <= 1 + 1e-6, f"{nombre} tiene que estar en [0, 1]"


# ------------------------------------------------------------------ Frente A
def verificar_a1():
    tabla = carga_de_datos.leer_etiqueta_pelos()
    assert {"nombre", "conjunto", "tiene_pelos"} <= set(tabla.columns), "faltan columnas en la etiqueta de pelos"
    if len(tabla) == 0:
        raise NotImplementedError("A1: la etiqueta de pelos todavía no tiene filas revisadas")
    assert tabla["tiene_pelos"].dtype == bool, "tiene_pelos tiene que ser bool"
    assert not tabla["nombre"].duplicated().any(), "hay imágenes repetidas en la etiqueta"


def verificar_filtro_crestas():
    img, info = generar_lesion(semilla=1, pelos=20)
    gris = mejoramiento.a_hsv(img)[..., 2]
    r = np.asarray(mejoramiento.filtro_crestas(gris))
    assert r.shape == gris.shape and np.all(np.isfinite(r)), "filtro_crestas tiene que devolver un array finito del tamaño de la imagen"
    piel = ~info["mascara"] & ~ndi.binary_dilation(info["mascara_pelos"], iterations=4) & info["mascara_vineta"]
    assert r[info["mascara_pelos"]].mean() > 2 * r[piel].mean(), "la respuesta sobre los pelos tiene que ser bastante mayor que sobre la piel"


def verificar_a2():
    img, info = generar_lesion(semilla=1, pelos=25)
    m = mejoramiento.detectar_pelos_crestas(img)
    _es_mascara(m, img.shape[:2], "detectar_pelos_crestas()")
    verdad = info["mascara_pelos"]
    recall = (ndi.binary_dilation(m, iterations=2) & verdad).sum() / verdad.sum()
    assert recall >= 0.6, f"detecta sólo el {recall:.0%} de los pelos (mínimo 60 %)"
    con_red, info2 = generar_lesion(semilla=7, textura=0.6, pelos=0)
    falsos = mejoramiento.detectar_pelos_crestas(con_red)[info2["mascara"]].mean()
    assert falsos < 0.05, f"en una lesión con red y sin pelos marca el {falsos:.0%} de la lesión como pelo (máximo 5 %)"


def verificar_a3():
    img, info = generar_lesion(semilla=1, pelos=25)
    pelos = ndi.binary_dilation(info["mascara_pelos"], iterations=1)
    for metodo in mejoramiento.METODOS_RELLENO:
        r = mejoramiento.rellenar(img, pelos, metodo)
        _es_imagen(r, img.shape, f"rellenar(..., '{metodo}')")
        assert np.allclose(r[~pelos], img[~pelos]), f"'{metodo}' cambia píxeles que no son de pelo"
        antes = np.abs(img - info["sin_pelos"])[info["mascara_pelos"]].mean()
        despues = np.abs(r - info["sin_pelos"])[info["mascara_pelos"]].mean()
        assert despues < 0.5 * antes, f"'{metodo}': en los pelos el error baja sólo de {antes:.3f} a {despues:.3f}"


def verificar_a4():
    img, info = generar_lesion(semilla=3, pelos=0)
    rng = np.random.default_rng(0)
    verdad = np.zeros(img.shape[:2], bool)
    f, c = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    for _ in range(6):                                    # manchitas blancas, como reflejos o burbujas
        cf, cc = rng.integers(60, img.shape[0] - 60), rng.integers(80, img.shape[1] - 80)
        verdad |= (f - cf) ** 2 + (c - cc) ** 2 <= 4 ** 2
    img = img.copy()
    img[verdad] = 0.98
    m = mejoramiento.detectar_reflejos(img)
    _es_mascara(m, img.shape[:2], "detectar_reflejos()")
    recall = (ndi.binary_dilation(m, iterations=2) & verdad).sum() / verdad.sum()
    assert recall >= 0.7, f"detecta sólo el {recall:.0%} de los reflejos (mínimo 70 %)"
    assert m[info["mascara"] & ~ndi.binary_dilation(verdad, iterations=4)].mean() < 0.02, "marca como reflejo partes de la lesión"


def verificar_a5():
    img, _ = generar_lesion(semilla=4)
    for metodo in mejoramiento.SUAVIZADOS:
        _es_imagen(mejoramiento.suavizar(img, metodo), img.shape, f"suavizar(..., '{metodo}')")


# ------------------------------------------------------------------ Frente B
def verificar_b1():
    for semilla in (3, 4, 5):
        img, info = generar_lesion(semilla=semilla, irregularidad=0.2)
        m = segmentacion.segmentar_random_walker(img, info["mascara_vineta"])
        _es_mascara(m, img.shape[:2], "segmentar_random_walker()")
        assert ndi.label(m)[1] == 1, "la máscara tiene que tener una sola región"
        d = segmentacion.dice(m, info["mascara"])
        assert d >= 0.80, f"en una lesión inventada fácil el Dice es {d:.2f} (mínimo 0,80)"


def verificar_b2():
    a = mascara_forma(ejes=(50, 50), irregularidad=0)
    m = segmentacion.metricas_segmentacion(a, a)
    assert {"dice", "sensibilidad", "especificidad", "hd95"} <= set(m), "faltan métricas"
    assert abs(m["dice"] - 1) < 1e-9 and abs(m["sensibilidad"] - 1) < 1e-9 and abs(m["especificidad"] - 1) < 1e-9, \
        "dos máscaras iguales tienen que dar Dice, sensibilidad y especificidad 1"
    assert m["hd95"] < 1e-6, "dos máscaras iguales tienen que dar hd95 = 0"
    corrida = segmentacion.metricas_segmentacion(np.roll(a, 5, axis=1), a)
    assert 3 <= corrida["hd95"] <= 7, f"corriendo la máscara 5 px, hd95 da {corrida['hd95']:.1f} (tendría que ser ~5)"
    chica = ndi.binary_erosion(a, iterations=5)
    mc = segmentacion.metricas_segmentacion(chica, a)
    assert mc["sensibilidad"] < 1 and abs(mc["especificidad"] - 1) < 1e-9, "quedarse corto baja la sensibilidad, no la especificidad"
    tabla = segmentacion.dice_entre_metodos({"x": a, "y": chica, "z": a})
    assert tabla.shape == (3, 3) and np.allclose(np.diag(tabla), 1), "dice_entre_metodos tiene que dar una tabla cuadrada con 1 en la diagonal"


def _lesion_dos_colores(mitad_distinta):
    alto, ancho = 280, 384
    m = mascara_forma(alto, ancho, ejes=(70, 70), irregularidad=0)
    img = np.ones((alto, ancho, 3)) * np.array([0.86, 0.66, 0.58])
    img[m] = (0.36, 0.22, 0.15)
    if mitad_distinta:
        izq = m & (np.arange(ancho)[None, :] < ancho // 2)
        img[izq] = (0.62, 0.42, 0.30)
    return img, m


def verificar_b3():
    sim, m = _lesion_dos_colores(False)
    asim, _ = _lesion_dos_colores(True)
    a, b = criterios_abc.asimetria_pigmento(sim, m), criterios_abc.asimetria_pigmento(asim, m)
    for k in ("delta_e_mayor", "delta_e_menor", "dist_hist_mayor", "dist_hist_menor", "corrimiento_centroide"):
        assert k in a and np.isfinite(a[k]), f"falta {k} o no es finito"
    assert max(b["delta_e_mayor"], b["delta_e_menor"]) > max(a["delta_e_mayor"], a["delta_e_menor"]) + 5, \
        "una lesión con media mitad más clara tiene que dar más ΔE que una pareja"
    assert b["corrimiento_centroide"] > a["corrimiento_centroide"], "el pigmento corrido tiene que correr el centroide"


def verificar_b5():
    circulo = mascara_forma(ejes=(60, 60), irregularidad=0)
    irregular = mascara_forma(ejes=(60, 60), irregularidad=0.4)
    a, b = criterios_abc.forma_del_borde(circulo), criterios_abc.forma_del_borde(irregular)
    assert a["solidez"] > 0.97, f"un círculo da solidez {a['solidez']:.2f}"
    assert 0.85 <= a["dimension_fractal"] <= 1.2, f"un círculo da dimensión fractal {a['dimension_fractal']:.2f} (≈1)"
    assert b["solidez"] < a["solidez"], "un borde irregular tiene que tener menos solidez"
    assert any(k.startswith("fourier_") for k in a), "faltan los descriptores de Fourier"


def verificar_b6():
    uno, m = _lesion_dos_colores(False)
    dos, _ = _lesion_dos_colores(True)
    a, b = criterios_abc.superpixeles_color(uno, m), criterios_abc.superpixeles_color(dos, m)
    assert {"n_distintos", "variacion_color"} <= set(a), "faltan claves"
    assert b["variacion_color"] > a["variacion_color"], "con dos colores la variación tiene que ser mayor"


# ------------------------------------------------------------------ Frente C
def verificar_c1():
    lisa, info = generar_lesion(semilla=7, textura=0)
    red, _ = generar_lesion(semilla=7, textura=0.6)
    a = textura_criterio_d.atributos_wavelet(mejoramiento.a_hsv(lisa)[..., 2], info["mascara"])
    b = textura_criterio_d.atributos_wavelet(mejoramiento.a_hsv(red)[..., 2], info["mascara"])
    assert len(a) == 18 and all(np.isfinite(v) for v in a.values()), "tienen que ser 18 valores finitos"
    assert all(b[k] > a[k] for k in a if k.endswith("energia")), "con red tiene que haber más energía en todas las subbandas"
    assert all(0 <= v <= 1 + 1e-9 for k, v in a.items() if k.endswith("entropia")), "la entropía normalizada va de 0 a 1"


def verificar_c2():
    lisa, info = generar_lesion(semilla=7, textura=0)
    red, _ = generar_lesion(semilla=7, textura=0.6)
    a = textura_criterio_d.red_pigmento_crestas(mejoramiento.a_hsv(lisa)[..., 2], info["mascara"])
    b = textura_criterio_d.red_pigmento_crestas(mejoramiento.a_hsv(red)[..., 2], info["mascara"])
    assert {"respuesta_media", "fraccion_red"} <= set(a), "faltan claves"
    assert b["respuesta_media"] > a["respuesta_media"], "una lesión con red tiene que responder más que una lisa"


def verificar_c4():
    rng = np.random.default_rng(0)
    n = 140
    y = rng.random(n) < 0.6
    t = pd.DataFrame({"A": y + rng.normal(0, 0.5, n), "B": rng.normal(size=n), "C": y * 2 + rng.normal(0, 0.8, n),
                      "D": rng.normal(size=n), "derm_red_pigmento": y})
    t["B_copia"] = t["B"] * 2 + 0.001 * rng.normal(size=n)
    t["sospechosa"], t["conjunto"] = y, "entrenamiento"
    cols = modelos.columnas_descriptores(t)
    assert "derm_red_pigmento" not in cols, "las columnas del dermatólogo no pueden entrar al modelo"
    filtro = modelos.FiltroCorrelacion().fit(t[cols].to_numpy(float))
    assert len(filtro.columnas_) == len(cols) - 1, "el filtro tiene que sacar la columna repetida (B_copia)"
    for m in ("svm", "rf"):
        b = modelos.entrenar(t, m, "correlacion", cols)
        assert b.best_score_ > 0.85, f"{m}: con datos fáciles el AUC de validación cruzada da {b.best_score_:.2f}"


TAREAS = [
    ("A1 Etiqueta de pelos", verificar_a1),
    ("A2 Filtro de crestas", verificar_filtro_crestas),
    ("A2 Pelos (top-hat + crestas)", verificar_a2),
    ("A3 Métodos de relleno", verificar_a3),
    ("A4 Reflejos y burbujas", verificar_a4),
    ("A5 Suavizado", verificar_a5),
    ("B1 Random Walker", verificar_b1),
    ("B2 Métricas de segmentación", verificar_b2),
    ("B3 Asimetría del pigmento", verificar_b3),
    ("B5 Forma del borde", verificar_b5),
    ("B6 Superpíxeles", verificar_b6),
    ("C1 Wavelet", verificar_c1),
    ("C2 Red de pigmento", verificar_c2),
    ("C4 Modelos (SVM y RF)", verificar_c4),
]


def revisar_tareas():
    """Imprime el estado de cada tarea nueva y devuelve {nombre: True si está LISTO}."""
    listos = {}
    for nombre, verificar in TAREAS:
        try:
            verificar()
            estado = "LISTO"
        except (NotImplementedError, carga_de_datos.FaltanDatos) as e:
            estado = f"FALTA   {e}"
        except AssertionError as e:
            estado = f"ERROR   {e}"
        except Exception as e:
            estado = f"ERROR   {type(e).__name__}: {e}"
        listos[nombre] = estado == "LISTO"
        print(f"  {nombre:32s}{estado}", flush=True)
    return listos
