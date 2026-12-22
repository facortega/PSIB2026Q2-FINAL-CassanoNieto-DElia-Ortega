"""Junta los módulos 1 a 6 (y los descriptores nuevos del final) y arma la tabla de características.

Ya está terminado: no hace falta tocarlo para programar los módulos.
Con `hasta=` se corre sólo hasta la etapa que ya esté programada, por ejemplo
procesar(caso, hasta="segmentacion").

    caso = carga_de_datos.cargar_caso("IMD002")
    res = procesar(caso)                         # todo, con los métodos elegidos
    res = procesar(caso, metodo_pelos="mediana") # hipótesis 1
    res = procesar(caso, calidad_jpeg=25)        # objetivo de máxima (compresión)
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from modulos.m0_carga_de_datos import carga_de_datos
from modulos.m0_carga_de_datos.carga_de_datos import Caso
from modulos.m1_mejoramiento import mejoramiento
from modulos.m2_compresion import compresion
from modulos.m3_segmentacion import segmentacion
from modulos.m4_criterios_abc import criterios_abc
from modulos.m5_textura_criterio_d import textura_criterio_d
from modulos.m6_zonas_y_mapas import zonas_y_mapas

ETAPAS = ("mejoramiento", "segmentacion", "criterios_abc", "textura", "zonas", "final")

# FINAL: descriptores nuevos que se agregan a la tabla. Cada uno es (prefijo de columna,
# función(img_mejorada, mascara) -> dict). Si una función todavía no está programada
# (NotImplementedError), se saltea y la tabla se arma igual: así cada frente puede integrar
# lo suyo cuando lo tenga, sin romper lo de los demás.
def _v(img):
    return mejoramiento.a_hsv(img)[..., 2]


DESCRIPTORES_FINAL = (
    ("wav_", lambda img, m: textura_criterio_d.atributos_wavelet(_v(img), m)),      # C1
    ("red_", lambda img, m: textura_criterio_d.red_pigmento_crestas(_v(img), m)),   # C2
    ("asim_", lambda img, m: criterios_abc.asimetria_pigmento(img, m)),             # B3
    ("forma_", lambda img, m: criterios_abc.forma_del_borde(m)),                    # B5
    ("sp_", lambda img, m: criterios_abc.superpixeles_color(img, m)),               # B6
)


@dataclass
class Resultado:
    """Todo lo que se obtiene de una imagen. Se usa así: res.mascara, res.criterios["A"]..."""
    caso: Caso
    img_entrada: np.ndarray = None       # la original, o la descomprimida si calidad_jpeg
    img_mejorada: np.ndarray = None
    valida: np.ndarray = None
    mascara_pelos: np.ndarray = None
    mascara: np.ndarray = None
    dice: float = np.nan
    criterios: dict = field(default_factory=dict)
    textura: dict = field(default_factory=dict)
    estructuras: dict = field(default_factory=dict)  # medida de cada estructura de D (M5)
    zonas: dict = field(default_factory=dict)       # contrastes entre zonas (dict plano)
    final: dict = field(default_factory=dict)       # FINAL: descriptores nuevos, ya con prefijo


def procesar(caso, hasta="final", metodo_pelos="final", metodo_seg=None, calidad_jpeg=None):
    """Corre el algoritmo sobre una imagen, en orden, hasta la etapa pedida.

    Entra: caso          Caso de M0
           hasta         str, una de ETAPAS
           metodo_pelos  str, uno de mejoramiento.METODOS_MEJORAMIENTO; "final" (por defecto) es
                         el mejoramiento del final (crestas + reflejos + relleno); "cierre" es el de
                         la cursada, que sirve para comparar (hipótesis 1)
           metodo_seg    str, uno de segmentacion.METODOS; None usa el elegido
           calidad_jpeg  int de 1 a 100 para comprimir antes de procesar; None no comprime
    Sale : Resultado con lo calculado hasta esa etapa
    """
    if hasta not in ETAPAS:
        raise ValueError(f"'hasta' tiene que ser una de estas: {ETAPAS}")
    ultima = ETAPAS.index(hasta)
    res = Resultado(caso=caso)

    img = caso.imagen
    if calidad_jpeg is not None:
        img, _ = compresion.comprimir_jpeg(img, calidad_jpeg)
    res.img_entrada = img

    res.img_mejorada, res.valida, res.mascara_pelos = mejoramiento.mejorar(img, metodo_pelos)
    if ultima < 1:
        return res
    metodo_seg = metodo_seg or segmentacion.METODO_ELEGIDO
    # INTEGRACIÓN: con el mejoramiento final se segmenta la copia con el suavizado elegido en A5
    # (hoy "ninguno", así que es la misma imagen); colores y texturas se miden sobre img_mejorada.
    a_segmentar = (mejoramiento.imagen_para_segmentar(res.img_mejorada) if metodo_pelos == "final"
                   else res.img_mejorada)
    res.mascara = segmentacion.segmentar(a_segmentar, res.valida, metodo_seg)
    res.dice = segmentacion.dice(res.mascara, caso.mascara_ref)
    if ultima < 2:
        return res
    res.criterios = criterios_abc.criterios(res.img_mejorada, res.mascara)
    if ultima < 3:
        return res
    v = mejoramiento.a_hsv(res.img_mejorada)[..., 2]
    res.textura = textura_criterio_d.atributos_glcm(v, res.mascara)
    res.estructuras = textura_criterio_d.medidas_estructuras(res.img_mejorada, res.mascara)
    if ultima < 4:
        return res
    por_zona = zonas_y_mapas.atributos_por_zona(res.img_mejorada, res.mascara)
    res.zonas = zonas_y_mapas.contrastes_entre_zonas(por_zona)
    if ultima < 5:
        return res
    for prefijo, funcion in DESCRIPTORES_FINAL:
        try:
            res.final.update({f"{prefijo}{k}": v for k, v in funcion(res.img_mejorada, res.mascara).items()})
        except NotImplementedError:
            pass                      # todavía no está programado: la tabla sigue sin esas columnas
    return res


def procesar_todos(conjunto="todos", hasta="final", **kwargs):
    """Procesa todas las imágenes de un conjunto.

    Entra: conjunto  "entrenamiento", "prueba" o "todos"
           hasta     str, una de ETAPAS
           kwargs    los demás argumentos de procesar()
    Sale : lista de Resultado
    """
    tabla = carga_de_datos.leer_tabla_ph2()
    salida = []
    for nombre in carga_de_datos.nombres(conjunto):
        caso = carga_de_datos.cargar_caso(nombre, tabla)
        salida.append(procesar(caso, hasta=hasta, **kwargs))
    return salida


def tabla_de_caracteristicas(resultados):
    """Una fila por imagen con todo lo medido y lo anotado por el dermatólogo.

    Las imágenes (que ocupan mucho) no se guardan: sólo los números.

    Entra: resultados  lista de Resultado
    Sale : DataFrame con una fila por imagen
    """
    particion = carga_de_datos.leer_particion().set_index("nombre")["conjunto"]
    filas = []
    for res in resultados:
        c = res.caso
        fila = {
            "nombre": c.nombre,
            "conjunto": particion.get(c.nombre, ""),
            "diagnostico": c.diagnostico,
            "sospechosa": c.sospechosa,
            "dice": res.dice,
            "A_derm": c.asimetria,
            "C_derm": c.c_dermatologo,
            "D_derm": c.d_dermatologo,
            "colores_derm": " ".join(c.colores),
        }
        for k, v in res.criterios.items():
            fila[k] = " ".join(v) if k == "colores" else v
        fila.update({f"glcm_{k}": v for k, v in res.textura.items()})
        fila.update({f"estr_{k}": v for k, v in res.estructuras.items()})
        fila.update({f"derm_{k}": v for k, v in c.estructuras.items()})
        fila.update(res.final)        # FINAL: wav_*, red_*, asim_*, forma_*, sp_* (los que estén)
        fila.update({f"zona_{k}": v for k, v in res.zonas.items()})
        filas.append(fila)
    return pd.DataFrame(filas)


def completar_d(tabla):
    """Agrega el criterio D estimado por estructuras, ajustando SOLO con entrenamiento.

    Entra: tabla  DataFrame de tabla_de_caracteristicas, con las columnas estr_*, derm_* y conjunto
    Sale : copia de la tabla con "D" (cantidad de estructuras detectadas) y una columna
           "detectada_<estructura>" por cada una; attrs["umbrales_estructuras"] guarda los umbrales
    """
    entrenamiento = tabla[tabla["conjunto"] == "entrenamiento"]
    umbrales = textura_criterio_d.umbrales_estructuras(entrenamiento)
    tabla = tabla.copy()
    detectadas = [textura_criterio_d.detectar_estructuras({e: fila[f"estr_{e}"] for e in umbrales}, umbrales)
                  for _, fila in tabla.iterrows()]
    for e in umbrales:
        tabla[f"detectada_{e}"] = [d[e] for d in detectadas]
    tabla["D"] = [sum(d.values()) for d in detectadas]
    tabla.attrs["umbrales_estructuras"] = {e: float(u) for e, u in umbrales.items()}
    return tabla
