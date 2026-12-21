"""Módulo 1 — Mejoramiento y reconstrucción.

Consigna: Pre-procesamiento (mejoramiento de imágenes; reconstrucción).
Anteproyecto: metodología 1 (análisis exploratorio) y 2 (mejoramiento); hipótesis 1.

Qué recibe : la imagen RGB float [0, 1] de un Caso.
Qué devuelve: mejorar(img) -> (img_mejorada, valida, mascara_pelos)
    img_mejorada   misma forma que la entrada, float [0, 1], sin pelos
    valida         bool (alto x ancho): False en las esquinas de la viñeta
    mascara_pelos  bool (alto x ancho): True donde se detectaron pelos

Etapas de mejorar():
  1. mascara_vineta   perfil radial del brillo -> radio donde empieza la viñeta
  2. quitar_pelos     cierre morfológico con elementos lineales en varias
                      orientaciones (o filtro de mediana, para comparar)
                      Los píxeles de pelo se "reconstruyen" a partir de sus vecinos.
Los métodos de quitar_pelos ("ninguno", "mediana", "cierre") son los que se
comparan en la hipótesis 1 (Dice de la segmentación en imágenes con pelos).
"""

import cv2                                   # AGREGADO (M1): morfología rápida e inpainting
import numpy as np
from scipy import ndimage as ndi             # AGREGADO (M1)
from skimage import color, measure, morphology   # AGREGADO (M1)

# ------------------------------ Parámetros ------------------------------
# Todos los números en un solo lugar. Si se cambia alguno, actualizar la tabla
# de parámetros del informe (sección 2) y regenerar las figuras del cuaderno.
# AGREGADO (M1): valores elegidos con el exploratorio sobre ENTRENAMIENTO (ver cuaderno).

# Viñeta. DECIDIDO: no se usa un umbral fijo sobre V porque el brillo de las esquinas cambia
# mucho entre imágenes (V de las esquinas entre 0,13 y 0,77): un umbral que capture las esquinas de todas
# captura también partes oscuras de casi todas las lesiones. Además, en 50 imágenes la
# lesión toca el borde, así que "regiones oscuras conectadas al borde" se llevaría lesión.
# En su lugar se usa que la viñeta es CIRCULAR: se calcula la mediana de V en anillos
# alrededor del centro y la viñeta empieza donde esa mediana cae por debajo de
# UMBRAL_VINETA veces el anillo más brillante. La mediana del anillo no se deja
# engañar por una lesión que ocupa sólo una parte del anillo.
UMBRAL_VINETA = 0.6         # fracción del brillo del anillo más brillante
ANCHO_ANILLO = 4            # píxeles
RADIO_MINIMO = 0.80         # la viñeta nunca empieza antes de esta fracción de la semidiagonal
                            # (evita que una lesión enorme se tome como viñeta: IMD031, IMD065...)

# Pelos (cierre con elementos lineales = "black-hat" lineal, idea de DullRazor)
LARGO_ELEMENTO = 21         # píxeles. Más largo que el ancho de un pelo (3-8 px), más corto que la lesión
ORIENTACIONES = 12          # cada 15°
UMBRAL_PELOS = 0.10         # cierre - original (en gris [0, 1]) a partir del cual un píxel es candidato
LARGO_MIN_PELO = 60         # píxeles de esqueleto: un pelo es largo...
ANCHO_MAX_PELO = 8          # ...fino (área / largo)...
EJE_MIN_PELO = 80           # ...y alargado: eje mayor de la región >= 80 px. AGREGADO (M1): sin esta
                            # condición, la red de pigmento enmarañada pasa el filtro (tiene esqueleto
                            # largo, pero es compacta): en IMD200, sin pelos, se marcaba el 14 % de la
                            # lesión como pelo; con ella, el 1 %, y las imágenes con pelos no cambian.
RADIO_INPAINT = 5           # píxeles de vecindad para reconstruir (cv2.inpaint, método de Telea)
TAMANO_MEDIANA = 9          # lado de la ventana del filtro de mediana (sólo para comparar)

METODOS_PELOS = ("ninguno", "mediana", "cierre")


# ----------------------------- AGREGADO (M1) -----------------------------

def _distancia_al_centro(forma):
    alto, ancho = forma
    f, c = np.mgrid[0:alto, 0:ancho]
    return np.hypot(f - (alto - 1) / 2, c - (ancho - 1) / 2)


def radio_vineta(img):
    """Radio (px) donde empieza la viñeta, a partir del perfil radial de V. inf si no hay viñeta."""
    v = a_hsv(img)[..., 2]
    r = _distancia_al_centro(v.shape)
    anillo = (r // ANCHO_ANILLO).astype(int)
    mediana = ndi.median(v, labels=anillo + 1, index=np.arange(1, anillo.max() + 2))
    radios = np.arange(len(mediana)) * ANCHO_ANILLO
    oscuro = (mediana < UMBRAL_VINETA * np.max(mediana)) & (radios >= RADIO_MINIMO * r.max())
    return float(radios[np.argmax(oscuro)]) if oscuro.any() else np.inf


def _elementos_lineales(largo, cantidad):
    """Segmentos de `largo` px en `cantidad` orientaciones entre 0° y 180°."""
    elementos = []
    centro = largo // 2
    for angulo in np.linspace(0, np.pi, cantidad, endpoint=False):
        se = np.zeros((largo, largo), np.uint8)
        dx, dy = centro * np.cos(angulo), centro * np.sin(angulo)
        cv2.line(se, (round(centro - dx), round(centro - dy)), (round(centro + dx), round(centro + dy)), 1, 1)
        elementos.append(se)
    return elementos


def detectar_pelos(img):
    """Máscara de pelos: black-hat lineal + filtro de forma (largo, fino y alargado)."""
    gris = (color.rgb2gray(img) * 255).astype(np.uint8)
    cierre = np.max([cv2.morphologyEx(gris, cv2.MORPH_CLOSE, se)
                     for se in _elementos_lineales(LARGO_ELEMENTO, ORIENTACIONES)], axis=0)
    candidatos = (cierre.astype(float) - gris) / 255 > UMBRAL_PELOS
    etiquetas = measure.label(candidatos)
    pelos = np.zeros_like(candidatos)
    for region in measure.regionprops(etiquetas):
        largo = morphology.skeletonize(region.image).sum()
        if (largo >= LARGO_MIN_PELO and region.area / max(largo, 1) <= ANCHO_MAX_PELO
                and region.axis_major_length >= EJE_MIN_PELO):
            pelos[etiquetas == region.label] = True
    return ndi.binary_dilation(pelos, iterations=1)    # incluye el borde difuso del pelo


# ---------------------------------------------------------------------------

def mascara_vineta(img):
    """True donde la imagen es válida, False en las esquinas oscuras de la lente.

    AGREGADO (M1): círculo de radio radio_vineta(img) (ver Parámetros).
    """
    return _distancia_al_centro(img.shape[:2]) < radio_vineta(img)


def quitar_pelos(img, metodo="cierre"):
    """Devuelve (img_sin_pelos, mascara_pelos) con el método indicado.

    "ninguno"  devuelve la imagen tal cual y una máscara vacía
    "mediana"  filtro de mediana por canal (la máscara queda vacía: no detecta, suaviza todo)
    "cierre"   detecta los pelos con el cierre lineal (detectar_pelos) y reconstruye
               esos píxeles con inpainting (cv2.inpaint, Telea) a partir de sus vecinos
    """
    if metodo not in METODOS_PELOS:
        raise ValueError(f"metodo tiene que ser uno de {METODOS_PELOS}")
    vacia = np.zeros(img.shape[:2], bool)
    if metodo == "ninguno":
        return img.copy(), vacia
    if metodo == "mediana":
        filtrada = np.stack([ndi.median_filter(img[..., k], size=TAMANO_MEDIANA) for k in range(3)], axis=-1)
        return filtrada, vacia
    pelos = detectar_pelos(img)
    u8 = (img * 255).round().astype(np.uint8)
    reconstruida = cv2.inpaint(u8, pelos.astype(np.uint8), RADIO_INPAINT, cv2.INPAINT_TELEA)
    salida = img.copy()
    salida[pelos] = reconstruida[pelos].astype(float) / 255   # sólo cambian los píxeles de pelo
    return salida, pelos


def mejorar(img, metodo_pelos="cierre"):
    """La función que llaman los demás módulos. Ver la convención arriba.

    FINAL: metodo_pelos="final" usa mejorar_final() (pelos con crestas, reflejos y relleno).
    """
    if metodo_pelos == "final":
        return mejorar_final(img)
    valida = mascara_vineta(img)
    sin_pelos, pelos = quitar_pelos(img, metodo_pelos)
    return sin_pelos, valida, pelos & valida


def a_hsv(img):
    """Conversión a HSV (H, S y V en [0, 1]). Ya está hecha."""
    from skimage.color import rgb2hsv
    return rgb2hsv(img)


# ================================ FINAL (frente A) ================================
# Lo de arriba es la versión de la cursada (viñeta + cierre lineal) y se mantiene para
# compararla (hipótesis 1 del final). Lo nuevo va acá abajo.

# Todo lo que sigue tiene su explicación paso a paso en mejoramiento_final.ipynb. Los números
# se eligieron SÓLO con las 140 imágenes de entrenamiento (la sección del cuaderno que elige
# cada uno está indicada al lado).

from scipy.interpolate import CloughTocher2DInterpolator, NearestNDInterpolator   # A3 (bicúbico)
from skimage import filters, restoration                                          # A2, A3, A5

METODOS_RELLENO = ("telea", "navier_stokes", "biharmonico", "bicubico")   # A3
SUAVIZADOS = ("ninguno", "bilateral", "nl_means", "variacion_total")      # A5
METODOS_MEJORAMIENTO = METODOS_PELOS + ("final",)   # lo que acepta mejorar(); "final" = mejorar_final()

# ---- A2: pelos con top-hat negro + filtro de crestas --------------------------------------
SIGMAS_CRESTAS = (1, 2, 3)     # px. Escalas del filtro de Frangi: líneas de unos 2 a 6 px de ancho,
                               # el rango de los pelos de PH2 (los más gruesos, ~8 px, los cubre el top-hat)
RADIO_TOPHAT = 6               # px. Disco del top-hat negro: resalta lo oscuro MÁS ANGOSTO que el disco
                               # (12 px de diámetro > ancho de un pelo; la lesión, mucho más ancha, no sale)
UMBRAL_TOPHAT_BAJO = 0.08      # contraste (gris en [0, 1]) para que un píxel pueda ser pelo...
UMBRAL_TOPHAT_ALTO = 0.15      # ...si está conectado con píxeles que superan este otro (histéresis)
UMBRAL_CRESTAS = 0.02          # respuesta mínima de Frangi: el píxel tiene que estar sobre algo alargado
AREA_MIN_CANDIDATO = 30        # px. Manchitas más chicas que esto no pueden ser un pelo
LARGO_MIN_TRAMO = 30           # px. Largo mínimo de un tramo de esqueleto entre dos cruces para ser pelo
                               # (los tramos de la red de pigmento miden lo que una celda, ~10-20 px)
CONTRASTE_TRAMO = 0.20         # un tramo más corto también es pelo si su top-hat medio supera esto:
LARGO_MIN_CONTRASTADO = 8      # px  ...y mide al menos esto. Los pelos son mucho más oscuros que las
                               # líneas de la red, así que entre muchos cruces (tramos cortos) se
                               # reconocen por el contraste
EXTENSION_TRAMO = 10           # px. Cuánto se extiende cada tramo largo por el esqueleto para recuperar
                               # los cruces entre pelos, que se cortan al separar los tramos
EJE_MIN_PEDAZO = 60            # px. Al final, cada pedazo de pelo tiene que medir al menos esto en su
                               # eje mayor: descarta manchitas sueltas de red muy oscura
MARGEN_VINETA = 6              # px. Se ignora esta franja junto al borde de la viñeta (el borde de la
                               # lente es un arco oscuro y fino que el filtro confunde con un pelo)

# ---- A3: relleno ----------------------------------------------------------------------------
RELLENO_ELEGIDO = "navier_stokes"   # cuaderno, sección 3: los cuatro dan el mismo Dice; Navier-Stokes
                                    # tiene el menor error de color (ΔE 2,88 vs 2,99 de Telea, p < 1e-15)
ANILLO_BICUBICO = 4            # px de píxeles conocidos alrededor de lo que se rellena (bicúbico)

# ---- A4: reflejos y burbujas ------------------------------------------------------------------
RADIO_TOPHAT_BLANCO = 7        # px. Top-hat blanco: resalta lo brillante más angosto que el disco
UMBRAL_TOPHAT_BLANCO = 0.15    # cuánto más brillante que su entorno tiene que ser la mancha
V_MIN_REFLEJO = 0.85           # brillo mínimo: los reflejos son casi blancos...
S_MAX_REFLEJO = 0.20           # ...y poco saturados (la luz se refleja sin el color de la piel)
AREA_MAX_REFLEJO = 300         # px. Una mancha más grande ya no es un reflejo (p. ej. regresión blanca)

# ---- A5: suavizado ----------------------------------------------------------------------------
SUAVIZADO_ELEGIDO = "ninguno"  # elegido en el cuaderno, sección 5
DIAMETRO_BILATERAL = 9         # px. Vecindario del filtro bilateral
SIGMA_COLOR_BILATERAL = 25     # en niveles de 0 a 255: vecinos más distintos que esto casi no pesan
SIGMA_ESPACIO_BILATERAL = 4    # px. Peso por distancia
PARCHE_NLM = 5                 # px. Lado del parche que compara non-local means
DISTANCIA_NLM = 6              # px. Radio de búsqueda de parches parecidos
FACTOR_H_NLM = 0.8             # h = FACTOR_H_NLM x ruido estimado (cuánto suaviza)
PESO_TV = 0.05                 # peso de la variación total (Chambolle) en una imagen en [0, 1]: más
                               # peso, imagen más "plana" por zonas; 0,05 quita el granulado de la piel

_VECINOS = np.ones((3, 3), int)


def filtro_crestas(gris, sigmas=SIGMAS_CRESTAS, oscuras=True):
    """Respuesta del filtro de crestas de Frangi: alta sobre estructuras alargadas (líneas).

    CONTRATO COMPARTIDO: lo usan los pelos (A2) y la red de pigmento (C2). Si se cambia, se
    mantiene esta firma.
    Entra: gris     array float (alto x ancho) en [0, 1]
           sigmas   escalas (px) a las que se buscan líneas
           oscuras  True para líneas más oscuras que el fondo (pelos, red)
    Sale : array float (alto x ancho) entre 0 y 1, mayor = más "línea"

    Cómo funciona (Frangi et al., 1998): en cada píxel y a cada escala sigma se calcula la matriz
    hessiana (las derivadas segundas de la imagen suavizada con una gaussiana de desvío sigma).
    Sus dos autovalores l1 y l2 (|l1| <= |l2|) dicen cómo se curva el brillo: sobre una línea
    oscura el brillo casi no cambia a lo largo (l1 ~ 0) y sube mucho de costado (l2 grande y
    positivo). El filtro da un valor alto cuando l1/l2 es chico (forma alargada, no una mancha
    redonda) y la curvatura total es grande (no es ruido de fondo), y se queda con la mejor
    escala de cada píxel. Se usa skimage.filters.frangi con sus constantes por defecto
    (beta = 0,5; gamma = la mitad de la norma hessiana máxima de la imagen, lo que normaliza el
    contraste de cada imagen).
    """
    return filters.frangi(np.asarray(gris, float), sigmas=sigmas, black_ridges=oscuras)


def respuestas_pelos(img, valida=None):
    """A2, paso 1: las dos respuestas que se combinan para encontrar pelos.

    Entra: img RGB float [0, 1]; valida (opcional) la máscara de la viñeta, para no recalcularla
    Sale : dict con
        gris     la imagen en gris (luminancia), donde los pelos son líneas oscuras
        tophat   top-hat negro = cierre(gris) - gris: cuánto más oscuro es cada píxel que lo que
                 queda al "tapar" con un disco de RADIO_TOPHAT todo lo oscuro más angosto que él.
                 Alto sobre pelos y sobre la red; casi 0 sobre la lesión (ancha) y la piel.
        crestas  filtro de Frangi (alto sobre lo alargado)
        valida   zona útil: dentro de la viñeta y a más de MARGEN_VINETA px de su borde
    """
    gris = color.rgb2gray(img)
    if valida is None:
        valida = mascara_vineta(img)
    return {
        "gris": gris,
        "tophat": morphology.black_tophat(gris, morphology.disk(RADIO_TOPHAT)),
        "crestas": filtro_crestas(gris),
        "valida": ndi.binary_erosion(valida, iterations=MARGEN_VINETA),
    }


def pelos_desde_respuestas(r, bajo=None, alto=None, crestas_min=None, largo_min=None, extension=None,
                           contraste=None, largo_contrastado=None, eje_min=None):
    """A2, pasos 2 a 5: de las respuestas a la máscara de pelos. Con None usa los parámetros del
    principio del archivo; el cuaderno le pasa otros valores para elegirlos con entrenamiento.

    Sale : dict con las etapas (para las figuras del cuaderno)
        candidatos  paso 2: histéresis sobre el top-hat (UMBRAL_TOPHAT_BAJO y _ALTO) y sólo donde
                    Frangi dice que hay algo alargado. La histéresis acepta un píxel de contraste
                    medio sólo si está conectado con uno de contraste alto: así un pelo no se corta
                    donde se aclara, pero las manchitas de contraste medio sueltas no entran.
        esqueleto   paso 3: los candidatos adelgazados a 1 px (su línea central)
        nudos       los cruces del esqueleto (píxeles con 3 vecinos o más)
        tramos      paso 4: el esqueleto cortado en los cruces; cada pedazo es un tramo
        largos      los tramos que son pelo, extendidos EXTENSION_TRAMO px por el esqueleto para
                    cubrir los cruces. Un tramo es pelo si mide LARGO_MIN_TRAMO px o más, o si
                    mide LARGO_MIN_CONTRASTADO px o más y su top-hat medio supera CONTRASTE_TRAMO
                    (entre muchos pelos que se cruzan, los tramos son cortos pero muy oscuros)
        pelos       paso 5: los píxeles candidatos cuyo punto más cercano del esqueleto es de un
                    tramo de pelo (así se recupera el ancho del pelo). Paso 6: se descartan los
                    pedazos con eje mayor menor que EJE_MIN_PEDAZO y se dilata 1 px por el borde
                    difuso del pelo
    """
    bajo = UMBRAL_TOPHAT_BAJO if bajo is None else bajo
    alto = UMBRAL_TOPHAT_ALTO if alto is None else alto
    crestas_min = UMBRAL_CRESTAS if crestas_min is None else crestas_min
    largo_min = LARGO_MIN_TRAMO if largo_min is None else largo_min
    extension = EXTENSION_TRAMO if extension is None else extension
    contraste = CONTRASTE_TRAMO if contraste is None else contraste
    largo_contrastado = LARGO_MIN_CONTRASTADO if largo_contrastado is None else largo_contrastado
    eje_min = EJE_MIN_PEDAZO if eje_min is None else eje_min

    # Paso 2: candidatos = contraste (histéresis) Y forma alargada (Frangi), dentro de la zona útil
    alargado = ndi.binary_dilation(r["crestas"] > crestas_min, iterations=2)   # Frangi marca el centro
    candidatos = filters.apply_hysteresis_threshold(r["tophat"], bajo, alto) & alargado & r["valida"]
    candidatos = morphology.remove_small_objects(candidatos, max_size=AREA_MIN_CANDIDATO)

    # Paso 3: esqueleto y cruces
    esqueleto = morphology.skeletonize(candidatos)
    vecinos = ndi.convolve(esqueleto.astype(int), _VECINOS, mode="constant") - 1
    nudos = esqueleto & (vecinos >= 3)

    # Paso 4: tramos entre cruces y su largo (en píxeles de esqueleto)
    tramos = esqueleto & ~ndi.binary_dilation(nudos, structure=np.ones((3, 3)))
    etiquetas, n = ndi.label(tramos, structure=np.ones((3, 3)))
    largo = np.bincount(etiquetas.ravel(), minlength=n + 1)
    largo[0] = 0
    contraste_medio = np.asarray(ndi.mean(r["tophat"], etiquetas, np.arange(n + 1))) if n else np.zeros(1)
    es_pelo = (largo >= largo_min) | ((largo >= largo_contrastado) & (contraste_medio >= contraste))
    es_pelo[0] = False
    largos = es_pelo[etiquetas]
    if extension > 0 and largos.any():       # dilatación geodésica: crece sólo POR el esqueleto
        largos = morphology.isotropic_dilation(largos, extension) & esqueleto | largos

    # Paso 5: cada píxel candidato hereda la decisión del punto de esqueleto más cercano
    if esqueleto.any():
        _, (fi, ci) = ndi.distance_transform_edt(~esqueleto, return_indices=True)
        pelos = candidatos & largos[fi, ci]
        etiquetas_p = measure.label(pelos)                      # paso 6: sólo pedazos alargados
        for region in measure.regionprops(etiquetas_p):
            if region.axis_major_length < eje_min:
                pelos[etiquetas_p == region.label] = False
    else:
        pelos = np.zeros_like(candidatos)
    pelos = ndi.binary_dilation(pelos, iterations=1) & r["valida"]
    return {"candidatos": candidatos, "esqueleto": esqueleto, "nudos": nudos, "tramos": tramos,
            "largos": largos, "pelos": pelos}


def detectar_pelos_crestas(img, valida=None):
    """A2: máscara de pelos con top-hat negro + filtro de crestas, sólo líneas largas y continuas.

    Entra: img RGB float [0, 1]; valida (opcional) máscara de la viñeta
    Sale : máscara bool (alto x ancho), True = pelo
    """
    return pelos_desde_respuestas(respuestas_pelos(img, valida))["pelos"]


def rellenar(img, mascara, metodo=RELLENO_ELEGIDO):
    """A3: rellena los píxeles de `mascara` con el método indicado; el resto no cambia.

    Entra: img RGB float [0, 1], mascara bool, metodo uno de METODOS_RELLENO
    Sale : imagen RGB float [0, 1], misma forma

    telea          (Telea, 2004) avanza desde el borde del hueco hacia adentro, en orden de
                   distancia al borde ("fast marching"); cada píxel nuevo es un promedio de los
                   ya conocidos de su alrededor (radio RADIO_INPAINT), pesado por cercanía y por
                   la dirección del gradiente.
    navier_stokes  (Bertalmío et al., 2001) propaga hacia adentro las líneas de igual brillo
                   (isofotas) que llegan al borde del hueco, como un fluido, así los bordes que
                   cruza el pelo se continúan.
    biharmonico    busca la superficie más suave posible (que minimiza la curvatura,
                   ecuación biharmónica) que coincide con la imagen en el borde del hueco.
    bicubico       interpola con polinomios cúbicos por partes (Clough-Tocher, sobre una
                   triangulación) a partir de un anillo de ANILLO_BICUBICO px de píxeles conocidos.
    """
    if metodo not in METODOS_RELLENO:
        raise ValueError(f"metodo tiene que ser uno de {METODOS_RELLENO}")
    mascara = np.asarray(mascara, bool)
    salida = img.copy()
    if not mascara.any():
        return salida
    if metodo in ("telea", "navier_stokes"):
        u8 = (img * 255).round().astype(np.uint8)
        bandera = cv2.INPAINT_TELEA if metodo == "telea" else cv2.INPAINT_NS
        rellena = cv2.inpaint(u8, mascara.astype(np.uint8), RADIO_INPAINT, bandera).astype(float) / 255
    elif metodo == "biharmonico":
        rellena = restoration.inpaint_biharmonic(img, mascara, split_into_regions=True, channel_axis=-1)
    else:
        anillo = ndi.binary_dilation(mascara, iterations=ANILLO_BICUBICO) & ~mascara
        conocidos = np.argwhere(anillo)
        buscados = np.argwhere(mascara)
        rellena = img.copy()
        valores = CloughTocher2DInterpolator(conocidos, img[anillo])(buscados)
        faltan = np.isnan(valores).any(axis=1)          # fuera de la triangulación: vecino más cercano
        if faltan.any():
            valores[faltan] = NearestNDInterpolator(conocidos, img[anillo])(buscados[faltan])
        rellena[mascara] = valores
    salida[mascara] = np.clip(rellena[mascara], 0, 1)
    return salida


def detectar_reflejos(img, valida=None):
    """A4: reflejos de la luz y burbujas del gel: manchas chicas, muy brillantes y poco saturadas.

    Entra: img RGB float [0, 1]; valida (opcional) máscara de la viñeta
    Sale : máscara bool, True = reflejo o borde brillante de una burbuja

    1. Top-hat blanco sobre V = V - apertura(V): cuánto más brillante es cada píxel que lo que
       queda al "borrar" con un disco de RADIO_TOPHAT_BLANCO todo lo brillante más angosto que él.
    2. Un píxel es candidato si resalta (top-hat > UMBRAL_TOPHAT_BLANCO), es casi blanco
       (V > V_MIN_REFLEJO) y tiene poco color (S < S_MAX_REFLEJO).
    3. Se descartan las manchas de más de AREA_MAX_REFLEJO px (zonas blancas grandes, como la
       regresión, que son parte del lunar y no hay que borrar), y se dilata 1 px.
    """
    if valida is None:
        valida = mascara_vineta(img)
    hsv = a_hsv(img)
    s, v = hsv[..., 1], hsv[..., 2]
    tophat = morphology.white_tophat(v, morphology.disk(RADIO_TOPHAT_BLANCO))
    candidatos = (tophat > UMBRAL_TOPHAT_BLANCO) & (v > V_MIN_REFLEJO) & (s < S_MAX_REFLEJO) & valida
    etiquetas, n = ndi.label(candidatos, structure=np.ones((3, 3)))
    area = np.bincount(etiquetas.ravel(), minlength=n + 1)
    area[0] = 0
    chicas = ((area > 0) & (area <= AREA_MAX_REFLEJO))[etiquetas]
    return ndi.binary_dilation(chicas, iterations=1) & valida


def suavizar(img, metodo=SUAVIZADO_ELEGIDO):
    """A5: suavizado que preserva bordes antes de segmentar (se compara con no suavizar).

    bilateral  cada píxel pasa a ser un promedio de sus vecinos pesado por DOS cosas: la
               distancia (como un gaussiano) y la diferencia de color. Un vecino del otro lado de
               un borde tiene otro color y casi no pesa, así que el borde no se borronea.
    nl_means   (non-local means) cada píxel pasa a ser un promedio de píxeles de toda una zona
               cuyos PARCHES (vecindarios de PARCHE_NLM px) se parecen al suyo, aunque estén
               lejos; el peso depende de cuánto se parecen los parches y de h, proporcional al
               ruido estimado de la imagen. Conserva texturas que se repiten.
    variacion_total  busca la imagen más parecida a la original cuya variación total (la suma
               del módulo del gradiente, norma L1) sea mínima, con PESO_TV como balance entre las
               dos cosas. La norma L1 castiga igual un salto grande que muchos chicos, así que
               aplana el ruido pero deja los bordes netos (algoritmo de Chambolle).
    """
    if metodo not in SUAVIZADOS:
        raise ValueError(f"metodo tiene que ser uno de {SUAVIZADOS}")
    if metodo == "ninguno":
        return img.copy()
    if metodo == "bilateral":
        u8 = (img * 255).round().astype(np.uint8)
        filtrada = cv2.bilateralFilter(u8, DIAMETRO_BILATERAL, SIGMA_COLOR_BILATERAL, SIGMA_ESPACIO_BILATERAL)
        return filtrada.astype(float) / 255
    if metodo == "variacion_total":
        return np.clip(restoration.denoise_tv_chambolle(img, weight=PESO_TV, channel_axis=-1), 0, 1)
    ruido = float(restoration.estimate_sigma(img, channel_axis=-1, average_sigmas=True))
    filtrada = restoration.denoise_nl_means(img, h=FACTOR_H_NLM * ruido, sigma=ruido, patch_size=PARCHE_NLM,
                                            patch_distance=DISTANCIA_NLM, fast_mode=True, channel_axis=-1)
    return np.clip(filtrada, 0, 1)


def mejorar_final(img, metodo_relleno=RELLENO_ELEGIDO):
    """Mejoramiento del final: viñeta + pelos (crestas) + reflejos, rellenados con `metodo_relleno`.

    Misma convención que mejorar(): devuelve (img_mejorada, valida, mascara_pelos).
    El suavizado (A5) NO se aplica acá, porque la imagen mejorada también se usa para medir
    colores y texturas, que el suavizado cambiaría; si se elige uno, se aplica sólo a la copia
    que se segmenta (ver imagen_para_segmentar()).
    """
    valida = mascara_vineta(img)
    pelos = detectar_pelos_crestas(img, valida)
    reflejos = detectar_reflejos(img, valida)
    mejorada = rellenar(img, pelos | reflejos, metodo_relleno)
    return mejorada, valida, pelos & valida


def imagen_para_segmentar(img_mejorada):
    """La copia de la imagen mejorada que se segmenta: con el suavizado elegido en A5."""
    return suavizar(img_mejorada, SUAVIZADO_ELEGIDO)


# ---- Herramientas para ELEGIR los parámetros de A2 con entrenamiento (las usa el cuaderno) ----

MARGEN_CONTACTO = 10           # px. Zona donde un pelo "toca la lesión": la lesión dilatada 10 px
                               # (el mismo criterio que la etiqueta manual: cruza la lesión o su borde)
PIXELES_MIN_CON_PELOS = 25     # px de pelo en esa zona para decir que la imagen "tiene pelos"
                               # (sólo para comparar el detector con la etiqueta; cuaderno, sección 2)


def medidas_pelos_lesion(pelos, mascara_ref):
    """Cuánto pelo marca un detector sobre la lesión, para compararlo con la etiqueta manual.

    Sólo se usa para EVALUAR (necesita la máscara de PH2): el detector en sí no la usa.
    Sale : dict con px_zona (píxeles de pelo sobre la lesión o a menos de MARGEN_CONTACTO px de
           su borde) y frac_lesion (fracción de la lesión marcada como pelo)
    """
    zona = ndi.binary_dilation(mascara_ref, iterations=MARGEN_CONTACTO)
    return {"px_zona": int((pelos & zona).sum()), "frac_lesion": float(pelos[mascara_ref].mean())}


def _grilla_una_imagen(argumentos):
    """Corre todas las combinaciones de la grilla sobre una imagen (una tarea del Pool)."""
    nombre, combinaciones = argumentos
    from modulos.m0_carga_de_datos import carga_de_datos as cd
    caso = cd.cargar_caso(nombre)
    filas = [{"nombre": nombre, "combinacion": "cursada", **medidas_pelos_lesion(detectar_pelos(caso.imagen),
                                                                                caso.mascara_ref)}]
    r = respuestas_pelos(caso.imagen)
    for i, parametros in enumerate(combinaciones):
        pelos = pelos_desde_respuestas(r, **parametros)["pelos"]
        filas.append({"nombre": nombre, "combinacion": i, **medidas_pelos_lesion(pelos, caso.mascara_ref)})
    return filas


def correr_grilla_pelos(nombres, combinaciones, procesos=3):
    """Mide el detector de la cursada y cada combinación de parámetros de A2 en cada imagen.

    Entra: nombres         imágenes (de ENTRENAMIENTO)
           combinaciones   lista de dicts con argumentos de pelos_desde_respuestas()
           procesos        cuántas imágenes se procesan a la vez
    Sale : DataFrame largo: nombre, combinacion ("cursada" o el índice), px_zona, frac_lesion
    """
    import multiprocessing as mp
    import pandas as pd
    tareas = [(n, combinaciones) for n in nombres]
    with mp.get_context("spawn").Pool(procesos) as pool:
        partes = pool.map(_grilla_una_imagen, tareas, chunksize=1)
    return pd.DataFrame([f for parte in partes for f in parte])


# ---- Experimentos de A3 a A6 (los usa el cuaderno; corren en paralelo y se guardan en resultados/) ----

VARIANTES = ("ninguno", "cierre", "final_telea", "final_navier_stokes", "final_biharmonico",
             "final_bicubico", "final_sin_reflejos", "final_bilateral", "final_nl_means",
             "final_variacion_total")


def _experimentos_una_imagen(nombre):
    """Segmenta una imagen con cada variante de mejoramiento y mide el Dice contra PH2.

    ninguno               sin quitar pelos (la imagen original)
    cierre                el mejoramiento de la cursada (cierre lineal + Telea): referencia de H1
    final_<relleno>       viñeta + pelos (crestas) + reflejos, rellenados con cada método (A3)
    final_sin_reflejos    igual que final_<RELLENO_ELEGIDO> pero sin rellenar los reflejos (A4)
    final_<suavizado>     final_<RELLENO_ELEGIDO> y la copia que se segmenta suavizada (A5)
    """
    import time
    from modulos.m0_carga_de_datos import carga_de_datos as cd
    from modulos.m3_segmentacion import segmentacion as seg
    caso = cd.cargar_caso(nombre)
    img, ref = caso.imagen, caso.mascara_ref
    fila = {"nombre": nombre}

    def medir(clave, mejorada, valida, t):
        fila[f"dice_{clave}"] = seg.dice(seg.segmentar(mejorada, valida), ref)
        fila[f"seg_{clave}"] = t

    valida = mascara_vineta(img)
    medir("ninguno", img, valida, 0.0)
    t = time.time(); m, v, _ = mejorar(img, "cierre"); medir("cierre", m, v, time.time() - t)

    t = time.time()
    pelos = detectar_pelos_crestas(img, valida)
    t_pelos = time.time() - t
    t = time.time()
    reflejos = detectar_reflejos(img, valida)
    t_reflejos = time.time() - t
    fila.update({"seg_detectar_pelos": t_pelos, "seg_detectar_reflejos": t_reflejos,
                 "frac_img_pelos": float(pelos[valida].mean()), "frac_lesion_pelos": float(pelos[ref].mean()),
                 "frac_img_reflejos": float(reflejos[valida].mean()),
                 "frac_lesion_reflejos": float(reflejos[ref].mean())})
    rellenas = {}
    for metodo in METODOS_RELLENO:
        t = time.time()
        rellenas[metodo] = rellenar(img, pelos | reflejos, metodo)
        medir(f"final_{metodo}", rellenas[metodo], valida, time.time() - t)
    t = time.time()
    medir("final_sin_reflejos", rellenar(img, pelos, RELLENO_ELEGIDO), valida, time.time() - t)
    for metodo in SUAVIZADOS[1:]:
        t = time.time()
        suave = suavizar(rellenas[RELLENO_ELEGIDO], metodo)
        medir(f"final_{metodo}", suave, valida, time.time() - t)
    return fila


def correr_experimentos(nombres, procesos=3):
    """Corre _experimentos_una_imagen() en paralelo. Sale: DataFrame con una fila por imagen."""
    import multiprocessing as mp
    import pandas as pd
    with mp.get_context("spawn").Pool(procesos) as pool:
        filas = pool.map(_experimentos_una_imagen, nombres, chunksize=1)
    return pd.DataFrame(filas)


def _relleno_controlado_una(argumentos):
    """A3, experimento controlado en UNA imagen sin pelos.

    Se le "pega" la máscara de pelos que el detector encontró en otra imagen (la donante), se
    rellenan esos píxeles con cada método y se compara con la imagen original, que en esos
    píxeles es la verdad (no había pelo). El error se mide como la diferencia de color media en
    Lab (Delta E, CIE76): una diferencia de ~2,3 es la mínima que nota el ojo.
    """
    nombre, donante = argumentos
    from skimage.transform import resize
    from modulos.m0_carga_de_datos import carga_de_datos as cd
    caso = cd.cargar_caso(nombre)
    img = caso.imagen
    valida = mascara_vineta(img)
    pelos_donante = detectar_pelos_crestas(cd.cargar_caso(donante).imagen)
    hueco = resize(pelos_donante, img.shape[:2], order=0, anti_aliasing=False).astype(bool) & valida
    lab = color.rgb2lab(img)
    fila = {"nombre": nombre, "donante": donante, "frac_hueco": float(hueco[valida].mean()),
            "frac_hueco_lesion": float(hueco[caso.mascara_ref].mean())}
    for metodo in METODOS_RELLENO:
        rellena = rellenar(img, hueco, metodo)
        de = np.linalg.norm(color.rgb2lab(rellena) - lab, axis=-1)
        fila[f"de_{metodo}"] = float(de[hueco].mean())
        en_lesion = hueco & caso.mascara_ref
        fila[f"de_lesion_{metodo}"] = float(de[en_lesion].mean()) if en_lesion.any() else np.nan
    return fila


def correr_relleno_controlado(pares, procesos=3):
    """pares: lista de (imagen sin pelos, imagen donante con pelos). Sale: DataFrame."""
    import multiprocessing as mp
    import pandas as pd
    with mp.get_context("spawn").Pool(procesos) as pool:
        filas = pool.map(_relleno_controlado_una, pares, chunksize=1)
    return pd.DataFrame(filas)


# ---- Experimento descartado: sumar aperturas con segmentos de recta (cuaderno, sección 2) ----
# Pregunta: los pelos que cruzan la lesión se pegan a la red y el esqueleto los corta en tramos
# cortos, así que se escapan. ¿Se recuperan buscando rectas largas en el top-hat?
# Apertura con un segmento de largo L: sobrevive lo que contiene un segmento de L px en esa
# dirección. El máximo sobre 12 orientaciones deja las líneas rectas largas (pelos) y apaga la
# malla de la red, cuyas líneas son más cortas que L. Lo que sobrevive se umbraliza con
# histéresis, se filtra por eje mayor y se SUMA a lo que ya marca el detector.

RECTAS_LARGOS = (31, 41, 51)                      # px, largo del segmento
RECTAS_UMBRALES = ((0.04, 0.10), (0.04, 0.15), (0.04, 0.20), (0.06, 0.10), (0.06, 0.15),
                   (0.06, 0.20), (0.08, 0.10), (0.08, 0.15), (0.08, 0.20))   # (bajo, alto)
RECTAS_EJES = (40, 80)                            # px, eje mayor mínimo de cada pedazo nuevo


def _segmento(largo, angulo):
    """Elemento estructurante: un segmento de recta de `largo` px con ese ángulo (grados)."""
    k = np.zeros((largo, largo), np.uint8)
    c = largo // 2
    dx, dy = np.cos(np.radians(angulo)), np.sin(np.radians(angulo))
    cv2.line(k, (int(round(c - dx * c)), int(round(c - dy * c))),
             (int(round(c + dx * c)), int(round(c + dy * c))), 1, 1)
    return k


def apertura_lineal(tophat, largo, orientaciones=12):
    """Máximo, sobre `orientaciones` direcciones, de la apertura del top-hat con un segmento."""
    t = tophat.astype(np.float32)
    return np.max([cv2.morphologyEx(t, cv2.MORPH_OPEN, _segmento(largo, a))
                   for a in np.arange(0, 180, 180 / orientaciones)], axis=0)


def pelos_rectas_extra(r, largo, bajo, alto, eje_min):
    """Pelos NUEVOS que agregan las rectas largas, a partir de respuestas_pelos()."""
    h = filters.apply_hysteresis_threshold(apertura_lineal(r["tophat"], largo), bajo, alto) & r["valida"]
    etiquetas = measure.label(h)
    conservar = np.zeros(etiquetas.max() + 1, bool)
    for p in measure.regionprops(etiquetas):
        conservar[p.label] = p.axis_major_length >= eje_min
    return ndi.binary_dilation(conservar[etiquetas], iterations=1)


def _variantes_rectas():
    return {f"L{L}_b{b}_a{a}_e{e}": (L, b, a, e) for L in RECTAS_LARGOS
            for (b, a) in RECTAS_UMBRALES for e in RECTAS_EJES}


def _rectas_una_imagen(nombre):
    """Mide el detector actual y cada variante con rectas en una imagen: zona, lesión y píxeles."""
    from modulos.m0_carga_de_datos import carga_de_datos as cd
    caso = cd.cargar_caso(nombre)
    les = caso.mascara_ref
    r = respuestas_pelos(caso.imagen)
    base = pelos_desde_respuestas(r)["pelos"]
    verdad = cd.cargar_mascara_pelos(nombre)
    filas = []

    def medir(det, clave):
        f = {"nombre": nombre, "variante": clave, **medidas_pelos_lesion(det, les)}
        if verdad is not None:          # píxel a píxel, con 2 px de tolerancia
            dd, vd = ndi.binary_dilation(det, iterations=2), ndi.binary_dilation(verdad, iterations=2)
            f.update(verdad_lesion=int((verdad & les).sum()), acierto_lesion=int((dd & verdad & les).sum()),
                     verdad_piel=int((verdad & ~les).sum()), acierto_piel=int((dd & verdad & ~les).sum()),
                     marcado=int(det.sum()), marcado_ok=int((det & vd).sum()))
        filas.append(f)

    medir(base, "actual")
    for clave, (L, b, a, e) in _variantes_rectas().items():
        medir(base | pelos_rectas_extra(r, L, b, a, e), clave)
    return filas


def correr_grilla_rectas(nombres, procesos=3):
    """Corre _rectas_una_imagen() en paralelo. Sale: DataFrame largo (nombre, variante, medidas)."""
    import multiprocessing as mp
    import pandas as pd
    with mp.get_context("spawn").Pool(procesos) as pool:
        partes = pool.map(_rectas_una_imagen, nombres, chunksize=1)
    return pd.DataFrame([f for parte in partes for f in parte])


def _dice_rectas_una(argumentos):
    """Dice de la segmentación con el mejoramiento final, con y sin la variante de rectas."""
    nombre, (L, b, a, e) = argumentos
    from modulos.m0_carga_de_datos import carga_de_datos as cd
    from modulos.m3_segmentacion import segmentacion as seg
    caso = cd.cargar_caso(nombre)
    img = caso.imagen
    valida = mascara_vineta(img)
    r = respuestas_pelos(img, valida)
    base = pelos_desde_respuestas(r)["pelos"] & valida
    reflejos = detectar_reflejos(img, valida)

    def dice(pelos):
        return seg.dice(seg.segmentar(imagen_para_segmentar(rellenar(img, pelos | reflejos, RELLENO_ELEGIDO)), valida),
                        caso.mascara_ref)
    return {"nombre": nombre, "dice_actual": dice(base),
            "dice_rectas": dice(base | pelos_rectas_extra(r, L, b, a, e))}


def correr_dice_rectas(nombres, variante, procesos=3):
    """variante: (largo, bajo, alto, eje_min). Sale: DataFrame con una fila por imagen."""
    import multiprocessing as mp
    import pandas as pd
    with mp.get_context("spawn").Pool(procesos) as pool:
        filas = pool.map(_dice_rectas_una, [(n, variante) for n in nombres], chunksize=1)
    return pd.DataFrame(filas)
