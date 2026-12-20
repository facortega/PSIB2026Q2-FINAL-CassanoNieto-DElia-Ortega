"""A1 · Herramienta para dibujar a mano la máscara de pelos de una imagen.

Sirve para medir el detector de pelos píxel a píxel (sensibilidad y precisión), no sólo por
imagen. Se dibuja en un subconjunto de imágenes de ENTRENAMIENTO con pelos (unas 10 por persona).
La máscara se guarda en datos/mascaras_pelos/<nombre>.png (blanco = pelo, negro = resto).

Uso, desde la carpeta del repo:

    python -m modulos.m0_carga_de_datos.dibujar_pelos IMD003

Mouse y teclas:
    clic izquierdo y arrastrar    pintar pelo (amarillo)
    clic derecho y arrastrar      borrar
    + / -                         pincel más grueso / más fino (empieza en 3 px de radio)
    h                             mostrar / ocultar lo pintado, para ver el pelo debajo
    g                             guardar
    q                             salir (pregunta si hay cambios sin guardar)

Para que la máscara sirva de referencia, conviene pintar cada pelo entero con un pincel apenas
más ancho que el pelo, y usar el zoom de la ventana (la lupa de la barra de herramientas) en los
pelos finos. No hace falta ser perfecto en el borde: al comparar con el detector se toleran
2 píxeles de diferencia.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from skimage import io

from modulos.m0_carga_de_datos import carga_de_datos as cd

RADIO_INICIAL = 3
COLOR_PINTADO = (1.0, 0.85, 0.0, 0.55)

# Matplotlib trae atajos propios en algunas de nuestras teclas (s = guardar figura, q = cerrar,
# h = vista inicial, g = grilla, flechas = zoom anterior/siguiente). Se sacan para que esas teclas
# sólo hagan lo que dice esta herramienta.
for _clave in ("keymap.save", "keymap.quit", "keymap.home", "keymap.grid", "keymap.back", "keymap.forward"):
    plt.rcParams[_clave] = []


def pintar_trazo(mascara, desde, hasta, radio, valor=True):
    """Pinta (o borra) en `mascara` un trazo de discos de `radio` px entre dos puntos (fila, col).

    Se separa de la parte gráfica para poder probarla sin ventana.
    """
    alto, ancho = mascara.shape
    largo = max(int(np.hypot(hasta[0] - desde[0], hasta[1] - desde[1])), 1)
    f, c = np.ogrid[-radio:radio + 1, -radio:radio + 1]
    disco = f ** 2 + c ** 2 <= radio ** 2
    for t in np.linspace(0, 1, largo + 1):
        cf = int(round(desde[0] + t * (hasta[0] - desde[0])))
        cc = int(round(desde[1] + t * (hasta[1] - desde[1])))
        f0, f1 = max(cf - radio, 0), min(cf + radio + 1, alto)
        c0, c1 = max(cc - radio, 0), min(cc + radio + 1, ancho)
        if f0 >= f1 or c0 >= c1:
            continue
        sub = disco[f0 - (cf - radio):f1 - (cf - radio), c0 - (cc - radio):c1 - (cc - radio)]
        mascara[f0:f1, c0:c1][sub] = valor
    return mascara


def main():
    parser = argparse.ArgumentParser(description="Dibujar la máscara de pelos de una imagen (A1)")
    parser.add_argument("nombre", help="imagen de PH2, p. ej. IMD003")
    args = parser.parse_args()

    caso = cd.cargar_caso(args.nombre)
    previa = cd.cargar_mascara_pelos(args.nombre)
    mascara = previa.copy() if previa is not None else np.zeros(caso.imagen.shape[:2], bool)
    estado = {"radio": RADIO_INICIAL, "boton": None, "ultimo": None, "visible": True, "cambios": False}

    fig, ax = plt.subplots(figsize=(12, 9))
    fig.canvas.manager.set_window_title(f"A1 · máscara de pelos · {args.nombre}")
    ax.imshow(caso.imagen)
    capa = np.zeros((*mascara.shape, 4))
    vista = ax.imshow(capa)
    ax.set_axis_off()

    def refrescar():
        capa[:] = 0
        if estado["visible"]:
            capa[mascara] = COLOR_PINTADO
        vista.set_data(capa)
        guardado = "" if not estado["cambios"] else "   (sin guardar)"
        ax.set_title(f"{args.nombre}   pincel {estado['radio']} px{guardado}\n"
                     "izq = pintar · der = borrar · +/- pincel · h = ocultar · g = guardar · q = salir",
                     fontsize=10)
        fig.canvas.draw_idle()

    def punto(evento):
        return int(round(evento.ydata)), int(round(evento.xdata))

    def apretar(evento):
        if evento.inaxes != ax or fig.canvas.toolbar.mode:       # no pintar con la lupa activa
            return
        estado["boton"], estado["ultimo"] = evento.button, punto(evento)
        mover(evento)

    def mover(evento):
        if estado["boton"] not in (1, 3) or evento.inaxes != ax:
            return
        p = punto(evento)
        pintar_trazo(mascara, estado["ultimo"], p, estado["radio"], valor=estado["boton"] == 1)
        estado["ultimo"], estado["cambios"] = p, True
        refrescar()

    def soltar(_evento):
        estado["boton"] = None

    def guardar():
        cd.CARPETA_MASCARAS_PELOS.mkdir(parents=True, exist_ok=True)
        io.imsave(cd.CARPETA_MASCARAS_PELOS / f"{args.nombre}.png", (mascara * 255).astype(np.uint8),
                  check_contrast=False)
        estado["cambios"] = False
        print(f"Guardada: datos/mascaras_pelos/{args.nombre}.png ({mascara.mean():.1%} de la imagen es pelo)")

    def tecla(evento):
        if evento.key in ("+", "="):
            estado["radio"] += 1
        elif evento.key == "-":
            estado["radio"] = max(estado["radio"] - 1, 1)
        elif evento.key == "h":
            estado["visible"] = not estado["visible"]
        elif evento.key == "g":
            guardar()
        elif evento.key == "q":
            if estado["cambios"] and input("Hay cambios sin guardar. ¿Guardar? (s/n) ").strip().lower() == "s":
                guardar()
            plt.close(fig)
            return
        refrescar()

    fig.canvas.mpl_connect("button_press_event", apretar)
    fig.canvas.mpl_connect("motion_notify_event", mover)
    fig.canvas.mpl_connect("button_release_event", soltar)
    fig.canvas.mpl_connect("key_press_event", tecla)
    refrescar()
    plt.show()


if __name__ == "__main__":
    main()
