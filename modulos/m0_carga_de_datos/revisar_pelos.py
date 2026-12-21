"""A1 · Herramienta para revisar a mano la etiqueta de pelos (columna tiene_pelos).

Muestra cada imagen de PH2 con el contorno de la lesión (máscara de PH2, en celeste) y la
sugerencia del modelo de visión en el título. La persona mira la imagen y decide con el
teclado; cada respuesta se guarda al instante en datos/etiqueta_pelos.csv.

Uso, desde la carpeta del repo:

    python -m modulos.m0_carga_de_datos.revisar_pelos --iniciales DE    # su tramo (ver REPARTO)
    python -m modulos.m0_carga_de_datos.revisar_pelos --iniciales O --desde IMD400   # dentro de su tramo
    python -m modulos.m0_carga_de_datos.revisar_pelos --iniciales DE --sin-reparto    # las 200
    python -m modulos.m0_carga_de_datos.revisar_pelos --iniciales CN --todas   # también las ya revisadas
    python -m modulos.m0_carga_de_datos.revisar_pelos --iniciales DE --imagenes IMD348,IMD349   # sólo ésas

Teclas:
    s        tiene pelos
    n        no tiene pelos
    ←  o  b  volver a la imagen anterior
    →        saltear sin responder
    z        acercar / alejar (ver la imagen a tamaño completo)
    q        salir (lo respondido ya quedó guardado)

Criterio (el mismo para los tres, ver datos/LEEME.md): la imagen "tiene pelos" si al menos un
pelo cruza la lesión o toca su borde. Los pelos que quedan sólo sobre la piel, lejos de la
lesión, no cuentan.
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from modulos.m0_carga_de_datos import carga_de_datos as cd

# Matplotlib trae atajos propios en algunas de nuestras teclas (s = guardar figura, q = cerrar,
# h = vista inicial, g = grilla, flechas = zoom anterior/siguiente). Se sacan para que esas teclas
# sólo hagan lo que dice esta herramienta.
for _clave in ("keymap.save", "keymap.quit", "keymap.home", "keymap.grid", "keymap.back", "keymap.forward"):
    plt.rcParams[_clave] = []


def guardar(tabla):
    tabla.to_csv(cd.ETIQUETA_PELOS, index=False)


# Reparto de la revisión (datos/LEEME.md): con sólo --iniciales, cada uno ve su tramo y la
# herramienta se frena sola al final. --desde / --hasta lo cambian; --sin-reparto muestra las 200.
REPARTO = {"CN": ("IMD002", "IMD133"), "DE": ("IMD134", "IMD347"), "O": ("IMD348", "IMD437")}


def main():
    parser = argparse.ArgumentParser(description="Revisión manual de la etiqueta de pelos (A1)")
    parser.add_argument("--iniciales", required=True, help="CN, DE u O: quién revisa")
    parser.add_argument("--desde", default=None, help="empezar en esta imagen (p. ej. IMD200)")
    parser.add_argument("--hasta", default=None, help="terminar en esta imagen, incluida (p. ej. IMD133)")
    parser.add_argument("--sin-reparto", action="store_true", help="no limitarse al tramo de las iniciales")
    parser.add_argument("--todas", action="store_true", help="mostrar también las ya revisadas")
    parser.add_argument("--imagenes", default=None,
                        help="sólo estas imágenes, separadas por comas (aunque ya estén revisadas)")
    args = parser.parse_args()

    tabla = pd.read_csv(cd.ETIQUETA_PELOS, dtype=str, keep_default_na=False)
    if args.imagenes:
        lista = {n.strip().upper() for n in args.imagenes.split(",") if n.strip()}
        faltan = lista - set(tabla["nombre"])
        if faltan:
            print("No existen en la etiqueta:", ", ".join(sorted(faltan)))
        pendientes = [i for i in range(len(tabla)) if tabla.at[i, "nombre"] in lista]
        args.sin_reparto = True
    else:
        pendientes = [i for i in range(len(tabla)) if args.todas or tabla.at[i, "tiene_pelos"] == ""]
    desde, hasta = (None, None) if args.sin_reparto else REPARTO.get(args.iniciales.upper(), (None, None))
    desde, hasta = args.desde or desde, args.hasta or hasta
    if desde:
        pendientes = [i for i in pendientes if tabla.at[i, "nombre"] >= desde]
    if hasta:
        pendientes = [i for i in pendientes if tabla.at[i, "nombre"] <= hasta]
    print(f"Tramo: {desde or 'el principio'} a {hasta or 'el final'} · quedan {len(pendientes)} imágenes por revisar")
    if not pendientes:
        print("No quedan imágenes por revisar.")
        return
    ph2 = cd.leer_tabla_ph2()

    estado = {"pos": 0, "zoom": False}
    fig, ax = plt.subplots(figsize=(11, 8))
    fig.canvas.manager.set_window_title("A1 · etiqueta de pelos")

    def dibujar():
        i = pendientes[estado["pos"]]
        nombre = tabla.at[i, "nombre"]
        caso = cd.cargar_caso(nombre, ph2)
        ax.clear()
        ax.imshow(caso.imagen)
        ax.contour(caso.mascara_ref.astype(float), [0.5], colors="cyan", linewidths=0.8)
        ax.set_axis_off()
        actual = tabla.at[i, "tiene_pelos"] or "sin revisar"
        ax.set_title(f"{nombre}  ({estado['pos'] + 1} de {len(pendientes)})   "
                     f"sugerencia del modelo: {tabla.at[i, 'sugerencia_modelo'] or '—'}   "
                     f"etiqueta actual: {actual}\n"
                     "s = tiene pelos · n = no tiene · ← volver · → saltear · q = salir", fontsize=10)
        fig.canvas.draw_idle()

    def avanzar(paso):
        estado["pos"] = min(max(estado["pos"] + paso, 0), len(pendientes) - 1)
        dibujar()

    def tecla(evento):
        i = pendientes[estado["pos"]]
        if evento.key in ("s", "n"):
            tabla.at[i, "tiene_pelos"] = "sí" if evento.key == "s" else "no"
            tabla.at[i, "revisado_por"] = args.iniciales
            guardar(tabla)
            if estado["pos"] == len(pendientes) - 1:
                print("Terminaste las imágenes de esta tanda.")
                plt.close(fig)
                return
            avanzar(1)
        elif evento.key in ("left", "b"):
            avanzar(-1)
        elif evento.key == "right":
            avanzar(1)
        elif evento.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", tecla)
    dibujar()
    plt.show()
    revisadas = (pd.read_csv(cd.ETIQUETA_PELOS, dtype=str, keep_default_na=False)["tiene_pelos"] != "").sum()
    print(f"Guardado en {cd.ETIQUETA_PELOS}. Imágenes revisadas en total: {revisadas} de {len(tabla)}.")


if __name__ == "__main__":
    main()
