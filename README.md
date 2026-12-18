# Clasificación de lesiones dermatoscópicas sospechosas con aprendizaje automático

**Examen final — 16.63 Procesamiento de Señales e Imágenes Biomédicas · ITBA · 2026Q2 · Grupo 2**
Cassano Nieto, Facundo Tomás · D'Elía, Lucas Valentín · Ortega, Facundo

Continuación del trabajo práctico de imágenes de la cursada. El algoritmo mejora la imagen
dermatoscópica (base PH2), segmenta la lesión, extrae descriptores clínicos (regla ABCD con
asimetría del pigmento y forma del borde), de textura (GLCM, wavelet, red de pigmento) y de
zonas, y clasifica la lesión como sospechosa o no con **dos modelos de aprendizaje automático**
(SVM y Random Forest), comparándolos con el puntaje dermatoscópico total (TDS).

> **Fechas**
> - Tema aprobado por mail **al menos 7 días antes** del final (todos en copia).
> - **Entrega por mail al menos 24 h antes** del horario del final en el SGA (si no, la nota máxima es 8).
> - Defensa: **20 minutos como máximo** + 5 de preguntas, con los tres.
> - Fecha del final: **_completar_**

---

## Instalación y ejecución

Requiere Python 3.10 o posterior.

```bash
git clone <link del repositorio>
cd PSIB2026Q2-FINAL-CassanoNieto-DElia-Ortega
python -m venv .venv
source .venv/bin/activate            # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Descargar la base **PH2** y dejarla en `datos/PH2Dataset/` (ver [`datos/LEEME.md`](datos/LEEME.md)).
2. Correr:

```bash
python main.py --revisar     # estado de los módulos de la cursada y de cada tarea nueva
python main.py               # además procesa las 200 imágenes y arma la tabla de características
python main.py --rehacer     # vuelve a procesar aunque ya exista la tabla
```

3. Los modelos se entrenan y evalúan en `modulos/m8_modelos/modelos.ipynb`.

## Qué hay en el repositorio

```
PSIB2026Q2-FINAL-CassanoNieto-DElia-Ortega/
├── main.py                       verifica todo, procesa las imágenes y arma la tabla
├── requirements.txt
├── consignas/                    consigna del final, anteproyecto, división de tareas (y cursada/)
├── modulos/
│   ├── m0_carga_de_datos/        PH2, partición, ETIQUETA DE PELOS (A1)
│   ├── m1_mejoramiento/          viñeta, pelos, relleno, reflejos, suavizado (frente A)
│   │   └── mejoramiento_final.ipynb
│   ├── m2_compresion/            de la cursada (fuera del alcance del final)
│   ├── m3_segmentacion/          crecimiento de regiones, Random Walker, métricas (frente B)
│   │   └── segmentacion_final.ipynb
│   ├── m4_criterios_abc/         A, B, C, asimetría del pigmento, forma, superpíxeles (frente B)
│   │   └── criterios_final.ipynb
│   ├── m5_textura_criterio_d/    GLCM, D por estructuras, WAVELET, red de pigmento (frente C)
│   ├── m6_zonas_y_mapas/         zonas de la lesión (frente C)
│   ├── m7_clasificacion_resultados/  TDS, métricas, bootstrap (frente C)
│   ├── m8_modelos/               NUEVO: selección, PCA, SVM, Random Forest (frente C)
│   │   ├── modelos.py
│   │   └── modelos.ipynb
│   └── herramientas/
│       ├── procesamiento_completo.py   corre todo en orden y arma la tabla (incluye lo nuevo)
│       ├── verificacion.py             módulos de la cursada
│       ├── verificacion_final.py       NUEVO: una prueba por tarea del final
│       ├── lesion_de_prueba.py         lesiones inventadas para probar sin PH2
│       └── graficos.py
├── interfaz/app.py               interfaz gráfica (B8 la actualiza)
├── datos/                        PH2 (no se sube), partición, etiqueta y máscaras de pelos
├── resultados/                   caracteristicas.csv (cursada) y wavelet.csv
├── informe/                      informe del final en LaTeX (Overleaf)
│   ├── informe.tex · secciones/ · referencias.bib · figuras/ · tablas/
│   └── cursada/                  informe de la cursada, como referencia para reescribir
└── presentacion/
```

En cada `.py`, lo nuevo del final está **al final del archivo**, bajo un título `FINAL (frente X)`.
Lo de la cursada no se tocó: sigue funcionando y sirve de referencia para las comparaciones.

## La consigna y dónde se cubre

| Obligatorio | Dónde |
|---|---|
| 1. Mejoramiento de imágenes | M1: viñeta, pelos (top-hat + crestas), relleno, reflejos, suavizado |
| 2. Algoritmos vistos en la materia | M3, M4, M5, M6: segmentación, morfología, criterios ABC, GLCM, zonas |
| 3. Técnica novedosa | Wavelet (M5), filtro de crestas (M1), Random Walker (M3), maskSLIC (M4), PCA (M8) |
| 4. Dos modelos de AA | M8: SVM RBF y Random Forest |
| Informe: estado del arte, problemática, objetivos y diseño, desarrollo, resultados, conclusión | `informe/secciones/01` a `06` |

## División del trabajo

### Frente A — Mejoramiento (M0, M1) · rama `frente-a`

| Tarea | Función / archivo | Cuaderno |
|---|---|---|
| A1 Etiqueta manual de pelos | `datos/etiqueta_pelos.csv`, `leer_etiqueta_pelos()`, `cargar_mascara_pelos()` | `mejoramiento_final.ipynb` §1 |
| A2 Pelos: top-hat + crestas | `filtro_crestas()` (**compartida con C2**), `detectar_pelos_crestas()` | §2 |
| A3 Métodos de relleno | `rellenar(img, mascara, metodo)` | §3 |
| A4 Reflejos y burbujas | `detectar_reflejos()` | §4 |
| A5 Suavizado | `suavizar(img, metodo)` | §5 |
| A6 Hipótesis 1 | — | §6 |
| A7 Máxima: derm7pt, ResNet-50 | `cargar_derm7pt()` | §7 |

### Frente B — Segmentación, forma y color (M3, M4, interfaz) · rama `frente-b`

| Tarea | Función / archivo | Cuaderno |
|---|---|---|
| B1 Random Walker | `segmentar_random_walker()` | `segmentacion_final.ipynb` §1 |
| B2 Métricas además del Dice | `metricas_segmentacion()`, `dice_entre_metodos()` | §2 |
| B3 Asimetría del pigmento | `asimetria_pigmento()` | `criterios_final.ipynb` §1 |
| B4 Hipótesis 4 | — | §2 |
| B5 Forma del borde | `forma_del_borde()` | §3 |
| B6 Superpíxeles | `superpixeles_color()` | §4 |
| B7 Sensibilidad a umbrales | — | §5 |
| B8 Interfaz | `interfaz/app.py` | — |

### Frente C — Textura y clasificación (M5 a M8) · rama `frente-c`

| Tarea | Función / archivo | Estado |
|---|---|---|
| C1 Wavelet | `atributos_wavelet()` en M5 | **hecho** (con la máscara manual; se recalcula al integrar) |
| C2 Red de pigmento | `red_pigmento_crestas()` en M5 | **hecho** (con la máscara manual; se recalcula al integrar) |
| C3 Correlación vs. PCA | `FiltroCorrelacion`, `armar_pipeline()` en M8 | **hecho**, se repite con la tabla final |
| C4 SVM y Random Forest | `entrenar()` en M8 | **hecho**, se reentrena con la tabla final |
| C5–C7 Evaluación, hipótesis 2 y 3, importancia | `evaluar_en_prueba()`, `importancia()` en M8 | programado; corrida final pendiente |
| C8 Máxima: tres clases | — | sólo si sobra tiempo |

Cada frente programa su parte, la evalúa, escribe sus secciones del informe (marcadas con
`\frente{A}`, `\frente{B}` o `\frente{C}`) y presenta sus diapositivas.

## Cómo saber qué falta: `python main.py --revisar`

```
1. Estado de los módulos (base de la cursada)
  M0 Carga de datos         LISTO
  ...
   Tareas nuevas del final
  A1 Etiqueta de pelos            FALTA   A1: falta programar leer_etiqueta_pelos()
  A2 Filtro de crestas            LISTO
  B1 Random Walker                FALTA   B1: falta programar segmentar_random_walker()
  C1 Wavelet                      LISTO
  ...
```

Cada tarea tiene una prueba con **lesiones inventadas** (`verificacion_final.py`): se puede
verificar sin PH2 y sin esperar a los otros frentes. `LISTO` = cumple lo acordado;
`FALTA` = sin programar; `ERROR` = programado pero no cumple (el mensaje dice qué).
Antes de abrir un Pull Request, tu tarea tiene que estar en `LISTO`.

## Lo que cada función recibe y devuelve

Si alguien necesita cambiar una firma, lo avisa al grupo primero.

| Función | Devuelve |
|---|---|
| `filtro_crestas(gris, sigmas, oscuras)` | array float del tamaño de la imagen (**la usan A2 y C2**) |
| `detectar_pelos_crestas(img)` / `detectar_reflejos(img)` | máscara bool |
| `rellenar(img, mascara, metodo)` | imagen RGB [0, 1]; sólo cambian los píxeles de la máscara |
| `segmentar_random_walker(img, valida)` | máscara bool, una región sin huecos |
| `metricas_segmentacion(auto, ref)` | dict: `dice`, `sensibilidad`, `especificidad`, `hd95` |
| `asimetria_pigmento(img, mascara)` | dict: `delta_e_mayor/menor`, `dist_hist_mayor/menor`, `corrimiento_centroide` |
| `forma_del_borde(mascara)` | dict: `solidez`, `dimension_fractal`, `fourier_1..10` |
| `superpixeles_color(img, mascara)` | dict: `n_distintos`, `variacion_color` |
| `atributos_wavelet(gris, mascara)` | dict con 18 valores |
| `red_pigmento_crestas(gris, mascara)` | dict: `respuesta_media`, `fraccion_red` |

**Integración.** `herramientas/procesamiento_completo.py` llama solo a los descriptores nuevos
(`DESCRIPTORES_FINAL`) y los agrega a la tabla con un prefijo (`wav_`, `red_`, `asim_`, `forma_`,
`sp_`). Si una función todavía no está programada, se saltea: la tabla se arma igual. M8 toma
automáticamente todas las columnas numéricas que no sean del dermatólogo.

**Regla de oro:** todo se elige con las **140 de entrenamiento**. Las 60 de prueba se usan **una
sola vez**, en la corrida final. La partición de la cursada (`datos/particion.csv`) no se toca.

## Orden de trabajo

1. **Arranque:** etiquetado de pelos repartido entre los tres; una rama por frente.
2. **Desarrollo por frente:** A2–A5, B1–B3 y B5–B6, C1–C4. B y C pueden usar la máscara manual
   de PH2 y la tabla de la cursada para no esperar.
3. **Integración:** se cierran mejoramiento y segmentación, se regenera la tabla
   (`python main.py --rehacer`) y se reentrenan los modelos.
4. **Corrida final sobre prueba**, una sola vez: A6, B4, B7, C5–C7. Después no se cambia nada.
5. **Máxima** (A7, C8), sólo si lo anterior está terminado.
6. **Informe y presentación:** redacción, revisión cruzada, ensayo cronometrado.
7. **Entrega.**

## Cómo trabajar con Git

La consigna evalúa la participación de cada uno: **cada integrante sube su trabajo desde su cuenta**,
con commits chicos y frecuentes.

```bash
git switch main && git pull origin main
git switch -c frente-c                 # frente-a / frente-b / frente-c
git add modulos/m8_modelos/modelos.py
git commit -m "C4: búsqueda en grilla con validación cruzada"
git push -u origin frente-c
```

- Pull Request hacia `main` cuando una tarea esté en `LISTO`; lo revisa otro integrante.
- Cada uno toca **sólo sus archivos y sus secciones del informe**. Lo nuevo de cada `.py` va al
  final, bajo `FINAL (frente X)`, así no se pisan.
- Antes del Pull Request: `git pull origin main`.

## Informe

- LaTeX en `informe/` (subir la carpeta entera a Overleaf y compilar `informe.tex` con biber).
- **Formato de la consigna:** Times New Roman 11 pt, interlineado 1,15, márgenes de 2,5 cm;
  **máximo 10 páginas** sin carátula, índice ni referencias; anexo de hasta 3.
- **Tiene que ser un informe nuevo y completo**, con lo de la cursada y lo nuevo en un solo hilo,
  **no una lista de cambios**. El de la cursada está en `informe/cursada/` como referencia.
- Lo que falta aparece en rojo con `\pendiente{...}` y quién lo escribe en azul con `\frente{X}`.
  Para la entrega, `\borradorfalse`.
- Las referencias nuevas de `referencias.bib` hay que **revisarlas contra la fuente**.

## Entrega

- [ ] `\borradorfalse`, sin `[PENDIENTE]`, ≤ 10 páginas + anexo ≤ 3
- [ ] PDF: `PSIB2026Q2-FINAL-CassanoNieto DElia Ortega.pdf`
- [ ] El informe detalla qué contiene cada archivo de Python (tabla del anexo)
- [ ] Presentación (también en `presentacion/`)
- [ ] Código `.py` y `.ipynb` (link al repositorio, con acceso para los docentes si es privado)
- [ ] Mail a **los cuatro docentes**, **al menos 24 h antes**, con: integrantes, tema, fecha de
      defensa en la que se inscribieron y **descripción de cada archivo adjunto**
