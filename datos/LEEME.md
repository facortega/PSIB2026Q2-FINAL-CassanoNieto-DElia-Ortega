# Datos

## PH2 (no se sube)

La base **PH2** (Mendonça et al., 2013) **no se sube al repositorio**. Cada integrante la
descarga una vez y la descomprime acá:

```
datos/
├── PH2Dataset/                  <- NO se sube (.gitignore)
│   ├── PH2 Dataset images/IMDxxx/...
│   └── PH2_dataset.txt
├── particion.csv                <- SÍ se sube: la MISMA partición de la cursada (no se toca)
├── etiqueta_pelos.csv           <- SÍ se sube: etiqueta manual de pelos (A1)
├── mascaras_pelos/              <- SÍ se sube: máscaras de pelos dibujadas a mano (A1, subconjunto)
├── anotaciones_rojo/            <- de la cursada (zonas rojas revisadas a mano, M4)
└── derm7pt/                     <- NO se sube: validación externa (máxima, A7)
```

## Etiqueta manual de pelos (A1)

`etiqueta_pelos.csv` tiene una fila por imagen con las columnas:

| Columna | Qué va |
|---|---|
| `nombre`, `conjunto` | ya completas |
| `sugerencia_modelo` | `sí` / `no`: lo que sugirió el modelo de visión en la primera pasada (opcional) |
| `tiene_pelos` | `sí` / `no`: **la etiqueta que cuenta**, puesta por una persona |
| `revisado_por` | iniciales de quien revisó (CN, DE u O) |

### Criterio para "con pelos"

Una imagen **tiene pelos** si **al menos un pelo cruza la lesión o toca su borde** (el contorno
celeste que muestra la herramienta, que es la máscara de PH2). Los pelos que quedan sólo sobre la
piel, lejos de la lesión, **no cuentan**, porque no cambian ni la segmentación ni lo que se mide
adentro de la lesión. Un pelo fino y claro cuenta igual que uno grueso y oscuro. Las estrías
blancas, las burbujas del gel y las marcas de la piel no son pelos. Ante la duda, se acerca la
imagen (tecla `z` o la lupa) y se decide mirando si la línea es continua y sigue de un lado al
otro, como un pelo, o si forma parte del dibujo del lunar.

### Cómo se completa

1. **Primera pasada (ya hecha).** Un modelo de visión miró las 200 imágenes con el contorno de la
   lesión dibujado y aplicó el criterio de arriba. Su respuesta está en `sugerencia_modelo`
   (73 con pelos: 47 de entrenamiento y 26 de prueba). Es sólo una ayuda.
2. **Revisión a mano (falta).** Cada integrante revisa su tercio con
   ```bash
   python -m modulos.m0_carga_de_datos.revisar_pelos --iniciales DE    # CN, DE u O
   ```
   que muestra la imagen y la sugerencia, y guarda `tiene_pelos` y `revisado_por` con las teclas
   `s` y `n`. Reparto sugerido por orden de nombre: CN de IMD002 a IMD133, DE de IMD134 a IMD347 y
   O de IMD348 a IMD437 (67, 67 y 66). Las dudas se resuelven entre los tres.
3. **Máscaras de pelos.** Cada uno dibuja unas 10 imágenes de entrenamiento con pelos con
   ```bash
   python -m modulos.m0_carga_de_datos.dibujar_pelos IMD003
   ```
   Conviene elegir imágenes variadas: pelos gruesos y finos, oscuros y claros, sobre lesiones con
   red de pigmento marcada (donde el detector se puede confundir).

Mientras falta la revisión, el cuaderno del frente A usa `leer_etiqueta_pelos(provisoria=True)`,
que completa con la sugerencia del modelo las filas sin revisar. **Los resultados que van al
informe se recalculan con la etiqueta revisada** (`provisoria=False`).

## Regla de oro

Los umbrales, métodos e hiperparámetros se eligen **sólo con las 140 imágenes de entrenamiento**.
Las 60 de prueba se usan **una sola vez, al final**, para los resultados del informe.
