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

Criterio para "con pelos": **PENDIENTE (A1)**, escribirlo acá antes de empezar, para que los tres
etiqueten igual (por ejemplo: al menos un pelo que cruce la lesión o su borde).

Las máscaras de pelos (`mascaras_pelos/<nombre>.png`, blanco = pelo) se dibujan en un subconjunto
de imágenes para medir la detección píxel a píxel.

## Regla de oro

Los umbrales, métodos e hiperparámetros se eligen **sólo con las 140 imágenes de entrenamiento**.
Las 60 de prueba se usan **una sola vez, al final**, para los resultados del informe.
