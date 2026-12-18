`python main.py` guarda acá `caracteristicas.csv`: una fila por imagen con todo lo medido
(Dice, A, B, C, circularidad, atributos GLCM, contrastes entre zonas) y las anotaciones del
dermatólogo. Es chica y sí se sube, así cualquiera puede trabajar en M7 sin reprocesar las imágenes.

## Del final

- `wavelet.csv`: descriptores wavelet (C1) de las 200 imágenes, calculados por ahora con la máscara manual de PH2. Se recalcula al integrar la segmentación nueva (`RECALCULAR = True` en el cuaderno de M8).
