`python main.py` guarda acá `caracteristicas.csv`: una fila por imagen con todo lo medido
(Dice, A, B, C, circularidad, atributos GLCM, contrastes entre zonas) y las anotaciones del
dermatólogo. Es chica y sí se sube, así cualquiera puede trabajar en M7 sin reprocesar las imágenes.

## Del final

- `wavelet.csv`: descriptores wavelet (C1) de las 200 imágenes, calculados por ahora con la máscara manual de PH2. Se recalcula al integrar la segmentación nueva (`RECALCULAR = True` en el cuaderno de M8).
- `m3_grilla_rw.csv` tiene la grilla del Random Walker (B1) sobre las 140 imágenes de entrenamiento, con las métricas de B2 para cada β y cada par de umbrales de semilla.
- `m3_final.csv` tiene las métricas de B2 de cada imagen con cuatro métodos (crecimiento de regiones, Random Walker, watershed y Otsu) y el Dice entre cada par de métodos. Se recalcula al integrar, poniendo `RECALCULAR = True` en `segmentacion_final.ipynb`.
- `m4_final.csv` tiene la asimetría de forma y del pigmento, la forma del borde, los superpíxeles y la fracción de cada color, calculados sobre la máscara de M3 (B3 a B7). Se recalcula al integrar, poniendo `RECALCULAR = True` en `criterios_final.ipynb`.
- `modelos_interfaz.joblib` guarda la SVM y el Random Forest que entrena la interfaz. No se sube al repositorio, y los modelos se vuelven a entrenar solos si cambia `caracteristicas.csv`.
- `m3_rw_lab.csv` tiene el Dice del Random Walker calculado sobre Lab en lugar del canal azul, que es un experimento de B1 hecho con entrenamiento.
- `m4_sigma_pigmento.csv` tiene el ΔE de la asimetría del pigmento con distintos suavizados (σ = 0, 2, 4 y 8 px), que se usa en el control de B4 sobre entrenamiento.
