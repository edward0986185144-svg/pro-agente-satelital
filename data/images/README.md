# Coloca aquí tus imágenes etiquetadas

```
normal/   -> escenas sin minería (clase 0)
mineria/  -> escenas con minería (clase 1)
labels.csv -> etiquetas opcionales por parche (ver ../DATASET.md)
```

La cuadrícula por defecto es 4 × 4: 16 parches por imagen. Los parches de agua
se etiquetan como normales y se excluyen del análisis de minería.

Sin imágenes en estas carpetas, `train_filter.py` usa el bootstrap sintético de
`samples/`.
