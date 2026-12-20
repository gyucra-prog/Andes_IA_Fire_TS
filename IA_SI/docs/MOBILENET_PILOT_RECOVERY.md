# Diagnóstico: DS01_v2 is not marked complete

El traceback ocurre antes del entrenamiento: la vista del dataset falta, o está ausente su marca `_VIEW_SUCCESS` de la restauración. La corrección no consiste en crear la marca manualmente ni eliminar la verificación.

Ejecuta en Colab, tras el git pull:

```python
from pathlib import Path
root=Path("/content/IA_SI")
d=root/"datasets/processed/DS01_v2"
for p in [d/"data.yaml",d/"_VIEW_SUCCESS",d/"train/images",d/"val/images",d/"test/images",root/"datasets/manifests/DS01_v2_decisions.json"]:
    print(p, p.exists())
```

Si faltan archivos o la marca, vuelve a ejecutar **solamente la celda de restauración** en `00_restore_session.ipynb`, no la celda de YOLO `--resume`. Los ZIP continúan en Drive; la restauración reutiliza archivos ya extraídos de igual tamaño. El script verifica las 20.093 parejas y no repite auditoría SHA-256.

El entrenamiento MobileNet requiere que `/content/IA_SI/models` sea un enlace simbólico al Drive persistente. El marcador solo documenta una restauración estructural de archivos previamente auditados: no demuestra independencia por evento ni auditó los archivos existentes durante la reanudación.

Pruebas unitarias MobileNet reportadas por el usuario: 2/2, antes de este cambio. La corrección de integridad está pendiente de ejecutarse en Colab.
