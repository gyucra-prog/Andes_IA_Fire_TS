# Registro experimental de detectores

## Datos y protocolo
DS01_v2 conjunto: 13.907 train, 3.061 val, 3.125 test. Clases 0 smoke y 1 fire. Test reservado. La independencia por evento no está demostrada; no interpretar las métricas como generalización a incendios independientes.

## Piloto YOLO11n — 16 diciembre 2026
Fuente: salida de consola Colab aportada por el usuario. Una época, 278 imágenes de entrenamiento, validación completa. GPU Tesla T4, AMP correcto, cero imágenes corruptas en las particiones escaneadas.

| Clase | Precisión | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Global | 0.0115 | 0.0497 | 0.00162 | 0.000519 |
| smoke | 0.00272 | 0.0782 | 0.000962 | 0.000308 |
| fire | 0.0202 | 0.0212 | 0.00229 | 0.00073 |

Parámetros de entrenamiento: 2.590.230; 6,5 GFLOPs reportados. Inferencia 3,2 ms/imagen, preprocesamiento 0,2 ms, posprocesamiento 3,7 ms. No equivalen a latencia extremo a extremo de video. El piloto no demuestra calidad predictiva ni sobreajuste.

## Entrenamiento completo configurado
YOLO11n/s/m: 100 épocas máximas, batch 8, 640 px, AdamW, lr0 0.001, lrf 0.01, weight decay 0.0005, coseno, warmup 3, paciencia 20, AMP, semilla 42, checkpoints cada 5 épocas. Los YAML existentes son la fuente de configuración. Dropout no se ha incorporado como regularización efectiva del detector YOLO.

## Comparación pendiente
SSDLite MobileNetV3-Large (320 px) y EfficientDet-D0 (512 px) son propuestas, no implementaciones verificadas. No hay métricas medidas para estos modelos ni para YOLO11s/m. Comparar con las mismas particiones, evaluador común, umbrales elegidos en validación y presupuesto documentado. Registrar diferencias de resolución y preentrenamiento. Evaluar falsas alarmas por hora y tiempo de detección en videos independientes cuando estén disponibles.

## Persistencia
Dataset temporal en Colab; modelos y experimentos persistentes en Drive mediante enlaces simbólicos configurados por el usuario. No guardar pesos ni datasets en Git. No se ha confirmado el resultado del entrenamiento completo.

## Resultado completo YOLO11n — 2026-12-18
100 épocas completadas, reanudación desde 26 confirmada. Best.pt en validación: P 0.746, R 0.661, mAP50 0.721, mAP50-95 0.428. Humo mAP50 0.804, fuego 0.638. Inferencia 3.4 ms/imagen; no FPS de video medidos. Test reservado. Optimizador eliminado de checkpoints finales por Ultralytics. Una etiqueta duplicada eliminada por el cargador; cero imágenes corruptas en train/val. Consultar results/2026-12-18_yolo11n_final.json. No ampliar entrenamiento sin protocolo nuevo.
