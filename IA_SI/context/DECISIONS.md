# Registro de decisiones
2026-12-15 — Propuesta inicial: detector YOLO de dos clases smoke/fire; versión y tamaño pendientes de benchmark. Seguimiento IoU/ByteTrack como candidatos; humo deformable requiere evaluación. LSTM unidireccional causal; ventanas candidatas 2/5/10 s. Comparar reglas y clasificador clásico. Meteorología desacoplada con fusión posterior y manejo de ausencia de sensores. ROS 2 mediante adaptador. Python como lenguaje candidato; hardware, dependencias, licencias y umbrales pendientes. Decisiones técnicas propuestas, revisables mediante experimentos.

2026-12-15 — Windows y Google Colab confirmados por usuario. Python 3.11 local y Google Drive propuestos; versiones finales pendientes de inventario. No fijar CUDA ni dependencias antes de comprobar compatibilidad.

2026-12-15 — Propuesta provisional: PyTorch CPU en Windows, entrenamiento GPU en Colab sujeto a inventario. No fijar versiones hasta comprobar instalación y compatibilidad. Ausencia de nvidia-smi no confirma ausencia de GPU.

2026-12-15 — CPU Windows y CUDA Colab confirmados por diagnóstico aportado. Mantener registros de dependencias separados; YOLO11n candidato únicamente para prueba de infraestructura, no selección definitiva.
