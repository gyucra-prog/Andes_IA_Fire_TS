# Arquitectura
```mermaid
flowchart TD
 A[MP4 / USB / RTSP] --> B[Entrada común y timestamps]
 B --> C[YOLO smoke/fire]
 C --> D[Seguimiento y características]
 D --> E[LSTM causal]
 E --> F[Motor de decisión]
 C --> F
 G[Meteorología futura] --> H[Fusión multimodal futura]
 E --> H
 H --> F
 F --> I[Alertas y evidencia]
 F --> J[Panel y adaptador ROS 2]
```
La ruta directa YOLO permite baseline y reglas; no implica confirmación automática. Cada frame lleva source_id, timestamp, frame_id y resolución. Detecciones: clase, caja normalizada, confianza. Seguimiento: identificador, persistencia, área, centro, variación, textura/movimiento y máscara de ausencias. LSTM: secuencia causal, puntuación de evento. Alertas: ID, cámara, hora, evidencia, versión de modelo, estado y umbrales.
Gestionar desconexiones, colas acotadas, frames perdidos y datos obsoletos. En grabaciones usar tiempo del video; en directo distinguir captura, recepción y procesamiento. Meteorología: unidades, ubicación, timestamps, calidad y dirección circular (sin/cos); no bloquear evidencia visual por falta de sensores. ROS 2 desacoplado del núcleo. No inferir coordenadas geográficas a partir de cajas sin calibración.
