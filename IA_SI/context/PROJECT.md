# Contexto científico
## Objetivo general
Diseñar e implementar un sistema híbrido de visión artificial para detectar y localizar humo y fuego forestal, analizar su evolución temporal y generar alertas tempranas.
## Objetivos específicos
1. Construir dataset de imágenes y videos.
2. Entrenar detector YOLO de humo y fuego.
3. Implementar seguimiento y extracción temporal.
4. Desarrollar LSTM.
5. Comparar con detector convencional.
6. Evaluar precisión, falsas alarmas, velocidad y tiempo de detección.
7. Soportar archivos grabados, USB y RTSP.
8. Preparar integración ROS 2 Jazzy.
## Pregunta
¿Una arquitectura híbrida de detección de objetos y aprendizaje temporal detecta incendios forestales más temprano y con menos falsas alarmas que un detector convencional?
## Hipótesis pendientes
H1: YOLO localiza humo y fuego. H2: LSTM mejora discriminación temporal. H3: información temporal reduce falsas alarmas. H4: latencia compatible con vigilancia en tiempo real.
## Alcance
Primera fase: detección visual y alertas, no predicción de ignición. Segunda fase: temperatura, humedad, velocidad y dirección del viento; fusión multimodal. Predicción de riesgo y propagación son tareas distintas.
