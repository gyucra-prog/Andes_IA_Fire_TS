# Progreso
Actualización: 2026-12-15
- [x] Definición inicial del problema, objetivos e hipótesis.
- [x] Diseño documental de arquitectura y protocolo experimental.
- [x] Inicialización del repositorio y estructura IA_SI.
- [ ] Inventario de hardware y entorno reproducible.
- [ ] Dataset, licencias, anotaciones y particiones.
- [ ] E0: entrenamiento y evaluación YOLO.
- [ ] E1: persistencia temporal por reglas.
- [ ] E2: seguimiento + LSTM causal.
- [ ] E3: clasificador clásico temporal.
- [ ] Validación MP4, USB y RTSP.
- [ ] E4: fusión meteorológica.
- [ ] Adaptador ROS 2 Jazzy.
No hay modelos entrenados, pruebas ejecutadas ni métricas propias. Próximo hito: protocolo de dataset e inventario de recursos.
## Registro de trabajo
2026-12-15: inicialización documental. Bloqueos: hardware, fuentes de datos, licencias y criterios cuantitativos de aceptación sin definir.

2026-12-15: usuario define Windows y Google Colab. Etapa 1 iniciada: guía, script de inventario, notebook y plantilla/protocolo de dataset creados. Pendiente ejecutar en ambos entornos y obtener fuentes autorizadas; sin pruebas ejecutadas.

2026-12-15: diagnóstico Windows aportado por usuario: Python 3.11.9 AMD64, Windows build 26300, AMD 8 CPU lógicas, 375.39 GiB libres; paquetes ML ausentes, nvidia-smi no localizado. RAM y GPU pendientes. Colab reporta returncode=0 del script, sin JSON de inventario visible. Instalación y validación pendientes.

2026-12-15: inventario Windows y Colab recibido; paquetes principales Windows instalados, CUDA T4 disponible en Colab. Añadido HARDWARE.md y prueba sintética de inferencia. Pendiente pip check, inventario completo Colab, ejecución de prueba y congelación de dependencias. Sin resultados de inferencia todavía.

2026-12-15: usuario reporta prueba sintética YOLO11n CPU exitosa en Windows (mediana 64.1104 ms, P95 162.2875 ms) y Colab (129.8680 ms, P95 134.7183 ms), 10 iteraciones cada una. Resultados registrados en experiments/results/2026-12-15_cpu_smoke.json. GPU pendiente; no es evaluación de incendios ni FPS operacional. pip check y congelación pendientes de evidencia.
