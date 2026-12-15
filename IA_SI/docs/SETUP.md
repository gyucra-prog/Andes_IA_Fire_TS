# Etapa 1 — Windows y Google Colab
Windows: Git, Python 3.11 candidato, VS Code opcional. En PowerShell:
```powershell
git clone https://github.com/gyucra-prog/Andes_IA_Fire_TS.git
cd Andes_IA_Fire_TS/IA_SI
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe scripts/check_environment.py
```
Si Python 3.11 no está instalado, comprobar primero con py -0p. No es necesario activar el entorno ni cambiar la política de ejecución. Si ya existe un clon, usar git pull --ff-only en vez de clonar.
Colab: abrir notebooks/01_environment.ipynb, seleccionar GPU si está disponible y ejecutar las celdas. Colab puede usar una versión distinta de Python; registrar versiones reales. No instalar CUDA manualmente ni reemplazar PyTorch preinstalado antes de verificarlo.
Dependencias de entrenamiento pendientes de fijar tras inventario y prueba de compatibilidad. Guardar pip freeze y commit para cada experimento. Google Drive es almacenamiento candidato, no sincronización automática; no publicar credenciales ni datos privados.
