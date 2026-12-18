# Recuperación Colab — 2026-12-17
Migración a otra cuenta confirmada por salida de usuario: checkpoint época 25, optimizador presente, próxima época 26. No se ha confirmado aún ejecución de época 26.
Cinco ZIP en MyDrive/IA_SI: DS01_v2_metadata.zip, DS01_v2_train.zip, DS01_v2_val.zip, DS01_v2_test.zip, IA_SI_training_backup.zip.
Usar notebooks/00_restore_session.ipynb en sesión GPU nueva. Extrae únicamente 20.093 imágenes conjuntas al disco temporal y conserva checkpoints existentes en Drive. No repite auditoría SHA-256; archivos nuevos se leen mediante ZIP con CRC y se comprueba estructura. Los archivos existentes de igual tamaño se reutilizan. No ejecutar dos entrenamientos simultáneos. No publicar cuentas, pesos ni datos en Git.
Resultados intermedios: experiments/results/2026-12-17_yolo11n_epoch25.json. No son resultados de test. El nuevo script/notebook aún requiere prueba de ejecución independiente.
