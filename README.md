# Reconstrucción PET 2D de baja dosis: FBP, EMV, U-Net y MAP-EM con prior de U-Net

**IBM2101 – Imágenes Biomédicas, 2.º semestre 2026 · Proyecto final** · Integrantes: Isidora Albornoz, Elena Bascou, Mariana Ovalle, Florencia Romo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ialbornozur/IBM2101-G1-Entrega-Final/blob/entrega-final/main.ipynb)

Se comparan cuatro formas de reconstruir un corte axial de cerebro (128×128) a partir de su sinograma simulado a baja dosis (1/10, 1/50 y 1/100 de $10^7$ cuentas): **FBP** (filtro rampa), **EMV/ML-EM**, una **U-Net** que estima la imagen de dosis normal, y **MAP-EM** que usa la salida de la U-Net como prior anclando la reconstrucción a los datos. Todo se evalúa por paciente sobre el conjunto UDPET.

## Cómo ejecutar

1. Abrir `main.ipynb` con el botón *Open in Colab* (versión `entrega-final`).
2. *Entorno de ejecución → Cambiar tipo de entorno → **GPU*** (única configuración manual).
3. *Entorno de ejecución → Ejecutar todas*.

- **Entorno:** Colab gratuito, GPU (T4). **Tiempo estimado de la ejecución por defecto:** *(completar con el valor medido en una sesión nueva)*.
- **Variable `ENTRENAR`** (primera celda): `False` (por defecto) carga los pesos entregados en `assets/mejor.pt` y evalúa; `True` reentrena la U-Net con el mismo código (80 épocas; requiere descargar además el grupo de entrenamiento). La ejecución por defecto omite **solo** el entrenamiento: evalúa la U-Net, ejecuta EMV y MAP-EM y genera todas las figuras y tablas.

## Estructura del repositorio

```
main.ipynb                    notebook principal (llama a los módulos y muestra los resultados)
README.md                     este archivo
requirements.txt              dependencias
division.csv                  partición por paciente (entrenamiento / validación / prueba); solo se lee
assets/
  mejor.pt                    pesos de la U-Net que produjeron los resultados del informe (época 78)
  historial_entrenamiento.csv pérdida y NRMSE por época del entrenamiento
  A_sparse.npz                matriz del sistema A (dispersa); si falta, el código la reconstruye (unos minutos)
  data_range.json             constante SCALE de normalización
src/petld/
  init.py
  config.py                   rutas y constantes (N_FULL, RHO, dosis, semillas, fuente de los datos)
  datos.py                    descarga con verificación, lectura y partición por paciente
  operador.py                 matriz A, adjunto exacto y proyector en GPU
  ruido_fbp.py                simulación de baja dosis (Poisson) y FBP en GPU
  unet.py                     arquitectura de la U-Net
  entrenar.py                 entrenamiento, carga y evaluación de la U-Net en validación
  recon.py                    ML-EM, MAP-EM (paso M exacto), SSIM/NRMSE en GPU, línea base EMV en validación
  barrido_lambda.py           elección de λ en validación
  comparar_pareado.py         MAP-EM vs U-Net en validación (diferencias pareadas, bootstrap por pacientes)
  evaluacion.py               evaluación final en prueba (tablas, estadística, curvas)
  figuras.py                  figuras de ejemplos con imagen low-dose y mapas de error
cltests/                        verificaciones del código (datos sintéticos)
preprocesamiento/             código que generó los datos (no se ejecuta en el notebook)
results/                      figuras y tablas que genera main.ipynb
```

## Datos

- **Fuente:** UDPET (*Ultra-low-dose PET*, uEXPLORER).https://udpet-challenge.github.io (requiere Data Transfer Agreement). Los datos no se incluyen en el repositorio.
- **Cita:** Xue et al., *UDPET: Ultra-low Dose PET Imaging Challenge Dataset*, MICCAI 2025.
- **Contenido usado:** 634 pacientes × 10 cortes axiales de cerebro con su sinograma, preprocesados por el equipo con `preprocesamiento/sinograma_cerebro.py`. Partición por paciente: 434 / 109 / 91 pacientes (4340 / 1090 / 910 cortes).
- **Licencia:**- **Licencia:** datos sujetos al Data Transfer Agreement (DTA) de UDPET; no se distribuyen bajo una licencia abierta. Formulario y condiciones en https://udpet-challenge.github.io.
- **Tamaño del zip:** 667.8 MB.
- **Cómo los obtiene el _notebook_:** El _notebook_ obtiene los datos mediante una carpeta de drive con link público que contienen los datos estudiados (sinogramas de cortes de cerebro)
- **Obtención:** los sinogramas de cortes cerebrales (provenientes del conjunto UDPET) no se alojan directamente en el repositorio (acceso restringido), sino en un archivo comprimido (sinogramas_cerebro_udpet.zip, de 667.8 MB) disponible en Google Drive con permisos públicos de lectura («cualquier persona con el enlace»). Al ejecutar main.ipynb en Google Colab, el cuaderno descarga automáticamente este paquete mediante su identificador único (FILE_ID) utilizando la librería gdown (sin necesidad de montar cuentas personales de Drive ni ingresar credenciales), verifica su integridad, descomprime las particiones (PART1, PART2, PART3 y control) y las vincula al directorio de trabajo mediante enlaces simbólicos para garantizar una ejecución completamente reproducible con Run all.

## Implementación propia y paquetes usados

| Implementado por el equipo | Dónde |
|---|---|
| Matriz del sistema $A$ a partir de `radon` y su adjunto exacto $A^T$; proyector en GPU (para optimizar tiempo)| `operador.py` |
| Simulación de baja dosis (Poisson) y FBP rampa en GPU | `ruido_fbp.py` |
| ML-EM y MAP-EM con paso M exacto; $\beta=\lambda\bar s/\bar p$ | `recon.py` |
| U-Net, entrenamiento con ruido nuevo por lote | `unet.py`, `entrenar.py` |
| Métricas (SSIM y NRMSE en GPU), bootstrap por pacientes, comparaciones pareadas | `recon.py`, `evaluacion.py`, `comparar_pareado.py` |
| Figuras (incluye mapas de error) | `figuras.py` |

| Paquete | Para qué |
|---|---|
| scikit-image | `radon` / `iradon` (construir y validar $A$, FBP de referencia), `structural_similarity` (validar el SSIM en GPU) |
| PyTorch | operaciones en GPU, matrices dispersas, U-Net y entrenamiento |
| SciPy | almacenar la matriz dispersa $A$ |
| NumPy, pandas, Matplotlib | cálculo, tablas y figuras |

*(indicar si algún fragmento se adaptó de código de terceros: fuente y qué se modificó)*

## Correspondencia con el informe

| Figura / tabla del informe | Sección de `main.ipynb` | Archivo en `results/` |
|---|---|---|
| *(completar números del informe)* Baja dosis vs. dosis completa | 7 | `prueba/fig_ruido_ejemplo_prueba.png` |
| Semiconvergencia del EMV (validación) | 5 | `validacion/semiconvergencia_gpu.png`, `validacion/resumen_emv_gpu.csv` |
| Curvas de entrenamiento y U-Net en validación | 4 | `validacion/curvas_entrenamiento.png`, `validacion/resumen_unet_validacion.csv` |
| Barrido de λ (validación) | 6 | `validacion/curvas_mapem_validacion.png`, `validacion/resumen_mapem_validacion.csv`, `validacion/comparacion_pareada.csv` |
| Tabla principal (prueba) | 7 | `prueba/tabla_principal_prueba.csv` |
| Comparaciones pareadas (prueba) | 7 | `prueba/comparaciones_pareadas_prueba.csv` |
| Curvas por iteración (prueba) | 7 | `prueba/curvas_prueba.png` |
| Reconstrucciones de ejemplo | 7 | `prueba/fig_ejemplos_prueba_*.png` |
| Mapas de error | 7 | `prueba/fig_mapas_error_prueba_*.png` |
| Verificaciones del código | 3 | salida de la sección 3 / `tests/` |

## Protocolo (sin fugas)

La partición es por paciente. Los hiperparámetros se fijaron **solo con validación**: época de la U-Net (78), λ = 1, 100 iteraciones de MAP-EM y las iteraciones del EMV (17, 10 y 8, que minimizan el NRMSE medio del EMV en validación). El código de la evaluación en prueba no elige ni ajusta nada. `datos.cargar_grupo` rechaza el grupo de prueba (`tests/test_fuga.py`).

## Modelos entrenados

- **Pesos:** `assets/mejor.pt` (época 78 de 80; los mismos que produjeron los resultados del informe). Historial: `assets/historial_entrenamiento.csv`.
- **Reentrenar:** `ENTRENAR = True` en `main.ipynb`. Hiperparámetros: 80 épocas, lote 16, AdamW (lr 1e-3, weight decay 1e-4), decaimiento coseno, recorte de gradiente 1,0, pérdida L1 en la máscara, dosis log-uniforme en [1/100, 1/10] y ruido de Poisson nuevo en cada lote, volteo izquierda-derecha, semilla 0. 1.926.721 parámetros.
- **Hardware y tiempo de entrenamiento:** *(completar: GPU de Colab y duración medida; la columna `seg` del historial da el tiempo por época)*.
