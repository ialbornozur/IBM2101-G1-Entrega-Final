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
- **Tiempo estimado del código completo:** Entre 14 y 18 minutos.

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

**Adaptación de código de terceros:** En base a las fórmulas de las fuentes de Green (1990) y Reader et al. (2021), se construyeron las funciones y archivos necesarios para aplicar el método EMV y MAP-EM en los sinogramas: `_x_em`, `mlem`, `beta_desde_lambda`, `mapem`, `phi_map`, `barrido_lambda.py`, `evauacion.py`. También, se utilizaron las fórmulas de la información de la base de datos UPDET implementada en el proyecto (Xue et al., 2025).

La cita de cada una de las fuentes:
- Green, P. J. (1990). On use of the EM algorithm for penalized likelihood estimation. Journal of the Royal Statistical Society: Series B (Methodological), 52(3), 443–452. https://doi.org/10.1111/j.2517-6161.1990.tb01798.x
- Reader, A. J., Corda, G., Mehranian, A., da Costa-Luis, C., Ellis, S., & Schnabel, J. A. (2021). Deep learning for PET image reconstruction. IEEE Transactions on Radiation and Plasma Medical Sciences, 5(1), 1–25. https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9161006
- Xue, S., Wang, H., Chen, Y., Liu, F., Zhu, H., Viscione, M., Guo, R., Rominger, A., Li, B., & Shi, K. (2025). UDPET: Ultra-low dose PET imaging challenge dataset. In Medical Image Computing and Computer Assisted Intervention – MICCAI 2025 (LNCS Vol. 15972, pp. 616–623). Springer Nature Switzerland. https://doi.org/10.1007/978-3-032-05169-1_59

## Correspondencia con el informe

La última columna indica si el elemento se incluyó en el informe. Los marcados con "No" los genera el notebook, pero se omitieron por límite de páginas en el informe (se priorizaron los resultados más relevantes y representativos).

| Elemento | Parte del informe | Sección en `main.ipynb` | Archivo en `results/` | En el informe |
|---|---|---|---|:---:|
| Desempeño en prueba (SSIM y NRMSE) | Cuadro 1, sección 5 | 7 | `prueba/tabla_principal_prueba.csv` | Sí |
| SSIM y NRMSE por iteración (prueba) | Figura 1, sección 5 | 7 | `prueba/curvas_prueba.png` | Sí |
| Mapas de error, dosis 1/100 | Figura 2, sección 5 | 7 | `prueba/fig_mapas_error_prueba_1_100.png` | Sí |
| Mapas de error, dosis 1/10 | — | 7 | `prueba/fig_mapas_error_prueba_1_10.png` | No |
| Mapas de error, dosis 1/50 | — | 7 | `prueba/fig_mapas_error_prueba_1_50.png` | No |
| Baja dosis vs. dosis completa | — | 7 | `prueba/fig_ruido_ejemplo_prueba.png` | No |
| Reconstrucciones de ejemplo, dosis 1/10 | — | 7 | `prueba/fig_ejemplos_prueba_1_10.png` | No |
| Reconstrucciones de ejemplo, dosis 1/50 | — | 7 | `prueba/fig_ejemplos_prueba_1_50.png` | No |
| Reconstrucciones de ejemplo, dosis 1/100 | — | 7 | `prueba/fig_ejemplos_prueba_1_100.png` | No |
| Comparaciones pareadas (prueba) | — | 7 | `prueba/comparaciones_pareadas_prueba.csv` | No |
| Curvas de entrenamiento | — | 4 | `validacion/curvas_entrenamiento.png` | No |
| U-Net en validación (tabla) | — | 4 | `validacion/resumen_unet_validacion.csv` | No |
| Ejemplos de la U-Net | — | 4 | `validacion/ejemplos_unet_validacion.png` | No |
| Semiconvergencia del EMV | — | 5 | `validacion/semiconvergencia_gpu.png` | No |
| EMV en validación (tabla) | — | 5 | `validacion/resumen_emv_gpu.csv` | No |
| Barrido de λ (curvas) | — | 6 | `validacion/curvas_mapem_validacion.png` | No |
| Barrido de λ (tabla) | — | 6 | `validacion/resumen_mapem_validacion.csv` | No |
| Verificaciones del código | — | 3 | Salida en pantalla (`tests/`) | No |

## Protocolo

La partición es por paciente. Los hiperparámetros se fijaron **solo con validación**: época de la U-Net (78), λ = 1, 100 iteraciones de MAP-EM y las iteraciones del EMV (17, 10 y 8, que minimizan el NRMSE medio del EMV en validación). El código de la evaluación en prueba no elige ni ajusta nada. `datos.cargar_grupo` rechaza el grupo de prueba.

## Modelos entrenados

**Pesos entregados:** `assets/mejor.pt`. Corresponden a la época 78 de 80, que es la de menor NRMSE promedio en validación (109 pacientes y 3 dosis, con ruido fijo). El historial por época está en `assets/historial_entrenamiento.csv`.

**Uso:** por defecto (`ENTRENAR = False`), `main.ipynb` carga estos pesos. Con `ENTRENAR = True`, entrena la red desde cero.

### Modelo
U-Net de 4 niveles con 1.926.721 parámetros. Recibe dos canales (la FBP de baja dosis y un canal que codifica el nivel de dosis) y estima la imagen de dosis completa.

### Datos de entrenamiento
- 434 pacientes (4.340 cortes), distintos de los de validación y prueba.
- En cada lote se sortea una dosis entre 1/100 y 1/10 (distribución log-uniforme) y se genera ruido de Poisson nuevo.
- Como aumento de datos, las imágenes se voltean al azar de izquierda a derecha.

### Hiperparámetros
| Parámetro | Valor |
|---|---|
| Épocas | 80 |
| Tamaño de lote | 16 |
| Optimizador | AdamW |
| Tasa de aprendizaje inicial | 0,001, con decaimiento coseno |
| Weight decay | 0,0001 |
| Recorte de gradiente | 1,0 |
| Función de pérdida | L1 dentro de la máscara circular |
| Semilla | 0 |

El ruido y las dosis de entrenamiento son aleatorios, por lo que al reentrenar no se obtendrán exactamente los mismos pesos.

### Hardware y tiempo de entrenamiento
- **GPU:** NVIDIA T4 (Google Colab).
- **Tiempo total:** ≈ 90 segundos por época, que equivalen a ≈ 2 horas de entrenamiento.
