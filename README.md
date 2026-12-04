# BlackjackFinal

Sistema inteligente de Blackjack desarrollado para la materia
de Sistemas Inteligentes de Ingeniería en Sistemas Computacionales.

El proyecto integra visión artificial, reconocimiento de cartas
mediante una red neuronal convolucional propia, razonamiento lógico,
identificación NFC y comunicación con sistemas embebidos.

## Objetivo

Desarrollar un sistema interactivo de Blackjack con cartas físicas,
capaz de reconocer las manos, administrar turnos, calcular puntuaciones
y recomendar decisiones mediante un sistema inteligente.

## Tecnologías

- Python 3.12
- OpenCV
- NumPy
- PyTorch
- Torchvision
- Pillow
- SWI-Prolog
- NFC ACR122U mediante PC/SC y Pyscard
- ESP32-S3

## Visión artificial

El sistema utiliza procesamiento clásico de imágenes para detectar
cartas y extraer sus índices, seguido de una CNN entrenada desde cero.

No se utilizaron modelos preentrenados ni APIs externas para el
reconocimiento de cartas.

### Resultados de la CNN definitiva

| Indicador | Resultado |
|---|---:|
| Clases | 52 |
| Imágenes propias | 1560 |
| Imágenes por clase | 30 |
| Capturas completas | 144 |
| Sesiones de captura | 43 |
| Parámetros entrenables | 235588 |
| Épocas de entrenamiento | 100 |
| Mejor época | 94 |
| TRAIN | 1035 imágenes |
| VAL | 234 imágenes |
| TEST | 291 imágenes |
| Accuracy TRAIN sin aumento de datos | 100% |
| Accuracy VAL | 100% |
| Accuracy TEST | 100% |
| Modelo de inferencia | 933.58 KiB |
| Resolución de cámara | 1280 x 720 |
| Procesamiento | CPU |

### Estabilidad temporal

| Prueba | Cartas | Accuracy temporal | FPS |
|---|---:|---:|---:|
| TEMP52-01 | 17 | 89.74% | 20.55 |
| TEMP52-01B | 17 | 100% | 20.56 |

TEMP52-01 presentó una incidencia geométrica en la detección
de cartas solapadas.

TEMP52-01B obtuvo 10489 reconocimientos correctos durante
617 fotogramas después de ajustar la separación física
de las cartas, sin modificar el detector ni la CNN.

Los resultados corresponden a las condiciones evaluadas
y no garantizan una precisión universal del 100%.

## Reglas del prototipo definitivo

- De uno a tres jugadores.
- Una baraja de 52 cartas.
- Dos cartas iniciales por participante.
- Máximo de cuatro cartas por jugador.
- Máximo de cinco cartas para el dealer.
- Los ases pueden valer 1 u 11.
- Las figuras J, Q y K valen 10.
- Los jugadores pueden pedir carta o plantarse.
- Una puntuación superior a 21 implica derrota.
- El dealer se planta desde 17, incluyendo 17 blando.
- La segunda carta del dealer permanece oculta hasta su revelación.

Los límites de cartas son adaptaciones del prototipo
debido a las restricciones físicas del montaje.

## Estructura

    BlackjackFinal/
    ├── assets/
    ├── config/
    ├── data/
    ├── dataset/
    ├── docs/
    ├── firmware/
    ├── models/
    ├── reference/
    ├── src/
    │   ├── audio/
    │   ├── blackjack/
    │   ├── communication/
    │   ├── expert/
    │   ├── interface/
    │   ├── nfc/
    │   └── vision/
    └── tests/

## Instalación en Linux

Se requiere Python 3.12.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## Instalación en Windows

    py -3.12 -m venv .venv
    .venv\Scripts\activate.bat
    python -m pip install -r requirements.txt

## Herramientas disponibles

### Reconocimiento integrado de cartas

    python src/vision/test_recognition_all_zones_v7_1_52.py

### Calibración HD de zonas

    python src/vision/calibrate_zones_hd.py

### Captura de índices para entrenamiento

    python src/vision/capture_training_data_v7_1.py

### Estadísticas del dataset

    python src/vision/dataset_progress_v7_1.py --diversity

### Diagnóstico de estabilidad temporal

    python src/vision/test_temporal_stability_v7_1_52.py

## Evidencia académica

El repositorio conserva:

- Imágenes originales de la webcam.
- Imágenes con contornos e índices detectados.
- Recortes individuales etiquetados.
- Metadatos de captura.
- Manifiestos del dataset.
- División de entrenamiento, validación y prueba.
- Auditorías visuales.
- Código de entrenamiento y evaluación.
- Historial de entrenamiento.
- Checkpoints y modelo ligero de inferencia.
- Matrices de confusión.
- Resultados de estabilidad temporal.

## Estado del desarrollo

- [x] Detección de cartas mediante OpenCV.
- [x] Dataset propio de 52 clases.
- [x] Entrenamiento de CNN desde cero.
- [x] Evaluación del modelo.
- [x] Reconocimiento en tiempo real.
- [x] Herramienta de calibración HD.
- [x] Migración al repositorio definitivo.
- [ ] Motor definitivo de Blackjack.
- [ ] Máquina de estados y gestión de turnos.
- [ ] Control mediante teclado.
- [ ] Interfaz gráfica definitiva.
- [ ] Actualización del sistema experto Prolog.
- [ ] Integración del lector NFC.
- [ ] Comunicación con ESP32-S3.
- [ ] Reconocimiento de comandos de voz.
- [ ] Reproducción de instrucciones de audio.
- [ ] Integración del display LCD.
- [ ] Validación del sistema completo.

## Limitaciones conocidas

- Posibles omisiones de índices en cartas muy solapadas.
- Posibles detecciones falsas con la mesa vacía.
- La CNN actual no dispone de una clase para cartas boca abajo.
- Validación pendiente del modelo definitivo en el salón.
- Los módulos anteriores de NFC, probabilidades y Prolog
  requieren adaptación a las reglas definitivas.

## Historial del proyecto

BlackjackFinal continúa el desarrollo realizado en BlackjackPrototype.

El repositorio original conserva las versiones experimentales
y el historial de desarrollo.

Repositorio de origen:
https://github.com/JNucamendiMorales/BlackjackPrototype

Commit de origen:
d997272aaaffb97c2e0aacfa6309ed8d3505d10f

El desarrollo del sistema definitivo continuará exclusivamente
en BlackjackFinal.
