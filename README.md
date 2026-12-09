<!-- BLACKJACK21-FINAL-VERSIONS -->

# Blackjack 21 — Versiones definitivas

Proyecto académico de Sistemas Inteligentes.
Reconocimiento visual mediante CNN propia, razonamiento
en Prolog, evaluación probabilística y control multimodal.
Ejecución local sin APIs externas ni modelos preentrenados.

## Versiones oficiales

| Característica | V1 Manual | V2 Gestual | V3 Multimodal |
|---|---|---|---|
| CNN | Sí | Sí | Sí |
| Confirmación manual | Sí | No | No |
| Confirmación automática | No | Sí | Sí |
| Decisiones por teclado | Sí | No | No |
| Gestos | No | Sí | Sí |
| Voz | No | No | Sí |
| ESP32 | No | No | Opcional |
| Auditoría NFC | No | No | Opcional |
| Prolog | Sí | Sí | Sí |
| Motor probabilístico | Sí | Sí | Sí |
| Paneles A/B | Sí | Sí | Sí |

## Instalación en Ubuntu

Requisitos: Python 3.12, SWI-Prolog, Git y webcam.

```bash
sudo apt install python3-venv swi-prolog git alsa-utils pcscd libpcsclite-dev swig
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

La instalación puede requerir Internet.
La ejecución del juego no requiere Internet.

## V1 — Manual

```bash
.venv/bin/python -m src.interface.test_full_session_intelligent_live --profile school_alt --players 3
```

## V2 — Gestual

```bash
.venv/bin/python -m src.interface.blackjack_gestural_live --players 3 --camera 0
```

## V3 — Multimodal

```bash
.venv/bin/python -m src.interface.blackjack_gestural_audio_live --players 3 --camera 0 --audio-port /dev/ttyACM0 --esp32-mic --nfc-audit
```

El puerto USB debe ajustarse al dispositivo real.

### V3 con micrófono de webcam

```bash
.venv/bin/python -m src.interface.blackjack_gestural_audio_live --players 3 --camera 0 --voice-device 'plughw:CARD=WEBCAM,DEV=0' --nfc-audit
```

## Reconocimiento visual

CNN V8 por defecto en V2 y V3.
CNN V7.1 disponible como respaldo.
Confirmación automática con confianza mínima del 85%
durante tres segundos continuos y validaciones adicionales.

## Reconocimiento vocal

Extracción MFCC y comparación temporal DTW.
Dataset propio de 70 grabaciones PCM WAV a 16000 Hz,
16 bits y un canal.

- dataset/voice/references/: 50 referencias.
- dataset/voice/test/: 20 pruebas.
- Exactitud evaluada: 90% (18/20).
- Dos rechazos y ninguna clasificación incorrecta.

Comandos: si, no, uno, dos, tres, hit, comer, stay,
plantarse.

La exactitud corresponde al conjunto evaluado y no
garantiza igual rendimiento con otros hablantes.

## Firmware ESP32

- Original: src/communication/firmware/blackjack_audio_v2/main_original.py
- Extendido: src/communication/firmware/blackjack_audio_v2/main.py

Respaldar la placa antes de instalar el firmware.
Conservar sus archivos WAV de reproducción.
El dataset de reconocimiento vocal es independiente
de los WAV utilizados para reproducir anuncios.

## Auditoría NFC

El lector registra la identidad real de cada carta antes
de colocarla sobre la mesa.

El NFC no interviene en el reconocimiento visual,
motor Blackjack, recomendaciones, paneles ni decisiones.

La comparación se presenta únicamente al finalizar.
Se informa exactitud, cobertura, ausencias y ambigüedades.

Respetar el orden de reparto y escanear cada carta una
sola vez antes de colocarla. No volver a escanear la
carta oculta cuando sea revelada.

## Validación

- V1 Manual: validada físicamente.
- V2 Gestual: validada físicamente.
- V3 con webcam: prueba funcional superada.
- Comparador NFC: 10/10 pruebas sintéticas.
- Controlador NFC: 13/13 pruebas sintéticas.
- Coordinador de audio: 8/8 pruebas simuladas.
- ESP32 e INMP441: validación física pendiente.
- NFC ACR122U integrado: validación física pendiente.

## Nomenclatura

V1 Manual, V2 Gestual y V3 Multimodal son los nombres
oficiales definitivos. Algunos archivos y registros
históricos denominan V3 a la versión gestual.
Sus nombres internos se conservan por compatibilidad.

---

## Documentación histórica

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
- El Blackjack natural tiene prioridad sobre un 21 ordinario.
- Dos Blackjack naturales producen empate.
- Los resultados se calculan individualmente contra el dealer.
- No se implementan apuestas monetarias, división de manos,
  doblar, seguro ni rendición.
- Si todos los jugadores superan 21, el dealer revela su carta
  oculta sin consumir cartas adicionales innecesarias.
- La memoria de la baraja se conserva entre rondas.
- La baraja se reinicia únicamente tras confirmar su mezcla física.

Los límites de cartas son adaptaciones del prototipo
debido a las restricciones físicas del montaje.

## Motor central de Blackjack

El motor central está implementado en Python y es independiente
de la interfaz gráfica, la cámara, el lector NFC, Prolog y el ESP32.

Administra las manos oficiales, las puntuaciones, los eventos,
las transiciones de estado, los resultados y la memoria de la baraja.

### Arquitectura del motor

| Archivo | Responsabilidad |
|---|---|
| `rules.py` | Configuración y reglas oficiales del prototipo |
| `cards.py` | Identidades, valores y normalización de las 52 cartas |
| `hand.py` | Administración de manos y puntuaciones |
| `deck.py` | Memoria de cartas públicas, privadas y reservadas |
| `states.py` | Estados, eventos y transiciones permitidas |
| `results.py` | Comparación de manos y resultados individuales |
| `game_engine.py` | Coordinación de la sesión completa |
| `__init__.py` | Definición del paquete Blackjack |

### Máquina de estados

El motor implementa 13 estados generales:

| Estado | Responsabilidad |
|---|---|
| `WELCOME` | Bienvenida |
| `SELECT_PLAYERS` | Selección de jugadores |
| `CONFIRM_START` | Confirmación de inicio |
| `SHUFFLE_REQUIRED` | Solicitud de mezcla |
| `INITIAL_DEAL` | Reparto inicial alternado |
| `PLAYER_TURN` | Decisiones del jugador |
| `PLAYER_WAIT_CARD` | Espera de carta adicional |
| `DEALER_REVEAL` | Revelación de la carta oculta |
| `DEALER_TURN` | Evaluación automática del dealer |
| `DEALER_WAIT_CARD` | Espera de carta adicional del dealer |
| `ROUND_RESULTS` | Resultados individuales |
| `ROUND_MENU` | Menú de continuación |
| `SESSION_ENDED` | Finalización de la sesión |

Las acciones se procesan mediante eventos independientes
del dispositivo que los genera.

La interfaz futura podrá producir los mismos eventos mediante
teclado, reconocimiento de voz o identificación NFC.

### Memoria de la baraja

El sistema conserva las identidades de las cartas utilizadas
durante toda la sesión, incluso al cambiar de ronda o jugadores.

Para iniciar una ronda se requiere la capacidad máxima
de consumo correspondiente:

| Jugadores | Cartas mínimas disponibles |
|---:|---:|
| 1 | 9 |
| 2 | 13 |
| 3 | 17 |

Si la cantidad disponible es insuficiente, el sistema solicita
recoger y mezclar físicamente las 52 cartas.

La confirmación de mezcla reinicia la memoria de la baraja,
pero conserva la numeración de las rondas de la sesión.

La memoria actualmente reside en RAM y no se recupera
automáticamente después de cerrar el programa.

### Información pública y privada

El motor admite dos modalidades para la carta oculta del dealer:

- Registro de una carta reservada cuya identidad aún se desconoce.
- Registro privado de una identidad conocida mediante un evento NFC.

En ambos casos, la información pública muestra la carta oculta
como `??` hasta su revelación.

Revelar una carta modifica el conocimiento público de la baraja,
pero no vuelve a descontar una carta físicamente utilizada.

El sistema experto V2 utiliza información pública,
sin recibir la identidad privada de la carta oculta.

La modalidad NFC ha sido validada mediante eventos simulados.
La integración con el lector físico permanece pendiente.

### Validación integral del motor

Validación GAME-04.8 realizada el 4 de diciembre de 2026.

Las pruebas utilizan barajas simuladas, semillas reproducibles,
decisiones variadas y algoritmos independientes para verificar
puntuaciones y resultados.

| Indicador | Resultado |
|---|---:|
| Configuraciones evaluadas | 6 |
| Sesiones completas | 600 |
| Rondas completas | 3000 |
| Resultados individuales correctos | 6000/6000 |
| Pares de sesiones NFC equivalentes | 300/300 |
| Eventos válidos procesados | 45688 |
| Eventos inválidos rechazados | 30764 |
| Comprobaciones de estado | 30628 |
| Cartas consumidas | 24352 |
| Mezclas confirmadas | 200 |
| Estados generales cubiertos | 13/13 |
| Tiempo en BlackjackPrototype | 11.074 segundos |
| Tiempo en BlackjackFinal | 10.979 segundos |

La prueba fue ejecutada satisfactoriamente en ambos repositorios,
utilizando sus respectivos entornos virtuales.

Todos los contadores funcionales coincidieron.

### Resultados de las partidas simuladas

| Resultado | Cantidad |
|---|---:|
| Victorias | 1890 |
| Derrotas | 3882 |
| Empates | 228 |
| Total | 6000 |

Las decisiones de los jugadores durante esta validación fueron
variadas mediante un generador pseudoaleatorio.

Estos resultados no representan la efectividad del
sistema experto ni de sus recomendaciones.

### Integridad del motor validado

SHA256 de `src/blackjack/game_engine.py`:

    d2aff79b4f2b197b9a8afa88dfccdae38b5a3031afe01e8898cb213d49c900fa

La transferencia HITO-01 incluyó ocho archivos del paquete
Blackjack y una prueba integral permanente.

Los nueve archivos fueron verificados mediante SHA256,
con un tamaño total de 70172 bytes.

La validación confirma el funcionamiento del núcleo en los
escenarios evaluados. No constituye una prueba exhaustiva
de todas las partidas posibles ni una validación del hardware.

## Sistema inteligente (HITO-02)

El sistema integra razonamiento simbólico y evaluación matemática sin
APIs externas ni modelos preentrenados. Se analiza exclusivamente al
jugador activo durante `PLAYER_TURN` y no se ejecutan acciones por él.

| Archivo en `src/expert/` | Responsabilidad |
|---|---|
| `blackjack_rules_v2.pl` | Reglas, inferencias y escenarios por rango |
| `expert_json_v2.pl` | Intercambio de resultados JSON |
| `expert_bridge_v2.py` | Comunicación con SWI-Prolog |
| `probability_engine_v2.py` | Probabilidades inmediatas por valor nominal |
| `ev_engine_v3.py` | Distribuciones del dealer y evaluación recursiva de acciones |
| `intelligent_engine.py` | Contexto público, integración y validación de coherencia |

### Modelo de decisión

Se utiliza una baraja única, sin reemplazo, con las reglas y límites
físicos del prototipo. Las identidades desconocidas incluyen la carta
oculta del dealer; su distribución se marginaliza sin consultar su
identidad privada. El modelo supone un orden aleatorio uniforme de las
cartas desconocidas. Se agrupan 10, J, Q y K para el cálculo matemático,
mientras Prolog conserva los rangos individuales.

La decisión maximiza el valor esperado de una recompensa no monetaria
(+1 victoria, -1 derrota, 0 empate), no necesariamente la probabilidad
de victoria. Se evalúan pedir y plantarse, considerando las decisiones
posteriores del jugador y los límites de cartas. La estrategia de
referencia de Prolog no impone la decisión matemática.

El contexto público se captura antes del análisis; se comprueba su
vigencia y la coherencia de puntuaciones, acciones, escenarios y
probabilidades. Las cachés matemáticas se liberan después de cada
consulta. La generación de recomendaciones y justificaciones
dinámicas se implementa mediante los componentes de HITO-03.

### Validación y rendimiento

Resultados obtenidos en BlackjackPrototype durante GAME-07, el 4 de
diciembre de 2026, y verificados en destino con pruebas permanentes.

| Indicador | Resultado |
|---|---:|
| Grupos de validación GAME-07 | 98 |
| Sesiones simuladas de integración | 12 |
| Rondas simuladas de integración | 72 |
| Consultas integradas en esas sesiones | 194 |
| Comparaciones de privacidad en GAME-07.8.5 | 30 |
| Consultas del benchmark sin instrumentación de memoria | 68 |
| Latencia media | 200.628 ms |
| Mediana | 190.140 ms |
| Percentil 95 | 288.969 ms |
| Máximo observado en benchmark | 400.064 ms |
| Pico adicional de asignaciones Python | 18.144 MiB |
| Residual Python tras 12 consultas instrumentadas | 0.006 MiB |
| Pruebas permanentes en BlackjackFinal | 6/6 |
| Tiempo de pruebas permanentes en BlackjackFinal | 3.531 s |

Las mediciones corresponden a Windows, Python 3.12.10 y SWI-Prolog 11.0.1.
La memoria medida no incluye el proceso independiente de SWI-Prolog ni
la CNN y otros dispositivos funcionando simultáneamente. Las pruebas
no demuestran ausencia absoluta de fugas ni garantizan victorias.

El sistema inteligente requiere Python 3.12 y SWI-Prolog disponible
como `swipl` en PATH; no requiere paquetes Python externos adicionales.

## Sistema de recomendaciones y justificaciones (HITO-03)

GAME-08 transforma el análisis matemático y simbólico en recomendaciones
contextualizadas para el jugador activo, sin modificar el estado oficial
del juego ni ejecutar automáticamente sus decisiones.

| Archivo en `src/expert/` | Responsabilidad |
|---|---|
| `recommendation_engine.py` | Construcción de recomendaciones, comparaciones y escenarios |
| `explanation_engine.py` | Generación determinista de explicaciones contextualizadas |

### Flujo de procesamiento

    GameEngine
        -> IntelligentEngine
        -> RecommendationEngine
        -> ExplanationEngine

RecommendationEngine reutiliza los resultados matemáticos y simbólicos
del sistema inteligente, revalida su coherencia y verifica la vigencia
del contexto antes y después de construir una recomendación actual.

No vuelve a ejecutar Prolog ni recalcula las distribuciones
recursivas del motor de valor esperado.

### Información de la recomendación

- Jugador activo, ronda, cartas públicas y puntuación.
- Evaluaciones de pedir y plantarse.
- Probabilidades finales de victoria, derrota y empate.
- Valores esperados y diferencias entre acciones.
- Probabilidad inmediata de superar 21.
- Probabilidad de alcanzar exactamente 21.
- Escenarios individuales por rango de carta.
- Rangos disponibles y agotados.
- Comparación con la estrategia de referencia de Prolog.

Las recomendaciones utilizan estructuras inmutables y permiten
exportar sus datos mediante as_dict().

### Explicaciones dinámicas

| Nivel | Propósito |
|---|---|
| Breve | Comunicación rápida y futura reproducción de audio |
| Normal | Presentación contextual para el jugador |
| Detallada | Consulta de probabilidades, escenarios y fundamentos |

Las explicaciones se generan mediante plantillas deterministas,
sin APIs externas, modelos generativos ni modelos preentrenados.

Los códigos de razonamiento permiten identificar las condiciones
matemáticas y contextuales asociadas a cada recomendación.

### Decisión y clasificación de riesgos

La acción recomendada maximiza el valor esperado de una recompensa
no monetaria: +1 por victoria, -1 por derrota y 0 por empate.

No necesariamente maximiza la probabilidad individual de victoria.

Los empates dentro de una tolerancia de 1e-12 favorecen plantarse.

Una diferencia absoluta de valor esperado superior a 1e-12 y menor
o igual a 0.01 se describe como una ventaja marginal.

| Clasificación | Probabilidad inmediata de exceso |
|---|---|
| Sin riesgo inmediato | 0% |
| Bajo | Mayor a 0% y menor a 25% |
| Moderado | 25% a menos de 50% |
| Alto | 50% a menos de 75% |
| Muy alto | 75% a menos de 100% |
| Exceso inevitable | 100% |

Los umbrales son descriptivos y no modifican la decisión matemática.

Las acciones no disponibles se representan mediante None,
no mediante probabilidades iguales a cero.

### Adaptación a la memoria de la baraja

Las recomendaciones consideran las cartas públicas consumidas
por todos los participantes y durante las rondas anteriores.

En una sesión controlada se agotaron los cuatro ases.
Para una mano de 20 puntos, pedir pasó a representar un exceso
inmediato inevitable.

También se verificó que las probabilidades originales se recuperan
después de confirmar el barajado y repetir la composición pública
del reparto inicial.

La identidad privada de la carta oculta del dealer no interviene
en las recomendaciones ni en las explicaciones.

### Validación de GAME-08

Resultados obtenidos en BlackjackPrototype el 5 de diciembre de 2026.

| Indicador | Resultado |
|---|---:|
| Grupos de validación de desarrollo | 89/89 |
| Pruebas permanentes en BlackjackPrototype | 12/12 |
| Tiempo de pruebas permanentes en origen | 3.999 s |
| Pruebas permanentes en BlackjackFinal | 12/12 |
| Tiempo de pruebas permanentes en destino | 3.957 s |
| Contextos diferentes del benchmark | 20 |
| Consultas integrales medidas | 100/100 |
| Objetivos de rendimiento cumplidos | 4/4 |
| Consultas inferiores a 500 ms | 100/100 |

Los grupos de validación incluyen pruebas reproducidas y regresiones;
no representan 101 escenarios independientes.

### Rendimiento integral

Mediciones obtenidas en HOME, Ubuntu 24.04, Python 3.12.3,
arquitectura x86_64 y SWI-Prolog.

Todos los tiempos están expresados en milisegundos.

| Componente | Media | Mediana | P95 | Máximo |
|---|---:|---:|---:|---:|
| IntelligentEngine | 118.2186 | 96.6879 | 243.0697 | 280.2254 |
| RecommendationEngine | 1.1570 | 1.1251 | 1.3024 | 1.3807 |
| ExplanationEngine | 0.0582 | 0.0578 | 0.0650 | 0.0752 |
| Sistema integral | 119.4338 | 97.8865 | 244.2620 | 281.4828 |

Los componentes de recomendación y explicación representaron
conjuntamente el 1.0174% del tiempo total observado.

Las mediciones no incluyen la cámara, CNN52, interfaz gráfica,
lector NFC, ESP32 ni reproducción de audio.

La documentación técnica ampliada se conserva en BlackjackPrototype,
en `docs/GAME-08_RECOMMENDATIONS.md`.

### Validación integral en destino

HITO-03 fue validado en BlackjackFinal el 5 de diciembre de 2026,
utilizando su propio entorno virtual, Ubuntu 24.04,
Python 3.12.3 y SWI-Prolog 9.0.4.

| Suite | Resultado | Tiempo |
|---|---|---:|
| GAME-04: motor central | 600 sesiones, 3000 rondas y 6000 resultados correctos | 11.126 s |
| GAME-07: sistema inteligente | 6/6 pruebas permanentes | 1.782 s |
| GAME-08: recomendaciones y explicaciones | 12/12 pruebas permanentes | 3.957 s |

Las tres suites finalizaron correctamente.

Los contadores funcionales de GAME-04 coincidieron con la
validación original. No se detectaron regresiones en los
escenarios evaluados de GAME-07 y GAME-08.

La transferencia selectiva fue verificada mediante SHA256
normalizado a LF. Los trece componentes anteriores comparados
permanecieron idénticos entre origen y destino.

Las pruebas se ejecutaron sin cámara, lector NFC físico,
ESP32, interfaz gráfica ni reproducción de audio.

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

### Validación integral del motor central

    python tests/test_game_engine_integration.py

La prueba ejecuta 600 sesiones y 3000 rondas completas
sin requerir cámara, lector NFC, Prolog ni ESP32.

### Validación integral del sistema inteligente

Desde la raíz del repositorio, con Python 3.12 y SWI-Prolog en PATH:

    python tests/test_intelligent_engine_integration.py

La prueba utiliza unittest, casos matemáticos de referencia,
privacidad multijugador, cambios de contexto, rechazo de estados
inválidos, detección de inconsistencias e importaciones locales.
No requiere cámara, NFC ni ESP32.

### Validación integral de recomendaciones

Desde la raíz del repositorio, con Python 3.12 y SWI-Prolog en PATH:

    python tests/test_recommendation_integration.py

Contiene 12 pruebas permanentes de decisiones matemáticas,
escenarios por rango, privacidad, coherencia, contextos obsoletos,
explicaciones, consumo acumulado, multijugador y barajado.

No requiere cámara, NFC, ESP32 ni dependencias adicionales de Python.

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
- Código del motor central de Blackjack.
- Máquina de estados y eventos.
- Prueba integral reproducible de 3000 rondas.
- Evidencia documentada de integridad SHA256.
- Sistema experto Prolog V2 y motores matemáticos validados.
- Prueba permanente del sistema inteligente y resultados de rendimiento.
- Sistema de recomendaciones y justificaciones contextualizadas.
- Doce pruebas permanentes de regresión de GAME-08.
- Evidencia de rendimiento integral de 100 consultas.

## Estado del desarrollo

- [x] Detección de cartas mediante OpenCV.
- [x] Dataset propio de 52 clases.
- [x] Entrenamiento de CNN desde cero.
- [x] Evaluación del modelo.
- [x] Reconocimiento en tiempo real.
- [x] Herramienta de calibración HD.
- [x] Migración al repositorio definitivo.
- [x] Motor definitivo de Blackjack.
- [x] Máquina de estados y gestión de turnos.
- [x] Memoria acumulativa de la baraja.
- [x] Resultados individuales y múltiples rondas.
- [x] Validación integral del motor central.
- [x] Transferencia selectiva del motor a BlackjackFinal.
- [ ] Control mediante teclado.
- [x] Actualización del sistema experto Prolog.
- [x] Motor probabilístico y cálculo de valor esperado.
- [x] Integración y validación del sistema inteligente.
- [x] Recomendaciones con justificaciones dinámicas.
- [ ] Integración del reconocimiento CNN52 con el motor.
- [ ] Interfaz gráfica definitiva.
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
- La integración NFC física requiere adaptación a las reglas definitivas.
- Se conservan módulos antiguos por compatibilidad; el sistema inteligente
  validado utiliza Prolog V2, Probability V2 y EV V3.
- La validación NFC del motor corresponde a eventos simulados,
  no a pruebas con el lector físico.
- La memoria de la baraja se conserva únicamente durante
  la ejecución del programa.
- La mezcla física depende de la confirmación del operador.
- El modelo individual no anticipa las decisiones futuras de otros
  jugadores ni sus efectos sobre la composición de la baraja.
- La validación matemática no garantiza victorias ni demuestra una
  ventaja estadística general.
- Las explicaciones dinámicas han sido validadas funcionalmente,
  pero todavía no mediante interacción física con usuarios.
- Los controles de coherencia no garantizan autenticidad absoluta
  ante modificaciones coordinadas de los datos.
- Los umbrales descriptivos de riesgo y ventaja marginal son criterios
  de presentación, no cambios en las reglas matemáticas.
- Falta medir el rendimiento con todos los componentes activos.
- La detección de contextos obsoletos no sustituye la sincronización
  necesaria en una futura arquitectura concurrente.
- La función definitiva de la CNN52 dentro del flujo de
  confirmación de cartas permanece pendiente de decisión.

## Historial del proyecto

BlackjackFinal continúa el desarrollo realizado en BlackjackPrototype.

El repositorio original conserva las versiones experimentales
y el historial de desarrollo.

Repositorio de origen:
https://github.com/JNucamendiMorales/BlackjackPrototype

Commit de origen:
d997272aaaffb97c2e0aacfa6309ed8d3505d10f

### Metodología de desarrollo

El proyecto mantiene dos repositorios independientes:

| Repositorio | Responsabilidad |
|---|---|
| BlackjackPrototype | Desarrollo, experimentación y validación |
| BlackjackFinal | Componentes estables previamente validados |

Las nuevas funcionalidades se desarrollan inicialmente
en BlackjackPrototype.

Una vez superadas las pruebas correspondientes, los componentes
estables se transfieren selectivamente a BlackjackFinal,
verificando su integridad y funcionamiento en destino.

No se realiza una sincronización completa entre repositorios.

Los respaldos temporales, archivos experimentales y entornos
virtuales no forman parte de las transferencias definitivas.

### Hitos completados

| Hito | Componente | Estado |
|---|---|---|
| VISIÓN | CNN52 definitiva y evidencia académica | Completado |
| HITO-01 | Motor central y validación integral | Completado en destino |
| HITO-02 | Sistema inteligente y prueba permanente | Validado en destino |
| HITO-03 | Recomendaciones y justificaciones dinámicas | Validado en destino |

Origen de HITO-02 (BlackjackPrototype):

    38b1077df1702d10fbe895100ef894073c61b441

SHA256 normalizado a LF de `src/expert/intelligent_engine.py`:

    aecc6dbf127a22f5fa7d2044f7601e711d74186082986be822e423bb0cfadc8d

SHA256 normalizado a LF de `src/expert/ev_engine_v3.py`:

    86b6c09da981739266e3026dc78670806c38f0ce49063795fe3cd226a6f1d3a3

Origen de HITO-03 (BlackjackPrototype):

    0770e6c9fb8a35d54f014d25f56a73c5b7beba2a

SHA256 normalizado a LF de `src/expert/recommendation_engine.py`:

    5b59ee5c0d4c952aaf89510ec5dd718b3cbd9e8862e01fb3698186e545dcd388

SHA256 normalizado a LF de `src/expert/explanation_engine.py`:

    8b029e622e4f31e661967dbae79e7728c38b31dcad07b79960f434e89283d2f7

SHA256 normalizado a LF de `tests/test_recommendation_integration.py`:

    aaae13af017abca3ead66c1f4d09f98c917bf35434176d98a13cb66eb04570e5

La transferencia HITO-03 incorpora tres archivos nuevos,
2236 líneas y 62525 bytes normalizados a LF.

El controlador de teclado está validado en BlackjackPrototype y queda
pendiente de transferencia. Las próximas etapas incluyen la integración
del reconocimiento CNN52, la interfaz gráfica y el hardware.
