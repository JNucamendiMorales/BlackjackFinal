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
consulta. La generación de justificaciones dinámicas para el jugador
queda pendiente de GAME-08.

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
- [ ] Recomendaciones con justificaciones dinámicas.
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
  ventaja estadística general; falta evaluar las justificaciones dinámicas.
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

Origen de HITO-02 (BlackjackPrototype):

    38b1077df1702d10fbe895100ef894073c61b441

SHA256 normalizado a LF de `src/expert/intelligent_engine.py`:

    aecc6dbf127a22f5fa7d2044f7601e711d74186082986be822e423bb0cfadc8d

SHA256 normalizado a LF de `src/expert/ev_engine_v3.py`:

    86b6c09da981739266e3026dc78670806c38f0ce49063795fe3cd226a6f1d3a3

El controlador de teclado está validado en BlackjackPrototype y queda
pendiente de transferencia. Las próximas etapas incluyen las
justificaciones dinámicas y la integración de visión, interfaz y hardware.
