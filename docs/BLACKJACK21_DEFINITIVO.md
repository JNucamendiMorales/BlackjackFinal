# BlackJack21 - Sistemas definitivos

Proyecto academico de Sistemas Inteligentes.

## Versiones

- V1 Manual: teclado y CNN V7.1.
- V2 Hardware: NFC y ESP32, pendiente de integracion.
- V3 Gestual: confirmacion automatica y CNN V8.

## Ejecucion en Ubuntu

Ejecutar desde la raiz del repositorio.

### V1 Manual

    .venv/bin/python -m src.interface.test_full_session_intelligent_live --profile school_alt --players 3

### V3 Gestual

    .venv/bin/python -m src.interface.blackjack_gestural_live --players 3 --camera 0

Ambas versiones permiten seleccionar --cnn v7_1 o --cnn v8.

## Dataset propio

| Conjunto | V7.1 | Adicional V8 | Total |
|---|---:|---:|---:|
| Entrenamiento | 1035 | 300 | 1335 |
| Validacion | 234 | 40 | 274 |
| Prueba | 291 | 20 | 311 |
| Total | 1560 | 360 | 1920 |

Las 1920 muestras fueron verificadas mediante SHA256.

Ubicaciones:

- dataset/training_v7_hd/
- dataset/training_v8_targeted/
- dataset/evaluation/

## Red neuronal

- Arquitectura CNN propia.
- 52 clases.
- 235588 parametros.
- Sin pesos externos preentrenados.
- Inferencia local.

## Resultados de evaluacion

- Prueba original: 291/291 identidades correctas.
- Prueba adicional: 20/20 identidades correctas.
- Continuidad temporal V7.1: 5/20 casos.
- Continuidad temporal V8: 20/20 casos.

Resultados correspondientes a las condiciones evaluadas.

## Evidencias

Los scripts originales y los registros del aprendizaje
adicional V8 se encuentran en evidence/learning_v8/.

Los scripts historicos conservan referencias al entorno
experimental original y no son herramientas portables.

## Repositorios

BlackjackPrototype conserva la evolucion del desarrollo.

BlackjackFinal conserva los componentes seleccionados
para la entrega academica.

La migracion verifico 2569 archivos mediante SHA256,
sin alterar los componentes funcionales.

Este documento complementa el README original.
