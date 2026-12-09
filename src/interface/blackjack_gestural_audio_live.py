"""BlackJack21 V3 Gestual - Sesion fisica multirronda."""

from pathlib import Path

from src.interface.test_full_session_intelligent_live import (
    EmptyTableGate,
)


from src.interface.gesture_side_panel import GestureSidePanel

from src.interface.side_panel import compose_side_panel


from src.gesture.adaptive_gesture_detector import (
    AdaptiveGestureDetector,
)

from src.gesture.gesture_detector import Gesture

from src.gesture.natural_gesture_confirmation import (
    NaturalGestureConfirmation,
)

from src.gesture.gesture_confirmation import (
    ConfirmationState,
)

from collections import Counter
from math import dist

from src.vision.automatic_card_gate import AutomaticCardGate
from src.vision.hidden_card_detector import HiddenCardDetector


from src.vision.gestural_table_reconciliation import (
    AutomaticTableReconciliation,
)
from src.interface.intelligent_controller import IntelligentController

from hashlib import sha256
from datetime import datetime
from time import monotonic, perf_counter
from statistics import mean
from dataclasses import replace
import argparse
import subprocess
import csv

import cv2
import numpy as np

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.vision_config import load_vision_config
from src.vision.vision_adapter import VisionAdapter
from src.vision.temporal_card_tracker import TemporalCardTracker

from src.vision.dealer_visibility import (
    DealerVisibility,
    DealerVisibilityMode,
)

from src.interface.session_controller import SessionController

from src.interface.automatic_deal_session_guard import (
    AutomaticDealSessionGuard,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--players",
        type=int,
        choices=(1, 2, 3),
        default=3
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Mostrar detalles adicionales de reconciliacion."
    )

    parser.add_argument(
        "--cnn",
        choices=("v7_1", "v8"),
        default="v8",
        help="Modelo neuronal local."
    )

    parser.add_argument(
        "--audio-port",
        default=None,
        help="Puerto USB del ESP32."
    )

    parser.add_argument(
        "--voice-device",
        default=None,
        help="Dispositivo ALSA para reconocimiento vocal."
    )

    parser.add_argument(
        "--nfc-audit",
        action="store_true",
        help="Auditoria NFC independiente al finalizar."
    )

    parser.add_argument(
        "--esp32-mic",
        action="store_true",
        help="Entrada y salida de voz coordinadas mediante ESP32."
    )

    args = parser.parse_args()

    if args.esp32_mic and not args.audio_port:
        parser.error("--esp32-mic requiere --audio-port")

    if args.voice_device and args.audio_port:
        parser.error(
            "No combinar microfono ALSA y audio ESP32. "
            "Utiliza --esp32-mic para audio bidireccional."
        )

    PLAYERS = args.players

    print("=" * 70)
    print("BLACKJACK21 V3 - SESION GESTUAL")
    print("=" * 70)


    def digest(path):

        return sha256(Path(path).read_bytes()).hexdigest()


    protected = {
        p: digest(p)
        for p in Path("src").rglob("*.py")
    }

    assert protected

    print(
        "[INTEGRIDAD] Archivos fuente protegidos:",
        len(protected)
    )

    head_before = subprocess.check_output(
        ["git", "rev-parse", "HEAD"]
    )

    status_before = subprocess.check_output(
        ["git", "status", "--short"]
    )

    config = load_vision_config("school_alt")

    visibility = DealerVisibility(config)

    dealer_zone = config.zone("DEALER")

    # 220 pixeles de ancho en el perfil actual.
    # El desplazamiento de 0.5 evita errores de redondeo.

    visibility = DealerVisibility(
        config,
        replace(
            visibility.config,
            visible_fraction=220.5 / dealer_zone.width
        )
    )

    assert visibility.visible_bounds == (
        240, 441, 460, 712
    )

    assert visibility.restricted_bounds == (
        460, 441, 1274, 712
    )

    print("[OK] Region visible del dealer: 220 pixeles.")

    session = SessionController()

    game = GameEngine()

    assert game.state == GameState.WELCOME

    empty_table = EmptyTableGate(required_frames=10)

    clearing_table = False

    clearing_ready = False

    clearing_rejections = 0

    clearing_confirmations = 0

    clearing_override = False

    clearing_override_confirmations = 0

    clearing_last_manual = False

    override_last_key_time = float("-inf")

    round_start_remaining = None

    menu_last_key_time = float("-inf")

    round_offsets = (0, 0, 0, 0, 0, 0)

    print("[SESION] Esperando inicio.")

    original_game = game

    original_snapshot = game.public_snapshot()

    original_unknown = game.public_unknown_cards

    guard = AutomaticDealSessionGuard(
        session,
        visibility
    )

    # Autorizar exclusivamente despues de despejar la mesa.

    tracker = TemporalCardTracker()

    reconciler = AutomaticTableReconciliation()

    gesture_detector = AdaptiveGestureDetector()

    definitive_panel = GestureSidePanel()

    panel_times = []

    composition_times = []

    panel_last_switch = float("-inf")


    gesture_confirmation = NaturalGestureConfirmation(
        release_seconds=0.5,
        transition_seconds=1.0
    )

    gesture_zones = {
        "PLAYER_1": (951, 8, 1081, 128),
        "PLAYER_2": (614, 7, 744, 127),
        "PLAYER_3": (239, 6, 369, 126),
    }

    gesture_context = None

    gesture_pending = None

    gesture_pending_context = None

    gesture_pending_deadline = None

    gesture_last_state = None

    gesture_frames = 0

    gesture_validations = 0

    gesture_confirmed_count = 0

    gesture_executed_count = 0

    gesture_cancelled_count = 0

    gesture_keyboard_ignored = 0

    gesture_times = []

    gesture_executed_ids = set()

    gesture_last_observation = Gesture.NONE

    GESTURE_PENDING_SECONDS = 5.0


    dealer_gate = AutomaticCardGate()

    dealer_hidden_detector = HiddenCardDetector()

    dealer_reveals = 0

    dealer_additional_count = 0

    dealer_evaluations = 0

    dealer_frames = 0

    dealer_times = []

    dealer_back_seen = False

    dealer_last_status = None

    dealer_baseline = None


    intelligence = IntelligentController()

    recommendation_active = False

    recommendation_count = 0

    hit_count = 0

    stay_count = 0

    additional_count = 0

    rejected_keys = 0

    decision_allowed = False

    initial_remaining = None

    initial_event_count = None


    recommendation_withdrawals = 0

    last_reconciliation = None

    last_intelligence = None

    reconciliation_frames = 0

    reconciliation_times = []

    official_snapshot = None

    official_unknown = None


    print("Cargando adaptador visual y CNN local...")

    from src.vision.recognizer_factory import create_recognizer

    adapter = VisionAdapter(
        config,
        recognizer=create_recognizer(
            args.cnn,
            cpu_threads=4
        ),
        cpu_threads=4
    )

    directory = (
        Path.home()
        / "BlackjackAutomaticCaptures"
        / (
            "V3_GESTUAL_"
            + datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )
        )
    )

    directory.mkdir(
        parents=True,
        exist_ok=False
    )

    csv_path = directory / "physical_initial_deal.csv"

    camera = cv2.VideoCapture(
        args.camera,
        cv2.CAP_V4L2
    )

    camera.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        1280
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        720
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        30
    )

    if not camera.isOpened():

        camera.release()

        raise RuntimeError(
            "No se pudo abrir la camara."
        )

    print()
    print("Jugadores:", PLAYERS)
    print("Region dealer visible:", visibility.visible_bounds)
    print("Region dealer oculta:", visibility.restricted_bounds)
    print("Resolucion solicitada: 1280x720")
    print("Confirmacion manual de cartas: DESACTIVADA")
    print("Gestos: ACTIVADOS")
    print("Panel inicial: A")
    print("V: Alternar panel A/B")
    print("Revelacion dealer: AUTOMATICA")
    print()
    print("CONTROLES")
    print("Q / ESC: Salir")
    print("S: Guardar captura publica protegida")
    print("ESPACIO: Gestionar menus y mesa despejada")
    print("M: Omitir o restaurar verificacion de mesa")
    print("1 / 2 / 3: Seleccionar jugadores")
    print("J: Cambiar jugadores entre rondas")
    print("HIT / STAY: Exclusivamente mediante gestos")
    print()

    WHITE = (235, 235, 235)

    GREEN = (70, 220, 80)

    YELLOW = (0, 220, 255)

    RED = (60, 60, 255)

    GRAY = (150, 150, 150)


    def text(image, value, x, y, color=WHITE, scale=0.48):

        cv2.putText(
            image,
            str(value),
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA
        )


    def rectangle(image, bounds, color):

        x1, y1, x2, y2 = bounds

        cv2.rectangle(
            image,
            (x1, y1),
            (x2 - 1, y2 - 1),
            color,
            2
        )


    def bar(panel, y, progress, color):

        progress = min(
            1.0,
            max(0.0, float(progress))
        )

        cv2.rectangle(
            panel,
            (15, y),
            (345, y + 14),
            GRAY,
            1
        )

        if progress > 0:

            cv2.rectangle(
                panel,
                (16, y + 1),
                (
                    16 + int(328 * progress),
                    y + 13
                ),
                color,
                -1
            )


    def apply_official_event(
        game,
        history,
        event,
        payload=None
    ):

        from copy import deepcopy

        before_snapshot = game.public_snapshot()

        before_unknown = game.public_unknown_cards

        before_remaining = game.remaining_count

        before_count = history.count

        # Trabajar sobre una copia independiente
        # del historial oficial.

        trial_history = deepcopy(history)

        trial_game = trial_history.apply(
            game,
            event,
            payload
        )

        assert trial_game is not game

        assert trial_history.count == before_count + 1

        assert trial_history.verify_current(
            trial_game
        )

        assert game.public_snapshot() == before_snapshot

        assert game.public_unknown_cards == before_unknown

        assert history.count == before_count

        if event == GameEvent.CARD_CONFIRMED:

            assert trial_game.remaining_count == (
                before_remaining - 1
            )

            assert trial_game.public_unknown_cards == (
                before_unknown - {payload}
            )

        elif event == GameEvent.HIDDEN_CARD_REVEALED:

            assert trial_game.remaining_count == before_remaining

            assert trial_game.public_unknown_cards == (
                before_unknown - {payload}
            )

            assert trial_game.dealer_revealed

            assert not game.dealer_revealed

        else:

            assert trial_game.remaining_count == before_remaining

            assert trial_game.public_unknown_cards == before_unknown

        if event != GameEvent.HIDDEN_CARD_REVEALED:

            assert (
                trial_game.dealer_revealed
                == game.dealer_revealed
            )

        if event in (
            GameEvent.HIDDEN_CARD_REVEALED,
            GameEvent.CONTINUE,
        ) or game.state == GameState.DEALER_WAIT_CARD:

            assert (
                trial_game.public_snapshot()["players"]
                == before_snapshot["players"]
            )

        return trial_game, trial_history


    previous_acquisition = None

    frame_gaps = []

    large_gap_count = 0

    intelligence_times = []

    slow_intelligence_count = 0

    last_detailed_status = None

    def dealer_evidence(
        game,
        visual,
        tracked,
        gate,
        now,
    ):

        snapshot = game.public_snapshot()

        state = game.state

        zones = frozenset(
            tuple(snapshot["players"]) + ("DEALER",)
        )

        def reject(reason):

            gate.clear_evidence()

            return False, None, reason

        if not (
            0 <= now - visual.timestamp <= 0.50
        ):

            return reject("Evidencia caducada")

        if (
            visual.frame_id != tracked.frame_id
            or visual.timestamp != tracked.timestamp
        ):

            return reject("Fotogramas inconsistentes")

        if (
            set(visual.processed_zones) != zones
            or len(visual.processed_zones) != len(zones)
        ):

            return reject("Regiones incorrectas")

        official_players = Counter(
            (zone, label)
            for zone, hand in snapshot["players"].items()
            for label in hand["cards"]
        )

        observed_players = Counter(
            (obs.zone, obs.label)
            for obs in visual.observations
            if obs.zone != "DEALER"
        )

        if observed_players != official_players:

            return reject("Manos de jugadores inconsistentes")

        observations = visual.observations

        if any(
            obs.zone not in zones
            or obs.frame_id != visual.frame_id
            or obs.timestamp != visual.timestamp
            for obs in observations
        ):

            return reject("Observaciones inconsistentes")

        counts = Counter(
            obs.label for obs in observations
        )

        if any(count > 1 for count in counts.values()):

            return reject("Identidades duplicadas")

        for index, first in enumerate(observations):

            for second in observations[index + 1:]:

                if (
                    first.zone == second.zone
                    and dist(first.corner, second.corner) <= 15.0
                ):

                    return reject("Posiciones ambiguas")

        official_dealer = tuple(
            label
            for label in snapshot["dealer"]["cards"]
            if label != "??"
        )

        dealer_observations = tuple(
            obs
            for obs in observations
            if obs.zone == "DEALER"
        )

        dealer_labels = {
            obs.label
            for obs in dealer_observations
        }

        if not set(official_dealer) <= dealer_labels:

            return reject("Carta anterior del dealer ausente")

        new_labels = (
            dealer_labels - set(official_dealer)
        )

        requires_new = state in (
            GameState.DEALER_REVEAL,
            GameState.DEALER_WAIT_CARD,
        )

        if requires_new:

            if (
                len(new_labels) != 1
                or len(dealer_observations)
                    != len(official_dealer) + 1
            ):

                return reject("Esperando exactamente una carta")

            new_label = next(iter(new_labels))

            if new_label not in game.public_unknown_cards:

                return reject("Carta previamente utilizada")

        else:

            if (
                new_labels
                or len(dealer_observations)
                    != len(official_dealer)
            ):

                return reject("Mano anterior inconsistente")

            new_label = None

        if state == GameState.DEALER_REVEAL:

            if len(official_dealer) != 1:

                return reject("Reserva oculta inconsistente")

            visible_observation = next(
                obs
                for obs in dealer_observations
                if obs.label == official_dealer[0]
            )

            new_observation = next(
                obs
                for obs in dealer_observations
                if obs.label == new_label
            )

            def inside(corner, bounds):

                x, y = corner

                x1, y1, x2, y2 = bounds

                return (
                    x1 <= x < x2
                    and y1 <= y < y2
                )

            if not inside(
                visible_observation.corner,
                visibility.visible_bounds
            ):

                return reject("Primera carta fuera de referencia")

            if not inside(
                new_observation.corner,
                visibility.restricted_bounds
            ):

                return reject("Revelacion fuera de referencia")

        context = (
            "AUTO_DEALER",
            game.round_number,
            state.value,
            game.remaining_count,
            game.expected_card_number,
            official_dealer,
            tuple(sorted(official_players.elements())),
            tuple(sorted(game.public_unknown_cards)),
        )

        automatic = gate.update(
            visual,
            tracked,
            context=context,
            allowed_zones=zones,
            now=now
        )

        current = {
            (item.zone, item.label): item
            for item in automatic.evidence
        }

        expected_current = {
            (obs.zone, obs.label)
            for obs in observations
        }

        # Cartas anteriores: evidencia actual del tracker.
        # Cartas nuevas: adicionalmente tres segundos.

        if set(current) != expected_current:

            return False, None, "Esperando estabilidad visual"

        if requires_new:

            evidence = current[("DEALER", new_label)]

            if not evidence.ready:

                return (
                    False,
                    None,
                    f"Validando carta: {evidence.elapsed:.2f}/3.00s"
                )

            assert evidence.elapsed >= 3.0

            assert evidence.minimum_confidence >= 0.85

            return True, new_label, "Carta nueva validada"

        return True, None, "Mano oficial reconciliada"



    def round_action_counts():

        current = (
            hit_count,
            stay_count,
            additional_count,
            dealer_reveals,
            dealer_evaluations,
            dealer_additional_count,
        )

        return tuple(
            value - offset
            for value, offset in zip(
                current,
                round_offsets
            )
        )


    def verify_round():

        assert official_history is not None

        (
            round_hits,
            round_stays,
            round_additional,
            round_reveals,
            round_evaluations,
            round_dealer_additional,
        ) = round_action_counts()

        assert game.remaining_count == (
            initial_remaining
            - round_additional
            - round_dealer_additional
        )

        assert official_history.count == (
            initial_event_count
            + round_hits
            + round_stays
            + round_additional
            + round_reveals
            + round_evaluations
            + round_dealer_additional
        )

        assert round_additional <= round_hits

        assert official_history.verify_current(game)

        if game.state == GameState.ROUND_RESULTS:

            assert round_reveals == 1

            assert game.dealer_revealed

        print("[PASS] Consumo e historial de ronda verificados.")


    def reset_round_evidence():

        tracker.reset()

        reconciler.reset()

        dealer_gate.reset()

        gesture_confirmation.deactivate()

        intelligence.reset()

        empty_table.reset()


    frames = 0

    captures = 0

    official_registrations = 0

    official_history = None

    vision_times = []

    coordinator_times = []

    transaction_age = None

    failure = None

    last_display = None

    start = monotonic()

    nfc_worker = None
    nfc_audit = None
    nfc_error = None

    if args.nfc_audit:

        try:

            from src.nfc.audit_worker import NFCAuditWorker
            from src.nfc.audit_controller import NFCAuditController

            nfc_audit = NFCAuditController()
            nfc_worker = NFCAuditWorker()
            nfc_worker.start()

        except Exception as exc:

            nfc_error = type(exc).__name__

    coordinator = None

    audio = None
    audio_last_context = None
    voice = None
    voice_executed_count = 0
    voice_cancelled_count = 0
    voice_menu_count = 0
    voice_executed_ids = set()

    if args.esp32_mic:

        try:

            from src.communication.audio_coordinator import (
                AudioCoordinator
            )

            coordinator = AudioCoordinator(
                port=args.audio_port,
                references=(
                    Path(__file__).resolve().parents[2] / "dataset/voice/references"
                )
            )

            coordinator.start()

            # Un mismo coordinador controla voz y bocina.

            audio = coordinator
            voice = coordinator

        except Exception as exc:

            print("[ESP32] Audio no disponible:", exc)

            coordinator = None
            audio = None
            voice = None

    elif args.voice_device:
        try:
            from src.communication.voice_worker import VoiceWorker

            voice = VoiceWorker(
                Path(__file__).resolve().parents[2] / "dataset/voice/references",
                args.voice_device
            )

            voice.start()

        except Exception as exc:
            print("[VOZ] No disponible:", exc)
            voice = None

    if args.audio_port and not args.esp32_mic:
        try:
            from src.communication.audio_worker import AudioWorker
            audio = AudioWorker(args.audio_port)
            audio.start()
        except Exception as exc:
            print("[AUDIO] No disponible:", exc)
            audio = None

    expected_public = 2 * PLAYERS + 1

    try:

        with csv_path.open(
            "x",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.writer(csv_file)

            writer.writerow([
                "frame",
                "timestamp",
                "fps",
                "vision_ms",
                "coordinator_ms",
                "public_observed",
                "public_ready",
                "hidden_elapsed",
                "hidden_ready",
                "state",
                "remaining",
                "registered",
            ])

            while True:

                acquired_at = monotonic()

                success, raw = camera.read()

                if previous_acquisition is not None:

                    gap_ms = (
                        acquired_at - previous_acquisition
                    ) * 1000

                    frame_gaps.append(gap_ms)

                    if gap_ms > 250:

                        large_gap_count += 1

                        print(
                            "[INTERVALO LARGO]",
                            f"{gap_ms:.3f} ms"
                        )

                previous_acquisition = acquired_at

                if not success:

                    failure = "Lectura de camara fallida"

                    break

                if raw.shape != (720, 1280, 3):

                    failure = (
                        f"Resolucion incompatible: {raw.shape}"
                    )

                    break

                frames += 1

                decision_allowed = False

                fps = frames / max(
                    0.001,
                    monotonic() - start
                )

                # La visualizacion tampoco muestra la region
                # oculta sin autorizacion.

                safe = visibility.prepare(
                    raw,
                    DealerVisibilityMode.VISIBLE_ONLY
                )

                display = safe.copy()

                panel = np.full(
                    (720, 360, 3),
                    23,
                    dtype=np.uint8
                )

                for i in range(1, PLAYERS + 1):

                    name = f"PLAYER_{i}"

                    zone = config.zone(name)

                    rectangle(
                        display,
                        zone.bounds,
                        GREEN
                    )

                    text(
                        display,
                        name,
                        zone.x1 + 8,
                        zone.y1 + 22
                    )

                rectangle(
                    display,
                    visibility.visible_bounds,
                    GREEN
                )

                rectangle(
                    display,
                    visibility.restricted_bounds,
                    YELLOW
                )

                hx1, hy1, hx2, hy2 = (
                    visibility.restricted_bounds
                )

                text(
                    display,
                    "REGION OCULTA PROTEGIDA",
                    hx1 + 12,
                    hy1 + 25,
                    YELLOW
                )

                text(
                    panel,
                    "V3 GESTUAL",
                    15, 30,
                    WHITE,
                    0.75
                )

                text(
                    panel,
                    f"Jugadores: {PLAYERS}  FPS: {fps:.2f}",
                    15, 60
                )

                if clearing_table:

                    # Analisis de las cuatro regiones.
                    # No se registra ninguna carta durante limpieza.

                    visual = adapter.process(
                        raw,
                        3,
                        include_dealer=True
                    )

                    visual = replace(
                        visual,
                        timestamp=acquired_at,
                        observations=tuple(
                            replace(
                                obs,
                                timestamp=acquired_at
                            )
                            for obs in visual.observations
                        )
                    )

                    clearing_ready = empty_table.observe(
                        visual
                    )

                    # Mantener protegida la presentacion.
                    # No publicar identidades de la limpieza.

                    if clearing_override:

                        text(
                            display,
                            "Verificacion omitida: confirma con ESPACIO",
                            250,
                            435,
                            YELLOW
                        )

                    elif clearing_ready:

                        text(
                            display,
                            "Mesa despejada",
                            250,
                            435,
                            GREEN
                        )

                    else:

                        text(
                            display,
                            "Retira todas las cartas",
                            250,
                            435,
                            YELLOW
                        )

                elif game.state in (
                    GameState.WELCOME,
                    GameState.SELECT_PLAYERS,
                    GameState.CONFIRM_START,
                    GameState.ROUND_MENU,
                    GameState.SHUFFLE_REQUIRED,
                    GameState.SESSION_ENDED,
                ):

                    # Los menus no autorizan reparto ni gestos.

                    pass

                elif (
                    game.state == GameState.INITIAL_DEAL
                    and official_history is None
                ):

                    # El reconocedor solo recibe una copia
                    # enmascarada y el recorte publico.

                    t0 = perf_counter()

                    visual = adapter.process(
                        safe,
                        PLAYERS,
                        include_dealer=True,
                        dealer_bounds=visibility.visible_bounds
                    )

                    # Utilizar la adquisicion real como
                    # referencia temporal de toda evidencia.

                    visual = replace(
                        visual,
                        timestamp=acquired_at,
                        observations=tuple(
                            replace(
                                obs,
                                timestamp=acquired_at
                            )
                            for obs in visual.observations
                        )
                    )

                    tracked = tracker.update(visual)

                    vision_ms = (
                        perf_counter() - t0
                    ) * 1000

                    vision_times.append(vision_ms)

                    t1 = perf_counter()

                    result = guard.update(
                        game,
                        raw,
                        visual,
                        tracked,
                        now=monotonic()
                    )

                    coordinator_ms = (
                        perf_counter() - t1
                    ) * 1000

                    coordinator_times.append(
                        coordinator_ms
                    )

                    public = result.public

                    hidden = result.hidden

                    observed = (
                        public.observed_count
                        if public is not None
                        else 0
                    )

                    ready = (
                        public.ready_count
                        if public is not None
                        else 0
                    )

                    hidden_elapsed = (
                        hidden.elapsed
                        if hidden is not None
                        else 0.0
                    )

                    hidden_ready = (
                        hidden.ready
                        if hidden is not None
                        else False
                    )

                    assert (
                        original_game.public_snapshot()
                        == original_snapshot
                    )

                    assert (
                        original_game.public_unknown_cards
                        == original_unknown
                    )

                    for obs in visual.observations:

                        x, y = (
                            int(obs.corner[0]),
                            int(obs.corner[1])
                        )

                        color = (
                            GREEN
                            if obs.confidence >= 0.85
                            else YELLOW
                        )

                        cv2.circle(
                            display,
                            (x, y),
                            4,
                            color,
                            -1
                        )

                        text(
                            display,
                            f"{obs.label} {obs.confidence:.1%}",
                            x,
                            max(20, y - 8),
                            color
                        )

                    text(
                        panel,
                        f"Vision: {vision_ms:.2f} ms",
                        15, 90
                    )

                    text(
                        panel,
                        f"Coordinador: {coordinator_ms:.2f} ms",
                        15, 115
                    )

                    text(
                        panel,
                        "CARTAS PUBLICAS",
                        15, 155,
                        WHITE,
                        0.60
                    )

                    text(
                        panel,
                        f"Detectadas: {observed}/{expected_public}",
                        15, 183
                    )

                    text(
                        panel,
                        f"Validadas: {ready}/{expected_public}",
                        15, 208
                    )

                    bar(
                        panel,
                        220,
                        ready / expected_public,
                        GREEN
                        if public is not None and public.ready
                        else YELLOW
                    )

                    text(
                        panel,
                        "CARTA OCULTA",
                        15, 270,
                        WHITE,
                        0.60
                    )

                    text(
                        panel,
                        f"Tiempo: {hidden_elapsed:.2f}/3.00s",
                        15, 300
                    )

                    bar(
                        panel,
                        312,
                        hidden_elapsed / 3.0,
                        GREEN if hidden_ready else YELLOW
                    )

                    texture = (
                        hidden.minimum_texture
                        if hidden is not None
                        else None
                    )

                    text(
                        panel,
                        (
                            f"Textura minima: {texture:.2%}"
                            if texture is not None
                            else "Textura minima: ---"
                        ),
                        15, 345
                    )

                    text(
                        panel,
                        f"ESTADO: {result.state.value}",
                        15, 395,
                        GREEN
                        if result.registered
                        else YELLOW
                    )

                    text(
                        panel,
                        f"Restantes oficiales: {game.remaining_count}",
                        15, 425
                    )

                    text(
                        panel,
                        "Repartir una carta a la vez.",
                        15, 475
                    )

                    text(
                        panel,
                        "No presionar ninguna tecla.",
                        15, 500
                    )

                    writer.writerow([
                        visual.frame_id,
                        acquired_at,
                        fps,
                        vision_ms,
                        coordinator_ms,
                        observed,
                        ready,
                        hidden_elapsed,
                        int(hidden_ready),
                        result.state.value,
                        game.remaining_count,
                        int(result.registered),
                    ])

                    if result.state.value == "ERROR":

                        failure = result.reason

                        print("[ERROR]", failure)

                        break

                    if result.registered:

                        # Ultima comprobacion inmediatamente
                        # antes de adoptar motor e historial.

                        transaction_age = (
                            monotonic() - acquired_at
                        )

                        if transaction_age > 0.50:

                            failure = (
                                "Transaccion caducada antes "
                                "de adoptar. No publicada."
                            )

                            print("[ERROR]", failure)

                            break

                        assert result.game is not game

                        assert result.history is not None

                        assert result.history.records[-1].event == (
                            GameEvent.HIDDEN_CARD_RESERVED
                        )

                        assert (
                            result.history.records[-1].payload
                            is None
                        )

                        # Adoptar ambos resultados juntos.

                        game, official_history = (
                            result.game,
                            result.history
                        )

                        if nfc_audit is not None:
                            nfc_audit.safe_observe(
                                game, official_history
                            )

                        tracker.reset()

                        reconciler.reset()

                        official_snapshot = (
                            game.public_snapshot()
                        )

                        official_unknown = (
                            game.public_unknown_cards
                        )

                        initial_remaining = (
                            game.remaining_count
                        )

                        initial_event_count = (
                            official_history.count
                        )

                        official_registrations += 1


                        assert official_registrations == (
                            session.completed_rounds + 1
                        )

                        assert game.remaining_count == (
                            round_start_remaining - 2 * (PLAYERS + 1)
                        )

                        assert official_history.count == (
                            2 * (PLAYERS + 1)
                        )

                        assert not game.dealer_revealed

                        assert official_history.verify_current(
                            game
                        )

                        print()
                        print("=" * 70)
                        print("[REGISTRADO] REPARTO AUTOMATICO")

                        print("Ronda:", game.round_number)

                        print("Ciclo:", session.deck_cycle)

                        print(
                            "Cartas al comenzar:",
                            round_start_remaining
                        )
                        print("=" * 70)

                        snapshot = game.public_snapshot()

                        for name, hand in snapshot["players"].items():

                            print(
                                name,
                                hand["cards"],
                                "| Total:",
                                hand["display_total"]
                            )

                        print(
                            "DEALER:",
                            snapshot["dealer"]["cards"]
                        )

                        print(
                            "Estado:",
                            game.state.value
                        )

                        print(
                            "Jugador activo:",
                            game.active_player
                        )

                        print(
                            "Cartas restantes:",
                            game.remaining_count
                        )

                        print(
                            "Eventos oficiales:",
                            official_history.count
                        )

                        print(
                            "Antiguedad al adoptar:",
                            f"{transaction_age * 1000:.3f} ms"
                        )

                        csv_file.flush()

                else:

                    snapshot = game.public_snapshot()

                    if game.state in (
                        GameState.PLAYER_TURN,
                        GameState.PLAYER_WAIT_CARD,
                    ):

                        reconciliation_frames += 1

                        # Dealer completamente excluido.
                        #
                        # La imagen de reconocimiento se
                        # prepara desde el mismo fotograma.

                        player_frame = visibility.prepare(
                            raw,
                            DealerVisibilityMode.EXCLUDED
                        )

                        reconciliation_start = perf_counter()

                        visual = adapter.process(
                            player_frame,
                            PLAYERS,
                            include_dealer=False
                        )

                        visual = replace(
                            visual,
                            timestamp=acquired_at,
                            observations=tuple(
                                replace(
                                    obs,
                                    timestamp=acquired_at
                                )
                                for obs in visual.observations
                            )
                        )

                        tracked = tracker.update(visual)

                        reconciliation = reconciler.update(
                            game,
                            visual,
                            tracked,
                            now=monotonic()
                        )

                        reconciliation_ms = (
                            perf_counter()
                            - reconciliation_start
                        ) * 1000

                        reconciliation_times.append(
                            reconciliation_ms
                        )

                        expected_zones = {
                            f"PLAYER_{i}"
                            for i in range(
                                1, PLAYERS + 1
                            )
                        }

                        assert set(
                            visual.processed_zones
                        ) == expected_zones

                        assert all(
                            obs.zone != "DEALER"
                            for obs in visual.observations
                        )

                        assert (
                            game.public_snapshot()
                            == official_snapshot
                        )

                        assert (
                            game.public_unknown_cards
                            == official_unknown
                        )

                        status = (
                            reconciliation.status.value
                        )

                        detailed_status = (
                            status,
                            reconciliation.reason,
                            reconciliation.missing,
                            reconciliation.unexpected,
                            reconciliation.pending,
                            reconciliation.duplicates,
                        )

                        if detailed_status != last_detailed_status:

                            if args.diagnostic and status != "RECONCILED":

                                print(
                                    "[DETALLE]",
                                    status,
                                    "| Ausentes:",
                                    reconciliation.missing,
                                    "| Inesperadas:",
                                    reconciliation.unexpected,
                                    "| Pendientes:",
                                    reconciliation.pending,
                                    "| Duplicadas:",
                                    reconciliation.duplicates
                                )

                            last_detailed_status = detailed_status

                        if status != last_reconciliation:

                            print(
                                "[MESA]",
                                status,
                                "|",
                                reconciliation.reason
                            )

                            last_reconciliation = status

                        for obs in visual.observations:

                            x, y = (
                                int(obs.corner[0]),
                                int(obs.corner[1])
                            )

                            color = (
                                GREEN
                                if obs.confidence >= 0.85
                                else YELLOW
                            )

                            cv2.circle(
                                display,
                                (x, y),
                                4,
                                color,
                                -1
                            )

                            text(
                                display,
                                f"{obs.label} {obs.confidence:.1%}",
                                x,
                                max(20, y - 8),
                                color
                            )

                        fresh = (
                            0 <= monotonic() - acquired_at <= 0.50
                        )

                        if game.state == GameState.PLAYER_WAIT_CARD:

                            recommendation_active = False

                            intelligence.invalidate(
                                "Esperando carta adicional"
                            )

                            text(
                                panel,
                                "ESPERANDO NUEVA CARTA",
                                15, 550,
                                YELLOW,
                                0.60
                            )

                            text(
                                panel,
                                f"Destinatario: {game.active_player}",
                                15, 578
                            )

                            text(
                                panel,
                                status,
                                15, 605,
                                YELLOW
                            )

                            if reconciliation.new_card_ready and fresh:

                                evidence = reconciliation.new_card

                                assert evidence is not None

                                label = evidence.label

                                recipient = game.active_player

                                assert evidence.zone == recipient

                                assert evidence.zone == (
                                    game.expected_recipient
                                )

                                assert label in (
                                    game.public_unknown_cards
                                )

                                assert evidence.ready

                                assert evidence.elapsed >= 3.0

                                assert evidence.minimum_confidence >= 0.85

                                assert evidence.candidate.frame_id == (
                                    visual.frame_id
                                )

                                assert evidence.candidate.timestamp == (
                                    acquired_at
                                )

                                before_hand = tuple(
                                    game.public_snapshot()
                                    ["players"][recipient]["cards"]
                                )

                                trial_game, trial_history = (
                                    apply_official_event(
                                        game,
                                        official_history,
                                        GameEvent.CARD_CONFIRMED,
                                        label
                                    )
                                )

                                after_hand = tuple(
                                    trial_game.public_snapshot()
                                    ["players"][recipient]["cards"]
                                )

                                assert after_hand == (
                                    before_hand + (label,)
                                )

                                if not (
                                    0 <= monotonic() - acquired_at <= 0.50
                                ):

                                    tracker.reset()

                                    reconciler.reset()

                                    print(
                                        "[BLOQUEADO] Carta adicional caducada"
                                    )

                                else:

                                    # Publicar motor e historial juntos.

                                    game, official_history = (
                                        trial_game,
                                        trial_history
                                    )

                                    if nfc_audit is not None:
                                        nfc_audit.safe_observe(
                                            game, official_history
                                        )

                                    additional_count += 1

                                    official_snapshot = (
                                        game.public_snapshot()
                                    )

                                    official_unknown = (
                                        game.public_unknown_cards
                                    )

                                    tracker.reset()

                                    reconciler.reset()

                                    intelligence.invalidate(
                                        "Nueva carta oficial"
                                    )

                                    last_reconciliation = None

                                    snapshot = game.public_snapshot()

                                    print()

                                    print(
                                        "[CARTA ADICIONAL REGISTRADA]"
                                    )

                                    print("Jugador:", recipient)

                                    print("Carta:", label)

                                    print("Mano:", after_hand)

                                    print(
                                        "Total:",
                                        snapshot["players"]
                                        [recipient]["display_total"]
                                    )

                                    print(
                                        "Estado:",
                                        game.state.value
                                    )

                                    print(
                                        "Jugador activo:",
                                        game.active_player
                                    )

                                    print(
                                        "Restantes:",
                                        game.remaining_count
                                    )

                                    print(
                                        "Eventos:",
                                        official_history.count
                                    )

                                    print()

                        elif reconciliation.reconciled and fresh:

                            intelligence_start = perf_counter()

                            intelligence.update(
                                game,
                                confirmed=True,
                                reconciled=True,
                                mismatches=(),
                                recovery_active=False,
                                session_blocked=False
                            )

                            intelligence_ms = (
                                perf_counter() - intelligence_start
                            ) * 1000

                            intelligence_times.append(
                                intelligence_ms
                            )

                            if intelligence_ms > 200:

                                slow_intelligence_count += 1

                                print(
                                    "[ANALISIS LARGO]",
                                    f"{intelligence_ms:.3f} ms"
                                )

                            publication = (
                                intelligence.publication
                            )

                            # La recomendacion tampoco debe
                            # publicarse con evidencia caducada.

                            fresh_after = (
                                0 <= monotonic() - acquired_at
                                <= 0.50
                            )

                            if publication.ready and fresh_after:

                                decision_allowed = True

                                recommendation = (
                                    publication.recommendation
                                )

                                assert recommendation is not None

                                if not recommendation_active:

                                    recommendation_active = True

                                    recommendation_count += 1

                                    print()
                                    print(
                                        "[MANO CONFIRMADA]"
                                    )

                                    print(
                                        "Jugador:",
                                        game.active_player
                                    )

                                    print(
                                        "Recomendacion:",
                                        recommendation.action
                                    )

                                    print(
                                        "Cartas restantes:",
                                        game.remaining_count
                                    )

                                    print(
                                        "Eventos oficiales:",
                                        official_history.count
                                    )

                                    print(
                                        "Confirmacion manual: NO"
                                    )

                                    print()

                                text(
                                    panel,
                                    "MESA CONFIRMADA",
                                    15, 550,
                                    GREEN,
                                    0.60
                                )

                                text(
                                    panel,
                                    "Recomendacion:",
                                    15, 578
                                )

                                text(
                                    panel,
                                    str(
                                        recommendation.action
                                    ),
                                    15, 605,
                                    GREEN,
                                    0.70
                                )

                            else:

                                if recommendation_active:

                                    recommendation_withdrawals += 1

                                    print(
                                        "[RECOMENDACION RETIRADA]"
                                    )

                                recommendation_active = False

                                intelligence.invalidate(
                                    "Publicacion no disponible o caducada"
                                )

                                text(
                                    panel,
                                    "RECOMENDACION NO DISPONIBLE",
                                    15, 550,
                                    YELLOW
                                )

                                text(
                                    panel,
                                    str(publication.reason)[:42],
                                    15, 578,
                                    YELLOW
                                )

                        else:

                            if recommendation_active:

                                recommendation_active = False

                                recommendation_withdrawals += 1

                                intelligence.invalidate(
                                    "Mesa no reconciliada"
                                )

                                print(
                                    "[RECOMENDACION RETIRADA]",
                                    reconciliation.reason
                                )

                            text(
                                panel,
                                "MESA SIN CONFIRMAR",
                                15, 550,
                                YELLOW,
                                0.60
                            )

                            text(
                                panel,
                                status,
                                15, 578,
                                YELLOW
                            )

                            text(
                                panel,
                                "Recomendacion bloqueada",
                                15, 605,
                                YELLOW
                            )

                        text(
                            panel,
                            f"Reconciliacion: {reconciliation_ms:.2f} ms",
                            15, 630
                        )

                    elif game.state in (
                        GameState.DEALER_REVEAL,
                        GameState.DEALER_TURN,
                        GameState.DEALER_WAIT_CARD,
                    ):

                        dealer_frames += 1

                        dealer_start = perf_counter()

                        decision_allowed = False

                        recommendation_active = False

                        reason = ""

                        can_process = True

                        # No reconocer la zona oculta mientras
                        # el reverso siga presente.

                        if game.state == GameState.DEALER_REVEAL:

                            x1, y1, x2, y2 = (
                                visibility.restricted_bounds
                            )

                            hidden_result = dealer_hidden_detector.detect(
                                raw[y1:y2, x1:x2].copy()
                            )

                            if hidden_result.present:

                                dealer_back_seen = True

                                can_process = False

                                reason = "DEALER: VOLTEA LA CARTA"

                            elif not dealer_back_seen:

                                can_process = False

                                reason = "Esperando reverso inicial"

                            elif not (
                                hidden_result.status.name == "INVALID_TEXTURE"
                                and hidden_result.object_count == 1
                                and hidden_result.candidate_count == 1
                                and 0 <= hidden_result.texture < 0.25
                            ):

                                can_process = False

                                reason = "Esperando carta frontal visible"

                            if not can_process:

                                dealer_gate.reset()

                                tracker.reset()

                        if can_process:

                            # Solo se alcanza esta rama despues
                            # de finalizar los turnos de jugadores.

                            assert game.active_player is None

                            full = visibility.prepare(
                                raw,
                                DealerVisibilityMode.FULL
                            )

                            display = full.copy()

                            rectangle(
                                display,
                                config.zone("DEALER").bounds,
                                GREEN
                            )

                            for number in range(1, PLAYERS + 1):

                                rectangle(
                                    display,
                                    config.zone(
                                        f"PLAYER_{number}"
                                    ).bounds,
                                    GREEN
                                )

                            visual = adapter.process(
                                full,
                                PLAYERS,
                                include_dealer=True,
                            )

                            visual = replace(
                                visual,
                                timestamp=acquired_at,
                                observations=tuple(
                                    replace(
                                        obs,
                                        timestamp=acquired_at
                                    )
                                    for obs in visual.observations
                                )
                            )

                            tracked = tracker.update(visual)

                            valid, label, reason = dealer_evidence(
                                game,
                                visual,
                                tracked,
                                dealer_gate,
                                monotonic()
                            )

                            for obs in visual.observations:

                                x, y = map(int, obs.corner)

                                color = (
                                    GREEN
                                    if obs.confidence >= 0.85
                                    else YELLOW
                                )

                                cv2.circle(
                                    display,
                                    (x, y),
                                    4,
                                    color,
                                    -1
                                )

                                text(
                                    display,
                                    f"{obs.label} {obs.confidence:.1%}",
                                    x,
                                    max(20, y - 8),
                                    color
                                )

                            if valid:

                                state_before = game.state

                                if state_before == GameState.DEALER_REVEAL:

                                    event = (
                                        GameEvent.HIDDEN_CARD_REVEALED
                                    )

                                    payload = label

                                elif state_before == GameState.DEALER_TURN:

                                    event = GameEvent.CONTINUE

                                    payload = None

                                else:

                                    event = GameEvent.CARD_CONFIRMED

                                    payload = label

                                    assert dealer_baseline is not None

                                    assert visual.frame_id > dealer_baseline[0]

                                    assert (
                                        tuple(snapshot["dealer"]["cards"])
                                        == dealer_baseline[1]
                                    )

                                    assert game.expected_recipient == "DEALER"

                                assert event in game.allowed_events

                                trial_game, trial_history = (
                                    apply_official_event(
                                        game,
                                        official_history,
                                        event,
                                        payload
                                    )
                                )

                                fresh = (
                                    0 <= monotonic() - acquired_at <= 0.50
                                )

                                if not fresh:

                                    tracker.reset()

                                    dealer_gate.reset()

                                    reason = "Transaccion caducada"

                                else:

                                    # Publicacion conjunta.

                                    game, official_history = (
                                        trial_game,
                                        trial_history
                                    )

                                    if nfc_audit is not None:
                                        nfc_audit.safe_observe(
                                            game, official_history
                                        )

                                    snapshot = game.public_snapshot()

                                    official_snapshot = snapshot

                                    official_unknown = (
                                        game.public_unknown_cards
                                    )

                                    if event == GameEvent.HIDDEN_CARD_REVEALED:

                                        dealer_reveals += 1

                                        assert dealer_reveals - round_offsets[3] == 1

                                        print()
                                        print("[REVELACION AUTOMATICA]")
                                        print("Carta:", payload)

                                    elif event == GameEvent.CONTINUE:

                                        dealer_evaluations += 1

                                        print()
                                        print("[EVALUACION AUTOMATICA DEALER]")

                                    else:

                                        dealer_additional_count += 1

                                        print()
                                        print("[CARTA ADICIONAL DEALER]")
                                        print("Carta:", payload)

                                    print(
                                        "Mano dealer:",
                                        snapshot["dealer"]["cards"]
                                    )

                                    print(
                                        "Total dealer:",
                                        snapshot["dealer"]["display_total"]
                                    )

                                    print("Estado:", game.state.value)

                                    print("Restantes:", game.remaining_count)

                                    print("Eventos:", official_history.count)

                                    if game.state == GameState.DEALER_WAIT_CARD:

                                        dealer_baseline = (
                                            visual.frame_id,
                                            tuple(snapshot["dealer"]["cards"])
                                        )

                                        print()
                                        print("[DEALER] COLOCA OTRA CARTA")

                                        reason = "DEALER: COLOCA OTRA CARTA"

                                    elif game.state == GameState.ROUND_RESULTS:

                                        dealer_baseline = None

                                        print()
                                        print("=" * 60)
                                        print("RESULTADOS OFICIALES")
                                        print("=" * 60)

                                        print(snapshot["results"])

                                        reason = "RONDA FINALIZADA"

                                    else:

                                        dealer_baseline = None

                                        reason = "Evaluando dealer"

                                    tracker.reset()

                                    dealer_gate.reset()

                        if reason != dealer_last_status:

                            if not reason.startswith("Validando carta:"):

                                print("[DEALER]", reason)

                            dealer_last_status = reason

                        dealer_times.append(
                            (perf_counter() - dealer_start) * 1000
                        )

                        text(
                            panel,
                            reason[:42],
                            15, 550,
                            YELLOW,
                            0.50
                        )

                    elif game.state == GameState.ROUND_RESULTS:

                        display = raw.copy()

                        text(
                            panel,
                            "RONDA FINALIZADA",
                            15, 550,
                            GREEN,
                            0.65
                        )

                        text(
                            panel,
                            "Resultados en terminal",
                            15, 578,
                            GREEN
                        )

                    else:

                        text(
                            panel,
                            "Estado no integrado",
                            15, 550,
                            YELLOW
                        )


                    text(
                        panel,
                        "REPARTO REGISTRADO",
                        15, 110,
                        GREEN,
                        0.65
                    )

                    y = 155

                    for name, hand in snapshot["players"].items():

                        text(
                            panel,
                            name,
                            15, y,
                            GREEN
                            if name == game.active_player
                            else WHITE
                        )

                        text(
                            panel,
                            " - ".join(hand["cards"]),
                            15, y + 26
                        )

                        text(
                            panel,
                            f"Total: {hand['display_total']}",
                            15, y + 50
                        )

                        y += 82

                    text(
                        panel,
                        "DEALER",
                        15, y
                    )

                    text(
                        panel,
                        " - ".join(
                            snapshot["dealer"]["cards"]
                        ),
                        15, y + 25
                    )

                    text(
                        panel,
                        f"Restantes: {game.remaining_count}",
                        15, y + 55
                    )

                    text(
                        panel,
                        f"Eventos: {official_history.count}",
                        15, y + 80
                    )

                    text(
                        panel,
                        game.state.value,
                        15, y + 110,
                        GREEN
                    )

                    text(
                        panel,
                        "1 dedo: HIT | 2 dedos: STAY",
                        15, 650,
                        GREEN
                    )

                text(
                    panel,
                    "S: Captura protegida | Q: Salir",
                    15, 695,
                    GRAY
                )


                # ==============================================
                # CONTROL GESTUAL EXCLUSIVO
                # ==============================================

                if audio is not None and audio.ready.is_set():
                    try:
                        audio_context = (
                            game.state.value,
                            game.round_number,
                            game.active_player,
                            game.player_count,
                            clearing_table
                        )

                        if audio_context != audio_last_context:
                            if coordinator is None:

                                from queue import Empty

                                while True:
                                    try:
                                        audio.messages.get_nowait()
                                        audio.messages.task_done()
                                    except Empty:
                                        break

                            else:

                                # El coordinador administra su propia cola.
                                # Invalidar el contexto antes del anuncio.
                                coordinator.set_context(None, ())

                            audio_last_context = audio_context

                            announcements = {
                                "WELCOME": ("Bienvenido", "Buena suerte"),
                                "SELECT_PLAYERS": ("Cuantos jugadores", ""),
                                "CONFIRM_START": (
                                    "Jugadores",
                                    str(game.player_count)
                                ),
                                "INITIAL_DEAL": ("Pase sus cartas", ""),
                                "PLAYER_TURN": (
                                    str(game.active_player).replace("PLAYER_", "J"),
                                    ""
                                ),
                                "PLAYER_WAIT_CARD": ("Otra carta", ""),
                                "DEALER_REVEAL": ("Revele la carta", ""),
                                "DEALER_WAIT_CARD": ("Otra carta dealer", ""),
                                "ROUND_RESULTS": ("Ronda terminada", ""),
                                "ROUND_MENU": ("Nueva ronda", ""),
                                "SESSION_ENDED": ("Fin del juego", "")
                            }

                            message = announcements.get(game.state.value)

                            if clearing_table:
                                message = ("Retire las cartas", "")

                            if message is not None:
                                audio.announce(*message)

                    except Exception as exc:
                        print("[AUDIO] Anuncio omitido:", exc)

                if voice is not None:

                    if clearing_table or game.state not in (
                        GameState.WELCOME,
                        GameState.SELECT_PLAYERS,
                        GameState.CONFIRM_START,
                        GameState.PLAYER_TURN,
                        GameState.ROUND_MENU
                    ):

                        voice.set_context(None, ())

                gesture_start = perf_counter()

                gesture_event = None

                gesture_result = None

                if (
                    official_history is not None
                    and game.state == GameState.PLAYER_TURN
                ):

                    active = game.active_player

                    current_context = (
                        game.round_number,
                        active,
                        official_history.count,
                        game.remaining_count,
                        tuple(sorted(game.public_unknown_cards)),
                    )

                    if gesture_context != current_context:

                        if gesture_pending is not None:

                            gesture_cancelled_count += 1

                        gesture_confirmation.deactivate()

                        gesture_pending = None

                        gesture_pending_context = None

                        gesture_pending_deadline = None

                        gesture_context = current_context

                        gesture_last_state = None

                    # Una nueva decision solo se habilita
                    # despues de reconciliar la mesa.

                    if (
                        gesture_confirmation.state
                        == ConfirmationState.INACTIVE
                        and gesture_pending is None
                        and decision_allowed
                        and recommendation_active
                    ):

                        gesture_confirmation.activate(active)

                        print(
                            "[GESTOS HABILITADOS]",
                            active
                        )

                    if (
                        gesture_confirmation.state
                        != ConfirmationState.INACTIVE
                        or gesture_pending is not None
                    ):

                        gx1, gy1, gx2, gy2 = gesture_zones[active]

                        gesture_roi = raw[
                            gy1:gy2,
                            gx1:gx2
                        ].copy()

                        assert gesture_roi.shape == (
                            120, 130, 3
                        )

                        gesture_detection = (
                            gesture_detector.detect(
                                gesture_roi
                            )
                        )

                        observed = gesture_detection.gesture

                        assert isinstance(observed, Gesture)

                        gesture_last_observation = observed

                        gesture_frames += 1

                        gesture_fresh = (
                            0 <= monotonic() - acquired_at <= 0.50
                        )

                        if not gesture_fresh:

                            if gesture_pending is not None:

                                gesture_cancelled_count += 1

                            gesture_pending = None

                            gesture_pending_context = None

                            gesture_pending_deadline = None

                            gesture_confirmation.deactivate()

                            gesture_last_state = None

                        elif gesture_pending is None:

                            gesture_result = (
                                gesture_confirmation.observe(
                                    active,
                                    observed,
                                    acquired_at,
                                    visual.frame_id
                                )
                            )

                            current_state = (
                                gesture_result.state
                            )

                            if current_state != gesture_last_state:

                                if (
                                    current_state
                                    == ConfirmationState.WAIT_RELEASE
                                    and gesture_last_state not in (
                                        ConfirmationState.WAIT_RELEASE,
                                        ConfirmationState.VERIFY_RELEASE,
                                    )
                                ):

                                    gesture_validations += 1

                                    print(
                                        "[GESTO VALIDADO]",
                                        active,
                                        gesture_result.candidate
                                    )

                                gesture_last_state = current_state

                            if gesture_result.newly_confirmed:

                                decision = gesture_result.decision

                                assert decision is not None

                                assert decision.player == active

                                assert decision.frame_id == (
                                    visual.frame_id
                                )

                                assert decision.gesture in (
                                    Gesture.HIT,
                                    Gesture.STAY
                                )

                                assert decision.decision_id not in (
                                    gesture_executed_ids
                                )

                                gesture_pending = decision

                                gesture_pending_context = (
                                    current_context
                                )

                                gesture_pending_deadline = (
                                    monotonic()
                                    + GESTURE_PENDING_SECONDS
                                )

                                gesture_confirmed_count += 1

                                print(
                                    "[GESTO CONFIRMADO]",
                                    active,
                                    decision.gesture,
                                    "| ID:",
                                    decision.decision_id
                                )

                        # La decision confirmada conserva
                        # su identidad original, pero nunca
                        # sustituye la reconciliacion visual.

                        if gesture_pending is not None:

                            invalid_pending = (
                                gesture_pending_context
                                != current_context

                                or monotonic()
                                > gesture_pending_deadline

                                or observed != Gesture.NONE
                            )

                            if invalid_pending:

                                gesture_cancelled_count += 1

                                print(
                                    "[GESTO CANCELADO]",
                                    gesture_pending.decision_id,
                                    "| Contexto, plazo o retirada invalida"
                                )

                                gesture_pending = None

                                gesture_pending_context = None

                                gesture_pending_deadline = None

                                gesture_confirmation.deactivate()

                                gesture_last_state = None

                            elif (
                                decision_allowed
                                and recommendation_active
                                and 0 <= monotonic() - acquired_at <= 0.50
                            ):

                                gesture_event = (
                                    GameEvent.HIT
                                    if gesture_pending.gesture
                                    == Gesture.HIT
                                    else GameEvent.STAND
                                )

                        # Conservar solo el contorno del ROI.

                        rectangle(
                            display,
                            gesture_zones[active],
                            GREEN
                            if gesture_pending is not None
                            else YELLOW
                        )


                else:

                    if gesture_pending is not None:

                        gesture_cancelled_count += 1

                    gesture_confirmation.deactivate()

                    gesture_context = None

                    gesture_pending = None

                    gesture_pending_context = None

                    gesture_pending_deadline = None

                    gesture_last_state = None

                # ==============================================
                # EJECUCION OFICIAL DE LA DECISION
                # ==============================================

                voice_event = None

                if voice is not None and game.state not in (
                    GameState.WELCOME,
                    GameState.SELECT_PLAYERS,
                    GameState.CONFIRM_START,
                    GameState.ROUND_MENU
                ):

                    voice_allowed = (
                        game.state == GameState.PLAYER_TURN
                        and official_history is not None
                        and decision_allowed
                        and recommendation_active
                        and not clearing_table
                        and 0 <= monotonic() - acquired_at <= 0.50
                        and gesture_event is None
                    )

                    if voice_allowed:

                        voice_context = (
                            game.round_number,
                            game.active_player,
                            official_history.count
                        )

                        voice.set_context(
                            voice_context,
                            ("hit", "comer", "stay", "plantarse")
                        )

                        command = voice.poll(voice_context)

                        candidate = {
                            "HIT": GameEvent.HIT,
                            "STAY": GameEvent.STAND
                        }.get(command)

                        if (
                            candidate is not None
                            and candidate in game.allowed_events
                        ):
                            voice_event = candidate

                    else:

                        voice.set_context(None, ())

                from_voice = voice_event is not None

                if from_voice:

                    gesture_event = voice_event

                    voice.set_context(None, ())

                    if gesture_pending is not None:
                        gesture_cancelled_count += 1

                if gesture_event is not None:

                    assert from_voice or gesture_pending is not None

                    assert game.state == GameState.PLAYER_TURN

                    if not from_voice:
                        assert gesture_pending.player == (
                            game.active_player
                        )

                    assert gesture_event in game.allowed_events

                    player_before = game.active_player

                    if from_voice:

                        decision_id = (
                            game.round_number,
                            game.active_player,
                            official_history.count,
                            "VOICE"
                        )

                        assert decision_id not in voice_executed_ids

                    else:

                        decision_id = gesture_pending.decision_id

                        assert decision_id not in gesture_executed_ids

                    trial_game, trial_history = (
                        apply_official_event(
                            game,
                            official_history,
                            gesture_event
                        )
                    )

                    if not (
                        0 <= monotonic() - acquired_at <= 0.50
                        and (
                            from_voice
                            or monotonic() <= gesture_pending_deadline
                        )
                    ):

                        if from_voice:
                            voice_cancelled_count += 1
                        else:
                            gesture_cancelled_count += 1

                        print(
                            "[VOZ CANCELADA]"
                            if from_voice else
                            "[GESTO CANCELADO]",
                            decision_id,
                            "| Evidencia caducada"
                        )

                    else:

                        game, official_history = (
                            trial_game,
                            trial_history
                        )

                        if nfc_audit is not None:
                            nfc_audit.safe_observe(
                                game, official_history
                            )

                        if from_voice:

                            voice_executed_ids.add(decision_id)
                            voice_executed_count += 1

                        else:

                            gesture_executed_ids.add(decision_id)
                            gesture_executed_count += 1

                        if gesture_event == GameEvent.HIT:

                            hit_count += 1

                        else:

                            stay_count += 1

                        official_snapshot = (
                            game.public_snapshot()
                        )

                        official_unknown = (
                            game.public_unknown_cards
                        )

                        print()

                        print(
                            "[DECISION VOCAL OFICIAL]"
                            if from_voice else
                            "[DECISION GESTUAL OFICIAL]",
                            player_before,
                            gesture_event.value,
                            "| ID:",
                            decision_id
                        )

                        print(
                            "Estado:",
                            game.state.value
                        )

                        print(
                            "Jugador activo:",
                            game.active_player
                        )

                        print(
                            "Restantes:",
                            game.remaining_count
                        )

                        print(
                            "Eventos:",
                            official_history.count
                        )

                        print()

                    # Consumir o cancelar la decision una
                    # sola vez, sin reutilizar su identificador.

                    gesture_pending = None

                    gesture_pending_context = None

                    gesture_pending_deadline = None

                    gesture_confirmation.deactivate()

                    gesture_context = None

                    gesture_last_state = None

                    recommendation_active = False

                    decision_allowed = False

                    tracker.reset()

                    reconciler.reset()

                    intelligence.invalidate(
                        "Decision vocal procesada"
                        if from_voice else
                        "Decision gestual procesada"
                    )

                    last_reconciliation = None

                gesture_times.append(
                    (perf_counter() - gesture_start) * 1000
                )



                # ==============================================
                # PANEL DEFINITIVO V3
                # ==============================================

                panel_start = perf_counter()

                panel_action = None

                panel_progress = 0.0

                panel_validated = False

                panel_instruction = (
                    "1 dedo: HIT | 2 dedos: STAY"
                )

                panel_messages = ()

                panel_state = game.state.value

                if panel_state == "PLAYER_TURN":

                    if gesture_pending is not None:

                        panel_action = (
                            gesture_pending.gesture.value
                        )

                        panel_progress = 1.0

                        panel_validated = True

                        panel_instruction = (
                            "Verificando mesa..."
                        )

                    elif (
                        gesture_result is not None
                        and gesture_result.player
                            == game.active_player
                        and gesture_event is None
                        and gesture_confirmation.state
                            != ConfirmationState.INACTIVE
                    ):

                        candidate = gesture_result.candidate

                        if candidate is not None:

                            panel_action = candidate.value

                            panel_progress = (
                                gesture_result.gesture_progress
                            )

                        if gesture_result.state in (
                            ConfirmationState.WAIT_RELEASE,
                            ConfirmationState.VERIFY_RELEASE,
                        ):

                            panel_validated = True

                            panel_progress = 1.0

                            panel_instruction = (
                                "Retira los dedos"
                            )

                    if not decision_allowed:

                        panel_messages = (
                            (
                                "Verificando cartas.",
                                (0, 220, 255)
                            ),
                        )

                    else:

                        panel_messages = (
                            (
                                "Mesa reconciliada",
                                (80, 230, 70)
                            ),
                        )

                elif panel_state == "INITIAL_DEAL":

                    panel_messages = (
                        (
                            "Realiza el reparto inicial.",
                            (255, 255, 255)
                        ),
                        (
                            "Validacion automatica.",
                            (255, 255, 255)
                        ),
                    )

                elif panel_state == "PLAYER_WAIT_CARD":

                    panel_messages = (
                        (
                            "Coloca otra carta.",
                            (0, 220, 255)
                        ),
                    )

                elif panel_state == "DEALER_REVEAL":

                    panel_messages = (
                        (
                            "Dealer: voltea la carta oculta.",
                            (0, 220, 255)
                        ),
                    )

                elif panel_state == "DEALER_WAIT_CARD":

                    panel_messages = (
                        (
                            "Dealer: coloca otra carta.",
                            (0, 220, 255)
                        ),
                    )

                elif panel_state == "DEALER_TURN":

                    panel_messages = (
                        (
                            "Evaluando mano del dealer.",
                            (255, 255, 255)
                        ),
                    )

                if clearing_table:

                    if clearing_override:

                        panel_messages = (
                            (
                                "Verificacion visual omitida.",
                                (0, 220, 255)
                            ),
                            (
                                "Comprueba fisicamente la mesa.",
                                (255, 255, 255)
                            ),
                            (
                                "ESPACIO: Confirmar barajado"
                                if game.state == GameState.SHUFFLE_REQUIRED
                                else "ESPACIO: Confirmar mesa",
                                (80, 230, 70)
                            ),
                            (
                                "M: Cancelar omision",
                                (255, 255, 255)
                            ),
                        )

                    elif game.state == GameState.SHUFFLE_REQUIRED:

                        panel_messages = (
                            (
                                "Recoge y mezcla las 52 cartas.",
                                (0, 220, 255)
                            ),
                            (
                                "ESPACIO: Confirmar barajado"
                                if clearing_ready
                                else "Retira todas las cartas.",
                                (80, 230, 70)
                                if clearing_ready
                                else (0, 220, 255)
                            ),
                            (
                                "J: Cambiar jugadores | M: Omitir",
                                (255, 255, 255)
                            ),
                        )

                    else:

                        panel_messages = (
                            (
                                "Despeja todas las regiones.",
                                (255, 255, 255)
                            ),
                            (
                                f"Verificacion: "
                                f"{empty_table.count}/10",
                                (255, 255, 255)
                            ),
                            (
                                "ESPACIO: Confirmar mesa"
                                if clearing_ready
                                else "M: Omitir verificacion visual.",
                                (80, 230, 70)
                                if clearing_ready
                                else (0, 220, 255)
                            ),
                        )

                elif game.state == GameState.WELCOME:

                    panel_messages = (
                        (
                            "Bienvenido a BlackJack 21",
                            (255, 255, 255)
                        ),
                        (
                            "ESPACIO: Iniciar",
                            (255, 255, 255)
                        ),
                    )

                elif game.state == GameState.SELECT_PLAYERS:

                    panel_messages = (
                        (
                            "Selecciona jugadores:",
                            (255, 255, 255)
                        ),
                        (
                            "1, 2 o 3",
                            (80, 230, 70)
                        ),
                    )

                elif game.state == GameState.CONFIRM_START:

                    panel_messages = (
                        (
                            f"Jugadores: {game.player_count}",
                            (255, 255, 255)
                        ),
                        (
                            "ESPACIO: Confirmar",
                            (80, 230, 70)
                        ),
                        (
                            "R: Regresar",
                            (255, 255, 255)
                        ),
                    )

                elif game.state == GameState.ROUND_MENU:

                    panel_messages = (
                        (
                            "ESPACIO: Nueva ronda",
                            (80, 230, 70)
                        ),
                        (
                            "J: Cambiar jugadores",
                            (255, 255, 255)
                        ),
                        (
                            "Q: Finalizar sesion",
                            (255, 255, 255)
                        ),
                    )

                # Normalizar nombre del gesto.
                # Compatible con Enum HIT/STAY.

                if panel_action is not None:

                    panel_action = str(
                        panel_action
                    ).upper()

                current_tracker = locals().get("tracked")

                if (
                    current_tracker is not None
                    and current_tracker.timestamp != acquired_at
                ):

                    current_tracker = None

                if gesture_event is not None:

                    current_tracker = None

                current_visual = locals().get("visual")

                panel_vision_ms = (
                    current_visual.total_ms
                    if current_visual is not None
                    and current_visual.timestamp == acquired_at
                    else 0.0
                )

                panel_stable = (
                    len(current_tracker.candidates)
                    if current_tracker is not None
                    else 0
                )

                panel_fps = (
                    1000.0 / mean(frame_gaps[-40:])
                    if frame_gaps
                    and mean(frame_gaps[-40:]) > 0
                    else 0.0
                )

                lateral = definitive_panel.render_gesture(
                    game,
                    session,
                    intelligence.publication,
                    action=panel_action,
                    progress=panel_progress,
                    validated=panel_validated,
                    instruction=panel_instruction,
                    camera_active=True,
                    fps=panel_fps,
                    vision_ms=panel_vision_ms,
                    stable_count=panel_stable,
                    tracker_result=current_tracker,
                    messages=panel_messages,
                    clearing=clearing_table,
                    blocked=False
                )

                panel_times.append(
                    (perf_counter() - panel_start) * 1000
                )

                composition_start = perf_counter()

                combined = compose_side_panel(
                    display,
                    lateral,
                    config
                )

                composition_times.append(
                    (perf_counter() - composition_start) * 1000
                )

                last_display = combined

                cv2.imshow(
                    "BlackJack 21 - V3 Gestual",
                    combined
                )

                key = cv2.waitKey(1) & 0xFF

                # ==============================================
                # COMANDOS VOCALES DE MENU
                # ==============================================

                if voice is not None:

                    from src.communication.voice_commands import (
                        allowed_words
                    )

                    menu_states = (
                        GameState.WELCOME,
                        GameState.SELECT_PLAYERS,
                        GameState.CONFIRM_START,
                        GameState.ROUND_MENU
                    )

                    if (
                        game.state in menu_states
                        and not clearing_table
                    ):

                        menu_context = (
                            "MENU",
                            game.state.value,
                            game.round_number,
                            game.player_count
                        )

                        voice.set_context(
                            menu_context,
                            allowed_words(game.state)
                        )

                        if key != 255:

                            # La entrada fisica tiene prioridad.
                            voice.set_context(None, ())

                        elif monotonic() - menu_last_key_time >= 0.75:

                            menu_command = voice.poll(
                                menu_context
                            )

                            menu_mapping = {
                                GameState.WELCOME: {
                                    "YES": 32
                                },
                                GameState.SELECT_PLAYERS: {
                                    "PLAYERS_1": ord("1"),
                                    "PLAYERS_2": ord("2"),
                                    "PLAYERS_3": ord("3")
                                },
                                GameState.CONFIRM_START: {
                                    "YES": 32,
                                    "NO": ord("r")
                                },
                                GameState.ROUND_MENU: {
                                    "YES": 32,
                                    "NO": ord("j")
                                }
                            }

                            voice_key = menu_mapping.get(
                                game.state, {}
                            ).get(menu_command)

                            if voice_key is not None:

                                key = voice_key

                                voice_menu_count += 1

                                voice.set_context(None, ())

                                print(
                                    "[MENU VOCAL]",
                                    game.state.value,
                                    menu_command
                                )

                            elif menu_command is not None:

                                voice.set_context(None, ())

                    elif game.state != GameState.PLAYER_TURN:
                        voice.set_context(None, ())


                if key in (ord("v"), ord("V")):

                    panel_now = monotonic()

                    if panel_now - panel_last_switch >= 0.50:

                        version = definitive_panel.toggle()

                        panel_last_switch = panel_now

                        print(
                            "[PANEL VISUAL]",
                            version
                        )


                if key in (
                    ord("h"), ord("H"),
                    ord("p"), ord("P"),
                ):

                    gesture_keyboard_ignored += 1

                    print(
                        "[TECLADO IGNORADO] "
                        "Utiliza los gestos."
                    )

                if key in (
                    ord("q"),
                    ord("Q"),
                    27
                ):

                    if game.state == GameState.ROUND_RESULTS:

                        verify_round()

                        archived = session.open_round_menu(
                            game,
                            official_history
                        )

                        print(
                            "[RONDA ARCHIVADA]",
                            archived.round_number
                        )

                        official_history = None

                    if official_history is None:

                        session.finish(game)

                    # Si existe historial incompleto,
                    # conservarlo sin alterar sus eventos.

                    break

                # Omision excepcional, exclusiva de preparacion.

                if (
                    clearing_table
                    and official_history is None
                    and game.state in (
                        GameState.INITIAL_DEAL,
                        GameState.SHUFFLE_REQUIRED,
                    )
                    and key in (ord("m"), ord("M"))
                ):

                    override_now = monotonic()

                    if override_now - override_last_key_time >= 0.75:

                        clearing_override = not clearing_override

                        if clearing_override:

                            print(
                                "[MESA] Omision excepcional habilitada."
                            )

                            print(
                                "Comprueba fisicamente la mesa."
                            )

                            print(
                                "ESPACIO: Confirmar | M: Cancelar"
                            )

                        else:

                            print(
                                "[MESA] Verificacion visual restaurada."
                            )

                    override_last_key_time = override_now

                # Proteger transiciones de menu contra
                # repeticiones de teclas.

                if key in (
                    32,
                    ord("1"),
                    ord("2"),
                    ord("3"),
                    ord("j"),
                    ord("J"),
                    ord("r"),
                    ord("R"),
                ):

                    menu_now = monotonic()

                    menu_key_allowed = (
                        menu_now - menu_last_key_time >= 0.75
                    )

                    menu_last_key_time = menu_now

                    if menu_key_allowed:

                        prepare_round = False

                        authorize_round = False

                        if clearing_table:

                            if (
                                game.state == GameState.SHUFFLE_REQUIRED
                                and key in (ord("j"), ord("J"))
                            ):

                                session.change_players(game)

                                clearing_table = False

                                clearing_ready = False

                                clearing_override = False

                                clearing_last_manual = False

                                empty_table.reset()

                            elif key == 32:

                                if not empty_table.ready and not clearing_override:

                                    clearing_rejections += 1

                                    print(
                                        "[MESA OCUPADA]",
                                        "Preparacion rechazada."
                                    )

                                else:

                                    clearing_last_manual = clearing_override

                                    if clearing_override:

                                        clearing_override_confirmations += 1

                                        print(
                                            "[MESA] Confirmacion excepcional del operador."
                                        )

                                    else:

                                        empty_table.require_confirmation(
                                            confirmed=True
                                        )

                                        clearing_confirmations += 1

                                    clearing_override = False

                                    if game.state == (
                                        GameState.SHUFFLE_REQUIRED
                                    ):

                                        session.confirm_shuffle(
                                            game,
                                            confirmed=True
                                        )

                                        assert game.remaining_count == 52

                                        assert len(
                                            game.public_unknown_cards
                                        ) == 52

                                        print(
                                            "[BARAJADO CONFIRMADO]",
                                            "Ciclo:",
                                            session.deck_cycle
                                        )

                                        # Exigir otra verificacion
                                        # antes de autorizar reparto.

                                        prepare_round = True

                                    elif game.state == (
                                        GameState.INITIAL_DEAL
                                    ):

                                        authorize_round = True

                        elif game.state == GameState.WELCOME:

                            if key == 32:

                                game.dispatch(
                                    GameEvent.CONTINUE
                                )

                        elif game.state == GameState.SELECT_PLAYERS:

                            if key in (
                                ord("1"),
                                ord("2"),
                                ord("3"),
                            ):

                                session.select_players(
                                    game,
                                    int(chr(key))
                                )

                        elif game.state == GameState.CONFIRM_START:

                            if key == 32:

                                session.confirm_players(
                                    game,
                                    confirmed=True
                                )

                                prepare_round = True

                            elif key in (
                                ord("r"),
                                ord("R"),
                            ):

                                session.cancel_players(game)

                        elif game.state == GameState.ROUND_RESULTS:

                            if key == 32:

                                verify_round()

                                archived = session.open_round_menu(
                                    game,
                                    official_history
                                )

                                print()
                                print(
                                    "[RONDA ARCHIVADA]",
                                    archived.round_number
                                )

                                print(
                                    "Consumo:",
                                    archived.cards_consumed
                                )

                                print(
                                    "Eventos:",
                                    archived.event_count
                                )

                                print(
                                    "Restantes:",
                                    archived.remaining_count
                                )

                                official_history = None

                                official_snapshot = None

                                official_unknown = None

                                reset_round_evidence()

                                recommendation_active = False

                        elif game.state == GameState.ROUND_MENU:

                            if key == 32:

                                session.new_round(game)

                                prepare_round = True

                            elif key in (
                                ord("j"),
                                ord("J"),
                            ):

                                session.change_players(game)

                        # Reiniciar exclusivamente evidencia
                        # y contexto de la siguiente ronda.

                        if prepare_round:

                            assert game.state in (
                                GameState.INITIAL_DEAL,
                                GameState.SHUFFLE_REQUIRED,
                            )

                            assert official_history is None

                            reset_round_evidence()

                            PLAYERS = game.player_count

                            expected_public = 2 * PLAYERS + 1

                            clearing_table = True

                            clearing_ready = False

                            clearing_override = False

                            clearing_last_manual = False

                            recommendation_active = False

                            decision_allowed = False

                            last_reconciliation = None

                            last_intelligence = None

                            dealer_back_seen = False

                            dealer_last_status = None

                            dealer_baseline = None

                            gesture_pending = None

                            gesture_pending_context = None

                            gesture_pending_deadline = None

                            gesture_context = None

                            gesture_last_state = None

                            initial_remaining = None

                            initial_event_count = None

                            official_snapshot = None

                            official_unknown = None

                            print(
                                "[PREPARACION DE RONDA]",
                                game.round_number
                            )

                            print("Jugadores:", PLAYERS)

                            print(
                                "Cartas disponibles:",
                                game.remaining_count
                            )

                            print(
                                "Ciclo:",
                                session.deck_cycle
                            )

                            print(
                                "Estado:",
                                game.state.value
                            )

                        if authorize_round:

                            assert game.state == (
                                GameState.INITIAL_DEAL
                            )

                            assert game.deal_progress == 0

                            assert official_history is None

                            reset_round_evidence()

                            original_game = game

                            original_snapshot = (
                                game.public_snapshot()
                            )

                            original_unknown = (
                                game.public_unknown_cards
                            )

                            round_start_remaining = (
                                game.remaining_count
                            )

                            round_offsets = (
                                hit_count,
                                stay_count,
                                additional_count,
                                dealer_reveals,
                                dealer_evaluations,
                                dealer_additional_count,
                            )

                            guard.authorize(game)

                            if nfc_audit is not None:
                                nfc_audit.begin_initial(
                                    game.round_number
                                )

                            clearing_table = False

                            clearing_ready = False

                            print()
                            print(
                                "[MESA CONFIRMADA POR OPERADOR]"
                                if clearing_last_manual
                                else "[MESA DESPEJADA CONFIRMADA]"
                            )

                            clearing_override = False

                            print(
                                "[REPARTO AUTORIZADO]",
                                game.round_number
                            )

                            print(
                                "Cartas disponibles:",
                                round_start_remaining
                            )

                            print(
                                "Realiza el reparto inicial."
                            )

                if key in (
                    ord("s"),
                    ord("S")
                ):

                    captures += 1

                    filename = directory / (
                        f"{captures:03d}_public.png"
                    )

                    assert cv2.imwrite(
                        str(filename),
                        last_display
                    )

                    print("[CAPTURA]", filename)

    finally:

        if nfc_worker is not None:

            try:
                if not nfc_worker.close():
                    nfc_error = "Cierre NFC incompleto"
            except Exception as exc:
                nfc_error = type(exc).__name__

        if coordinator is not None:

            coordinator.close()

        else:

            if voice is not None:
                voice.close()

            if audio is not None:
                audio.close()

        camera.release()

        cv2.destroyAllWindows()

    duration = monotonic() - start

    assert protected == {
        p: digest(p)
        for p in Path("src").rglob("*.py")
    }

    assert subprocess.check_output(
        ["git", "rev-parse", "HEAD"]
    ) == head_before

    assert subprocess.check_output(
        ["git", "status", "--short"]
    ) == status_before

    print()
    print("=" * 70)
    print("RESULTADOS BLACKJACK21 V3 GESTUAL")
    print("=" * 70)

    print("Jugadores:", PLAYERS)
    print("Fotogramas:", frames)
    print("Fotogramas con reconocimiento:", len(vision_times))
    print("Duracion:", f"{duration:.3f}s")

    print(
        "FPS promedio global:",
        f"{frames / max(duration, 0.001):.3f}"
    )

    print(
        "Vision promedio:",
        f"{mean(vision_times):.3f} ms"
        if vision_times
        else "N/A"
    )

    print(
        "Vision maxima:",
        f"{max(vision_times):.3f} ms"
        if vision_times
        else "N/A"
    )

    print(
        "Coordinador promedio:",
        f"{mean(coordinator_times):.3f} ms"
        if coordinator_times
        else "N/A"
    )

    print(
        "Coordinador maximo:",
        f"{max(coordinator_times):.3f} ms"
        if coordinator_times
        else "N/A"
    )

    print(
        "Registros automaticos:",
        official_registrations
    )

    if official_history is not None:

        assert official_history.verify_current(game)

        assert (
            game.public_snapshot()
            == official_snapshot
        )

        assert (
            game.public_unknown_cards
            == official_unknown
        )

    print()
    print("RECONCILIACION AUTOMATICA")
    print("Fotogramas:", reconciliation_frames)

    print(
        "Procesamiento promedio:",
        f"{mean(reconciliation_times):.3f} ms"
        if reconciliation_times
        else "N/A"
    )

    print(
        "Procesamiento maximo:",
        f"{max(reconciliation_times):.3f} ms"
        if reconciliation_times
        else "N/A"
    )

    print(
        "Habilitaciones de recomendacion:",
        recommendation_count
    )

    print(
        "Retiradas de recomendacion:",
        recommendation_withdrawals
    )

    print(
        "Recomendacion activa al finalizar:",
        recommendation_active
    )

    print()
    print("AUDITORIA TEMPORAL")

    print(
        "Intervalo promedio entre fotogramas:",
        f"{mean(frame_gaps):.3f} ms"
        if frame_gaps else "N/A"
    )

    print(
        "Intervalo maximo entre fotogramas:",
        f"{max(frame_gaps):.3f} ms"
        if frame_gaps else "N/A"
    )

    print(
        "Intervalos superiores a 250 ms:",
        large_gap_count
    )

    print(
        "Llamadas al sistema inteligente:",
        len(intelligence_times)
    )

    print(
        "Tiempo inteligente promedio:",
        f"{mean(intelligence_times):.3f} ms"
        if intelligence_times else "N/A"
    )

    print(
        "Tiempo inteligente maximo:",
        f"{max(intelligence_times):.3f} ms"
        if intelligence_times else "N/A"
    )

    print(
        "Llamadas superiores a 200 ms:",
        slow_intelligence_count
    )

    print()
    print("TURNO AUTOMATICO DEALER")

    print("Fotogramas dealer:", dealer_frames)

    print(
        "Procesamiento dealer promedio:",
        f"{mean(dealer_times):.3f} ms"
        if dealer_times else "N/A"
    )

    print(
        "Procesamiento dealer maximo:",
        f"{max(dealer_times):.3f} ms"
        if dealer_times else "N/A"
    )

    print("Revelaciones automaticas:", dealer_reveals)

    print("Evaluaciones automaticas:", dealer_evaluations)

    print("Cartas adicionales dealer:", dealer_additional_count)

    print(
        "Rondas completas durante la sesion:",
        session.completed_rounds
        + int(game.state == GameState.ROUND_RESULTS)
    )

    print(
        "Ronda incompleta al finalizar:",
        official_history is not None
        and game.state != GameState.ROUND_RESULTS
    )

    if game.state == GameState.ROUND_RESULTS:

        assert dealer_reveals - round_offsets[3] == 1

        assert official_history.verify_current(game)

        print("[PASS] Ronda completa reproducible.")

        print(
            "Resultados oficiales:",
            game.public_snapshot()["results"]
        )

    print()
    print("PANELES DEFINITIVOS V3")

    print("Renderizados:", definitive_panel.renders)

    print("Reutilizaciones:", definitive_panel.reuses)

    print("Cambios A/B:", definitive_panel.switches)

    print(
        "Actualizaciones del relleno:",
        definitive_panel.overlay_updates
    )

    print(
        "Reutilizaciones del relleno:",
        definitive_panel.overlay_reuses
    )

    print(
        "Procesamiento del panel promedio:",
        f"{mean(panel_times):.3f} ms"
        if panel_times else "N/A"
    )

    print(
        "Procesamiento del panel maximo:",
        f"{max(panel_times):.3f} ms"
        if panel_times else "N/A"
    )

    print(
        "Composicion promedio:",
        f"{mean(composition_times):.3f} ms"
        if composition_times else "N/A"
    )

    print()

    print("INTEGRACION GESTUAL")

    print("Fotogramas gestuales:", gesture_frames)

    print("Gestos validados:", gesture_validations)

    print("Gestos confirmados:", gesture_confirmed_count)

    print("Gestos ejecutados:", gesture_executed_count)

    print("Gestos cancelados:", gesture_cancelled_count)

    print("Teclas HIT/STAY ignoradas:", gesture_keyboard_ignored)

    print(
        "Procesamiento gestual promedio global:",
        f"{mean(gesture_times):.3f} ms"
        if gesture_times else "N/A"
    )

    print(
        "Procesamiento gestual maximo:",
        f"{max(gesture_times):.3f} ms"
        if gesture_times else "N/A"
    )

    assert (
        gesture_executed_count + voice_executed_count
        == hit_count + stay_count
    )

    assert len(voice_executed_ids) == voice_executed_count

    print("Decisiones vocales ejecutadas:", voice_executed_count)
    print("Decisiones vocales canceladas:", voice_cancelled_count)
    print("Comandos vocales de menu:", voice_menu_count)

    if coordinator is not None:

        audio_stats = coordinator.statistics()

        print()
        print("ESTADISTICAS DE AUDIO ESP32")

        print(
            "Anuncios reproducidos:",
            audio_stats["announcements"]
        )

        print(
            "Capturas INMP441:",
            audio_stats["captures"]
        )

        print(
            "Reconocimientos vocales:",
            audio_stats["recognized"]
        )

        print(
            "Capturas descartadas:",
            audio_stats["discarded"]
        )

        print(
            "Incidencias:",
            audio_stats["error"] or "Ninguna registrada"
        )

        print(
            "Hilo ESP32 finalizado:",
            not coordinator.thread.is_alive()
            if coordinator.thread is not None
            else True
        )

    assert len(gesture_executed_ids) == gesture_executed_count

    assert gesture_executed_count <= gesture_confirmed_count

    print("[PASS] Decisiones oficiales gestuales y vocales verificadas.")

    print("[PASS] Identificadores de decisiones unicos.")

    print()

    print("ACCIONES OFICIALES")
    print("Decisiones HIT:", hit_count)
    print("Decisiones STAY:", stay_count)
    print("Cartas adicionales automaticas:", additional_count)
    print("Decisiones bloqueadas:", rejected_keys)


    if official_history is not None:

        verify_round()

    summary = session.summary()

    assert official_registrations == (
        summary["completed_rounds"]
        + int(official_history is not None)
    )

    for archived in session.archives:

        reconstructed = archived.reconstruct()

        assert reconstructed.public_snapshot() == (
            archived.snapshot
        )

        assert reconstructed.public_unknown_cards == (
            archived.unknown_cards
        )

    print()
    print("=" * 70)
    print("AUDITORIA MULTIRRONDA")
    print("=" * 70)

    print(
        "Rondas completadas:",
        summary["completed_rounds"]
    )

    print(
        "Barajados:",
        summary["shuffle_count"]
    )

    print(
        "Ciclo actual:",
        summary["deck_cycle"]
    )

    print(
        "Cartas consumidas en rondas archivadas:",
        summary["cards_consumed"]
    )

    print(
        "Eventos oficiales archivados:",
        summary["official_events"]
    )

    print(
        "Confirmaciones visuales de mesa:",
        clearing_confirmations
    )

    print(
        "Confirmaciones excepcionales de mesa:",
        clearing_override_confirmations
    )

    print(
        "Confirmaciones totales de preparacion:",
        clearing_confirmations
        + clearing_override_confirmations
    )

    print(
        "Rechazos de mesa ocupada:",
        clearing_rejections
    )

    for row in summary["rounds"]:

        print(
            "[RONDA]",
            row["round_number"],
            "| Jugadores:", row["player_count"],
            "| Ciclo:", row["deck_cycle"],
            "| Consumo:", row["cards_consumed"],
            "| Restantes:", row["remaining_count"],
            "| Eventos:", row["event_count"]
        )

    print(
        "[PASS] Todos los historiales archivados "
        "son reproducibles."
    )


    print("Confirmaciones manuales de cartas: 0")
    print("Confirmaciones manuales durante turnos: 0")
    print("Carta oculta revelada:", game.dealer_revealed)
    print("Capturas publicas:", captures)
    print("Estado final:", game.state.value)
    print("Cartas restantes:", game.remaining_count)

    print(
        "Eventos oficiales:",
        session.summary()["official_events"]
        + (
            official_history.count
            if official_history is not None
            else 0
        )
    )

    print("Archivos fuente protegidos:", len(protected))
    print("Archivos fuente modificados: 0")
    print("Archivos fuente nuevos: 0")
    print("Dependencias nuevas: 0")
    print("Version manual: INTACTA")
    print("Panel A definitivo: INTACTO")
    print("Panel B definitivo: INTACTO")
    print("Registro:", csv_path)
    print("DIRECTORIO:", directory)

    if failure is not None:

        print("[ERROR]", failure)

    elif official_registrations >= 1:

        print("[PASS] REPARTO FISICO AUTOMATICO REGISTRADO.")

    else:

        print("[PENDIENTE] REPARTO NO COMPLETADO.")

    print("[FIN] DIAGNOSTICO FISICO FINALIZADO.")

    if args.nfc_audit:

        try:

            if nfc_audit is None:
                print("[AUDITORIA NFC] No disponible:", nfc_error)

            else:

                from src.nfc.audit_report import print_report

                records = (
                    nfc_worker.snapshot()
                    if nfc_worker is not None
                    else ()
                )

                worker_stats = (
                    nfc_worker.statistics()
                    if nfc_worker is not None
                    else {}
                )

                if nfc_error:
                    worker_stats["error"] = nfc_error

                if nfc_audit.error is not None:

                    print(
                        "[AUDITORIA NFC] Resultados incompletos:",
                        nfc_audit.error
                    )

                    print("Exactitud de la sesion: N/D")

                elif nfc_error:

                    print("[AUDITORIA NFC]", nfc_error)
                    print("Exactitud de la sesion: N/D")

                else:

                    rows = nfc_audit.results(records)

                    print_report(
                        rows,
                        records,
                        worker_stats
                    )

                    print(
                        "Lecturas NFC sin intervalo asignado:",
                        nfc_audit.unassigned_count(records)
                    )

        except Exception as exc:

            print(
                "[AUDITORIA NFC] No disponible:",
                type(exc).__name__
            )


if __name__ == "__main__":
    main()
