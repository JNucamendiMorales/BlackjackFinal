"""Diagnostico de ronda completa con recuperacion e inteligencia GAME-09."""

import argparse

from src.interface.session_controller import SessionController

from copy import deepcopy
from collections import deque
from statistics import mean
from time import monotonic, perf_counter

import cv2

from src.blackjack.states import GameState, GameEvent

from src.vision.vision_config import (
    load_vision_config,
    PROFILE_FILES,
)

from src.vision.vision_observation import MIN_CONFIDENCE
from src.vision.vision_adapter import VisionAdapter
from src.vision.temporal_card_tracker import TemporalCardTracker

from src.vision.dealer_visibility import (
    DealerVisibility,
    DealerVisibilityMode,
)

from src.vision.card_context import CardContext
from src.vision.additional_card_context import AdditionalCardContext

from src.interface.initial_deal_controller import InitialDealController
from src.interface.additional_card_controller import AdditionalCardController
from src.interface.hand_confirmation import HandConfirmationController

from src.interface.dealer_turn_controller import DealerTurnController

from src.vision.test_dealer_roi_live import (
    draw_zones as draw_roi_zones,
)

from src.interface.test_initial_deal_live import (
    create_game,
    print_official_result,
)

from src.vision.test_temporal_tracker_live import (
    text,
    draw_tracks,
    GREEN,
    YELLOW,
    WHITE,
)

from src.interface.round_history_bridge import (
    RoundHistoryBridge,
    HistoryIntegrationError,
)

from src.interface.recovery_controller import (
    RecoveryController,
)

from src.interface.round_reconstruction import (
    CardAuthority,
)


from src.interface.intelligent_controller import (
    IntelligentController,
    IntelligentPublication,
    IntelligentStatus,
)


WINDOW = "BlackJack 21"


class KeyGate:
    """Reduce confirmaciones repetidas por autorepeticion."""

    def __init__(self):
        self.last_activity = None

    def accept(self, key):

        if key == 255:
            return False

        now = monotonic()

        previous = self.last_activity
        self.last_activity = now

        return (
            previous is None
            or now - previous >= 0.75
        )


def print_snapshot(game):

    snapshot = game.public_snapshot()

    print()
    print("=" * 60)
    print("ESTADO OFICIAL")
    print("=" * 60)

    for name, player in snapshot["players"].items():

        print(
            name,
            player["cards"],
            "| Total:", player["display_total"],
            "| Estado:", player["status"],
        )

    dealer = snapshot["dealer"]

    print(
        "DEALER",
        dealer["cards"],
        "| Total visible:", dealer["display_total"],
    )

    print("Estado:", game.state.value)
    print("Jugador activo:", game.active_player)
    print("Cartas restantes:", game.remaining_count)


from src.interface.side_panel import (
    render_panel_a,
    render_panel_b,
    compose_side_panel,
)


class LiveSidePanel:

    """Panel A principal y panel B de diagnostico."""

    def __init__(self):

        self.version = "A"

        self._cache_key = None

        self._cached_panel = None

        self._metrics = None

        self._metrics_time = None

        self.renders = 0

        self.reuses = 0

        self.switches = 0

    def toggle(self):

        self.version = (
            "B" if self.version == "A" else "A"
        )

        self._cache_key = None

        self._cached_panel = None

        self._metrics = None

        self._metrics_time = None

        self.switches += 1

        return self.version

    def render(
        self,
        game,
        session,
        publication,
        *,
        camera_active=True,
        clearing=False,
        blocked=False,
        fps=0.0,
        vision_ms=0.0,
        stable_count=0,
        messages=(),
        tracker_result=None,
        now=None,
    ):

        from time import monotonic

        from PIL import Image, ImageDraw

        from src.interface import side_panel as sp

        if now is None:

            now = monotonic()

        snapshot = game.public_snapshot()

        messages = tuple(
            (str(message), tuple(color))
            for message, color in messages
        )

        recommendation = sp.valid_panel_recommendation(
            snapshot,
            publication,
            clearing=clearing,
            blocked=blocked,
        )

        # Actualizar exclusivamente las metricas tecnicas
        # cada medio segundo. Los estados y mensajes no esperan.

        if self.version == "B":

            if (
                self._metrics is None
                or self._metrics_time is None
                or now - self._metrics_time >= 0.50
                or now < self._metrics_time
            ):

                self._metrics = (
                    round(float(fps), 2),
                    round(float(vision_ms), 2),
                    int(stable_count),
                )

                self._metrics_time = now

            metrics = self._metrics

        else:

            metrics = None

        confidence_rows = (
            sp.official_card_confidences(
                snapshot,
                tracker_result,
                clearing=clearing,
            )
            if self.version == "B"
            else ()
        )

        key = (
            self.version,
            snapshot,
            session.deck_cycle,
            clearing,
            blocked,
            publication.status,
            publication.revision,
            publication.reason,
            recommendation,
            messages,
            metrics,
            confidence_rows,
        )

        if (
            self._cached_panel is not None
            and key == self._cache_key
        ):

            self.reuses += 1

            return self._cached_panel

        if self.version == "B":

            panel = sp.render_diagnostic_panel(
                snapshot,
                fps=metrics[0],
                vision_ms=metrics[1],
                stable_count=metrics[2],
                deck_cycle=session.deck_cycle,
                confidence_rows=confidence_rows,
                messages=messages,
                clearing=clearing,
                blocked=blocked,
            )

        else:

            justification = (
                build_short_justification(
                    recommendation
                )
                if recommendation is not None
                else ""
            )

            panel = sp.render_panel_b(
                snapshot,
                publication,
                justification=justification,
                clearing=clearing,
                blocked=blocked,
            )

            # El antiguo panel inferior ya no existe.
            # Incorporar instrucciones al panel principal.

            image = Image.fromarray(
                panel[:, :, ::-1].copy()
            )

            draw = ImageDraw.Draw(image)

            final_results = (
                snapshot["state"] == "ROUND_RESULTS"
                and not clearing
                and not blocked
            )

            if final_results:

                # Conservar los resultados y su instruccion
                # ESPACIO: Continuar.

                pass

            elif recommendation is not None:

                # Mantener HIT/STAY y reservar espacio
                # para instrucciones debajo de la justificacion.

                draw.rectangle(
                    (0, 630, sp.PANEL_WIDTH - 1, 719),
                    fill=sp.BACKGROUND,
                )

                sp.draw_panel_justification(
                    draw,
                    justification,
                    y=634,
                    max_height=58,
                )

                sp.centered_text(
                    draw,
                    "C: HIT | P: STAY",
                    y=700,
                    size=15,
                    minimum=13,
                    color=sp.MUTED,
                    bold=True,
                )

            else:

                # Cuando no existe una recomendacion vigente,
                # el espacio de decision muestra instrucciones
                # reales del flujo oficial.

                draw.rectangle(
                    (0, 482, sp.PANEL_WIDTH - 1, 719),
                    fill=sp.BACKGROUND,
                )

                title = (
                    "INDICACIONES"
                    if not blocked
                    else "REVISION PENDIENTE"
                )

                sp.centered_text(
                    draw,
                    title,
                    y=493,
                    size=21,
                    minimum=14,
                    bold=True,
                    color=sp.YELLOW,
                )

                if messages:

                    sp.draw_diagnostic_messages(
                        draw,
                        messages,
                        y=524,
                        max_height=166,
                    )

                else:

                    sp.draw_diagnostic_messages(
                        draw,
                        (
                            (
                                snapshot["message"],
                                (255, 255, 255),
                            ),
                        ),
                        y=524,
                        max_height=166,
                    )

                sp.centered_text(
                    draw,
                    "V: Informacion tecnica",
                    y=700,
                    size=15,
                    minimum=13,
                    color=sp.MUTED,
                )

            panel = sp.panel_to_bgr(image)

        self._cache_key = key

        self._cached_panel = panel

        self.renders += 1

        return panel


def draw_player_totals(image, game, config):

    """Dibuja exclusivamente puntuaciones oficiales."""

    allowed_states = (
        GameState.PLAYER_TURN,
        GameState.PLAYER_WAIT_CARD,
        GameState.DEALER_REVEAL,
        GameState.DEALER_TURN,
        GameState.DEALER_WAIT_CARD,
        GameState.ROUND_RESULTS,
    )

    if game.state not in allowed_states:

        return

    snapshot = game.public_snapshot()

    height, width = image.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX

    for number in range(1, game.player_count + 1):

        name = f"PLAYER_{number}"

        player = snapshot["players"].get(name)

        if player is None or player["count"] == 0:

            continue

        zone = config.zone(name)

        total = player["total"]

        message = str(total)

        if total > 21:

            color = (0, 0, 255)

        elif total == 21:

            color = (0, 255, 0)

        else:

            color = (255, 255, 255)

        left = max(0, zone.x1)

        top = max(0, zone.y1)

        right = min(width, zone.x2)

        bottom = min(height, zone.y2)

        x = left + 12

        available_width = right - x - 10

        available_height = bottom - top - 42

        if available_width <= 0 or available_height <= 0:

            continue

        scale = 2.0

        thickness = 4

        while scale >= 0.50:

            size, baseline = cv2.getTextSize(
                message,
                font,
                scale,
                thickness + 3,
            )

            if (
                size[0] + 5 <= available_width
                and size[1] + baseline + 5 <= available_height
            ):

                break

            scale *= 0.85

        else:

            continue

        # Dejar libre el identificador PLAYER_X.

        y = top + 32 + size[1]

        # Dibujar exclusivamente dentro de la ROI.

        roi = image[top:bottom, left:right]

        origin = (
            x - left,
            y - top,
        )

        # Contorno negro para mejorar el contraste.

        cv2.putText(
            roi,
            message,
            origin,
            font,
            scale,
            (0, 0, 0),
            thickness + 3,
            cv2.LINE_AA,
        )

        # Numero principal.

        cv2.putText(
            roi,
            message,
            origin,
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )


def build_panel(
    image,
    game,
    visual,
    result,
    messages,
    fps,
):

    panel = cv2.copyMakeBorder(
        image,
        0, 185, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20),
    )

    y = image.shape[0]

    text(
        panel,
        f"GAME-09.9.4b | FPS: {fps:.2f} | "
        f"Vision: {visual.total_ms:.2f} ms | "
        f"Estables: {len(result.candidates)}",
        (10, y + 20),
    )

    text(
        panel,
        f"Estado: {game.state.value} | "
        f"Activo: {game.active_player} | "
        f"Restantes: {game.remaining_count}",
        (10, y + 43),
    )

    for index, message in enumerate(messages[:5]):

        line, color = message

        text(
            panel,
            line,
            (10, y + 66 + index * 23),
            color,
            0.48,
        )

    return panel


def require_reconciled_table(
    context,
    game,
    visual,
    result,
):

    """Impide decisiones con evidencia visual incompatible."""

    mismatches = context.validate_player_table(
        game,
        visual,
        result,
    )

    if mismatches:

        raise ValueError(
            "Discrepancia visual: "
            + ", ".join(mismatches)
        )

    return True


class LiveIntelligence:

    """Coordina permisos visuales y publicacion inteligente."""

    def __init__(self):

        self.controller = IntelligentController()

        self.failed_game = None

        self.failed_signature = None

        self.failed_publication = None

        self.last_logged_revision = 0

        self.last_logged_error = None

        self.expired_publications = 0

        self.published_revisions = 0

        self.suppressed_failures = 0

    def _clear_failure(self):

        self.failed_game = None

        self.failed_signature = None

        self.failed_publication = None

    @staticmethod
    def _signature(game):

        return (
            game.public_snapshot(),
            game.public_unknown_cards,
            game.allowed_events,
        )

    def refresh(
        self,
        game,
        hands,
        recovery,
        context,
        visual,
        result,
        *,
        table_ready,
        table_mismatches,
        terminal_pending,
        fatal_error,
    ):

        session_blocked = (
            fatal_error is not None
            or terminal_pending
            or hands.blocked
        )

        recovery_active = recovery.active

        confirmed = False

        if (
            game.state == GameState.PLAYER_TURN
            and not session_blocked
            and not recovery_active
            and not game.dealer_revealed
        ):

            confirmed = hands.can_decide(game)

        reconciled = (
            confirmed
            and table_ready
            and not table_mismatches
        )

        # No conservar fallos de sesiones o manos invalidadas.

        if (
            not confirmed
            or session_blocked
            or recovery_active
        ):

            self._clear_failure()

        # Evitar repetir errores de captura del contexto
        # publico que ocurran antes de iniciar el analisis.

        if self.failed_publication is not None:

            if (
                game is not self.failed_game
                or self._signature(game)
                    != self.failed_signature
            ):

                self._clear_failure()

        if (
            confirmed
            and reconciled
            and self.failed_publication is not None
        ):

            self.suppressed_failures += 1

            return self.failed_publication, None

        attempts_before = self.controller.statistics.attempts

        publication = self.controller.update(

            game,

            confirmed=confirmed,

            reconciled=reconciled,

            mismatches=table_mismatches,

            recovery_active=recovery_active,

            session_blocked=session_blocked,

        )

        # Capturar errores anteriores a la consulta para
        # no repetirlos continuamente en cada fotograma.

        if (
            publication.status == IntelligentStatus.ERROR
            and confirmed
            and reconciled
            and self.controller.statistics.attempts
                == attempts_before
            and self.failed_publication is None
        ):

            self.failed_game = game

            self.failed_signature = self._signature(game)

            self.failed_publication = publication

        visual_error = None

        # El calculo inteligente puede tardar varios cientos
        # de milisegundos. Verificar nuevamente la evidencia
        # antes de permitir su publicacion.

        if confirmed and reconciled:

            current_mismatches = ()

            try:

                current_mismatches = (
                    context.validate_player_table(
                        game,
                        visual,
                        result,
                    )
                )

                if current_mismatches:

                    visual_error = (
                        "Discrepancia visual: "
                        + ", ".join(current_mismatches)
                    )

            except ValueError as error:

                visual_error = str(error)

            if visual_error is not None:

                if publication.ready:

                    self.expired_publications += 1

                publication = self.controller.update(

                    game,

                    confirmed=confirmed,

                    reconciled=False,

                    mismatches=current_mismatches,

                    recovery_active=recovery.active,

                    session_blocked=(
                        fatal_error is not None
                        or terminal_pending
                        or hands.blocked
                    ),

                )

        # Registrar exclusivamente publicaciones nuevas
        # que hayan superado la revalidacion visual.

        if publication.ready:

            self.last_logged_error = None

            if (
                publication.revision
                != self.last_logged_revision
            ):

                self.last_logged_revision = publication.revision

                self.published_revisions += 1

                print()
                print("=" * 65)
                print("ANALISIS INTELIGENTE")
                print("=" * 65)

                print("Revision:", publication.revision)

                print(
                    "Tiempo de analisis:",
                    f"{publication.elapsed_ms:.3f} ms",
                )

                print(publication.explanation.detailed)

        elif publication.status == IntelligentStatus.ERROR:

            error_key = (
                id(game),
                publication.revision,
                publication.reason,
            )

            if error_key != self.last_logged_error:

                self.last_logged_error = error_key

                print(
                    "[ERROR INTELIGENTE]",
                    publication.reason,
                )

                print(
                    "La partida puede continuar "
                    "con decisiones manuales autorizadas."
                )

        return publication, visual_error

    def reset_evidence(self):

        if (
            self.controller.publication.status
                == IntelligentStatus.ERROR
            or self.failed_publication is not None
        ):

            self._clear_failure()

            self.controller.invalidate(
                "Reintento inteligente autorizado."
            )

            self.last_logged_error = None

            print("[REINTENTO INTELIGENTE AUTORIZADO]")

    def summary(self):

        statistics = self.controller.statistics

        print()
        print("========== INTELIGENCIA ==========")

        print("Intentos inteligentes:", statistics.attempts)

        print("Analisis nuevos:", statistics.analyses)

        print("Reutilizaciones:", statistics.reuses)

        print("Invalidaciones:", statistics.invalidations)

        print("Fallos inteligentes:", statistics.failures)

        print(
            "Publicaciones nuevas:",
            self.published_revisions,
        )

        print(
            "Publicaciones suspendidas tras revalidacion:",
            self.expired_publications,
        )

        print(
            "Reintentos de error evitados:",
            self.suppressed_failures,
        )

        print(
            "Tiempo inteligente promedio:",
            f"{statistics.average_analysis_ms:.3f} ms",
        )

        print(
            "Tiempo inteligente maximo:",
            f"{statistics.max_analysis_ms:.3f} ms",
        )

    def close(self):

        self._clear_failure()

        self.controller.reset()


def build_short_justification(recommendation):

    """Genera una frase breve desde el contexto publico.

    No calcula ni modifica la accion recomendada.
    No utiliza la identidad oculta del dealer.
    """

    total = recommendation.player_total

    rank = recommendation.dealer_visible.split(
        "_",
        1,
    )[0]

    if rank == "A":

        dealer_value = "un As"

    elif rank in ("J", "Q", "K"):

        dealer_value = "10"

    elif rank in (
        "2", "3", "4", "5", "6",
        "7", "8", "9", "10",
    ):

        dealer_value = rank

    else:

        raise ValueError(
            "Rango visible del dealer invalido."
        )

    decision = {

        "pedir": "pedir carta",

        "plantarse": "plantarse",

    }[recommendation.action]

    return (
        f"Teniendo {total} contra {dealer_value}, "
        f"lo mejor es {decision}."
    )


def build_intelligent_panel(image, publication):

    """Presentacion simplificada para el jugador activo."""

    panel = cv2.copyMakeBorder(
        image,
        0, 145, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25),
    )

    y = image.shape[0]

    width = panel.shape[1]

    def draw_centered(
        message,
        offset,
        color,
        scale=0.70,
        thickness=1,
    ):

        font = cv2.FONT_HERSHEY_SIMPLEX

        available_width = width - 30

        size, _ = cv2.getTextSize(
            message,
            font,
            scale,
            thickness,
        )

        while (
            size[0] > available_width
            and scale > 0.35
        ):

            scale *= 0.90

            size, _ = cv2.getTextSize(
                message,
                font,
                scale,
                thickness,
            )

        x = max(
            15,
            (width - size[0]) // 2,
        )

        cv2.putText(
            panel,
            message,
            (x, y + offset),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    if publication.ready:

        recommendation = publication.recommendation

        player_number = (
            recommendation.active_player.rsplit(
                "_",
                1,
            )[-1]
        )

        title = f"JUGADOR {player_number}"

        action = {

            "pedir": "PEDIR CARTA",

            "plantarse": "PLANTARSE",

        }[recommendation.action]

        draw_centered(
            title,
            27,
            WHITE,
            0.90,
            2,
        )

        draw_centered(
            f"RECOMENDACION: {action}",
            57,
            GREEN,
            0.85,
            2,
        )

        if (
            recommendation.hit is not None
            and recommendation.risk is not None
        ):

            risk = recommendation.risk

            draw_centered(
                f"Riesgo de pasarse al pedir: "
                f"{risk.bust_probability:.2%}",
                83,
                WHITE,
                0.68,
                1,
            )


            justification = (
                build_short_justification(
                    recommendation
                )
            )

        else:

            draw_centered(
                "Pedir otra carta no esta disponible.",
                83,
                WHITE,
                0.68,
                1,
            )

            justification = (
                "Debes conservar tu mano."
            )

        recommended_outcome = {

            "pedir": recommendation.hit,

            "plantarse": recommendation.stand,

        }[recommendation.action]

        win_action = {
            "pedir": "comiendo",
            "plantarse": "plantandose",
        }[recommendation.action]

        draw_centered(
            f"Probabilidad de ganar {win_action}: "
            f"{recommended_outcome.win_probability:.2%}",
            106,
            WHITE,
            0.68,
            1,
        )

        draw_centered(
            justification,
            133,
            WHITE,
            0.72,
            1,
        )

    elif publication.status == IntelligentStatus.ERROR:

        draw_centered(
            "RECOMENDACION NO DISPONIBLE",
            38,
            YELLOW,
            0.85,
            2,
        )

        draw_centered(
            "Puedes decidir si las protecciones lo permiten.",
            78,
            WHITE,
            0.70,
            1,
        )

        draw_centered(
            "R: reintentar analisis.",
            112,
            WHITE,
            0.65,
            1,
        )

    elif publication.status == IntelligentStatus.BLOCKED:

        draw_centered(
            "RECOMENDACION SUSPENDIDA",
            53,
            YELLOW,
            0.85,
            2,
        )

        draw_centered(
            "Revisa la mesa o la mano indicada.",
            94,
            WHITE,
            0.70,
            1,
        )

    elif publication.status == IntelligentStatus.WAITING:

        draw_centered(
            "ESPERANDO CONFIRMACION",
            53,
            YELLOW,
            0.85,
            2,
        )

        draw_centered(
            "Esperando cartas correctas y estables.",
            94,
            WHITE,
            0.70,
            1,
        )

    else:

        draw_centered(
            "SIN JUGADOR ACTIVO",
            53,
            WHITE,
            0.80,
            2,
        )

        draw_centered(
            "No hay una decision pendiente.",
            94,
            WHITE,
            0.70,
            1,
        )

    return panel



class EmptyTableGate:

    """Evidencia consecutiva de mesa sin cartas detectadas.

    Requiere las tres zonas de jugadores y dealer completo.
    La confirmacion humana sigue siendo obligatoria.
    """

    REQUIRED_ZONES = frozenset((
        "PLAYER_1",
        "PLAYER_2",
        "PLAYER_3",
        "DEALER",
    ))

    def __init__(self, required_frames=10):

        if type(required_frames) is not int or required_frames < 1:

            raise ValueError(
                "Cantidad de fotogramas invalida."
            )

        self.required_frames = required_frames

        self.reset()

    def reset(self):

        self.count = 0

        self.last_frame_id = None

        self.last_timestamp = None

    def observe(self, visual):

        now = monotonic()

        if (
            frozenset(visual.processed_zones)
                != self.REQUIRED_ZONES
            or len(visual.processed_zones) != 4
            or visual.timestamp > now
            or now - visual.timestamp > 0.5
        ):

            self.reset()

            return False

        if self.last_frame_id is not None:

            if (
                visual.frame_id <= self.last_frame_id
                or visual.timestamp <= self.last_timestamp
            ):

                self.reset()

                return False

            if (
                visual.frame_id != self.last_frame_id + 1
                or visual.timestamp - self.last_timestamp > 0.5
            ):

                self.reset()

        self.last_frame_id = visual.frame_id

        self.last_timestamp = visual.timestamp

        # No filtrar por confianza.
        # Cualquier observacion impide confirmar mesa vacia.

        if visual.observations:

            self.count = 0

            return False

        self.count = min(
            self.count + 1,
            self.required_frames,
        )

        return self.ready

    @property
    def ready(self):

        if self.last_timestamp is None:

            return False

        age = monotonic() - self.last_timestamp

        return (
            self.count >= self.required_frames
            and 0 <= age <= 0.5
        )

    def require_confirmation(self, *, confirmed=False):

        if confirmed is not True:

            raise ValueError(
                "Confirma fisicamente que la mesa esta vacia."
            )

        if not self.ready:

            raise ValueError(
                "Mesa despejada no verificada."
            )

        return True


def reset_round_components(
    tracker,
    hands,
    additional_context,
    dealer_turn,
    recovery,
    intelligence,
):

    """Elimina evidencia de otra ronda sin reiniciar la baraja."""

    tracker.reset()

    hands.reset()

    additional_context.reset()

    dealer_turn.reset()

    recovery.reset()

    intelligence.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_FILES),
        default="school_alt",
    )

    parser.add_argument(
        "--players",
        type=int,
        choices=(1, 2, 3),
        default=3,
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--cnn",
        choices=("v7_1", "v8"),
        default="v7_1",
        help="Modelo neuronal local."
    )

    args = parser.parse_args()

    config = load_vision_config(args.profile)

    visibility = DealerVisibility(config)

    initial_context = CardContext(visibility)

    initial_controller = InitialDealController(
        initial_context
    )

    additional_context = AdditionalCardContext(config)

    additional_controller = AdditionalCardController(
        additional_context
    )

    hands = HandConfirmationController()

    intelligence = LiveIntelligence()

    dealer_turn = DealerTurnController(visibility)

    game = create_game(args.players)

    session = SessionController()

    side_panel = LiveSidePanel()

    from time import monotonic as panel_clock

    last_panel_switch = float("-inf")

    print("V: Alternar panel A/B")
    print("Panel inicial: A - BlackJack 21")

    empty_table = EmptyTableGate()

    clearing_table = False

    active_players = args.players

    history = None

    history_bridge = RoundHistoryBridge()

    recovery = RecoveryController(
        config,
        authority=CardAuthority.CNN_ONLY,
    )

    recoveries_started = 0

    recoveries_completed = 0

    recoveries_corrected = 0

    recoveries_unchanged = 0

    recovery_rejections = 0

    recovery_audit = []

    tracker = TemporalCardTracker()

    gate = KeyGate()

    print("=" * 65)
    print("GAME-09.9.4b - SESION FISICA MULTIRRONDA")
    print("=" * 65)

    print("Perfil:", args.profile)
    print("Jugadores:", args.players)
    print("Confianza requerida:", f">{MIN_CONFIDENCE:.0%}")

    print("Cargando CNN local...", flush=True)

    from src.vision.recognizer_factory import create_recognizer

    adapter = VisionAdapter(
        config,
        recognizer=create_recognizer(
            args.cnn,
            cpu_threads=4
        ),
        cpu_threads=4
    )

    camera_index = (
        config.camera.index
        if args.camera is None
        else args.camera
    )

    camera = cv2.VideoCapture(camera_index)

    cycles = deque(maxlen=120)

    frames = 0
    hits_requested = 0
    hits_registered = 0
    stands = 0
    confirmations = 0
    rejected = 0
    capture_failures = 0

    reveal_authorizations = 0
    reveals_registered = 0

    dealer_cards_requested = 0
    dealer_cards_registered = 0

    previous_cycle = None

    session_start = perf_counter()

    stop_reason = "Salida solicitada"

    last_pending = None

    # Una mano terminal se muestra antes de continuar.
    terminal_result = None

    # Tras un error inesperado no se permite continuar.
    fatal_error = None

    results_presented = False

    try:

        if not camera.isOpened():
            raise RuntimeError("No se pudo abrir la webcam.")

        camera.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*config.camera.fourcc),
        )

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            config.camera.width,
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            config.camera.height,
        )

        camera.set(
            cv2.CAP_PROP_FPS,
            config.camera.fps,
        )

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

        print()
        print("ESPACIO: Confirmar")
        print("N: Mano incorrecta")
        print("C: Pedir carta")
        print("P: Plantarse")
        print("R: Reiniciar evidencia")
        print("J: Cambiar jugadores en menu")
        print("1/2/3: Seleccionar jugadores")
        print("Q/ESC: Salir")
        print()
        print("Realiza el reparto inicial normalmente.")

        while True:

            cycle_start = perf_counter()

            success, frame = camera.read()

            if (
                not success
                or frame is None
                or frame.shape != (
                    config.camera.height,
                    config.camera.width,
                    3,
                )
            ):

                capture_failures += 1

                tracker.reset()
                additional_context.reset()

                dealer_turn.reset()

                if recovery.active:

                    recovery.reset_evidence()

                stop_reason = "Fallo de captura. Evidencia invalidada."

                print("[ERROR]", stop_reason)

                break

            initial = (
                game.state == GameState.INITIAL_DEAL
            )

            menu_state = game.state in (
                GameState.ROUND_MENU,
                GameState.SELECT_PLAYERS,
                GameState.CONFIRM_START,
                GameState.SHUFFLE_REQUIRED,
            )

            clearing_phase = (
                clearing_table
                or game.state == GameState.SHUFFLE_REQUIRED
            )

            scan_all_zones = (
                clearing_phase
                and fatal_error is None
            )

            scan_players = (
                3 if scan_all_zones else active_players
            )

            if (fatal_error is not None or hands.blocked or recovery.active):
                mode = DealerVisibilityMode.EXCLUDED

            elif scan_all_zones:

                mode = DealerVisibilityMode.FULL

            elif menu_state:

                mode = DealerVisibilityMode.EXCLUDED

            else:

                mode = dealer_turn.visibility_mode(game)

            if mode == DealerVisibilityMode.VISIBLE_ONLY:

                visual = adapter.process(
                    frame,
                    scan_players,
                    include_dealer=True,
                    dealer_bounds=visibility.visible_bounds,
                )

            elif mode == DealerVisibilityMode.EXCLUDED:

                visual = adapter.process(
                    frame,
                    scan_players,
                    include_dealer=False,
                )

            else:

                visual = adapter.process(
                    frame,
                    scan_players,
                    include_dealer=True,
                )

            if scan_all_zones:

                empty_table.observe(visual)

            else:

                empty_table.reset()

            if recovery.active and fatal_error is None:

                try:

                    result = recovery.observe(
                        game,
                        history,
                        visual,
                    )

                except ValueError:

                    # Evidencia invalida: conservar bloqueo y
                    # esperar un fotograma nuevo.

                    recovery.reset_evidence()

                    tracker.reset()

                    result = tracker.update(visual)

                except Exception as error:

                    fatal_error = str(error)

                    tracker.reset()

                    result = tracker.update(visual)

                    print("[ERROR CRITICO]", fatal_error)

            else:

                result = tracker.update(visual)

            frames += 1

            if previous_cycle is not None:

                cycles.append(
                    cycle_start - previous_cycle
                )

            previous_cycle = cycle_start

            fps = (
                1 / mean(cycles)
                if cycles else 0.0
            )

            messages = []

            initial_plan = None
            additional_plan = None
            reveal_plan = None
            dealer_plan = None
            baseline_ready = False

            table_ready = False

            table_mismatches = ()

            table_reason = ""

            recovery_preview = None
            pending = None

            reason = ""

            if fatal_error is not None:

                messages.append((
                    "ERROR CRITICO: " + fatal_error,
                    YELLOW,
                ))

                messages.append((
                    "Avance bloqueado. Q para salir.",
                    WHITE,
                ))

            elif clearing_phase:

                if game.state == GameState.SHUFFLE_REQUIRED:

                    required = game.rules.required_round_cards(
                        game.player_count
                    )

                    messages.append((
                        "BARAJADO REQUERIDO",
                        YELLOW,
                    ))

                    messages.append((
                        f"Restantes: {game.remaining_count} | "
                        f"Necesarias: {required}",
                        WHITE,
                    ))

                    messages.append((
                        "Recoge y mezcla las 52 cartas.",
                        WHITE,
                    ))

                else:

                    messages.append((
                        f"PREPARANDO RONDA {game.round_number}",
                        GREEN,
                    ))

                    messages.append((
                        "Retira todas las cartas de la mesa.",
                        WHITE,
                    ))

                messages.append((
                    f"Mesa despejada: "
                    f"{empty_table.count}/{empty_table.required_frames}",
                    GREEN if empty_table.ready else YELLOW,
                ))

                if empty_table.ready:

                    messages.append((
                        "ESPACIO: confirmar mesa despejada"
                        if clearing_table
                        else "ESPACIO: confirmar barajado",
                        GREEN,
                    ))

                else:

                    messages.append((
                        "Esperando mesa despejada...",
                        YELLOW,
                    ))

            elif game.state == GameState.ROUND_MENU:

                messages.append((
                    f"RONDA {game.round_number} FINALIZADA",
                    GREEN,
                ))

                messages.append((
                    f"Cartas restantes: {game.remaining_count}",
                    WHITE,
                ))

                messages.append((
                    "ESPACIO: nueva ronda",
                    GREEN,
                ))

                messages.append((
                    "J: cambiar jugadores | Q: finalizar",
                    WHITE,
                ))

            elif game.state == GameState.SELECT_PLAYERS:

                messages.append((
                    "CUANTOS JUGADORES PARTICIPARAN?",
                    GREEN,
                ))

                messages.append((
                    "Presiona 1, 2 o 3.",
                    WHITE,
                ))

            elif game.state == GameState.CONFIRM_START:

                messages.append((
                    f"Jugadores seleccionados: {game.player_count}",
                    GREEN,
                ))

                messages.append((
                    "ESPACIO: confirmar | N: cancelar",
                    WHITE,
                ))

            elif recovery.active:

                try:

                    recovery_preview = recovery.prepare(
                        game,
                        history,
                    )

                except ValueError as error:

                    reason = str(error)

                except Exception as error:

                    fatal_error = str(error)

                    reason = fatal_error

                    print("[ERROR CRITICO]", fatal_error)

                messages.append((
                    f"RECUPERACION: {recovery.request.recipient}",
                    YELLOW,
                ))

                if recovery_preview is not None:

                    messages.append((
                        f"Anterior: {recovery_preview.original_cards} | "
                        f"Total: {recovery_preview.original_total}",
                        WHITE,
                    ))

                    messages.append((
                        f"Propuesta: {recovery_preview.proposed_cards} | "
                        f"Total: {recovery_preview.proposed_total}",
                        GREEN,
                    ))

                    messages.append((
                        f"Estado: {recovery_preview.proposed_status} | "
                        f"Activo: {recovery_preview.proposed_active_player}",
                        GREEN,
                    ))

                    messages.append((
                        "ESPACIO: aceptar | N: rechazar | R: reiniciar",
                        WHITE,
                    ))

                else:

                    messages.append((
                        "Obteniendo nueva evidencia visual...",
                        WHITE,
                    ))

                    messages.append((
                        reason,
                        YELLOW,
                    ))

                    messages.append((
                        "HIT/STAND bloqueados. R: reiniciar",
                        WHITE,
                    ))

            elif terminal_result is not None:

                messages.append((
                    f"{terminal_result.recipient}: "
                    f"{terminal_result.cards}",
                    GREEN,
                ))

                messages.append((
                    f"Total oficial: {terminal_result.total} | "
                    f"Estado: {terminal_result.status}",
                    GREEN,
                ))

                messages.append((
                    "ESPACIO: continuar | N: discrepancia",
                    WHITE,
                ))

            elif initial:

                try:

                    initial_plan = initial_context.validate_initial_deal(
                        game,
                        visual,
                        result,
                        hidden_confirmed=True,
                    )

                except ValueError as error:

                    reason = str(error)

                if initial_plan is not None:

                    messages.append((
                        "REPARTO LISTO PARA CONFIRMAR",
                        GREEN,
                    ))

                    messages.append((
                        " | ".join(
                            f"{name}: "
                            + ", ".join(
                                card.label for card in cards
                            )
                            for name, cards
                            in initial_plan.player_hands
                        ),
                        GREEN,
                    ))

                    messages.append((
                        "Dealer visible: "
                        + initial_plan.dealer_visible.label,
                        GREEN,
                    ))

                    messages.append((
                        "ESPACIO: confirmar reparto y carta oculta",
                        WHITE,
                    ))

                else:

                    messages.append((
                        "ESPERANDO REPARTO: " + reason,
                        YELLOW,
                    ))

            elif hands.blocked:

                messages.append((
                    "MANO INCORRECTA. Avance bloqueado.",
                    YELLOW,
                ))

                messages.append((
                    "No se modificaran las cartas oficiales.",
                    WHITE,
                ))

                messages.append((
                    "Q: salir y revisar discrepancia.",
                    WHITE,
                ))

            elif game.state in (
                GameState.PLAYER_TURN,
                GameState.DEALER_REVEAL,
            ) and not dealer_turn.authorized:

                pending = hands.pending_player(game)

                try:

                    table_mismatches = (
                        additional_context.validate_player_table(
                            game,
                            visual,
                            result,
                        )
                    )

                    table_ready = not table_mismatches

                    if table_mismatches:

                        table_reason = (
                            "Discrepancia visual: "
                            + ", ".join(table_mismatches)
                        )

                except ValueError as error:

                    table_reason = str(error)

                snapshot = game.public_snapshot()

                if pending is not None:

                    data = snapshot["players"][pending]

                    if pending != last_pending:

                        print()
                        print(hands.render_confirmation(game))

                        last_pending = pending

                    messages.append((
                        f"CONFIRMAR MANO: {pending}",
                        YELLOW,
                    ))

                    messages.append((
                        f"Cartas: {data['cards']} | "
                        f"Total: {data['display_total']}",
                        WHITE,
                    ))

                    messages.append((
                        "ESPACIO: Si | N: No",
                        WHITE,
                    ))

                elif game.state == GameState.DEALER_REVEAL:

                    messages.append((
                        "TURNOS DE JUGADORES COMPLETADOS",
                        GREEN,
                    ))

                    messages.append((
                        "Dealer oculto. No revelar todavia.",
                        WHITE,
                    ))

                    if table_ready:

                        messages.append((
                            "ESPACIO: autorizar revelacion del dealer",
                            WHITE,
                        ))

                    else:

                        messages.append((
                            "REVELACION BLOQUEADA: " + table_reason,
                            YELLOW,
                        ))

                        if table_mismatches:

                            messages.append((
                                "Revisar manos fisicas. No cambiar cartas.",
                                WHITE,
                            ))

                        else:

                            messages.append((
                                "Esperando evidencia visual estable.",
                                WHITE,
                            ))

                elif hands.can_decide(game):

                    active = game.active_player

                    data = snapshot["players"][active]

                    messages.append((
                        f"TURNO: {active}",
                        GREEN,
                    ))

                    messages.append((
                        f"Cartas: {data['cards']} | "
                        f"Total: {data['display_total']}",
                        WHITE,
                    ))

                    # Comprobar referencia visual mediante
                    # una simulacion que no modifica el motor.

                    baseline_ready = (
                        table_ready
                        and GameEvent.HIT in game.allowed_events
                    )

                    if table_ready:

                        if baseline_ready:

                            messages.append((
                                "C: Pedir carta | P: Plantarse",
                                GREEN,
                            ))

                        elif GameEvent.STAND in game.allowed_events:

                            messages.append((
                                "P: Plantarse",
                                GREEN,
                            ))

                        messages.append((
                            "Mesa reconciliada | N: Revisar mano",
                            WHITE,
                        ))

                    else:

                        messages.append((
                            "HIT/STAND BLOQUEADOS",
                            YELLOW,
                        ))

                        messages.append((
                            table_reason,
                            YELLOW,
                        ))

                        messages.append((
                            "N: Revisar mano activa",
                            WHITE,
                        ))

            elif game.state == GameState.PLAYER_WAIT_CARD:

                try:

                    additional_plan = additional_context.validate(
                        game,
                        visual,
                        result,
                    )

                except ValueError as error:

                    reason = str(error)

                messages.append((
                    f"ESPERANDO CARTA: {game.expected_recipient} | "
                    f"Numero: {game.expected_card_number}",
                    WHITE,
                ))

                if additional_plan is not None:

                    messages.append((
                        "NUEVA CARTA: "
                        + additional_plan.label,
                        GREEN,
                    ))

                    messages.append((
                        f"Mano propuesta: "
                        f"{additional_plan.resulting_cards}",
                        GREEN,
                    ))

                    messages.append((
                        "ESPACIO: confirmar nueva carta",
                        GREEN,
                    ))

                else:

                    messages.append((
                        reason,
                        YELLOW,
                    ))

            elif (
                game.state == GameState.DEALER_REVEAL
                and dealer_turn.authorized
            ):

                messages.append((
                    "DEALER: voltea la carta oculta.",
                    WHITE,
                ))

                try:

                    reveal_plan = dealer_turn.validate_reveal(
                        game,
                        visual,
                        result,
                    )

                except ValueError as error:

                    reason = str(error)

                if reveal_plan is not None:

                    messages.append((
                        "Mano propuesta: "
                        + str(reveal_plan.resulting_cards),
                        GREEN,
                    ))

                    messages.append((
                        "ESPACIO: confirmar revelacion | N: incorrecta",
                        GREEN,
                    ))

                else:

                    messages.append((reason, YELLOW))

            elif game.state == GameState.DEALER_TURN:

                messages.append((
                    "Evaluando reglas oficiales del dealer.",
                    WHITE,
                ))

                try:

                    history_before = history_bridge.capture_before(
                        game,
                        history,
                    )

                    game = dealer_turn.evaluate_dealer(game)

                    history_bridge.record_event(
                        history,
                        history_before,
                        game,
                        GameEvent.CONTINUE,
                    )

                    print("[EVALUACION AUTOMATICA DEALER]")

                    print_snapshot(game)

                    tracker.reset()

                except Exception as error:

                    fatal_error = str(error)

                    tracker.reset()

                    print("[ERROR CRITICO]", fatal_error)

            elif game.state == GameState.DEALER_WAIT_CARD:

                if dealer_turn.additional_request is None:

                    try:

                        request = dealer_turn.begin_additional(
                            game,
                            visual,
                            result,
                        )

                    except ValueError as error:

                        reason = str(error)

                        messages.append((
                            "NO TOMAR CARTA TODAVIA.",
                            YELLOW,
                        ))

                        messages.append((
                            "Esperando referencia: " + reason,
                            YELLOW,
                        ))

                    except Exception as error:

                        fatal_error = str(error)

                        tracker.reset()

                        print("[ERROR CRITICO]", fatal_error)

                    else:

                        tracker.reset()

                        dealer_cards_requested += 1

                        print()
                        print(
                            "[DEALER SOLICITA CARTA]",
                            request.card_number,
                        )

                        print("Dealer: toma UNA carta nueva.")

                        messages.append((
                            f"DEALER: toma carta numero {request.card_number}",
                            GREEN,
                        ))

                else:

                    messages.append((
                        f"DEALER: esperando carta {game.expected_card_number}",
                        WHITE,
                    ))

                    try:

                        dealer_plan = dealer_turn.validate_additional(
                            game,
                            visual,
                            result,
                        )

                    except ValueError as error:

                        reason = str(error)

                    if dealer_plan is not None:

                        messages.append((
                            "Nueva carta: " + dealer_plan.label,
                            GREEN,
                        ))

                        messages.append((
                            "Mano propuesta: "
                            + str(dealer_plan.resulting_cards),
                            GREEN,
                        ))

                        messages.append((
                            "ESPACIO: confirmar | N: incorrecta",
                            GREEN,
                        ))

                    else:

                        messages.append((reason, YELLOW))

            elif game.state == GameState.ROUND_RESULTS:

                try:

                    history_bridge.verify_current(game, history)

                    reconstructed = history.reconstruct()

                    if (
                        reconstructed.public_snapshot()
                        != game.public_snapshot()
                        or reconstructed.public_unknown_cards
                        != game.public_unknown_cards
                    ):

                        raise HistoryIntegrationError(
                            "La ronda final no es reproducible."
                        )

                except Exception as error:

                    fatal_error = str(error)

                    print("[ERROR CRITICO]", fatal_error)

                    continue

                results_presented = True

                snapshot = game.public_snapshot()

                dealer = snapshot["dealer"]

                messages.append((
                    f"DEALER: {dealer['cards']} | "
                    f"Total: {dealer['display_total']}",
                    GREEN,
                ))

                for name, data in snapshot["results"].items():

                    messages.append((
                        f"{name}: {data['label']} | "
                        f"Total: {data['player_total']}",
                        GREEN,
                    ))

                messages.append((
                    "ESPACIO: continuar al menu",
                    WHITE,
                ))

            messages.append((
                "R: reiniciar evidencia | Q/ESC: salir",
                WHITE,
            ))

            publication, intelligence_visual_error = intelligence.refresh(

                game,

                hands,

                recovery,

                additional_context,

                visual,

                result,

                table_ready=table_ready,

                table_mismatches=table_mismatches,

                terminal_pending=terminal_result is not None,

                fatal_error=fatal_error,

            )

            if intelligence_visual_error is not None:

                # No mantener instrucciones de decision habilitadas
                # cuando la evidencia ha caducado durante el analisis.

                table_ready = False

                baseline_ready = False

                table_reason = intelligence_visual_error

                player_data = game.public_snapshot()["players"][
                    game.active_player
                ]

                messages = [

                    (
                        f"TURNO: {game.active_player}",
                        GREEN,
                    ),

                    (
                        f"Cartas: {player_data['cards']} | "
                        f"Total: {player_data['display_total']}",
                        WHITE,
                    ),

                    (
                        "HIT/STAND BLOQUEADOS",
                        YELLOW,
                    ),

                    (
                        table_reason,
                        YELLOW,
                    ),

                    (
                        "N: Revisar mano activa",
                        WHITE,
                    ),

                ]

            display = frame.copy()

            draw_roi_zones(
                display,
                config,
                visibility,
                scan_players,
                mode,
            )

            draw_tracks(
                display,
                result,
                tracker.config.window_size,
            )

            draw_player_totals(
                display,
                game,
                config,
            )



            lateral = side_panel.render(
                game,
                session,
                publication,
                camera_active=True,
                fps=fps,
                vision_ms=visual.total_ms,
                stable_count=len(result.candidates),
                tracker_result=result,
                messages=messages,
                clearing=clearing_phase,
                blocked=(
                    fatal_error is not None
                    or hands.blocked
                    or recovery.active
                    or publication.status.value == "BLOCKED"
                ),
            )

            display = compose_side_panel(
                display,
                lateral,
                config,
            )

            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("v"), ord("V")):

                now_panel = panel_clock()

                if now_panel - last_panel_switch >= 0.50:

                    version = side_panel.toggle()

                    last_panel_switch = now_panel

                    print(
                        "[PANEL VISUAL]",
                        "Version:",
                        version,
                        "| Renderizados:",
                        side_panel.renders,
                        "| Reutilizaciones:",
                        side_panel.reuses,
                    )

                continue

            if key in (ord("q"), ord("Q"), 27):

                if fatal_error is None:

                    try:

                        if game.state == GameState.ROUND_RESULTS:

                            session.open_round_menu(
                                game,
                                history,
                            )

                            history = None

                        # Una ronda incompleta conserva su estado
                        # para la auditoria final del historial.

                        if history is None:

                            session.finish(game)

                    except Exception as error:

                        fatal_error = str(error)

                        print("[ERROR CRITICO]", fatal_error)

                stop_reason = "Sesion finalizada por el usuario."

                break

            if not gate.accept(key):
                continue

            if fatal_error is not None:
                continue

            if key in (ord("r"), ord("R")):

                intelligence.reset_evidence()

                empty_table.reset()

                if recovery.active:

                    recovery.reset_evidence()

                    print(
                        "[RESET RECUPERACION] "
                        "Esperando evidencia completamente nueva."
                    )

                else:

                    tracker.reset()

                    print(
                        "[RESET] Evidencia temporal eliminada. "
                        "Motor oficial conservado."
                    )

                continue

            try:

                if clearing_phase:

                    if key == 32:

                        empty_table.require_confirmation(
                            confirmed=True
                        )

                        if game.state == GameState.SHUFFLE_REQUIRED:

                            session.confirm_shuffle(
                                game,
                                confirmed=True,
                            )


                            reset_round_components(
                                tracker,
                                hands,
                                additional_context,
                                dealer_turn,
                                recovery,
                                intelligence,
                            )

                            history = None

                            terminal_result = None

                            last_pending = None

                            results_presented = False

                            empty_table.reset()

                            active_players = game.player_count

                            clearing_table = (
                                game.state == GameState.INITIAL_DEAL
                            )

                            print()
                            print("[NUEVA PREPARACION DE RONDA]")
                            print("Ronda:", game.round_number)
                            print("Jugadores:", game.player_count)
                            print("Restantes:", game.remaining_count)


                            print("[BARAJADO CONFIRMADO]")

                        else:

                            clearing_table = False

                            empty_table.reset()

                            tracker.reset()

                            print("[MESA DESPEJADA CONFIRMADA]")
                            print("Realiza el reparto inicial.")

                    elif (
                        game.state == GameState.SHUFFLE_REQUIRED
                        and key in (ord("j"), ord("J"))
                    ):

                        session.change_players(game)

                        empty_table.reset()

                    continue

                if game.state == GameState.ROUND_MENU:

                    if key == 32:

                        session.new_round(game)


                        reset_round_components(
                            tracker,
                            hands,
                            additional_context,
                            dealer_turn,
                            recovery,
                            intelligence,
                        )

                        history = None

                        terminal_result = None

                        last_pending = None

                        results_presented = False

                        empty_table.reset()

                        active_players = game.player_count

                        clearing_table = (
                            game.state == GameState.INITIAL_DEAL
                        )

                        print()
                        print("[NUEVA PREPARACION DE RONDA]")
                        print("Ronda:", game.round_number)
                        print("Jugadores:", game.player_count)
                        print("Restantes:", game.remaining_count)


                    elif key in (ord("j"), ord("J")):

                        session.change_players(game)

                    continue

                if game.state == GameState.SELECT_PLAYERS:

                    if key in (ord("1"), ord("2"), ord("3")):

                        session.select_players(
                            game,
                            int(chr(key)),
                        )

                    continue

                if game.state == GameState.CONFIRM_START:

                    if key == 32:

                        session.confirm_players(
                            game,
                            confirmed=True,
                        )


                        reset_round_components(
                            tracker,
                            hands,
                            additional_context,
                            dealer_turn,
                            recovery,
                            intelligence,
                        )

                        history = None

                        terminal_result = None

                        last_pending = None

                        results_presented = False

                        empty_table.reset()

                        active_players = game.player_count

                        clearing_table = (
                            game.state == GameState.INITIAL_DEAL
                        )

                        print()
                        print("[NUEVA PREPARACION DE RONDA]")
                        print("Ronda:", game.round_number)
                        print("Jugadores:", game.player_count)
                        print("Restantes:", game.remaining_count)


                    elif key in (ord("n"), ord("N")):

                        session.cancel_players(game)

                    continue

                if recovery.active:

                    if key == 32:

                        if recovery_preview is None:

                            raise ValueError(
                                "No existe propuesta estable."
                            )

                        if not hands.blocked:

                            raise HistoryIntegrationError(
                                "Recuperacion sin rechazo oficial."
                            )

                        if dealer_turn.authorized:

                            raise HistoryIntegrationError(
                                "Dealer autorizado durante recuperacion."
                            )

                        if (
                            hands.rejected_hand.player
                            != recovery_preview.recipient
                        ):

                            raise HistoryIntegrationError(
                                "Destinatario de recuperacion inconsistente."
                            )

                        history_bridge.verify_current(
                            game,
                            history,
                        )

                        confirmed_recovery = recovery.confirm(
                            game,
                            history,
                            recovery_preview,
                            confirmed=True,
                        )

                        # Desde este punto cualquier fallo de adopcion
                        # es critico. No permitir decisiones intermedias.

                        try:

                            transferred = hands.accept_recovery(
                                game,
                                history,
                                confirmed_recovery,
                                confirmed=True,
                            )

                            game, history = (
                                confirmed_recovery.game,
                                confirmed_recovery.history,
                            )

                            history_bridge.verify_current(
                                game,
                                history,
                            )

                        except Exception as error:

                            fatal_error = (
                                "Fallo de adopcion de recuperacion: "
                                + str(error)
                            )

                            raise HistoryIntegrationError(
                                fatal_error
                            ) from error

                        recoveries_completed += 1

                        if confirmed_recovery.corrected:

                            recoveries_corrected += 1

                        else:

                            recoveries_unchanged += 1

                        recovery_audit.append(
                            confirmed_recovery.preview
                        )

                        tracker.reset()

                        additional_context.reset()

                        terminal_result = None

                        last_pending = None

                        print()
                        print("[RECUPERACION CONFIRMADA]")

                        print(
                            "Jugador:",
                            confirmed_recovery.recipient,
                        )

                        print(
                            "Mano anterior:",
                            confirmed_recovery.preview.original_cards,
                        )

                        print(
                            "Mano recuperada:",
                            confirmed_recovery.preview.proposed_cards,
                        )

                        print(
                            "Confirmaciones conservadas:",
                            transferred,
                        )

                        print(
                            "Cartas restantes:",
                            game.remaining_count,
                        )

                        print_snapshot(game)

                    elif key in (ord("n"), ord("N")):

                        if recovery_preview is None:

                            recovery.reset_evidence()

                        else:

                            recovery.reject_proposal(
                                recovery_preview
                            )

                        recovery_rejections += 1

                        print(
                            "[PROPUESTA RECHAZADA] "
                            "Se requiere evidencia nueva."
                        )

                    elif key in (
                        ord("c"), ord("C"),
                        ord("p"), ord("P"),
                    ):

                        raise ValueError(
                            "HIT/STAND bloqueados durante recuperacion."
                        )

                    continue

                if terminal_result is not None:

                    if key == 32:

                        terminal_result = None
                        last_pending = None

                    elif key in (ord("n"), ord("N")):

                        history_bridge.verify_current(
                            game,
                            history,
                        )

                        recipient = terminal_result.recipient

                        try:

                            identity = hands.reject_terminal(
                                game,
                                recipient,
                            )

                            recovery.begin(
                                game,
                                history,
                                identity.player,
                                visual,
                                rejected=True,
                            )

                        except Exception as error:

                            fatal_error = (
                                "No se pudo iniciar recuperacion terminal: "
                                + str(error)
                            )

                            raise HistoryIntegrationError(
                                fatal_error
                            ) from error

                        recoveries_started += 1

                        tracker.reset()

                        additional_context.reset()

                        print()
                        print("[RECUPERACION TERMINAL INICIADA]", recipient)

                    continue

                if initial:

                    if key != 32:
                        continue

                    if initial_plan is None:
                        raise ValueError(reason)

                    transaction = initial_controller.register_initial_deal(
                        game,
                        visual,
                        result,
                        hidden_confirmed=True,
                    )

                    if transaction.plan != initial_plan:

                        raise ValueError(
                            "El reparto confirmado cambio."
                        )

                    history = history_bridge.record_initial_deal(
                        game,
                        transaction,
                    )

                    game = transaction.game

                    history_bridge.verify_current(game, history)

                    print("[HISTORIAL INICIAL]", history.count)

                    tracker.reset()

                    print_official_result(transaction)

                    continue

                if hands.blocked:
                    continue

                if game.state in (
                    GameState.PLAYER_TURN,
                    GameState.DEALER_REVEAL,
                ) and not dealer_turn.authorized:

                    if pending is not None:

                        if key == 32:

                            if hands.confirm(game, pending):

                                confirmations += 1

                                print(
                                    "[CONFIRMADA]",
                                    pending,
                                )

                            last_pending = None

                        elif key in (
                            ord("n"),
                            ord("N"),
                        ):

                            history_bridge.verify_current(
                                game,
                                history,
                            )

                            try:

                                hands.reject(
                                    game,
                                    pending,
                                )

                                recovery.begin(
                                    game,
                                    history,
                                    pending,
                                    visual,
                                    rejected=True,
                                )

                            except Exception as error:

                                fatal_error = (
                                    "No se pudo iniciar recuperacion: "
                                    + str(error)
                                )

                                raise HistoryIntegrationError(
                                    fatal_error
                                ) from error

                            recoveries_started += 1

                            tracker.reset()

                            additional_context.reset()

                            print("[RECUPERACION INICIADA]", pending)

                            print(
                                "[MANO INCORRECTA]",
                                pending,
                            )

                        elif key in (
                            ord("c"),
                            ord("C"),
                            ord("p"),
                            ord("P"),
                        ):

                            raise ValueError(
                                "Primero confirma la mano."
                            )

                        continue

                    if game.state == GameState.DEALER_REVEAL:

                        if key == 32:

                            players_confirmed = (
                                pending is None
                                and not hands.blocked
                                and terminal_result is None
                                and hands.pending_player(game) is None
                                and game.active_player is None
                            )

                            history_bridge.verify_current(game, history)

                            if recovery.active or hands.blocked:

                                raise HistoryIntegrationError(
                                    "Existe una recuperacion pendiente."
                                )

                            require_reconciled_table(
                                additional_context,
                                game,
                                visual,
                                result,
                            )

                            dealer_turn.authorize_reveal(
                                game,
                                visual,
                                authorized=True,
                                players_confirmed=players_confirmed,
                            )

                            tracker.reset()

                            reveal_authorizations += 1

                            print()
                            print("[REVELACION AUTORIZADA]")
                            print("Dealer: voltea la carta oculta.")

                        continue

                    if key in (ord("n"), ord("N")):

                        if not hands.can_decide(game):

                            raise ValueError(
                                "No existe una mano activa confirmada."
                            )

                        history_bridge.verify_current(
                            game,
                            history,
                        )

                        recipient = game.active_player

                        try:

                            identity = hands.reject_confirmed(
                                game,
                                recipient,
                                rejected=True,
                            )

                            recovery.begin(
                                game,
                                history,
                                identity.player,
                                visual,
                                rejected=True,
                            )

                        except Exception as error:

                            fatal_error = (
                                "No se pudo revisar la mano confirmada: "
                                + str(error)
                            )

                            raise HistoryIntegrationError(
                                fatal_error
                            ) from error

                        recoveries_started += 1

                        tracker.reset()

                        additional_context.reset()

                        last_pending = None

                        print()
                        print("[CONFIRMACION REVOCADA]", recipient)
                        print("[RECUPERACION INICIADA]", recipient)

                        continue

                    if key in (ord("p"), ord("P")):

                        require_reconciled_table(
                            additional_context,
                            game,
                            visual,
                            result,
                        )

                        player = game.active_player

                        history_before = history_bridge.capture_before(
                            game,
                            history,
                        )

                        hands.decide(
                            game,
                            GameEvent.STAND,
                        )

                        history_bridge.record_event(
                            history,
                            history_before,
                            game,
                            GameEvent.STAND,
                        )

                        stands += 1

                        last_pending = None

                        print("[STAND]", player)

                        print_snapshot(game)

                        tracker.reset()

                        continue

                    if key in (ord("c"), ord("C")):

                        require_reconciled_table(
                            additional_context,
                            game,
                            visual,
                            result,
                        )

                        if not baseline_ready:

                            raise ValueError(
                                "Referencia visual no disponible."
                            )

                        # No autorizar al dealer a entregar
                        # la carta hasta completar begin().

                        request_time = monotonic()

                        history_before = history_bridge.capture_before(
                            game,
                            history,
                        )

                        hands.decide(
                            game,
                            GameEvent.HIT,
                        )

                        history_bridge.record_event(
                            history,
                            history_before,
                            game,
                            GameEvent.HIT,
                        )

                        try:

                            request = additional_context.begin(
                                game,
                                visual,
                                result,
                                now=request_time,
                            )

                        except Exception as error:

                            tracker.reset()
                            additional_context.reset()

                            fatal_error = str(error)

                            print(
                                "[ERROR CRITICO] HIT iniciado "
                                "sin referencia contextual."
                            )

                            continue

                        tracker.reset()

                        hits_requested += 1

                        print()
                        print(
                            "[HIT]",
                            request.recipient,
                            "| Carta:",
                            request.card_number,
                        )

                        print(
                            "Dealer: entrega UNA carta "
                            "al destinatario indicado."
                        )

                        continue

                if game.state == GameState.PLAYER_WAIT_CARD:

                    if key != 32:
                        continue

                    if additional_plan is None:
                        raise ValueError(reason)

                    before = game.public_snapshot()

                    unknown_before = game.public_unknown_cards

                    history_before = history_bridge.capture_before(
                        game,
                        history,
                    )

                    try:

                        registered = additional_controller.register(
                            game,
                            visual,
                            result,
                            confirmed=True,
                        )

                    except Exception as error:

                        unchanged = (
                            game.public_snapshot() == before
                            and game.public_unknown_cards
                                == unknown_before
                        )

                        if (
                            isinstance(error, ValueError)
                            and unchanged
                            and additional_context.request
                                is not None
                        ):

                            raise

                        fatal_error = str(error)

                        tracker.reset()
                        additional_context.reset()

                        print(
                            "[ERROR CRITICO]",
                            fatal_error,
                        )

                        continue

                    history_bridge.record_event(
                        history,
                        history_before,
                        game,
                        GameEvent.CARD_CONFIRMED,
                        registered.label,
                    )

                    hits_registered += 1

                    tracker.reset()

                    last_pending = None

                    print()
                    print("[CARTA REGISTRADA]")
                    print("Jugador:", registered.recipient)
                    print("Nueva carta:", registered.label)
                    print("Mano:", registered.cards)
                    print("Total oficial:", registered.total)
                    print("Estado:", registered.status)
                    print(
                        "Restantes:",
                        registered.remaining_count,
                    )

                    if registered.status != "PLAYING":

                        terminal_result = registered

                    print_snapshot(game)

                    continue

                if (
                    game.state == GameState.DEALER_REVEAL
                    and dealer_turn.authorized
                ):

                    if key in (ord("n"), ord("N")):

                        fatal_error = (
                            "Discrepancia en revelacion del dealer."
                        )

                        tracker.reset()

                        continue

                    if key != 32:

                        continue

                    if reveal_plan is None:

                        raise ValueError(
                            reason or "Revelacion no disponible."
                        )

                    history_before = history_bridge.capture_before(
                        game,
                        history,
                    )

                    transaction = dealer_turn.register_reveal(
                        game,
                        visual,
                        result,
                        confirmed=True,
                    )

                    game = transaction.game

                    history_bridge.record_event(
                        history,
                        history_before,
                        game,
                        GameEvent.HIDDEN_CARD_REVEALED,
                        transaction.label,
                    )

                    reveals_registered += 1

                    tracker.reset()

                    print()
                    print("[REVELACION REGISTRADA]")

                    print("Carta revelada:", transaction.label)
                    print("Mano:", transaction.cards)
                    print("Total:", transaction.total)
                    print("Restantes:", transaction.remaining_count)

                    print_snapshot(game)

                    continue

                if game.state == GameState.DEALER_WAIT_CARD:

                    if key in (ord("n"), ord("N")):

                        fatal_error = (
                            "Discrepancia en carta adicional dealer."
                        )

                        tracker.reset()

                        continue

                    if key != 32:

                        continue

                    if dealer_plan is None:

                        raise ValueError(
                            reason or "Carta adicional no disponible."
                        )

                    history_before = history_bridge.capture_before(
                        game,
                        history,
                    )

                    transaction = dealer_turn.register_additional(
                        game,
                        visual,
                        result,
                        confirmed=True,
                    )

                    game = transaction.game

                    history_bridge.record_event(
                        history,
                        history_before,
                        game,
                        GameEvent.CARD_CONFIRMED,
                        transaction.label,
                    )

                    dealer_cards_registered += 1

                    tracker.reset()

                    print()
                    print("[CARTA ADICIONAL DEALER REGISTRADA]")

                    print("Nueva carta:", transaction.label)
                    print("Mano:", transaction.cards)
                    print("Total:", transaction.total)
                    print("Estado:", transaction.status)
                    print("Restantes:", transaction.remaining_count)

                    print_snapshot(game)

                    continue

                if game.state == GameState.ROUND_RESULTS:

                    if key == 32:

                        if not results_presented:

                            raise ValueError(
                                "Espera a visualizar los resultados."
                            )

                        archived = session.open_round_menu(
                            game,
                            history,
                        )

                        print()
                        print("[RONDA ARCHIVADA]", archived.round_number)
                        print("Eventos:", archived.event_count)
                        print("Consumo:", archived.cards_consumed)
                        print("Restantes:", archived.remaining_count)

                        history = None

                        continue

            except ValueError as error:

                rejected += 1

                print("[RECHAZADO]", error)

            except Exception as error:

                tracker.reset()
                additional_context.reset()

                fatal_error = str(error)

                print("[ERROR CRITICO]", fatal_error)

    finally:

        tracker.reset()

        additional_context.reset()

        dealer_turn.reset()

        recovery.reset()

        camera.release()

        cv2.destroyAllWindows()

        intelligence.summary()

        intelligence.close()

        print()
        print("========== SESION COMPLETA ==========")

        session_summary = session.summary()

        print(
            "Rondas completadas:",
            session_summary["completed_rounds"],
        )

        print(
            "Barajados:",
            session_summary["shuffle_count"],
        )

        print(
            "Ciclo de baraja:",
            session_summary["deck_cycle"],
        )

        print(
            "Cartas consumidas en rondas completas:",
            session_summary["cards_consumed"],
        )

        print(
            "Eventos archivados:",
            session_summary["official_events"],
        )

        for item in session_summary["rounds"]:

            print(
                "Ronda:", item["round_number"],
                "| Jugadores:", item["player_count"],
                "| Ciclo:", item["deck_cycle"],
                "| Consumo:", item["cards_consumed"],
                "| Restantes:", item["remaining_count"],
                "| Eventos:", item["event_count"],
            )

            for player, data in item["results"].items():

                print(
                    " ",
                    player,
                    "|", data["label"],
                    "| Total:", data["player_total"],
                )

        elapsed = perf_counter() - session_start

        print()
        print("=" * 65)
        print("RESUMEN GAME-09.9.4b")
        print("=" * 65)

        print("Motivo de salida:", stop_reason)

        print("Frames procesados:", frames)

        print("Fallos de captura:", capture_failures)

        print("Manos confirmadas:", confirmations)

        print("HIT solicitados:", hits_requested)

        print("HIT registrados:", hits_registered)

        print("STAND registrados:", stands)

        print("Autorizaciones de revelacion:", reveal_authorizations)

        print("Revelaciones registradas:", reveals_registered)

        print("Cartas solicitadas dealer:", dealer_cards_requested)

        print("Cartas registradas dealer:", dealer_cards_registered)

        print("Operaciones rechazadas:", rejected)

        print("Error critico:", fatal_error)

        print(f"Duracion: {elapsed:.3f} s")

        if elapsed > 0:

            print(
                f"FPS globales: {frames / elapsed:.3f}"
            )

        if cycles:

            print(
                f"FPS recientes: {1 / mean(cycles):.3f}"
            )

        print_snapshot(game)

        snapshot = game.public_snapshot()

        print()
        print("========== RECUPERACIONES ==========")

        print(
            "Recuperaciones iniciadas:",
            recoveries_started,
        )

        print(
            "Recuperaciones completadas:",
            recoveries_completed,
        )

        print(
            "Identidades corregidas:",
            recoveries_corrected,
        )

        print(
            "Recuperaciones sin cambios:",
            recoveries_unchanged,
        )

        print(
            "Propuestas rechazadas:",
            recovery_rejections,
        )

        for index, item in enumerate(
            recovery_audit,
            start=1,
        ):

            print(
                f"{index:02d}",
                "|", item.recipient,
                "|", item.original_cards,
                "->", item.proposed_cards,
                "| Total:",
                item.original_total,
                "->", item.proposed_total,
                "| Restantes:",
                item.remaining_count,
            )

        print()

        print("========== HISTORIAL OFICIAL ==========")

        if history is None:

            print("Reparto inicial no registrado.")

        else:

            print("Eventos oficiales:", history.count)

            try:

                history_bridge.verify_current(game, history)

                print("Integridad motor-historial: OK")

            except HistoryIntegrationError as error:

                print("Integridad motor-historial: ERROR")

                print(str(error))

            for record in history.records:

                print(
                    f"{record.sequence:02d}",
                    "|", record.event.value,
                    "|", record.recipient,
                    "| Carta:", record.card_number,
                    "| Identidad:", record.payload,
                    "| Restantes:",
                    record.remaining_before,
                    "->",
                    record.remaining_after,
                )

        print()

        print("========== BARAJA OFICIAL ==========")

        print("Usadas:", snapshot["deck"]["used_count"])

        print("Restantes:", snapshot["deck"]["remaining_count"])

        print("Identidades desconocidas:", snapshot["deck"]["unknown_count"])

        if game.state == GameState.ROUND_RESULTS:

            print()
            print("========== RESULTADOS OFICIALES ==========")

            for name, data in snapshot["results"].items():

                print(
                    name,
                    "| Resultado:", data["label"],
                    "| Jugador:", data["player_total"],
                    "| Dealer:", data["dealer_total"],
                )


if __name__ == "__main__":
    main()
