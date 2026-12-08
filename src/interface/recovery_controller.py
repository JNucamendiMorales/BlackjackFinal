"""Controlador de recuperacion transaccional GAME-09."""

from dataclasses import dataclass

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState

from src.interface.round_event_history import (
    RoundEventHistory,
)

from src.interface.round_reconstruction import (
    CardAuthority,
    CardCorrection,
    RoundReconstruction,
)

from src.vision.recovery_context import (
    RecoveryContext,
    RecoveryOutcome,
    RecoveryRequest,
)


@dataclass(frozen=True, slots=True)
class RecoveryPreview:

    """Propuesta publica e inmutable para confirmacion humana."""

    request: RecoveryRequest

    outcome: RecoveryOutcome

    correction: CardCorrection | None

    original_cards: tuple[str, ...]

    proposed_cards: tuple[str, ...]

    original_total: int

    proposed_total: int

    original_status: str

    proposed_status: str

    original_active_player: str | None

    proposed_active_player: str | None

    original_state: GameState

    proposed_state: GameState

    remaining_count: int

    @property
    def recipient(self):

        return self.request.recipient

    @property
    def requires_correction(self):

        return self.outcome == RecoveryOutcome.CORRECTION


@dataclass(frozen=True, slots=True)
class RecoveryResult:

    """Resultado confirmado para adopcion por la sesion."""

    game: GameEngine

    history: RoundEventHistory

    preview: RecoveryPreview

    @property
    def corrected(self):

        return self.preview.requires_correction

    @property
    def recipient(self):

        return self.preview.recipient

    @property
    def snapshot(self):

        return self.game.public_snapshot()

    @property
    def remaining_count(self):

        return self.game.remaining_count


class RecoveryController:

    """Coordina evidencia, reconstruccion y confirmacion explicita.

    La sesion propietaria debe bloquear las decisiones mientras
    exista una recuperacion activa y adoptar juntos el motor
    y el historial devueltos por confirm().
    """

    def __init__(
        self,
        vision_config,
        authority=CardAuthority.CNN_ONLY,
    ):

        if not isinstance(authority, CardAuthority):

            raise ValueError(
                "Fuente de autoridad invalida."
            )

        self._authority = authority

        self._context = RecoveryContext(
            vision_config,
            authority=authority,
        )

        self._reconstructor = RoundReconstruction(
            authority=authority,
        )

        self._preview = None

    @property
    def authority(self):

        return self._authority

    @property
    def request(self):

        return self._context.request

    @property
    def active(self):

        return self.request is not None

    @property
    def blocked(self):

        return self.active

    @property
    def latest_result(self):

        return self._context.latest_result

    @property
    def current_preview(self):

        return self._preview

    def _require_cnn(self):

        if self.authority != CardAuthority.CNN_ONLY:

            raise ValueError(
                "La recuperacion CNN no tiene autoridad NFC."
            )

    def begin(
        self,
        game,
        history,
        recipient,
        visual,
        *,
        rejected,
        now=None,
    ):

        """Inicia la recuperacion de una mano rechazada."""

        self._require_cnn()

        if self.active:

            raise ValueError(
                "Ya existe recuperacion activa."
            )

        request = self._context.begin(
            game,
            history,
            recipient,
            visual,
            rejected=rejected,
            now=now,
        )

        self._preview = None

        return request

    def observe(
        self,
        game,
        history,
        visual,
        *,
        now=None,
    ):

        """Alimenta el tracker exclusivo de recuperacion."""

        self._require_cnn()

        try:

            return self._context.observe(
                game,
                history,
                visual,
                now=now,
            )

        except Exception:

            self._preview = None

            raise

    def reset_evidence(self):

        """Descarta una propuesta sin desbloquear la partida."""

        self._require_cnn()

        self._context.reset_evidence()

        self._preview = None

    def reset(self):

        """Limpieza completa para cierre o reinicio de sesion.

        No equivale a confirmar una mano rechazada.
        """

        self._context.reset()

        self._preview = None

    @staticmethod
    def _make_preview(
        original,
        updated,
        plan,
    ):

        before = original.public_snapshot()

        after = updated.public_snapshot()

        recipient = plan.recipient

        original_hand = before["players"][recipient]

        proposed_hand = after["players"][recipient]

        if tuple(original_hand["cards"]) != (
            plan.request.official_cards
        ):

            raise RuntimeError(
                "Mano original inconsistente."
            )

        if tuple(proposed_hand["cards"]) != (
            plan.resulting_cards
        ):

            raise RuntimeError(
                "Mano reconstruida inconsistente."
            )

        if before["deck"] != after["deck"]:

            raise RuntimeError(
                "La recuperacion modifico el consumo."
            )

        if before["dealer"] != after["dealer"]:

            raise RuntimeError(
                "La recuperacion modifico al dealer."
            )

        for name, data in before["players"].items():

            if name == recipient:

                continue

            if tuple(data["cards"]) != tuple(
                after["players"][name]["cards"]
            ):

                raise RuntimeError(
                    "La recuperacion modifico otra mano."
                )

        return RecoveryPreview(

            request=plan.request,

            outcome=plan.outcome,

            correction=plan.correction,

            original_cards=tuple(
                original_hand["cards"]
            ),

            proposed_cards=tuple(
                proposed_hand["cards"]
            ),

            original_total=original_hand["total"],

            proposed_total=proposed_hand["total"],

            original_status=original_hand["status"],

            proposed_status=proposed_hand["status"],

            original_active_player=original.active_player,

            proposed_active_player=updated.active_player,

            original_state=original.state,

            proposed_state=updated.state,

            remaining_count=updated.remaining_count,

        )

    def _build(
        self,
        game,
        history,
        plan,
    ):

        """Construye una recuperacion independiente si es necesaria."""

        if plan.outcome == RecoveryOutcome.UNCHANGED:

            if plan.correction is not None:

                raise RuntimeError(
                    "Recuperacion sin cambios inconsistente."
                )

            updated_game = game

            updated_history = history

        elif plan.outcome == RecoveryOutcome.CORRECTION:

            if not isinstance(
                plan.correction,
                CardCorrection,
            ):

                raise RuntimeError(
                    "Correccion contextual invalida."
                )

            reconstructed = self._reconstructor.propose(
                game,
                history,
                plan.correction,
            )

            updated_game = reconstructed.game

            updated_history = reconstructed.history

        else:

            raise RuntimeError(
                "Resultado de recuperacion desconocido."
            )

        updated_history.verify_current(
            updated_game
        )

        preview = self._make_preview(
            game,
            updated_game,
            plan,
        )

        return (
            updated_game,
            updated_history,
            preview,
        )

    def prepare(
        self,
        game,
        history,
        *,
        now=None,
    ):

        """Valida evidencia y genera una propuesta publica."""

        self._require_cnn()

        try:

            plan = self._context.validate(
                game,
                history,
                now=now,
            )

            previous = self._preview

            # No repetir reconstrucciones mientras la
            # propuesta semantica permanezca sin cambios.

            if (
                previous is not None
                and previous.request is plan.request
                and previous.outcome == plan.outcome
                and previous.correction == plan.correction
                and previous.proposed_cards == plan.resulting_cards
            ):

                return previous

            _, _, preview = self._build(
                game,
                history,
                plan,
            )

            self._preview = preview

            return preview

        except Exception:

            self._preview = None

            raise

    def reject_proposal(self, preview):

        """Rechaza una propuesta y exige evidencia nueva."""

        self._require_cnn()

        if not self.active:

            raise ValueError(
                "No existe recuperacion activa."
            )

        if (
            self._preview is None
            or preview is not self._preview
        ):

            raise ValueError(
                "La propuesta rechazada no esta vigente."
            )

        self.reset_evidence()

    def confirm(
        self,
        game,
        history,
        preview,
        *,
        confirmed,
        now=None,
    ):

        """Revalida y devuelve una recuperacion confirmada.

        No modifica las instancias originales.
        """

        self._require_cnn()

        if confirmed is not True:

            raise ValueError(
                "Se requiere confirmacion explicita."
            )

        if not self.active:

            raise ValueError(
                "No existe recuperacion activa."
            )

        if (
            self._preview is None
            or preview is not self._preview
        ):

            raise ValueError(
                "La propuesta confirmada no esta vigente."
            )

        try:

            # La evidencia puede haber cambiado desde
            # que la propuesta fue mostrada al jugador.

            plan = self._context.validate(
                game,
                history,
                now=now,
            )

            if (
                plan.request is not preview.request
                or plan.outcome != preview.outcome
                or plan.correction != preview.correction
                or plan.resulting_cards != preview.proposed_cards
            ):

                raise ValueError(
                    "La evidencia cambio. Revisa la nueva propuesta."
                )

            before = game.public_snapshot()

            unknown_before = game.public_unknown_cards

            records_before = history.records

            # Reconstruccion nueva al momento de confirmar.
            # No se adopta una copia mutable almacenada previamente.

            updated_game, updated_history, current = self._build(
                game,
                history,
                plan,
            )

            if current != preview:

                raise ValueError(
                    "El resultado cambio desde la propuesta mostrada."
                )

            if (
                game.public_snapshot() != before
                or game.public_unknown_cards != unknown_before
                or history.records != records_before
            ):

                raise RuntimeError(
                    "El estado original fue modificado."
                )

            history.verify_current(game)

            updated_history.verify_current(
                updated_game
            )

            if updated_game.remaining_count != game.remaining_count:

                raise RuntimeError(
                    "Consumo fisico modificado."
                )

            result = RecoveryResult(

                game=updated_game,

                history=updated_history,

                preview=current,

            )

        except Exception:

            # No liberar el bloqueo si falla la confirmacion.

            self._preview = None

            raise

        self.reset()

        return result
