import math

from src.gesture.gesture_detector import Gesture

from src.gesture.gesture_confirmation import (
    GestureConfirmation,
    ConfirmationState,
    GestureDecision,
)


class NaturalGestureConfirmation(GestureConfirmation):

    PENDING_STATES = frozenset({
        ConfirmationState.WAIT_RELEASE,
        ConfirmationState.VERIFY_RELEASE,
    })

    def __init__(
        self,
        release_seconds=0.5,
        transition_seconds=1.0
    ):

        if (
            not math.isfinite(transition_seconds)
            or transition_seconds <= 0
        ):

            raise ValueError(
                "Tiempo de transicion invalido."
            )

        self.transition_seconds = float(
            transition_seconds
        )

        self.transition_started_at = None

        super().__init__(
            release_seconds=release_seconds
        )

    def deactivate(self):

        super().deactivate()

        self.transition_started_at = None

    def reject_pending(self, gesture, reason):

        self.cancel_pending()

        return self.make_result(
            gesture,
            reason
        )

    def observe(
        self,
        player,
        gesture,
        timestamp,
        frame_id
    ):

        if not isinstance(gesture, Gesture):

            raise ValueError("Gesto invalido.")

        # Antes de validar tres segundos se conserva
        # exactamente el comportamiento anterior.

        if (
            self.state not in self.PENDING_STATES
            or player != self.player
        ):

            return super().observe(
                player,
                gesture,
                timestamp,
                frame_id
            )

        # Desde aqui existe una decision pendiente.
        # Nunca se modifica el gesto original.

        if (
            not math.isfinite(timestamp)
            or timestamp < 0
            or type(frame_id) is not int
            or frame_id < 0
        ):

            return self.reject_pending(
                gesture,
                "Observacion invalida durante retirada"
            )

        last_timestamp = (
            self.tracker.last_timestamp
        )

        last_frame_id = (
            self.tracker.last_frame_id
        )

        if (
            last_timestamp is None
            or last_frame_id is None
            or timestamp <= last_timestamp
            or frame_id != last_frame_id + 1
            or timestamp - last_timestamp
            > self.tracker.config.max_frame_gap
        ):

            return self.reject_pending(
                gesture,
                "Continuidad de camara interrumpida"
            )

        self.tracker.last_timestamp = timestamp

        self.tracker.last_frame_id = frame_id

        original = self.candidate

        if original not in (
            Gesture.HIT,
            Gesture.STAY
        ):

            return self.reject_pending(
                gesture,
                "Decision pendiente invalida"
            )

        # Un HIT no debe convertirse en STAY.
        # STAY a HIT puede corresponder a retirada
        # parcial de uno de los dedos.

        if (
            original == Gesture.HIT
            and gesture == Gesture.STAY
        ):

            return self.reject_pending(
                gesture,
                "Gesto incompatible durante retirada"
            )

        # Mientras se conserve el gesto validado,
        # no comienza el plazo de retirada.

        if self.transition_started_at is None:

            if gesture == original:

                return self.make_result(
                    gesture,
                    "Esperando retirada de dedos"
                )

            self.transition_started_at = timestamp

        transition_elapsed = (
            timestamp - self.transition_started_at
        )

        # Tiempo total acotado: un segundo para iniciar
        # una retirada limpia y medio segundo para
        # verificarla. No existe extension acumulativa.

        if transition_elapsed > (
            self.transition_seconds
            + self.release_seconds
        ):

            return self.reject_pending(
                gesture,
                "Tiempo total de retirada agotado"
            )

        # NONE inicia o continua la verificacion.

        if gesture == Gesture.NONE:

            if self.release_started_at is None:

                if (
                    transition_elapsed
                    > self.transition_seconds
                ):

                    return self.reject_pending(
                        gesture,
                        "Transicion de retirada agotada"
                    )

                self.release_started_at = timestamp

                self.release_elapsed = 0.0

                self.state = (
                    ConfirmationState.VERIFY_RELEASE
                )

                return self.make_result(
                    gesture,
                    "Verificando zona despejada"
                )

            self.release_elapsed = (
                timestamp - self.release_started_at
            )

            if (
                self.release_elapsed
                < self.release_seconds
            ):

                return self.make_result(
                    gesture,
                    "Verificando retirada continua"
                )

            self.release_elapsed = (
                self.release_seconds
            )

            self.sequence += 1

            self.decision = GestureDecision(
                decision_id=self.sequence,
                player=self.player,
                gesture=original,
                validated_at=self.validated_at,
                confirmed_at=timestamp,
                frame_id=frame_id
            )

            self.state = (
                ConfirmationState.CONFIRMED
            )

            return self.make_result(
                gesture,
                "Decision original confirmada",
                newly_confirmed=True
            )

        # INVALID o retirada parcial pueden aparecer
        # durante el movimiento natural.
        # Nunca cuentan como zona despejada.

        if transition_elapsed > self.transition_seconds:

            return self.reject_pending(
                gesture,
                "Transicion de retirada agotada"
            )

        self.release_started_at = None

        self.release_elapsed = 0.0

        self.state = (
            ConfirmationState.WAIT_RELEASE
        )

        return self.make_result(
            gesture,
            "Transicion natural de retirada"
        )
