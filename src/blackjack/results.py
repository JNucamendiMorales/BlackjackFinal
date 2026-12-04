"""Evaluacion oficial de resultados de Blackjack."""

from dataclasses import dataclass
from enum import Enum

from .hand import Hand
from .rules import DEFAULT_RULES


class Outcome(str, Enum):
    """Resultado final de un jugador."""

    WIN = "WIN"
    LOSS = "LOSS"
    PUSH = "PUSH"


class ResultReason(str, Enum):
    """Motivo que determina el resultado."""

    PLAYER_BUST = "PLAYER_BUST"
    BOTH_BLACKJACK = "BOTH_BLACKJACK"
    PLAYER_BLACKJACK = "PLAYER_BLACKJACK"
    DEALER_BLACKJACK = "DEALER_BLACKJACK"
    DEALER_BUST = "DEALER_BUST"
    HIGHER_SCORE = "HIGHER_SCORE"
    EQUAL_SCORE = "EQUAL_SCORE"
    LOWER_SCORE = "LOWER_SCORE"


@dataclass(frozen=True, slots=True)
class RoundResult:
    """Resultado individual de una ronda."""

    outcome: Outcome
    reason: ResultReason

    player_total: int
    dealer_total: int

    player_blackjack: bool
    dealer_blackjack: bool

    message: str

    @property
    def reward(self) -> int:
        """Recompensa para el razonamiento matematico."""

        if self.outcome == Outcome.WIN:
            return 1

        if self.outcome == Outcome.LOSS:
            return -1

        return 0

    @property
    def label(self) -> str:
        """Resultado para la interfaz del usuario."""

        labels = {
            Outcome.WIN: "GANA",
            Outcome.LOSS: "PIERDE",
            Outcome.PUSH: "EMPATE",
        }

        return labels[self.outcome]


def evaluate_result(
    player: Hand,
    dealer: Hand,
) -> RoundResult:
    """Compara dos manos oficiales al finalizar una ronda."""

    if not isinstance(player, Hand):
        raise ValueError("Mano del jugador invalida.")

    if not isinstance(dealer, Hand):
        raise ValueError("Mano del dealer invalida.")

    if player.count < DEFAULT_RULES.initial_cards:
        raise ValueError("Mano del jugador incompleta.")

    if dealer.count < DEFAULT_RULES.initial_cards:
        raise ValueError("Mano del dealer incompleta.")

    if player.count > DEFAULT_RULES.max_player_cards:
        raise ValueError("El jugador excede su limite de cartas.")

    if dealer.count > DEFAULT_RULES.max_dealer_cards:
        raise ValueError("El dealer excede su limite de cartas.")

    if set(player.cards) & set(dealer.cards):
        raise ValueError("Existen cartas compartidas entre manos.")

    pt = player.total
    dt = dealer.total

    pb = player.is_blackjack
    db = dealer.is_blackjack

    if player.is_bust:

        outcome = Outcome.LOSS
        reason = ResultReason.PLAYER_BUST
        message = f"Pierdes porque superaste 21 con {pt} puntos."

    elif pb and db:

        outcome = Outcome.PUSH
        reason = ResultReason.BOTH_BLACKJACK
        message = "Empate: ambos tienen Blackjack natural."

    elif pb:

        outcome = Outcome.WIN
        reason = ResultReason.PLAYER_BLACKJACK
        message = "Ganas con Blackjack natural."

    elif db:

        outcome = Outcome.LOSS
        reason = ResultReason.DEALER_BLACKJACK
        message = "Pierdes: el dealer tiene Blackjack natural."

    elif dealer.is_bust:

        outcome = Outcome.WIN
        reason = ResultReason.DEALER_BUST
        message = f"Ganas: el dealer se paso con {dt} puntos."

    elif pt > dt:

        outcome = Outcome.WIN
        reason = ResultReason.HIGHER_SCORE
        message = (
            f"Ganas con {pt} puntos "
            f"contra {dt} del dealer."
        )

    elif pt == dt:

        outcome = Outcome.PUSH
        reason = ResultReason.EQUAL_SCORE
        message = f"Empate: ambos tienen {pt} puntos."

    else:

        outcome = Outcome.LOSS
        reason = ResultReason.LOWER_SCORE
        message = (
            f"Pierdes con {pt} puntos "
            f"contra {dt} del dealer."
        )

    return RoundResult(
        outcome=outcome,
        reason=reason,
        player_total=pt,
        dealer_total=dt,
        player_blackjack=pb,
        dealer_blackjack=db,
        message=message,
    )
