"""
BLACKJACK FINAL
Motor de valor esperado V3.

GAME-07.4

Distribucion final del dealer mediante enumeracion
determinista, memorizacion y extracciones sin reemplazo.

La carta oculta se marginaliza utilizando exclusivamente
el conocimiento publico disponible.

No modifica el estado oficial de la partida.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import fsum, isclose, isfinite

from src.blackjack.rules import DEFAULT_RULES
from src.blackjack.results import Outcome

from src.expert.probability_engine_v2 import (
    VALUES,
    HandState,
    ProbabilityContext,
    validate_value_counts,
    draw_value,
)


RULES = DEFAULT_RULES

BUST_INDEX = 22

BLACKJACK_INDEX = 23

DISTRIBUTION_SIZE = 24

TOLERANCE = 1e-12


# ============================================================
# 1. EXCEPCIONES
# ============================================================

class ProbabilityEngineError(RuntimeError):
    """Error del motor de evaluacion probabilistica."""


class InsufficientDeckError(ProbabilityEngineError):
    """No existen cartas suficientes para resolver un escenario."""


# ============================================================
# 2. DISTRIBUCION FINAL DEL DEALER
# ============================================================

@dataclass(frozen=True, slots=True)
class DealerDistribution:

    probabilities: tuple[float, ...]

    def __post_init__(self):

        if not isinstance(self.probabilities, tuple):

            raise ValueError(
                "La distribucion debe ser una tupla."
            )

        if len(self.probabilities) != DISTRIBUTION_SIZE:

            raise ValueError(
                "La distribucion debe contener 24 posiciones."
            )

        for probability in self.probabilities:

            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not isfinite(probability)
                or probability < 0
                or probability > 1 + TOLERANCE
            ):

                raise ValueError(
                    "Probabilidad invalida."
                )

        if not isclose(
            fsum(self.probabilities),
            1.0,
            rel_tol=0.0,
            abs_tol=TOLERANCE,
        ):

            raise ValueError(
                "La distribucion no suma uno."
            )

    @property
    def bust_probability(self):

        return self.probabilities[BUST_INDEX]

    @property
    def blackjack_probability(self):

        return self.probabilities[BLACKJACK_INDEX]

    @property
    def total_probability(self):

        return fsum(self.probabilities)

    def probability_of_total(
        self,
        total,
        *,
        include_blackjack=False,
    ):

        if (
            type(total) is not int
            or not 0 <= total <= RULES.target_score
        ):

            raise ValueError(
                "Puntuacion invalida."
            )

        if type(include_blackjack) is not bool:

            raise ValueError(
                "include_blackjack debe ser booleano."
            )

        probability = self.probabilities[total]

        if include_blackjack and total == RULES.target_score:

            probability += self.blackjack_probability

        return probability

    def as_dict(self):

        return {
            "totals": {
                total: self.probabilities[total]
                for total in range(RULES.target_score + 1)
            },
            "bust": self.bust_probability,
            "blackjack": self.blackjack_probability,
        }


# ============================================================
# 3. FUNCIONES MATEMATICAS AUXILIARES
# ============================================================

def deterministic_distribution(index):

    if (
        type(index) is not int
        or not 0 <= index < DISTRIBUTION_SIZE
    ):

        raise ValueError(
            "Indice de distribucion invalido."
        )

    probabilities = [0.0] * DISTRIBUTION_SIZE

    probabilities[index] = 1.0

    return tuple(probabilities)


def dealer_terminal_index(hand):

    if not isinstance(hand, HandState):

        raise ValueError(
            "Se esperaba HandState."
        )

    if not (
        RULES.initial_cards
        <= hand.card_count
        <= RULES.max_dealer_cards
    ):

        raise ValueError(
            "Cantidad de cartas del dealer invalida."
        )

    if hand.is_bust:

        return BUST_INDEX

    if hand.is_blackjack:

        return BLACKJACK_INDEX

    if hand.total >= RULES.dealer_stand_score:

        return hand.total

    if hand.card_count >= RULES.max_dealer_cards:

        return hand.total

    return None


# ============================================================
# 4. EVALUADOR RECURSIVO
# ============================================================

class DealerEvaluator:
    """
    Calcula distribuciones utilizando estados inmutables.

    Cada instancia mantiene su propia memoria de calculos.
    Puede reutilizarse durante una evaluacion completa
    de las acciones del jugador.
    """

    def __init__(self):

        self._cached_distribution = lru_cache(
            maxsize=None
        )(self._distribution)

        self._cached_unknown_distribution = lru_cache(
            maxsize=None
        )(self._unknown_distribution)

    def clear_cache(self):

        self._cached_distribution.cache_clear()

        self._cached_unknown_distribution.cache_clear()

    def cache_info(self):

        return {
            "dealer": self._cached_distribution.cache_info(),
            "unknown": (
                self._cached_unknown_distribution.cache_info()
            ),
        }

    # --------------------------------------------------------
    # Dealer con mano inicial hipoteticamente conocida.
    #
    # remaining representa exclusivamente las cartas
    # fisicas posteriores a la carta oculta.
    # --------------------------------------------------------

    def _distribution(self, hand, remaining):

        terminal = dealer_terminal_index(hand)

        if terminal is not None:

            return deterministic_distribution(
                terminal
            )

        n = sum(remaining)

        if n == 0:

            raise InsufficientDeckError(
                "El dealer necesita otra carta, "
                "pero la baraja hipotetica esta agotada."
            )

        distributions = []

        for value, count in zip(VALUES, remaining):

            if count == 0:

                continue

            next_hand = hand.add_value(
                value,
                max_cards=RULES.max_dealer_cards,
            )

            next_remaining = draw_value(
                remaining,
                value,
            )

            branch = self._cached_distribution(
                next_hand,
                next_remaining,
            )

            distributions.append(
                (count / n, branch)
            )

        return tuple(
            fsum(
                probability * branch[index]
                for probability, branch in distributions
            )
            for index in range(DISTRIBUTION_SIZE)
        )

    # --------------------------------------------------------
    # Marginalizacion de la carta oculta.
    #
    # unknown incluye la carta oculta como posibilidad.
    # --------------------------------------------------------

    def _unknown_distribution(
        self,
        visible_value,
        unknown,
    ):

        n = sum(unknown)

        if n == 0:

            raise InsufficientDeckError(
                "No existe una posible carta oculta."
            )

        visible_hand = HandState(
            hard_total=(
                1 if visible_value == 11
                else visible_value
            ),
            aces=int(visible_value == 11),
            card_count=1,
        )

        distributions = []

        for hidden_value, count in zip(
            VALUES,
            unknown,
        ):

            if count == 0:

                continue

            initial_hand = visible_hand.add_value(
                hidden_value,
                max_cards=RULES.max_dealer_cards,
            )

            remaining = draw_value(
                unknown,
                hidden_value,
            )

            branch = self._cached_distribution(
                initial_hand,
                remaining,
            )

            distributions.append(
                (count / n, branch)
            )

        return tuple(
            fsum(
                probability * branch[index]
                for probability, branch in distributions
            )
            for index in range(DISTRIBUTION_SIZE)
        )

    # ========================================================
    # 5. INTERFACES PUBLICAS
    # ========================================================

    def distribution_from_hand(
        self,
        hand,
        remaining,
    ):
        """
        Evalua una mano hipotetica del dealer con al
        menos dos cartas.

        Esta interfaz se utiliza para calculos internos
        y pruebas, no para recibir informacion NFC privada.
        """

        if not isinstance(hand, HandState):

            raise ValueError(
                "Se esperaba HandState."
            )

        validate_value_counts(remaining)

        dealer_terminal_index(hand)

        if (
            hand.card_count + sum(remaining)
            > RULES.total_cards
        ):

            raise ValueError(
                "Cantidad total de cartas inconsistente."
            )

        if hand.aces + remaining[VALUES.index(11)] > 4:

            raise ValueError(
                "Cantidad total de ases inconsistente."
            )

        probabilities = self._cached_distribution(
            hand,
            remaining,
        )

        return DealerDistribution(
            probabilities
        )

    def distribution_from_unknown(
        self,
        visible_value,
        unknown,
    ):
        """
        Evalua al dealer sin conocer su carta oculta.

        unknown representa todas las identidades
        publicamente desconocidas, agrupadas por valor.
        """

        if (
            type(visible_value) is not int
            or visible_value not in VALUES
        ):

            raise ValueError(
                "Valor visible invalido."
            )

        validate_value_counts(unknown)

        from src.expert.probability_engine_v2 import (
            FULL_VALUE_COUNTS,
        )

        index = VALUES.index(visible_value)

        if unknown[index] >= FULL_VALUE_COUNTS[index]:

            raise ValueError(
                "La carta visible debe estar descontada."
            )

        probabilities = (
            self._cached_unknown_distribution(
                visible_value,
                unknown,
            )
        )

        return DealerDistribution(
            probabilities
        )

    def evaluate(self, context):
        """
        Calcula la distribucion final hipotetica del
        dealer utilizando ProbabilityContext.

        Supone que al menos un jugador no se ha excedido
        y que no existen extracciones intermedias de otros
        jugadores posteriores al contexto analizado.
        """

        if not isinstance(context, ProbabilityContext):

            raise ValueError(
                "Se esperaba ProbabilityContext."
            )

        return self.distribution_from_unknown(
            context.dealer_value,
            context.value_counts,
        )


# ============================================================
# GAME-07.5
# 6. DISTRIBUCION DE RESULTADOS DEL JUGADOR
# ============================================================

@dataclass(frozen=True, slots=True)
class OutcomeDistribution:

    win: float

    loss: float

    push: float

    def __post_init__(self):

        for probability in (
            self.win,
            self.loss,
            self.push,
        ):

            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not isfinite(probability)
                or probability < 0
                or probability > 1 + TOLERANCE
            ):

                raise ValueError(
                    "Probabilidad de resultado invalida."
                )

        if not isclose(
            self.total_probability,
            1.0,
            rel_tol=0.0,
            abs_tol=TOLERANCE,
        ):

            raise ValueError(
                "Las probabilidades deben sumar uno."
            )

    @property
    def total_probability(self):

        return fsum((
            self.win,
            self.loss,
            self.push,
        ))

    @property
    def expected_value(self):

        return self.win - self.loss

    def as_dict(self):

        return {
            "win": self.win,
            "loss": self.loss,
            "push": self.push,
            "expected_value": self.expected_value,
        }


# ============================================================
# 7. COMPARACION DE RESULTADOS
# ============================================================

def validate_player_state(hand):

    if not isinstance(hand, HandState):

        raise ValueError(
            "Se esperaba HandState."
        )

    if not (
        RULES.initial_cards
        <= hand.card_count
        <= RULES.max_player_cards
    ):

        raise ValueError(
            "Cantidad de cartas del jugador invalida."
        )

    return hand


def outcome_against_dealer(
    player,
    dealer_index,
):
    """
    Compara un estado matematico del jugador con un
    resultado final hipotetico del dealer.

    Conserva la prioridad oficial de results.py.
    """

    validate_player_state(player)

    if (
        type(dealer_index) is not int
        or not 0 <= dealer_index < DISTRIBUTION_SIZE
    ):

        raise ValueError(
            "Resultado del dealer invalido."
        )

    if player.is_bust:

        return Outcome.LOSS

    if player.is_blackjack:

        if dealer_index == BLACKJACK_INDEX:

            return Outcome.PUSH

        return Outcome.WIN

    if dealer_index == BLACKJACK_INDEX:

        return Outcome.LOSS

    if dealer_index == BUST_INDEX:

        return Outcome.WIN

    if player.total > dealer_index:

        return Outcome.WIN

    if player.total < dealer_index:

        return Outcome.LOSS

    return Outcome.PUSH


def outcomes_from_dealer(
    player,
    dealer_distribution,
):

    validate_player_state(player)

    if not isinstance(
        dealer_distribution,
        DealerDistribution,
    ):

        raise ValueError(
            "Se esperaba DealerDistribution."
        )

    probabilities = {
        Outcome.WIN: [],
        Outcome.LOSS: [],
        Outcome.PUSH: [],
    }

    for index, probability in enumerate(
        dealer_distribution.probabilities
    ):

        if probability == 0:

            continue

        outcome = outcome_against_dealer(
            player,
            index,
        )

        probabilities[outcome].append(
            probability
        )

    return OutcomeDistribution(
        win=fsum(probabilities[Outcome.WIN]),
        loss=fsum(probabilities[Outcome.LOSS]),
        push=fsum(probabilities[Outcome.PUSH]),
    )


# ============================================================
# 8. EVALUACION DE QUEDARSE
# ============================================================

class StandEvaluator:
    """
    Evalua resultados si el jugador conserva su mano.

    Utiliza un DealerEvaluator compartible con futuras
    evaluaciones de comer.

    No conoce la identidad real de la carta oculta.
    """

    def __init__(
        self,
        dealer_evaluator=None,
    ):

        if dealer_evaluator is None:

            dealer_evaluator = DealerEvaluator()

        if not isinstance(
            dealer_evaluator,
            DealerEvaluator,
        ):

            raise ValueError(
                "Se esperaba DealerEvaluator."
            )

        self.dealer_evaluator = dealer_evaluator

        self._cached_evaluation = lru_cache(
            maxsize=None
        )(self._evaluate)

    def clear_cache(self):

        self._cached_evaluation.cache_clear()

    def cache_info(self):

        return self._cached_evaluation.cache_info()

    def _evaluate(
        self,
        player,
        visible_value,
        unknown,
    ):

        # Una mano excedida pierde sin importar
        # el resultado posterior del dealer.

        if player.is_bust:

            return OutcomeDistribution(
                win=0.0,
                loss=1.0,
                push=0.0,
            )

        dealer_distribution = (
            self.dealer_evaluator
            .distribution_from_unknown(
                visible_value,
                unknown,
            )
        )

        return outcomes_from_dealer(
            player,
            dealer_distribution,
        )

    def _resolve(
        self,
        player,
        visible_value,
        unknown,
    ):

        validate_player_state(player)

        validate_value_counts(unknown)

        if (
            type(visible_value) is not int
            or visible_value not in VALUES
        ):

            raise ValueError(
                "Valor visible invalido."
            )

        if sum(unknown) < 1:

            raise InsufficientDeckError(
                "No existe una posible carta oculta."
            )

        from src.expert.probability_engine_v2 import (
            FULL_VALUE_COUNTS,
        )

        visible_index = VALUES.index(
            visible_value
        )

        if (
            unknown[visible_index]
            >= FULL_VALUE_COUNTS[visible_index]
        ):

            raise ValueError(
                "La carta visible debe estar descontada."
            )

        if (
            player.card_count + 1 + sum(unknown)
            > RULES.total_cards
        ):

            raise ValueError(
                "Cantidad total de cartas inconsistente."
            )

        if (
            player.aces
            + int(visible_value == 11)
            + unknown[VALUES.index(11)]
            > 4
        ):

            raise ValueError(
                "Cantidad de ases inconsistente."
            )

        return self._cached_evaluation(
            player,
            visible_value,
            unknown,
        )

    def evaluate_from_state(
        self,
        player,
        visible_value,
        unknown,
    ):
        """
        Interfaz matematica interna para resolver una mano
        que ya no recibira cartas.

        Admite manos abiertas y terminales.

        No determina por si sola si plantarse es legal.
        El contexto debe representar cartas desconocidas
        coherentes con la mano y la carta visible.
        """

        return self._resolve(
            player,
            visible_value,
            unknown,
        )

    def evaluate(self, context):
        """
        Evalua la accion voluntaria de quedarse.

        Solo admite manos abiertas con turno activo.
        No requiere cartas fisicamente disponibles
        para que plantarse sea una accion legal.
        """

        if not isinstance(
            context,
            ProbabilityContext,
        ):

            raise ValueError(
                "Se esperaba ProbabilityContext."
            )

        player = context.player_state

        if not context.turn_active:

            raise ValueError(
                "El jugador no se encuentra en su turno."
            )

        if player.is_terminal(
            RULES.max_player_cards
        ):

            raise ValueError(
                "La mano ya se encuentra finalizada."
            )

        return self._resolve(
            player,
            context.dealer_value,
            context.value_counts,
        )

    def evaluate_terminal(self, context):
        """
        Resuelve una mano que termino automaticamente:
        exceso, Blackjack, 21 o limite de cuatro cartas.

        No representa una accion voluntaria adicional.
        """

        if not isinstance(
            context,
            ProbabilityContext,
        ):

            raise ValueError(
                "Se esperaba ProbabilityContext."
            )

        player = context.player_state

        if not player.is_terminal(
            RULES.max_player_cards
        ):

            raise ValueError(
                "La mano todavia no es terminal."
            )

        return self._resolve(
            player,
            context.dealer_value,
            context.value_counts,
        )


# ============================================================
# GAME-07.6
# 9. EVALUACION DE COMER
# ============================================================

ACTION_HIT = "pedir"

ACTION_STAND = "plantarse"

ACTION_FINISH = "finalizar"

EV_TIE_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class HitBranch:
    """
    Consecuencias de recibir hipoteticamente una carta.

    outcomes representa los resultados posteriores,
    siguiendo la politica optima del modelo.
    """

    value: int

    count: int

    probability: float

    resulting_hand: HandState

    next_action: str

    outcomes: OutcomeDistribution

    @property
    def total(self):

        return self.resulting_hand.total

    @property
    def is_bust(self):

        return self.resulting_hand.is_bust

    @property
    def expected_value(self):

        return self.outcomes.expected_value


@dataclass(frozen=True, slots=True)
class HitAnalysis:

    outcomes: OutcomeDistribution

    branches: tuple[HitBranch, ...]

    bust_probability: float

    @property
    def win(self):

        return self.outcomes.win

    @property
    def loss(self):

        return self.outcomes.loss

    @property
    def push(self):

        return self.outcomes.push

    @property
    def expected_value(self):

        return self.outcomes.expected_value

    @property
    def total_probability(self):

        return self.outcomes.total_probability

    def as_dict(self):

        return {
            **self.outcomes.as_dict(),
            "bust_probability": self.bust_probability,
        }


# ============================================================
# 10. COMBINACION DE DISTRIBUCIONES
# ============================================================

def weighted_outcomes(branches):
    """
    Combina distribuciones condicionadas por sus pesos.

    branches contiene pares:
        (probabilidad, OutcomeDistribution)
    """

    branches = tuple(branches)

    if not branches:

        raise ValueError(
            "No existen ramas para combinar."
        )

    for weight, distribution in branches:

        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not isfinite(weight)
            or not 0 <= weight <= 1
        ):

            raise ValueError(
                "Peso probabilistico invalido."
            )

        if not isinstance(
            distribution,
            OutcomeDistribution,
        ):

            raise ValueError(
                "Distribucion de resultados invalida."
            )

    if not isclose(
        fsum(weight for weight, _ in branches),
        1.0,
        rel_tol=0.0,
        abs_tol=TOLERANCE,
    ):

        raise ValueError(
            "Los pesos no suman uno."
        )

    return OutcomeDistribution(
        win=fsum(
            weight * result.win
            for weight, result in branches
        ),

        loss=fsum(
            weight * result.loss
            for weight, result in branches
        ),

        push=fsum(
            weight * result.push
            for weight, result in branches
        ),
    )


# ============================================================
# 11. EVALUADOR RECURSIVO DEL JUGADOR
# ============================================================

class HitEvaluator:
    """
    Evalua comer y las decisiones posteriores.

    La politica se optimiza exclusivamente sobre el
    conocimiento publico, nunca sobre una carta oculta
    hipoteticamente conocida.

    Supone que no existen extracciones intermedias
    de otros jugadores posteriores al contexto.
    """

    def __init__(
        self,
        stand_evaluator=None,
    ):

        if stand_evaluator is None:

            stand_evaluator = StandEvaluator()

        if not isinstance(
            stand_evaluator,
            StandEvaluator,
        ):

            raise ValueError(
                "Se esperaba StandEvaluator."
            )

        self.stand_evaluator = stand_evaluator

        self._cached_hit = lru_cache(
            maxsize=None
        )(self._hit)

        self._cached_optimal = lru_cache(
            maxsize=None
        )(self._optimal)

    @property
    def dealer_evaluator(self):

        return self.stand_evaluator.dealer_evaluator

    def cache_info(self):

        return {
            "hit": self._cached_hit.cache_info(),
            "optimal": self._cached_optimal.cache_info(),
            "stand": self.stand_evaluator.cache_info(),
            **self.dealer_evaluator.cache_info(),
        }

    def clear_cache(self, *, shared=False):

        if type(shared) is not bool:

            raise ValueError(
                "shared debe ser booleano."
            )

        self._cached_hit.cache_clear()

        self._cached_optimal.cache_clear()

        if shared:

            self.stand_evaluator.clear_cache()

            self.dealer_evaluator.clear_cache()

    # --------------------------------------------------------
    # Resolucion posterior a una carta hipotetica.
    # --------------------------------------------------------

    def _resolve_after_draw(
        self,
        player,
        visible_value,
        unknown,
    ):

        if player.is_terminal(
            RULES.max_player_cards
        ):

            outcomes = (
                self.stand_evaluator
                .evaluate_from_state(
                    player,
                    visible_value,
                    unknown,
                )
            )

            return ACTION_FINISH, outcomes

        return self._cached_optimal(
            player,
            visible_value,
            unknown,
        )

    # --------------------------------------------------------
    # Politica optima sobre conocimiento publico.
    # --------------------------------------------------------

    def _optimal(
        self,
        player,
        visible_value,
        unknown,
    ):

        stand = (
            self.stand_evaluator
            .evaluate_from_state(
                player,
                visible_value,
                unknown,
            )
        )

        if player.is_terminal(
            RULES.max_player_cards
        ):

            return ACTION_FINISH, stand

        # Una identidad desconocida corresponde
        # necesariamente a la carta oculta.

        if sum(unknown) < 2:

            return ACTION_STAND, stand

        hit = self._cached_hit(
            player,
            visible_value,
            unknown,
        )

        # En un empate numerico se prefiere quedarse.

        if (
            hit.expected_value
            > stand.expected_value + EV_TIE_TOLERANCE
        ):

            return ACTION_HIT, hit.outcomes

        return ACTION_STAND, stand

    # --------------------------------------------------------
    # Evaluacion de recibir una carta.
    # --------------------------------------------------------

    def _hit(
        self,
        player,
        visible_value,
        unknown,
    ):

        validate_player_state(player)

        if not player.can_hit(
            RULES.max_player_cards
        ):

            raise ValueError(
                "La mano no puede recibir otra carta."
            )

        n = sum(unknown)

        if n < 2:

            raise InsufficientDeckError(
                "No queda una carta fisicamente extraible."
            )

        branches = []

        for value, count in zip(
            VALUES,
            unknown,
        ):

            if count == 0:

                continue

            resulting_hand = player.add_value(
                value,
                max_cards=RULES.max_player_cards,
            )

            next_unknown = draw_value(
                unknown,
                value,
            )

            next_action, outcomes = (
                self._resolve_after_draw(
                    resulting_hand,
                    visible_value,
                    next_unknown,
                )
            )

            branches.append(
                HitBranch(
                    value=value,
                    count=count,
                    probability=count / n,
                    resulting_hand=resulting_hand,
                    next_action=next_action,
                    outcomes=outcomes,
                )
            )

        branches = tuple(branches)

        outcomes = weighted_outcomes(
            (
                branch.probability,
                branch.outcomes,
            )
            for branch in branches
        )

        bust_probability = sum(
            branch.count
            for branch in branches
            if branch.is_bust
        ) / n

        return HitAnalysis(
            outcomes=outcomes,
            branches=branches,
            bust_probability=bust_probability,
        )

    # ========================================================
    # 12. INTERFAZ PUBLICA
    # ========================================================

    def evaluate(self, context):
        """
        Evalua comer en un contexto publico validado.

        Devuelve probabilidades finales considerando
        las mejores decisiones posteriores del modelo.
        """

        if not isinstance(
            context,
            ProbabilityContext,
        ):

            raise ValueError(
                "Se esperaba ProbabilityContext."
            )

        if not context.can_hit:

            raise ValueError(
                "La accion de comer no esta disponible."
            )

        return self._cached_hit(
            context.player_state,
            context.dealer_value,
            context.value_counts,
        )


# ============================================================
# GAME-07.7
# 13. COMPARADOR UNIFICADO DE ACCIONES
# ============================================================

@dataclass(frozen=True, slots=True)
class DecisionAnalysis:
    """
    Comparacion matematica de las acciones disponibles.

    La seleccion maximiza el valor esperado, no
    necesariamente la probabilidad de victoria.
    """

    stand: OutcomeDistribution

    hit: HitAnalysis | None

    def __post_init__(self):

        if not isinstance(
            self.stand,
            OutcomeDistribution,
        ):
            raise ValueError(
                "Evaluacion de quedarse invalida."
            )

        if (
            self.hit is not None
            and not isinstance(self.hit, HitAnalysis)
        ):
            raise ValueError(
                "Evaluacion de comer invalida."
            )

    @property
    def legal_actions(self):

        if self.hit is None:
            return (ACTION_STAND,)

        return (ACTION_HIT, ACTION_STAND)

    @property
    def ev_difference(self):

        if self.hit is None:
            return None

        return (
            self.hit.expected_value
            - self.stand.expected_value
        )

    @property
    def win_probability_difference(self):

        if self.hit is None:
            return None

        return self.hit.win - self.stand.win

    @property
    def loss_probability_difference(self):

        if self.hit is None:
            return None

        return self.hit.loss - self.stand.loss

    @property
    def push_probability_difference(self):

        if self.hit is None:
            return None

        return self.hit.push - self.stand.push

    @property
    def is_tie(self):

        if self.hit is None:
            return False

        return (
            abs(self.ev_difference)
            <= EV_TIE_TOLERANCE
        )

    @property
    def best_action(self):

        if (
            self.hit is not None
            and self.ev_difference > EV_TIE_TOLERANCE
        ):
            return ACTION_HIT

        return ACTION_STAND

    @property
    def best_outcomes(self):

        if self.best_action == ACTION_HIT:
            return self.hit.outcomes

        return self.stand

    @property
    def best_expected_value(self):
        return self.best_outcomes.expected_value

    @property
    def hit_bust_probability(self):

        if self.hit is None:
            return None

        return self.hit.bust_probability

    def as_dict(self):

        return {
            "legal_actions": list(self.legal_actions),

            "stand": self.stand.as_dict(),

            "hit": (
                self.hit.as_dict()
                if self.hit is not None
                else None
            ),

            "best_action": self.best_action,

            "best_outcomes": (
                self.best_outcomes.as_dict()
            ),

            "best_expected_value": (
                self.best_expected_value
            ),

            "ev_difference": self.ev_difference,

            "win_probability_difference": (
                self.win_probability_difference
            ),

            "loss_probability_difference": (
                self.loss_probability_difference
            ),

            "push_probability_difference": (
                self.push_probability_difference
            ),

            "hit_bust_probability": (
                self.hit_bust_probability
            ),

            "is_tie": self.is_tie,
        }


# ============================================================
# 14. EVALUADOR UNIFICADO
# ============================================================

class DecisionEvaluator:
    """
    Coordina los evaluadores matematicos existentes.

    No implementa otro algoritmo recursivo.
    No ejecuta acciones sobre GameEngine.
    """

    def __init__(self, hit_evaluator=None):

        if hit_evaluator is None:
            hit_evaluator = HitEvaluator()

        if not isinstance(
            hit_evaluator,
            HitEvaluator,
        ):
            raise ValueError(
                "Se esperaba HitEvaluator."
            )

        self.hit_evaluator = hit_evaluator

    @property
    def stand_evaluator(self):
        return self.hit_evaluator.stand_evaluator

    @property
    def dealer_evaluator(self):
        return self.hit_evaluator.dealer_evaluator

    def cache_info(self):
        return self.hit_evaluator.cache_info()

    def clear_cache(self):
        self.hit_evaluator.clear_cache(shared=True)

    def evaluate(self, context):

        if not isinstance(
            context,
            ProbabilityContext,
        ):
            raise ValueError(
                "Se esperaba ProbabilityContext."
            )

        standing = self.stand_evaluator.evaluate(
            context
        )

        hitting = None

        if context.can_hit:

            hitting = self.hit_evaluator.evaluate(
                context
            )

        return DecisionAnalysis(
            stand=standing,
            hit=hitting,
        )
