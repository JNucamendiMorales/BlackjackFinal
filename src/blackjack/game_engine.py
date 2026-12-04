"""Motor central del sistema BlackjackFinal."""

from .rules import GameRules, DEFAULT_RULES
from .hand import Hand
from .deck import Deck
from .cards import normalize_card

from .states import (
    GameState,
    GameEvent,
    allowed_events,
    validate_event,
)

from .results import RoundResult, evaluate_result


class GameEngine:
    """Administra una sesion completa de Blackjack."""

    def __init__(self):

        self._rules: GameRules = DEFAULT_RULES

        self._state = GameState.WELCOME

        self._deck = Deck(self._rules)

        self._player_count: int | None = None

        self._players: dict[str, Hand] = {}

        self._player_status: dict[str, str] = {}

        self._dealer = Hand(
            max_cards=self._rules.max_dealer_cards
        )

        self._active_player: str | None = None

        self._round_number = 0

        self._dealer_revealed = False
        self._dealer_status = "WAITING"

        self._results: dict[str, RoundResult] = {}

        self._deal_sequence: tuple[str, ...] = ()
        self._deal_index = 0

        self._message = "Bienvenido a BlackjackFinal."

    @property
    def state(self) -> GameState:
        """Estado actual del juego."""
        return self._state

    @property
    def rules(self) -> GameRules:
        """Configuracion oficial."""
        return self._rules

    @property
    def player_count(self) -> int | None:
        """Cantidad de jugadores seleccionada."""
        return self._player_count

    @property
    def active_player(self) -> str | None:
        """Identificador del jugador activo."""
        return self._active_player

    @property
    def round_number(self) -> int:
        """Numero de ronda actual."""
        return self._round_number

    @property
    def dealer_revealed(self) -> bool:
        """Indica si la mano del dealer es publica."""
        return self._dealer_revealed

    @property
    def message(self) -> str:
        """Mensaje actual para la interfaz."""
        return self._message

    @property
    def remaining_count(self) -> int:
        """Cantidad de cartas fisicamente disponibles."""
        return self._deck.remaining_count

    @property
    def allowed_events(self) -> frozenset[GameEvent]:
        """Eventos potencialmente permitidos."""
        return allowed_events(self._state)

    @property
    def public_unknown_cards(self) -> frozenset[str]:
        """Posibilidades desconocidas desde la perspectiva publica."""
        return self._deck.unknown_cards

    @property
    def deal_progress(self) -> int:
        """Cantidad de cartas repartidas inicialmente."""
        return self._deal_index

    @property
    def deal_total(self) -> int:
        """Cantidad de cartas necesarias para el reparto."""
        return len(self._deal_sequence)

    @property
    def expected_recipient(self) -> str | None:
        """Destinatario esperado de una nueva carta."""

        if self._state == GameState.PLAYER_WAIT_CARD:
            return self._active_player

        if self._state in (
            GameState.DEALER_REVEAL,
            GameState.DEALER_WAIT_CARD,
        ):
            return "DEALER"

        if self._state != GameState.INITIAL_DEAL:
            return None

        if self._deal_index >= self.deal_total:
            return None

        return self._deal_sequence[self._deal_index]

    @property
    def expected_card_number(self) -> int | None:
        """Numero de carta esperado para el destinatario."""

        recipient = self.expected_recipient

        if recipient is None:
            return None

        if self._state == GameState.PLAYER_WAIT_CARD:

            return self._players[recipient].count + 1

        if self._state == GameState.DEALER_REVEAL:
            return 2

        if self._state == GameState.DEALER_WAIT_CARD:
            return self._dealer.count + 1

        return (
            self._deal_sequence[:self._deal_index]
            .count(recipient) + 1
        )

    @property
    def expected_hidden(self) -> bool:
        """Indica si se espera la carta oculta del dealer."""

        return (
            self._state == GameState.INITIAL_DEAL
            and self.expected_recipient == "DEALER"
            and self.expected_card_number == 2
        )

    def public_snapshot(self) -> dict:
        """Construye una copia del estado publico del juego.

        No expone objetos Hand ni identidades privadas.
        """

        players = {}

        for name, hand in self._players.items():

            players[name] = {
                "cards": hand.cards,
                "count": hand.count,
                "total": hand.total,
                "display_total": hand.display_total,
                "is_blackjack": hand.is_blackjack,
                "is_bust": hand.is_bust,
                "is_full": hand.is_full,
                "status": self._player_status[name],
            }

        if self._dealer_revealed:

            dealer_cards = self._dealer.cards
            dealer_total = self._dealer.total
            dealer_display = self._dealer.display_total

        else:

            visible = self._dealer.cards[:1]

            visible_hand = Hand(
                visible,
                max_cards=self._rules.max_dealer_cards,
            )

            dealer_cards = visible

            if self._deck.hidden_count > 0:
                dealer_cards += ("??",)

            dealer_total = visible_hand.total
            dealer_display = visible_hand.display_total

        return {
            "state": self._state.value,
            "message": self._message,
            "round_number": self._round_number,
            "player_count": self._player_count,
            "active_player": self._active_player,

            "expected_recipient": self.expected_recipient,
            "expected_card_number": self.expected_card_number,
            "expected_hidden": self.expected_hidden,

            "deal_progress": self.deal_progress,
            "deal_total": self.deal_total,

            "players": players,

            "dealer": {
                "cards": dealer_cards,
                "total": dealer_total,
                "display_total": dealer_display,
                "revealed": self._dealer_revealed,
                "count": len(dealer_cards),
                "status": self._dealer_status,
                "is_blackjack": (
                    self._dealer_revealed
                    and self._dealer.is_blackjack
                ),
                "is_bust": (
                    self._dealer_revealed
                    and self._dealer.is_bust
                ),
                "is_soft": (
                    self._dealer.is_soft
                    if self._dealer_revealed
                    else visible_hand.is_soft
                ),
            },

            "deck": {
                "total_cards": self._rules.total_cards,
                "used_count": self._deck.used_count,
                "remaining_count": self._deck.remaining_count,
                "unknown_count": len(self._deck.unknown_cards),
            },

            "allowed_events": tuple(
                sorted(
                    event.value
                    for event in self.allowed_events
                )
            ),

            "results": {
                name: {
                    "outcome": result.outcome.value,
                    "reason": result.reason.value,
                    "label": result.label,

                    "player_total": result.player_total,
                    "dealer_total": result.dealer_total,

                    "player_blackjack": result.player_blackjack,
                    "dealer_blackjack": result.dealer_blackjack,

                    "reward": result.reward,
                    "message": result.message,
                }
                for name, result in self._results.items()
            },
        }

    def _transition(
        self,
        state: GameState,
        message: str,
    ) -> None:
        """Actualiza el estado y su mensaje asociado."""

        if not isinstance(state, GameState):
            raise ValueError("Estado de destino invalido.")

        self._state = state
        self._message = message

    def _select_players(self, players: int) -> None:
        """Valida y registra la cantidad de jugadores."""

        self._rules.validate_player_count(players)

        self._player_count = players

        self._transition(
            GameState.CONFIRM_START,
            f"Participaran {players} jugador(es). "
            "Confirmas iniciar la partida?",
        )

    def _prepare_round(self) -> None:
        """Comprueba la baraja y prepara una nueva ronda."""

        if self._player_count is None:
            raise RuntimeError(
                "Primero debes seleccionar los jugadores."
            )

        if self._deck.hidden_count != 0:
            raise RuntimeError(
                "Existen cartas ocultas de una ronda anterior."
            )

        required = self._rules.required_round_cards(
            self._player_count
        )

        if not self._deck.can_start_round(self._player_count):

            self._transition(
                GameState.SHUFFLE_REQUIRED,
                f"Quedan {self._deck.remaining_count} cartas. "
                f"Se necesitan al menos {required}. "
                "Recoge y mezcla las 52 cartas.",
            )

            return

        self._players = {
            f"PLAYER_{i}": Hand(
                max_cards=self._rules.max_player_cards
            )
            for i in range(1, self._player_count + 1)
        }

        self._dealer = Hand(
            max_cards=self._rules.max_dealer_cards
        )

        self._player_status = {
            name: "WAITING"
            for name in self._players
        }

        self._active_player = None
        self._dealer_revealed = False
        self._dealer_status = "WAITING"
        self._results = {}

        self._round_number += 1

        recipients = tuple(self._players) + ("DEALER",)

        self._deal_sequence = (
            recipients * self._rules.initial_cards
        )

        self._deal_index = 0

        self._transition(
            GameState.INITIAL_DEAL,
            "Preparando reparto inicial.",
        )

        self._update_deal_message()

    def _confirm_shuffle(self) -> None:
        """Reinicia la memoria tras confirmar la mezcla fisica."""

        if self._player_count is None:
            raise RuntimeError(
                "No hay jugadores seleccionados."
            )

        if self._deck.hidden_count != 0:
            raise RuntimeError(
                "Hay cartas ocultas pendientes de revelar."
            )

        self._deck.reset(shuffled=True)

        self._prepare_round()

    def _update_deal_message(self) -> None:
        """Genera la instruccion del siguiente reparto."""

        recipient = self.expected_recipient

        if recipient is None:
            return

        number = self.expected_card_number

        visibility = (
            "oculta" if self.expected_hidden else "visible"
        )

        self._message = (
            f"Ronda {self._round_number}. "
            f"Reparte carta {number} ({visibility}) "
            f"a {recipient}."
        )

    def _add_public_card(
        self,
        recipient: str,
        card: str,
    ) -> None:
        """Valida y registra una carta publica."""

        card = normalize_card(card)

        if recipient == "DEALER":

            hand = self._dealer
            limit = self._rules.max_dealer_cards

        else:

            if recipient not in self._players:
                raise ValueError("Jugador inexistente.")

            hand = self._players[recipient]
            limit = self._rules.max_player_cards

        # Validar primero sobre una copia independiente.
        candidate = Hand(
            hand.cards,
            max_cards=limit,
        )

        candidate.add_card(card)

        # Registrar en baraja solo despues de validar la mano.
        self._deck.register(card, public=True)

        # Sustituir la mano oficial por la copia validada.
        if recipient == "DEALER":
            self._dealer = candidate
        else:
            self._players[recipient] = candidate

    def _register_initial_card(self, card: str) -> None:
        """Registra la carta esperada durante el reparto."""

        if self._state != GameState.INITIAL_DEAL:
            raise ValueError("No existe reparto inicial activo.")

        recipient = self.expected_recipient

        if recipient is None:
            raise RuntimeError("Secuencia de reparto agotada.")

        card = normalize_card(card)

        if self.expected_hidden:

            if self._deck.hidden_count != 0:
                raise RuntimeError(
                    "Ya existe una carta oculta."
                )

            candidate = Hand(
                self._dealer.cards,
                max_cards=self._rules.max_dealer_cards,
            )

            candidate.add_card(card)

            # La identidad permanece exclusivamente privada.
            self._deck.register(card, public=False)

            # La mano del dealer conserva solo su carta visible.
            # La segunda carta se incorpora durante la revelacion.

        else:

            self._add_public_card(recipient, card)

        self._advance_initial_deal()

    def _reserve_initial_hidden(self, payload=None) -> None:
        """Reserva una carta oculta sin conocer su identidad."""

        if payload is not None:
            raise ValueError(
                "La reserva de carta oculta no recibe identidad."
            )

        if not self.expected_hidden:
            raise ValueError(
                "No se espera una carta oculta en este momento."
            )

        if self._deck.hidden_count != 0:
            raise RuntimeError("Ya existe una carta oculta.")

        self._deck.reserve_hidden()

        self._advance_initial_deal()

    def _advance_initial_deal(self) -> None:
        """Avanza al siguiente destinatario."""

        self._deal_index += 1

        if self._deal_index == self.deal_total:

            self._finish_initial_deal()

        else:

            self._update_deal_message()

    def _finish_initial_deal(self) -> None:
        """Finaliza el reparto y localiza el primer turno."""

        if self._deal_index != self.deal_total:
            raise RuntimeError("Reparto inicial incompleto.")

        for hand in self._players.values():

            if hand.count != self._rules.initial_cards:
                raise RuntimeError("Mano inicial incompleta.")

        if self._dealer.count != 1:
            raise RuntimeError("Carta visible del dealer incorrecta.")

        if self._deck.hidden_count != 1:
            raise RuntimeError("Falta la carta oculta del dealer.")

        self._dealer_status = "HIDDEN"

        self._active_player = None

        for name, hand in self._players.items():

            terminal = self._terminal_status(hand)

            self._player_status[name] = (
                terminal if terminal is not None
                else "WAITING"
            )

        self._advance_player_turn()


    def _terminal_status(self, hand: Hand) -> str | None:
        """Determina si una mano debe finalizar automaticamente."""

        if hand.is_blackjack:
            return "BLACKJACK"

        if hand.is_bust:
            return "BUST"

        if hand.is_twenty_one:
            return "TWENTY_ONE"

        if hand.is_full:
            return "CARD_LIMIT"

        return None

    def _advance_player_turn(self) -> None:
        """Selecciona al siguiente jugador pendiente."""

        self._active_player = None

        for name, hand in self._players.items():

            if self._player_status[name] != "WAITING":
                continue

            terminal = self._terminal_status(hand)

            if terminal is not None:

                self._player_status[name] = terminal

                continue

            self._active_player = name
            self._player_status[name] = "PLAYING"

            self._transition(
                GameState.PLAYER_TURN,
                f"Turno de {name}. "
                "Quieres comer o quedarte?",
            )

            return

        self._transition(
            GameState.DEALER_REVEAL,
            "Revela la carta oculta del dealer.",
        )

    def _require_active_player(self) -> str:
        """Comprueba que existe un jugador activo valido."""

        name = self._active_player

        if name is None or name not in self._players:
            raise RuntimeError("No existe jugador activo.")

        if self._player_status[name] != "PLAYING":
            raise RuntimeError("El jugador no esta jugando.")

        return name

    def _player_hit(self, payload=None) -> None:
        """Solicita una carta adicional."""

        if payload is not None:
            raise ValueError("HIT no recibe datos adicionales.")

        name = self._require_active_player()

        hand = self._players[name]

        if not hand.can_hit:
            raise ValueError("El jugador no puede comer.")

        if self._deck.is_empty:
            raise ValueError("La baraja esta agotada.")

        self._transition(
            GameState.PLAYER_WAIT_CARD,
            f"Reparte carta {hand.count + 1} a {name}.",
        )

    def _player_stand(self, payload=None) -> None:
        """Finaliza voluntariamente el turno."""

        if payload is not None:
            raise ValueError("STAND no recibe datos adicionales.")

        name = self._require_active_player()

        self._player_status[name] = "STOOD"

        self._advance_player_turn()

    def _register_player_card(self, card: str) -> None:
        """Registra una carta adicional del jugador activo."""

        name = self._require_active_player()

        self._add_public_card(name, card)

        hand = self._players[name]

        terminal = self._terminal_status(hand)

        if terminal is not None:

            self._player_status[name] = terminal

            self._advance_player_turn()

            return

        self._transition(
            GameState.PLAYER_TURN,
            f"{name} tiene {hand.display_total} puntos. "
            "Quieres comer o quedarte?",
        )

    def _reveal_dealer_card(self, card: str) -> None:
        """Identifica y revela la segunda carta del dealer."""

        if self._state != GameState.DEALER_REVEAL:
            raise ValueError("No corresponde revelar al dealer.")

        if self._dealer_revealed:
            raise RuntimeError("El dealer ya fue revelado.")

        if self._dealer.count != 1:
            raise RuntimeError("Mano visible del dealer incorrecta.")

        if self._deck.hidden_count != 1:
            raise RuntimeError("Cantidad de cartas ocultas invalida.")

        card = normalize_card(card)

        candidate = Hand(
            self._dealer.cards,
            max_cards=self._rules.max_dealer_cards,
        )

        candidate.add_card(card)

        if self._deck.reserved_hidden_count == 1:

            # Modo sin NFC: identificar la carta reservada.
            self._deck.reveal_reserved(card)

        else:

            # Modo NFC: debe coincidir con el registro privado.
            if card not in self._deck.hidden_cards:
                raise ValueError(
                    "La carta revelada no coincide con el registro."
                )

            self._deck.reveal(card)

        self._dealer = candidate

        self._dealer_revealed = True
        self._dealer_status = "PLAYING"

        self._transition(
            GameState.DEALER_TURN,
            f"Dealer revelado: {self._dealer.display_total} puntos.",
        )

    def _dealer_should_hit(self) -> bool:
        """Aplica la regla S17 y el limite de cartas."""

        if not self._dealer_revealed:
            raise RuntimeError("La mano del dealer sigue oculta.")

        if not self._dealer.can_hit:
            return False

        return (
            self._dealer.total < self._rules.dealer_stand_score
        )

    def _evaluate_dealer_turn(self, payload=None) -> None:
        """Determina automaticamente la siguiente accion."""

        if payload is not None:
            raise ValueError("CONTINUE no recibe datos adicionales.")

        if self._state != GameState.DEALER_TURN:
            raise RuntimeError("No corresponde evaluar al dealer.")

        if not self._dealer_revealed:
            raise RuntimeError("Primero debes revelar al dealer.")

        terminal = self._terminal_status(self._dealer)

        if terminal is not None:

            self._finish_dealer_turn(terminal)

            return

        if all(
            hand.is_bust
            for hand in self._players.values()
        ):

            self._finish_dealer_turn("SKIPPED")

            return

        if self._dealer_should_hit():

            if self._deck.is_empty:
                raise RuntimeError("No quedan cartas para el dealer.")

            self._dealer_status = "WAIT_CARD"

            self._transition(
                GameState.DEALER_WAIT_CARD,
                f"Dealer tiene {self._dealer.display_total} puntos. "
                f"Reparte carta {self._dealer.count + 1} al dealer.",
            )

            return

        self._finish_dealer_turn("STOOD")

    def _register_dealer_card(self, card: str) -> None:
        """Registra una carta adicional del dealer."""

        if self._state != GameState.DEALER_WAIT_CARD:
            raise ValueError("El dealer no espera una carta.")

        if not self._dealer_should_hit():
            raise ValueError("El dealer no puede recibir otra carta.")

        self._add_public_card("DEALER", card)

        self._dealer_status = "PLAYING"

        self._transition(
            GameState.DEALER_TURN,
            f"Dealer tiene {self._dealer.display_total} puntos.",
        )

        # Evaluacion inmediata despues de cada carta adicional.
        self._evaluate_dealer_turn()

    def _calculate_round_results(self) -> dict[str, RoundResult]:
        """Calcula los resultados individuales de una ronda."""

        if not self._dealer_revealed:
            raise RuntimeError("La mano del dealer sigue oculta.")

        if self._deck.hidden_count != 0:
            raise RuntimeError("Existen cartas ocultas pendientes.")

        if not self._players:
            raise RuntimeError("No existen jugadores activos.")

        if self._active_player is not None:
            raise RuntimeError("Todavia existe un turno activo.")

        terminal_statuses = {
            "STOOD",
            "BLACKJACK",
            "TWENTY_ONE",
            "BUST",
            "CARD_LIMIT",
        }

        for name in self._players:

            if self._player_status[name] not in terminal_statuses:
                raise RuntimeError(
                    f"El turno de {name} no ha terminado."
                )

        results = {}

        for name, hand in self._players.items():

            results[name] = evaluate_result(
                hand,
                self._dealer,
            )

        return results

    def _show_round_menu(self, payload=None) -> None:
        """Presenta las opciones posteriores a la ronda."""

        if payload is not None:
            raise ValueError("CONTINUE no recibe datos adicionales.")

        if self._state != GameState.ROUND_RESULTS:
            raise RuntimeError("No corresponde mostrar el menu.")

        if set(self._results) != set(self._players):
            raise RuntimeError("Los resultados estan incompletos.")

        self._transition(
            GameState.ROUND_MENU,
            "Quieres jugar otra ronda, cambiar jugadores "
            "o finalizar la sesion?",
        )

    def _finish_dealer_turn(self, status: str) -> None:
        """Finaliza el turno y prepara la fase de resultados."""

        if not self._dealer_revealed:
            raise RuntimeError("No se puede finalizar sin revelar.")

        if self._deck.hidden_count != 0:
            raise RuntimeError("Existen cartas ocultas pendientes.")

        results = self._calculate_round_results()

        self._dealer_status = status
        self._results = results

        self._transition(
            GameState.ROUND_RESULTS,
            f"Ronda {self._round_number} finalizada. "
            f"Dealer: {self._dealer.display_total} puntos. "
            "Resultados disponibles.",
        )

    def _validate_completed_round(self) -> None:
        """Comprueba que la ronda anterior termino correctamente."""

        if self._state != GameState.ROUND_MENU:
            raise ValueError("No corresponde iniciar otra ronda.")

        if self._round_number < 1:
            raise RuntimeError("No existe una ronda anterior.")

        if self._active_player is not None:
            raise RuntimeError("Todavia existe un jugador activo.")

        if not self._dealer_revealed:
            raise RuntimeError("El dealer no ha sido revelado.")

        if self._deck.hidden_count != 0:
            raise RuntimeError("Existen cartas ocultas pendientes.")

        if not self._players:
            raise RuntimeError("No existen manos anteriores.")

        if set(self._results) != set(self._players):
            raise RuntimeError("Los resultados estan incompletos.")

    def _new_round(self, payload=None) -> None:
        """Prepara otra ronda conservando los jugadores."""

        if payload is not None:
            raise ValueError("NEW_ROUND no recibe datos adicionales.")

        self._validate_completed_round()

        # La baraja se conserva.
        # Si no hay suficientes cartas, se solicita una mezcla.
        self._prepare_round()

    def _change_players(self, payload=None) -> None:
        """Regresa a la seleccion sin reiniciar la baraja."""

        if payload is not None:
            raise ValueError(
                "CHANGE_PLAYERS no recibe datos adicionales."
            )

        self._validate_completed_round()

        self._player_count = None

        self._transition(
            GameState.SELECT_PLAYERS,
            "Cuantos jugadores participaran? (1-3)",
        )

    def dispatch(self, event: GameEvent, payload=None) -> None:
        """Recibe un evento independiente de su dispositivo de origen."""

        validate_event(self._state, event)

        if event == GameEvent.EXIT:

            self._transition(
                GameState.SESSION_ENDED,
                "Sesion finalizada.",
            )

            return

        if self._state == GameState.WELCOME:

            if event == GameEvent.CONTINUE:

                self._transition(
                    GameState.SELECT_PLAYERS,
                    "Cuantos jugadores participaran? (1-3)",
                )

                return

        if self._state == GameState.SELECT_PLAYERS:

            if event == GameEvent.SELECT_PLAYER_COUNT:

                self._select_players(payload)

                return

        if self._state == GameState.CONFIRM_START:

            if event == GameEvent.CONFIRM:

                self._prepare_round()

                return

            if event == GameEvent.CANCEL:

                self._player_count = None

                self._transition(
                    GameState.SELECT_PLAYERS,
                    "Cuantos jugadores participaran? (1-3)",
                )

                return

        if self._state == GameState.SHUFFLE_REQUIRED:

            if event == GameEvent.SHUFFLE_CONFIRMED:

                self._confirm_shuffle()

                return

            if event == GameEvent.CHANGE_PLAYERS:

                self._player_count = None

                self._transition(
                    GameState.SELECT_PLAYERS,
                    "Cuantos jugadores participaran? (1-3)",
                )

                return

        if self._state == GameState.INITIAL_DEAL:

            if event == GameEvent.CARD_CONFIRMED:

                self._register_initial_card(payload)

                return

            if event == GameEvent.HIDDEN_CARD_RESERVED:

                self._reserve_initial_hidden(payload)

                return

        if self._state == GameState.PLAYER_TURN:

            if event == GameEvent.HIT:

                self._player_hit(payload)

                return

            if event == GameEvent.STAND:

                self._player_stand(payload)

                return

        if self._state == GameState.PLAYER_WAIT_CARD:

            if event == GameEvent.CARD_CONFIRMED:

                self._register_player_card(payload)

                return

        if self._state == GameState.DEALER_REVEAL:

            if event == GameEvent.HIDDEN_CARD_REVEALED:

                self._reveal_dealer_card(payload)

                return

        if self._state == GameState.DEALER_TURN:

            if event == GameEvent.CONTINUE:

                self._evaluate_dealer_turn(payload)

                return

        if self._state == GameState.DEALER_WAIT_CARD:

            if event == GameEvent.CARD_CONFIRMED:

                self._register_dealer_card(payload)

                return

        if self._state == GameState.ROUND_RESULTS:

            if event == GameEvent.CONTINUE:

                self._show_round_menu(payload)

                return

        if self._state == GameState.ROUND_MENU:

            if event == GameEvent.NEW_ROUND:

                self._new_round(payload)

                return

            if event == GameEvent.CHANGE_PLAYERS:

                self._change_players(payload)

                return

        raise NotImplementedError(
            f"Evento {event.value} pendiente de implementar "
            f"en estado {self._state.value}."
        )
