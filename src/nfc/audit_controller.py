"""Controlador de auditoria NFC exclusivamente observacional."""

from dataclasses import replace
from time import monotonic

from src.blackjack.states import GameState, GameEvent

from src.nfc.recognition_audit import (
    VisualCard,
    VisualBatch,
    compare_batch
)


class NFCAuditController:

    def __init__(self):

        self.batches = []
        self.processed = {}
        self.positions = {}
        self.pending = None
        self.hidden = {}
        self.error = None

    def begin_initial(self, round_number, now=None):

        now = monotonic() if now is None else now

        self.pending = (
            round_number,
            "INITIAL",
            now
        )

    def begin_additional(self, round_number, now=None):

        now = monotonic() if now is None else now

        self.pending = (
            round_number,
            "ADDITIONAL",
            now
        )

    def next_position(self, round_number):

        position = self.positions.get(
            round_number, 0
        ) + 1

        self.positions[round_number] = position

        return position

    def add_batch(self, round_number, kind, cards, now):

        start = now

        if self.pending is not None:

            pending_round, pending_kind, pending_start = (
                self.pending
            )

            if (
                pending_round == round_number
                and pending_kind == kind
            ):
                start = pending_start

        self.batches.append(
            VisualBatch(
                round_number,
                start,
                now,
                tuple(cards)
            )
        )

        self.pending = None

        return len(self.batches) - 1

    def observe(self, game, history, now=None):

        if history is None or self.error is not None:
            return

        now = monotonic() if now is None else now

        round_number = history.round_number

        previous = self.processed.get(
            round_number, 0
        )

        records = history.records

        if previous > len(records):
            raise RuntimeError("Historial de auditoria retrocedio")

        if previous == len(records):
            return

        new_records = records[previous:]

        if previous == 0:

            initial = [
                record for record in new_records
                if record.state_before == GameState.INITIAL_DEAL
            ]

            if not initial:
                raise RuntimeError("Falta reparto inicial")

            if initial[-1].event != GameEvent.HIDDEN_CARD_RESERVED:
                raise RuntimeError("Reparto inicial incompleto")

            cards = []
            hidden_index = None

            for record in initial:

                position = self.next_position(round_number)

                if record.event == GameEvent.HIDDEN_CARD_RESERVED:

                    card = None
                    hidden_index = len(cards)

                elif record.event == GameEvent.CARD_CONFIRMED:

                    card = record.payload

                else:
                    raise RuntimeError("Evento inicial inesperado")

                cards.append(
                    VisualCard(
                        position,
                        record.recipient,
                        card
                    )
                )

            batch_index = self.add_batch(
                round_number,
                "INITIAL",
                cards,
                now
            )

            self.hidden[round_number] = (
                batch_index,
                hidden_index
            )

            new_records = new_records[len(initial):]

        for record in new_records:

            if record.event == GameEvent.HIDDEN_CARD_REVEALED:

                batch_index, card_index = (
                    self.hidden.pop(round_number)
                )

                batch = self.batches[batch_index]

                cards = list(batch.cards)

                cards[card_index] = replace(
                    cards[card_index],
                    card=record.payload
                )

                self.batches[batch_index] = replace(
                    batch,
                    cards=tuple(cards)
                )

            elif record.event == GameEvent.CARD_CONFIRMED:

                self.add_batch(
                    round_number,
                    "ADDITIONAL",
                    (
                        VisualCard(
                            self.next_position(round_number),
                            record.recipient,
                            record.payload
                        ),
                    ),
                    now
                )

            if record.state_after in (
                GameState.PLAYER_WAIT_CARD,
                GameState.DEALER_WAIT_CARD
            ):

                if record.state_before != record.state_after:

                    self.begin_additional(
                        round_number,
                        now
                    )

        self.processed[round_number] = len(records)

    def safe_observe(self, game, history):

        try:
            self.observe(game, history)

        except Exception as exc:

            self.error = (
                type(exc).__name__ + ": " + str(exc)
            )

    def results(self, records):

        return tuple(
            row
            for batch in self.batches
            for row in compare_batch(batch, records)
        )

    def unassigned_count(self, records):

        return sum(
            not any(
                batch.start <= record.timestamp < batch.end
                for batch in self.batches
            )
            for record in records
        )
