"""Auditoria independiente del reconocimiento visual mediante NFC."""

from dataclasses import dataclass

from src.blackjack.cards import FULL_DECK


NFC_SUITS = {
    "H": "C",
    "D": "D",
    "C": "T",
    "S": "P"
}


def nfc_to_official(card):

    rank = card[:-1]
    suit = NFC_SUITS.get(card[-1:])

    if suit is None:
        raise ValueError("Palo NFC invalido")

    result = f"{rank}_{suit}"

    if result not in FULL_DECK:
        raise ValueError("Identidad NFC invalida")

    return result


@dataclass(frozen=True)
class VisualCard:

    position: int
    recipient: str
    card: str | None


@dataclass(frozen=True)
class VisualBatch:

    round_number: int
    start: float
    end: float
    cards: tuple


@dataclass(frozen=True)
class AuditRow:

    round_number: int
    position: int
    recipient: str
    nfc: str | None
    visual: str | None
    status: str


def compare_batch(batch, records):

    selected = sorted(
        (
            record for record in records
            if batch.start <= record.timestamp < batch.end
        ),
        key=lambda record: record.sequence
    )

    cards = batch.cards

    # Nunca utilizar las identidades para elegir correspondencias.

    if not selected:

        return tuple(
            AuditRow(
                batch.round_number,
                card.position,
                card.recipient,
                None,
                card.card,
                "SIN_NFC"
            )
            for card in cards
        )

    if (
        len(selected) != len(cards)
        or len({r.uid for r in selected}) != len(selected)
    ):

        return tuple(
            AuditRow(
                batch.round_number,
                card.position,
                card.recipient,
                None,
                card.card,
                "AMBIGUO"
            )
            for card in cards
        )

    rows = []

    for reference, visual in zip(selected, cards):

        expected = nfc_to_official(reference.card)

        if visual.card is None:
            status = "SIN_REVELAR"

        elif expected == visual.card:
            status = "CORRECTO"

        else:
            status = "INCORRECTO"

        rows.append(
            AuditRow(
                batch.round_number,
                visual.position,
                visual.recipient,
                expected,
                visual.card,
                status
            )
        )

    return tuple(rows)


def summarize(rows):

    rows = tuple(rows)

    correct = sum(
        row.status == "CORRECTO"
        for row in rows
    )

    incorrect = sum(
        row.status == "INCORRECTO"
        for row in rows
    )

    compared = correct + incorrect

    recognized = sum(
        row.visual is not None
        for row in rows
    )

    return {
        "total_positions": len(rows),
        "visual_recognized": recognized,
        "compared": compared,
        "correct": correct,
        "incorrect": incorrect,
        "ambiguous": sum(
            row.status == "AMBIGUO"
            for row in rows
        ),
        "without_nfc": sum(
            row.status == "SIN_NFC"
            for row in rows
        ),
        "unrevealed": sum(
            row.visual is None
            for row in rows
        ),
        "accuracy": (
            100.0 * correct / compared
            if compared else None
        ),
        "coverage": (
            100.0 * compared / recognized
            if recognized else None
        )
    }
