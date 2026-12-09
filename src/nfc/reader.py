"""Lector NFC independiente para auditoria visual."""

RANKS = (
    "2", "3", "4", "5", "6", "7",
    "8", "9", "10", "J", "Q", "K", "A"
)

SUITS = {
    "♥": "H",
    "♦": "D",
    "♣": "C",
    "♠": "S"
}


def parse_card(text):

    text = text.replace("\ufe0f", "").replace("\ufe0e", "")

    parts = text.strip().split("|")

    if len(parts) != 2:
        raise ValueError("Formato NFC invalido")

    rank = parts[0].strip().upper()
    suit = parts[1].strip()

    if rank not in RANKS or suit not in SUITS:
        raise ValueError("Carta NFC invalida")

    return rank + SUITS[suit]


def ndef_text_from_type2(memory):
    """Extrae el primer registro NDEF de texto de una etiqueta NFC Forum Type 2."""
    # Las primeras cuatro páginas contienen UID y datos del fabricante.
    offset = 16
    while offset < len(memory):
        tag = memory[offset]
        offset += 1
        if tag == 0x00:  # TLV nulo
            continue
        if tag == 0xFE:  # Terminador
            break
        if offset >= len(memory):
            break
        length = memory[offset]
        offset += 1
        if length == 0xFF:
            if offset + 2 > len(memory):
                break
            length = int.from_bytes(memory[offset:offset + 2], 'big')
            offset += 2
        if offset + length > len(memory):
            raise ValueError('TLV NDEF incompleto.')
        value = memory[offset:offset + length]
        offset += length
        if tag != 0x03:
            continue
        # Mensaje NDEF: buscar el primer registro de texto (TNF=Well Known, tipo T).
        pos = 0
        while pos < len(value):
            header = value[pos]
            pos += 1
            if pos + 2 > len(value):
                raise ValueError('Cabecera NDEF incompleta.')
            type_len = value[pos]
            pos += 1
            short_record = bool(header & 0x10)
            if short_record:
                payload_len = value[pos]
                pos += 1
            else:
                if pos + 4 > len(value):
                    raise ValueError('Longitud NDEF incompleta.')
                payload_len = int.from_bytes(value[pos:pos + 4], 'big')
                pos += 4
            id_len = 0
            if header & 0x08:
                id_len = value[pos]
                pos += 1
            if pos + type_len + id_len + payload_len > len(value):
                raise ValueError('Registro NDEF incompleto.')
            record_type = value[pos:pos + type_len]
            pos += type_len + id_len
            payload = value[pos:pos + payload_len]
            pos += payload_len
            if (header & 0x07) == 0x01 and record_type == b'T':
                if not payload:
                    raise ValueError('Registro de texto NDEF vacío.')
                status = payload[0]
                lang_len = status & 0x3F
                if 1 + lang_len > len(payload):
                    raise ValueError('Idioma NDEF inválido.')
                encoding = 'utf-16' if status & 0x80 else 'utf-8'
                return payload[1 + lang_len:].decode(encoding)
        raise ValueError('No se encontró un registro NDEF de texto.')
    raise ValueError('La etiqueta no contiene un mensaje NDEF.')


class NFCAuditReader:

    def __init__(self):

        from smartcard.System import readers

        available = [
            reader for reader in readers()
            if "ACR122" in str(reader).upper()
        ]

        if len(available) != 1:
            raise RuntimeError(
                "Se requiere exactamente un lector ACR122U"
            )

        self.reader = available[0]

    @staticmethod
    def transmit(conn, apdu):

        data, sw1, sw2 = conn.transmit(apdu)

        if (sw1, sw2) != (0x90, 0x00):
            raise RuntimeError(
                f"Error PCSC: {sw1:02X}{sw2:02X}"
            )

        return bytes(data)

    def read_tag(self):

        conn = self.reader.createConnection()

        try:
            conn.connect()

            uid = self.transmit(
                conn,
                [0xFF, 0xCA, 0x00, 0x00, 0x00]
            ).hex().upper()

            initial = self.transmit(
                conn,
                [0xFF, 0xB0, 0x00, 0x00, 0x10]
            )

            if len(initial) != 16 or initial[12] != 0xE1:
                raise ValueError("Etiqueta Type 2 invalida")

            capacity = initial[14] * 8

            if capacity <= 0 or capacity > 1024 - 16:
                raise ValueError("Capacidad NFC invalida")

            total = 16 + capacity
            memory = bytearray(initial)

            for page in range(4, (total + 3) // 4, 4):

                block = self.transmit(
                    conn,
                    [0xFF, 0xB0, 0x00, page, 0x10]
                )

                if len(block) != 16:
                    raise ValueError("Lectura NFC incompleta")

                memory.extend(block)

            text = ndef_text_from_type2(
                bytes(memory[:total])
            )

            return uid, parse_card(text)

        finally:

            try:
                conn.disconnect()
            except Exception:
                pass
