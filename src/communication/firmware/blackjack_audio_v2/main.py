# main.py - Blackjack NFC en el ESP32-S3 (MicroPython)
#
# LCD 16x2 con modulo I2C : SDA = GPIO 8, SCL = GPIO 9
# Amplificador MAX98357A  : BCLK = GPIO 5, LRC = GPIO 6, DIN = GPIO 7
#
# La laptop (puente_nfc.py) manda por el cable USB:
#   HOLA                -> la placa contesta LISTO
#   linea1|linea2       -> se escribe en el LCD y suena el sonido que toque
#
# Sonidos: si existe siga.wav / quede.wav / nocoma.wav en la placa, los toca.
# Si no existen, toca una melodia corta generada aqui mismo.

import os
import math
import struct
import ubinascii
from time import sleep_ms, sleep_us
from machine import I2C, Pin, I2S
import framebuf
try:
    from machine import ADC
except ImportError:
    ADC = None

PIN_SDA = 8
PIN_SCL = 9
PIN_BCLK = 5
PIN_LRC = 6
PIN_DIN = 7

VOLUMEN = 5000  # para las melodias generadas (sube a 9000 si suena bajo)

# Filtro de voz para los .wav (opcion 4 de las pruebas): quita graves y agudos
FILTRO_VOZ = True      # False = tocar el .wav tal cual
CORTE_AGUDOS = 2500    # Hz
VOLUMEN_WAV = 0.4

# Perilla de volumen (potenciometro): pata izquierda a GND, derecha a 3V3,
# pata del centro al GPIO 1. Ponlo en True solo cuando ya este conectado
# (si el pin queda al aire, el volumen cambia solo).
USAR_POT = True
PIN_POT = 1
VOL_MIN = 0.05
VOL_MAX = 0.9
      # de 0.1 a 1.0 (bajalo mas si todavia es fuerte)

# Palabra que aparece en el mensaje -> sonido que se toca.
# Se revisa en orden y gana la primera que coincida.
# Palabra que buscamos en el mensaje -> archivo .wav (sin la extension)
# Se revisa de arriba hacia abajo; gana la primera que coincida.
# Para agregar un mensaje nuevo: agrega una linea aqui y graba su .wav
SONIDOS = [
    ("ya no coma", "nocoma"),
    ("ya se quede", "quede"),
    ("siga comiendo", "siga"),
]

# Mensajes que se graban con el microfono: archivo -> frase que se dice
FRASES = {
    "siga": "Siga comiendo",
    "quede": "Ya se quede asi",
    "nocoma": "Ya no coma",
    "paso": "Se paso",
    "blackjack": "Blackjack",
}

# (frecuencia en Hz, duracion en ms) - respaldo si no existe el .wav
MELODIAS = {
    "siga": ((523, 180), (659, 180), (784, 300)),
    "quede": ((659, 250), (659, 350)),
    "nocoma": ((494, 250), (392, 250), (262, 450)),
    "paso": ((392, 250), (330, 250), (262, 450)),
    "blackjack": ((523, 150), (659, 150), (784, 150), (1047, 400)),
    "aviso": ((880, 120),),
}


# ---------------- LCD 16x2 con modulo I2C (PCF8574) ----------------
class LCD:
    def __init__(self, i2c, direccion):
        self.i2c = i2c
        self.dir = direccion
        self.luz = 0x08
        sleep_ms(50)
        for _ in range(3):
            self._nibble(0x30)
            sleep_ms(5)
        self._nibble(0x20)
        sleep_ms(1)
        self._cmd(0x28)  # 4 bits, 2 lineas
        self._cmd(0x0C)  # pantalla encendida, sin cursor
        self._cmd(0x06)
        self.limpiar()

    def _escribir(self, valor):
        self.i2c.writeto(self.dir, bytes([valor | self.luz]))

    def _nibble(self, n, rs=0):
        n = (n & 0xF0) | rs
        self._escribir(n)
        self._escribir(n | 0x04)  # E arriba
        sleep_us(50)
        self._escribir(n)         # E abajo
        sleep_us(50)

    def _byte(self, b, rs=0):
        self._nibble(b & 0xF0, rs)
        self._nibble((b << 4) & 0xF0, rs)

    def _cmd(self, c):
        self._byte(c, 0)
        if c < 4:
            sleep_ms(2)

    def limpiar(self):
        self._cmd(0x01)
        sleep_ms(2)

    def linea(self, fila, texto):
        self._cmd(0x80 | (0x40 if fila else 0x00))
        texto = (texto + " " * 16)[:16]
        for c in texto:
            o = ord(c)
            self._byte(o if 32 <= o < 127 else 63, 1)  # raros -> "?"


# ---------------- Sonido ----------------
def crear_i2s(rate):
    return I2S(0, sck=Pin(PIN_BCLK), ws=Pin(PIN_LRC), sd=Pin(PIN_DIN),
               mode=I2S.TX, bits=16, format=I2S.MONO,
               rate=rate, ibuf=8000)


pot = None
if USAR_POT and ADC is not None:
    try:
        pot = ADC(Pin(PIN_POT))
        pot.atten(ADC.ATTN_11DB)
    except Exception as error:
        print("No pude leer el potenciometro:", error)
        pot = None


def leer_volumen():
    """Lee la perilla y ajusta el volumen de las voces (0.05 a 0.9)."""
    global VOLUMEN_WAV
    if pot is None:
        return
    try:
        total = 0
        for _ in range(16):
            total += pot.read_u16()
        v = total / 16 / 65535
        VOLUMEN_WAV = VOL_MIN + (VOL_MAX - VOL_MIN) * v
        print("perilla:", round(v, 2), "volumen:", round(VOLUMEN_WAV, 2))
    except Exception as error:
        print("Error al leer el potenciometro:", error)


def tocar_tonos(i2s, tonos):
    for freq, ms in tonos:
        n = 16 * ms  # 16000 muestras por segundo
        buf = bytearray(n * 2)
        for i in range(n):
            env = min(1, i / 300, (n - i) / 900)
            v = math.sin(2 * math.pi * freq * i / 16000)
            v += 0.25 * math.sin(4 * math.pi * freq * i / 16000)
            struct.pack_into("<h", buf, i * 2, int(VOLUMEN * env * v / 1.25))
        i2s.write(buf)
        i2s.write(bytearray(640))  # pausa corta entre notas


def filtrar(trozo, e, alfa):
    # e = [x_anterior, y_anterior, pasada1, pasada2]
    n = len(trozo) // 2
    xa, ya, l1, l2 = e
    res = []
    for x in struct.unpack("<%dh" % n, trozo[:n * 2]):
        y = 0.88 * (ya + x - xa)      # quita graves (menos de ~300 Hz)
        xa = x
        ya = y
        l1 += alfa * (y - l1)         # recorta agudos (dos pasadas)
        l2 += alfa * (l1 - l2)
        s = int(l2 * VOLUMEN_WAV)
        if s > 32767:
            s = 32767
        elif s < -32768:
            s = -32768
        res.append(s)
    e[0] = xa
    e[1] = ya
    e[2] = l1
    e[3] = l2
    return struct.pack("<%dh" % n, *res)


def tocar_wav(ruta, i2s_comun=None):
    with open(ruta, "rb") as f:
        if f.read(4) != b"RIFF":
            return False
        f.read(4)
        if f.read(4) != b"WAVE":
            return False
        rate = 16000
        while True:
            ident = f.read(4)
            if len(ident) < 4:
                return False
            largo = struct.unpack("<I", f.read(4))[0]
            if ident == b"fmt ":
                fmt = f.read(largo)
                canales, rate = struct.unpack("<HI", fmt[2:8])
                bits = struct.unpack("<H", fmt[14:16])[0]
                if canales != 1 or bits != 16:
                    return False
            elif ident == b"data":
                break
            else:
                f.seek(largo, 1)
        i2s = i2s_comun or crear_i2s(rate)
        estado = [0.0, 0.0, 0.0, 0.0]
        alfa = 1 - math.exp(-2 * math.pi * CORTE_AGUDOS / rate)
        try:
            resto = largo
            while resto > 0:
                trozo = f.read(min(512, resto))
                if not trozo:
                    break
                if FILTRO_VOZ:
                    trozo = filtrar(trozo, estado, alfa)
                i2s.write(trozo)
                resto -= len(trozo)
            if not i2s_comun:
                i2s.write(bytearray(6400))  # silencio para no cortar el final
        finally:
            if not i2s_comun:
                i2s.deinit()
    return True


def sonar(nombre):
    try:
        if (nombre + ".wav") in os.listdir():
            if tocar_wav(nombre + ".wav"):
                return
    except Exception as error:
        print("Fallo el WAV:", error)
    i2s = crear_i2s(16000)
    try:
        tocar_tonos(i2s, MELODIAS[nombre])
        i2s.write(bytearray(6400))
    finally:
        i2s.deinit()


def elegir_sonido(texto):
    texto = texto.lower()
    for palabra, nombre in SONIDOS:
        if palabra in texto:
            return nombre
    return None


canal = None        # bocina abierta mientras se dice un mensaje completo
archivos = set()


def clip(nombre):
    """Toca nombre.wav si existe (por el canal abierto). True si sono."""
    try:
        if (nombre + ".wav") in archivos:
            return tocar_wav(nombre + ".wav", canal)
    except Exception as error:
        print("Fallo el WAV:", error)
    return False


# Frases completas (grabadas de corrido, suenan mas naturales).
# Clave = lo que sale en el LCD, en minusculas y sin signos.
# Si el archivo no existe, se dice palabra por palabra.
FRASES = {
    "registre jugador": "f_registre",
    "con su tarjeta": "f_consutarjeta",
    "carta ya usada": "f_cartausada",
    "pasa tu carta": "f_pasatucarta",
    "bienvenido": "f_bienvenido",
    "ya registrado": "f_yaregistrado",
    "turno del crupie": "f_turnocrupier",
    "pase sus cartas": "f_pasesuscartas",
    "la casa gana": "f_casagana",
    "nadie gano": "f_nadiegano",
    "ha ganado": "f_haganado",
    "felicidades": "f_felicidades",
    "atencion": "f_atencion",
    "el juego empieza": "f_juegoempieza",
    "buena suerte": "f_buenasuerte",
    "ahora": "f_ahora",
    "perdio la ronda": "f_perdio",
    "nueva ronda": "f_nuevaronda",
}
# Frases que van seguidas de un numero o de otras palabras: "Empate con 18"
PREFIJOS = {
    "empate con": "f_empatecon",
    "crupier con": "f_crupiercon",
}

LETRAS_CARTA = {"a": "as", "k": "rey", "q": "reina", "j": "jota"}
ALIAS = {"crupie": "crupier"}   # el LCD corta a 16 letras
faltan = set()


def decir_texto(texto):
    """Dice palabra por palabra lo que haya en el texto (solo clips que existan).
    Numeros: n12.wav   Palabras: w_trebol.wav   Letras de carta: A K Q J.
    Lo que no tenga clip se anota en faltan.txt para grabarlo despues."""
    hubo = False
    palabra = ""
    for c in texto.lower() + " ":
        if c.isalpha() or c.isdigit():
            palabra += c
            continue
        if not palabra:
            continue
        if palabra.isdigit():
            nombre = "n" + palabra
        elif palabra[0] == "j" and palabra[1:].isdigit():
            # "J2" = jugador 2
            hubo = clip("w_jugador") or hubo
            nombre = "n" + palabra[1:]
        else:
            palabra = LETRAS_CARTA.get(palabra, ALIAS.get(palabra, palabra))
            nombre = "w_" + palabra[:20]
        if clip(nombre):
            hubo = True
        elif nombre not in faltan:
            faltan.add(nombre)
            try:
                with open("faltan.txt", "a") as f:
                    f.write(nombre + "\n")
            except Exception:
                pass
        palabra = ""
    return hubo


def normal(texto):
    """'Ha ganado!!!' -> 'ha ganado'"""
    r = ""
    for c in texto.lower():
        r += c if (c.isalpha() or c.isdigit()) else " "
    return " ".join(r.split())


def decir_linea(texto):
    """Usa la frase completa si existe; si no, dice palabra por palabra."""
    k = normal(texto)
    if k in FRASES and clip(FRASES[k]):
        return True
    for pref in PREFIJOS:
        if k.startswith(pref + " ") and clip(PREFIJOS[pref]):
            decir_texto(k[len(pref):])
            return True
    return decir_texto(texto)


def hablar(l1, l2):
    global canal, archivos
    archivos = set(os.listdir())
    leer_volumen()
    canal = crear_i2s(16000)
    try:
        hubo = False
        if not l1.strip().isdigit():          # cuenta regresiva: "3" / "Tres" -> solo dice "tres"
            hubo = decir_linea(l1)
        nombre = elegir_sonido(l2)
        if nombre:
            if not clip(nombre):              # frase grabada completa
                tocar_tonos(canal, MELODIAS[nombre])
            hubo = True
        elif decir_linea(l2):
            hubo = True
        if not hubo:
            tocar_tonos(canal, MELODIAS["aviso"])
        canal.write(bytearray(16000))
        sleep_ms(300)          # 0.1 s de silencio al final
    finally:
        canal.deinit()
        canal = None


# ---------------- Pantalla OLED 128x64 (SSD1306) ----------------
class OLED(framebuf.FrameBuffer):
    def __init__(self, i2c, direccion, ancho=128, alto=64):
        self.i2c = i2c
        self.dir = direccion
        self.ancho = ancho
        self.alto = alto
        self.buf = bytearray(ancho * alto // 8)
        super().__init__(self.buf, ancho, alto, framebuf.MONO_VLSB)
        for c in (0xAE, 0x20, 0x00, 0x40, 0xA1, 0xA8, alto - 1, 0xC8,
                  0xD3, 0x00, 0xDA, 0x12, 0xD5, 0x80, 0xD9, 0xF1,
                  0xDB, 0x30, 0x81, 0xFF, 0xA4, 0xA6, 0x8D, 0x14, 0xAF):
            self._cmd(c)
        self.fill(0)
        self.show()

    def _cmd(self, c):
        self.i2c.writeto(self.dir, bytes([0x00, c]))

    def show(self):
        for c in (0x21, 0, self.ancho - 1, 0x22, 0, self.alto // 8 - 1):
            self._cmd(c)
        self.i2c.writeto(self.dir, b"\x40" + self.buf)

    def grande(self, texto, x, y, escala=3):
        molde = bytearray(8)
        letra = framebuf.FrameBuffer(molde, 8, 8, framebuf.MONO_HLSB)
        for ch in texto:
            letra.fill(0)
            letra.text(ch, 0, 0, 1)
            for fy in range(8):
                for fx in range(8):
                    if letra.pixel(fx, fy):
                        self.fill_rect(x + fx * escala, y + fy * escala,
                                       escala, escala, 1)
            x += 8 * escala

    def centrado(self, texto, y, escala=1):
        ancho = len(texto) * 8 * escala
        x = max(0, (self.ancho - ancho) // 2)
        if escala == 1:
            self.text(texto, x, y, 1)
        else:
            self.grande(texto, x, y, escala)


def dibujar_oled(o, l1, l2):
    """Jugador y total en grande, consejo abajo."""
    o.fill(0)
    if ":" in l1 and l1.split(":")[-1].strip().isdigit():
        nombre, total = l1.rsplit(":", 1)
        o.centrado(nombre.strip()[:16], 0, 1)
        o.centrado(total.strip(), 14, 5 if len(total.strip()) < 3 else 4)
        o.centrado(l2[:16], 56, 1)
    elif l1.strip().isdigit():
        o.centrado(l1.strip(), 4, 6)
        o.centrado(l2[:16], 56, 1)
    else:
        esc1 = 2 if len(l1) <= 8 else 1
        esc2 = 2 if len(l2) <= 8 else 1
        o.centrado(l1[:16], 8, esc1)
        o.centrado(l2[:16], 40, esc2)
    o.show()


# ---------------- Programa principal ----------------
lcd = None
oled = None
try:
    i2c = I2C(0, sda=Pin(PIN_SDA), scl=Pin(PIN_SCL), freq=100000)
    for d in i2c.scan():
        if d in (0x27, 0x3F):
            lcd = LCD(i2c, d)
            break
    for d in i2c.scan():
        if d in (0x3C, 0x3D):
            oled = OLED(i2c, d)
            break
except Exception as error:
    print("Error con el LCD:", error)

if lcd is None:
    print("AVISO: no encontre el LCD (revisa SDA=8, SCL=9)")


def mostrar(l1, l2=""):
    if lcd is not None:
        try:
            lcd.linea(0, l1)
            lcd.linea(1, l2)
        except Exception as error:
            print("Error al escribir en el LCD:", error)
    if oled is not None:
        try:
            dibujar_oled(oled, l1, l2)
        except Exception as error:
            print("Error al escribir en la OLED:", error)


# ---------------------------------------------------------------------------
# MODO GRABAR (sin Thonny): mantén presionado el boton al encender la placa.
#   Boton corto  = grabar (o seguir, si ya grabaste)
#   Boton largo  = saltar (o repetir, si no te gusto)
# Microfono INMP441: SCK = GPIO 15, WS = GPIO 16, SD = GPIO 17
# ---------------------------------------------------------------------------
from array import array
import time

PIN_BOTON = 4        # una pata del boton al GPIO 4 y la otra a GND
SEG_GRABAR = 3       # segundos que dura cada grabacion
LARGO_MS = 800       # cuanto hay que mantener para que cuente como "largo"
OBJETIVO = 12000
GANANCIA_MAX = 40

LISTA_GRABAR = [
    ("f_registre", "Registre jugador"), ("f_consutarjeta", "Con su tarjeta"),
    ("f_cartausada", "Carta ya usada"), ("f_pasatucarta", "Pasa tu carta"),
    ("f_bienvenido", "Bienvenido"), ("f_yaregistrado", "Ya registrado"),
    ("f_turnocrupier", "Turno del crupier"), ("f_pasesuscartas", "Pase sus cartas"),
    ("f_casagana", "La casa gana"), ("f_nadiegano", "Nadie gano"),
    ("f_haganado", "Ha ganado"), ("f_felicidades", "Felicidades"),
    ("f_atencion", "Atencion"), ("f_juegoempieza", "El juego empieza"),
    ("f_buenasuerte", "Buena suerte"), ("f_ahora", "Ahora"),
    ("f_perdio", "Perdio la ronda"), ("f_nuevaronda", "Nueva ronda"),
    ("f_empatecon", "Empate con"), ("f_crupiercon", "Crupier con"),
]

boton = Pin(PIN_BOTON, Pin.IN, Pin.PULL_UP)


def esperar_boton():
    """Espera una pulsacion. Devuelve 'corto' o 'largo'."""
    while boton.value() == 0:      # por si todavia esta apretado
        sleep_ms(20)
    sleep_ms(50)
    while boton.value() == 1:
        sleep_ms(10)
    t0 = time.ticks_ms()
    while boton.value() == 0:
        sleep_ms(10)
        if time.ticks_diff(time.ticks_ms(), t0) >= LARGO_MS:
            while boton.value() == 0:   # espera a que lo sueltes
                sleep_ms(10)
            return "largo"
    return "corto"


def grabar_audio(seg):
    """Graba con el microfono. Devuelve (audio 16 bits, pico)."""
    rate = 16000
    total = rate * seg
    descartar = rate // 10
    mic = I2S(1, sck=Pin(15), ws=Pin(16), sd=Pin(17),
              mode=I2S.RX, bits=32, format=I2S.MONO, rate=rate, ibuf=16000)
    crudo = array("i", [0] * total)
    raw = bytearray(2048)
    hechas = 0
    while hechas < total:
        n = mic.readinto(raw)
        cuantas = n // 4
        if cuantas <= 0:
            continue
        for v in struct.unpack("<%di" % cuantas, raw[:cuantas * 4]):
            if descartar > 0:
                descartar -= 1
                continue
            if hechas >= total:
                break
            crudo[hechas] = v >> 8
            hechas += 1
    mic.deinit()
    media = sum(crudo) // total
    x1 = 0.0
    y1 = 0.0
    pico = 1
    for i in range(total):
        x = crudo[i] - media
        y = 0.92 * (y1 + x - x1)
        x1 = x
        y1 = y
        crudo[i] = int(y)
        if abs(y) > pico:
            pico = abs(y)
    pico16 = pico / 256
    factor = min(OBJETIVO / pico16, GANANCIA_MAX) / 256
    audio = bytearray(total * 2)
    rampa = rate // 50
    for i in range(total):
        s = int(crudo[i] * factor)
        if i < rampa:
            s = s * i // rampa
        elif i >= total - rampa:
            s = s * (total - 1 - i) // rampa
        if s > 32767:
            s = 32767
        elif s < -32768:
            s = -32768
        struct.pack_into("<h", audio, i * 2, s)
    return audio, int(pico16)


def recortar_audio(datos, margen=480):
    n = len(datos) // 2
    m = array("h", bytes(datos[:n * 2]))
    pico = 0
    for v in m:
        if v < 0:
            v = -v
        if v > pico:
            pico = v
    if pico < 150:
        return datos
    umbral = pico // 10
    ini = 0
    while ini < n and abs(m[ini]) < umbral:
        ini += 1
    fin = n - 1
    while fin > ini and abs(m[fin]) < umbral:
        fin -= 1
    ini = max(0, ini - margen)
    fin = min(n, fin + 1 + margen)
    return bytearray(m[ini:fin])


def guardar_audio(nombre, datos):
    datos = recortar_audio(datos)
    rate = 16000
    with open(nombre, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(datos)))
        f.write(b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", len(datos)))
        f.write(datos)


def lista_con_faltantes():
    """Las 20 frases + las palabras o numeros que anoto faltan.txt."""
    lista = list(LISTA_GRABAR)
    conocidos = set(a for a, _ in lista)
    try:
        with open("faltan.txt") as f:
            for linea in f:
                nombre = linea.strip()
                if nombre and nombre not in conocidos:
                    conocidos.add(nombre)
                    texto = nombre[2:] if nombre.startswith("w_") else nombre
                    lista.append((nombre, texto))
    except OSError:
        pass
    return lista


def modo_grabar():
    lista = lista_con_faltantes()
    mostrar("Modo grabar", "Boton corto=ok")
    sleep_ms(2000)
    for archivo, frase in lista:
        while True:
            ya = (archivo + ".wav") in os.listdir()
            mostrar(frase[:16], "C:regrab L:salta" if ya else "C:graba L:salta")
            if esperar_boton() == "largo":
                break                      # saltar
            for n in (2, 1):
                mostrar(frase[:16], "Habla en %d..." % n)
                sleep_ms(1000)
            mostrar(frase[:16], "HABLA YA!")
            audio, pico = grabar_audio(SEG_GRABAR)
            if pico < 150:
                mostrar("Muy bajo!", "Acerca el micro")
                sleep_ms(2000)
                continue                   # repetir
            guardar_audio(archivo + ".wav", audio)
            mostrar(frase[:16], "Escucha...")
            try:
                tocar_wav(archivo + ".wav")
            except Exception as error:
                print("No pude tocarlo:", error)
            mostrar(frase[:16], "C:sigue L:repite")
            if esperar_boton() == "corto":
                break
    mostrar("Listo!", "Reiniciando...")
    sleep_ms(2000)
    import machine
    machine.reset()


if boton.value() == 0:      # boton apretado al encender -> modo grabar
    modo_grabar()

mostrar("Blackjack NFC", "Iniciando...")
ultimo = ""

while True:
    try:
        linea = input().strip()
    except EOFError:
        sleep_ms(100)
        continue
    if not linea:
        continue
    if linea == "HOLA":
        mostrar("Conectado!", "")
        print("LISTO")
        continue
    if linea == "CAPACIDADES":
        print("BLACKJACK_AUDIO_V2|16000|16|MONO")
        continue

    if linea.startswith("AUDIO|"):

        datos = linea.split("|", 3)

        if len(datos) != 4:
            print("PROTOCOLO_ERROR")
            continue

        solicitud = datos[1]
        l1 = datos[2]
        l2 = datos[3]

        try:

            mostrar(l1, l2)
            hablar(l1, l2)

            print("AUDIO_FIN|" + solicitud)

        except Exception as error:

            print("AUDIO_ERROR|" + solicitud)

        continue

    if linea.startswith("CAPTURAR|"):

        solicitud = linea.split("|", 1)[1]

        try:

            audio, pico = grabar_audio(2)

            print(
                "MIC_INICIO|%s|16000|%d|%d"
                % (solicitud, len(audio), pico)
            )

            bloque = 384

            for inicio in range(0, len(audio), bloque):

                datos = audio[inicio:inicio + bloque]

                contenido = ubinascii.b2a_base64(
                    datos
                ).decode().strip()

                print(
                    "MIC_DATOS|%s|%d|%s"
                    % (solicitud, inicio, contenido)
                )

            print("MIC_FIN|" + solicitud)

        except Exception as error:

            print("MIC_ERROR|" + solicitud)

        continue

    partes = linea.split("|")
    l1 = partes[0]
    l2 = partes[1] if len(partes) > 1 else ""
    mostrar(l1, l2)
    # Suena solo cuando el mensaje cambia (no repite si la pagina lo reenvia)
    if linea != ultimo:
        ultimo = linea
        hablar(l1, l2)
