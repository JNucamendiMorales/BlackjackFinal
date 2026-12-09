"""Captura local de ejemplos propios de voz."""

import argparse
import subprocess
from pathlib import Path
import numpy as np

from src.communication.voice_commands import COMMANDS
from src.communication.voice_recognizer import read_wav, features


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="plughw:CARD=WEBCAM,DEV=0"
    )

    parser.add_argument(
        "--output",
        default=str(Path.home() / "BlackjackVoiceDataset")
    )

    parser.add_argument("--references", type=int, default=5)
    parser.add_argument("--tests", type=int, default=2)

    args = parser.parse_args()

    root = Path(args.output)

    for split, count in (
        ("references", args.references),
        ("test", args.tests)
    ):
        for word in COMMANDS:

            directory = root / split / word
            directory.mkdir(parents=True, exist_ok=True)

            for index in range(1, count + 1):

                target = directory / f"{index:03d}.wav"

                if target.exists():
                    print("[EXISTENTE]", target.name, word)
                    continue

                temporary = directory / "temporary.wav"

                while True:

                    print()
                    print("=" * 50)
                    print("Conjunto:", split)
                    print("PALABRA:", word.upper())
                    print("Muestra:", index, "/", count)

                    answer = input(
                        "ENTER para grabar, Q para salir: "
                    ).strip().lower()

                    if answer == "q":
                        return

                    print("GRABANDO: HABLA AHORA", flush=True)

                    try:
                        subprocess.run([
                            "arecord",
                            "-q",
                            "-D", args.device,
                            "-f", "S16_LE",
                            "-r", "16000",
                            "-c", "1",
                            "-d", "2",
                            "-t", "wav",
                            str(temporary)
                        ], check=True, timeout=6)

                        samples = read_wav(temporary)
                        mfcc = features(samples)

                        clipping = np.mean(
                            np.abs(samples) >= 0.99
                        )

                        if clipping > 0.01:
                            raise ValueError(
                                "Exceso de saturacion"
                            )

                        print("MFCC:", mfcc.shape)
                        print("Saturacion:", round(
                            clipping * 100, 3
                        ), "%")

                        answer = input(
                            "ENTER aceptar, R repetir: "
                        ).strip().lower()

                        if answer == "r":
                            continue

                        if answer == "q":
                            return

                        if answer != "":
                            continue

                        with target.open("xb") as f:
                            f.write(temporary.read_bytes())

                        print("[OK]", target.name, word)
                        break

                    except (
                        ValueError,
                        OSError,
                        subprocess.SubprocessError
                    ) as exc:
                        print("[REPETIR]", exc)

                    finally:
                        temporary.unlink(missing_ok=True)

    print()
    print("[PASS] CAPTURA COMPLETADA")
    print("Dataset:", root)


if __name__ == "__main__":
    main()
