
from pathlib import Path
from hashlib import sha256
import torch

import src.vision.vision_adapter as vision_adapter

ROOT = Path.cwd()

ORIGINAL = (
    ROOT / "models/v7_1_definitive_01/inference_model.pth"
)

CANDIDATE = (
    ROOT / "models/v8_targeted_20261208_153542/inference_model.pth"
)

ORIGINAL_HASH = (
    "fba20e543c012d270f1a4e6de83dd2c76"
    "c3b878a99d08c8f948c7761626026c5"
)

CANDIDATE_HASH = (
    "803f4aaee51faaed6e53e3030a8cb45f06"
    "c673560c5d832a76810845b2344dfe"
)

BACKUP = (
    Path.home()
    / ".blackjack_backups/CNN-08.1"
    / "20261208_142452_610923"
)


def digest(path):

    return sha256(path.read_bytes()).hexdigest()


def verify_original():

    count = 0

    with (BACKUP / "sha256_inventory.txt").open() as f:

        for line in f:

            expected, relative = line.rstrip().split("  ", 1)

            assert digest(ROOT / relative) == expected, relative

            count += 1

    assert count == 1745

    assert digest(ORIGINAL) == ORIGINAL_HASH

    assert digest(CANDIDATE) == CANDIDATE_HASH

    assert len(list((ROOT / "src").rglob("*.py"))) == 185

    for name in ("manifest_v7_1.csv", "split_v7_1.csv"):

        assert digest(
            ROOT / "dataset/training_v7_hd" / name
        ) == digest(
            BACKUP / "dataset" / name
        )

    print("[OK] Integridad de ambos modelos verificada.")
    print("[OK] Archivos originales protegidos.")


verify_original()

original_loader = vision_adapter.load_visual_components

player, dealer, OriginalRecognizer = original_loader()

loads = 0


class ExperimentalRecognizer(OriginalRecognizer):

    def __init__(self, cpu_threads=4):

        global loads

        super().__init__(
            model_path=ORIGINAL,
            cpu_threads=cpu_threads
        )

        assert digest(CANDIDATE) == CANDIDATE_HASH

        checkpoint = torch.load(
            CANDIDATE,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["architecture"] == "CardCNNv7"

        assert checkpoint["parent_model_sha256"] == ORIGINAL_HASH

        assert checkpoint["source_epoch"] == 29

        assert checkpoint["classes"] == self.classes

        assert checkpoint["num_classes"] == 52

        assert checkpoint["parameters"] == 235588

        assert checkpoint["pretrained"] is False

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.model.eval()

        self.model_path = CANDIDATE

        self.model_sha256 = CANDIDATE_HASH

        self.source_epoch = 29

        loads += 1

        print()
        print("=" * 65)
        print("CNN V8 EXPERIMENTAL ACTIVADA")
        print("=" * 65)
        print("Modelo:", self.model_path)
        print("SHA256:", self.model_sha256)
        print("Clases:", self.num_classes)
        print("Parametros:", self.parameters)
        print("Epoca adicional:", self.source_epoch)
        print("CNN V7.1: PROTEGIDA")
        print("Umbrales oficiales: SIN CAMBIOS")
        print("=" * 65)


def experimental_loader():

    return player, dealer, ExperimentalRecognizer


vision_adapter.load_visual_components = experimental_loader

try:

    from src.interface.blackjack_gestural_live import main

    main()

finally:

    vision_adapter.load_visual_components = original_loader

    verify_original()

    print()
    print("=" * 65)
    print("RESULTADOS CNN-08.8")
    print("=" * 65)
    print("Cargas de CNN V8:", loads)
    print("CNN original: INTACTA")
    print("CNN experimental: INTACTA")
    print("Dataset original: INTACTO")
    print("Archivos fuente modificados: 0")
    print("Motor: INTACTO")
    print("Detector Otsu: INTACTO")
    print("Entrenamientos adicionales: 0")

    assert loads >= 1, "V8 no fue utilizada."

    print("[OK] Uso de CNN V8 comprobado.")
