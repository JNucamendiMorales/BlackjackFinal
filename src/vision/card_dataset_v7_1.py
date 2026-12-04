"""
Cargador del dataset definitivo BlackjackPrototype V7.1 HD.

Utiliza la separacion definitiva auditada de 52 clases.
No realiza divisiones aleatorias adicionales.
No modifica las imagenes originales.
"""

import csv
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from transforms_dataset_v7 import (
    get_train_transform,
    get_eval_transform
)


ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dataset" / "training_v7_hd"

MANIFEST = BASE / "manifest_v7_1.csv"

SPLIT_MANIFEST = BASE / "split_v7_1.csv"

EXPECTED_COUNTS = {
    "train": 1035,
    "val": 234,
    "test": 291
}

EXPECTED_CLASSES = 52
EXPECTED_TOTAL = 1560

EXPECTED_MANIFEST_SHA256 = (
    "c1d29346cf150591cae884bf59ed9e51f"
    "a90c46ee74d0a9c4d89bfdb80ad1420"
)

EXPECTED_SPLIT_SHA256 = (
    "7cc4ad2a4630eb2c822d3a753c6df9f611"
    "9e5a9104b3c43f0eaca4c6ef210180"
)

EXPECTED_LABELS = {
    f"{rank}_{suit}"
    for rank in [
        "A", "2", "3", "4", "5", "6",
        "7", "8", "9", "10", "J", "Q", "K"
    ]
    for suit in ["C", "D", "T", "P"]
}


def load_split_manifest():

    manifest_hash = hashlib.sha256(
        MANIFEST.read_bytes()
    ).hexdigest()

    split_hash = hashlib.sha256(
        SPLIT_MANIFEST.read_bytes()
    ).hexdigest()

    if manifest_hash != EXPECTED_MANIFEST_SHA256:
        raise ValueError(
            "El hash del manifiesto V7.1 no coincide."
        )

    if split_hash != EXPECTED_SPLIT_SHA256:
        raise ValueError(
            "El hash del split V7.1 no coincide."
        )

    with SPLIT_MANIFEST.open(
        encoding="utf-8",
        newline=""
    ) as f:

        registros = list(csv.DictReader(f))

    if len(registros) != EXPECTED_TOTAL:
        raise ValueError(
            "Cantidad inesperada de registros."
        )

    actual_hash = hashlib.sha256(
        MANIFEST.read_bytes()
    ).hexdigest()

    hashes = {
        r["source_manifest_sha256"]
        for r in registros
    }

    if hashes != {actual_hash}:
        raise ValueError(
            "El manifiesto original ha cambiado."
        )

    clases = sorted({
        r["label"] for r in registros
    })

    if len(clases) != EXPECTED_CLASSES:
        raise ValueError(
            "Cantidad inesperada de clases."
        )

    if set(clases) != EXPECTED_LABELS:
        raise ValueError(
            "Las etiquetas no corresponden a la baraja completa."
        )

    counts = Counter(
        r["split"] for r in registros
    )

    if dict(counts) != EXPECTED_COUNTS:
        raise ValueError(
            f"Separacion inesperada: {dict(counts)}"
        )

    rutas = {
        r["image_path"] for r in registros
    }

    if len(rutas) != len(registros):
        raise ValueError(
            "Existen rutas duplicadas."
        )

    for campo in [
        "session_id",
        "capture_id",
        "capture_block"
    ]:

        grupos = defaultdict(set)

        for r in registros:
            grupos[r[campo]].add(r["split"])

        if any(
            len(v) > 1 for v in grupos.values()
        ):
            raise ValueError(
                f"Fuga de datos detectada: {campo}"
            )

    for split in EXPECTED_COUNTS:

        presentes = {
            r["label"]
            for r in registros
            if r["split"] == split
        }

        if presentes != set(clases):
            raise ValueError(
                f"Cobertura incompleta: {split}"
            )

    return registros, clases


def resolve_image_path(ruta):

    ruta = Path(ruta)

    candidatos = [
        ROOT / ruta,
        BASE / ruta,
        BASE / "images" / ruta
    ]

    for candidato in candidatos:

        if candidato.is_file():

            return candidato.resolve()

    raise FileNotFoundError(
        f"Imagen no localizada: {ruta}"
    )


class CardDatasetV71(Dataset):

    def __init__(
        self,
        split="train",
        augmentation=None
    ):

        if split not in EXPECTED_COUNTS:
            raise ValueError(
                f"Split invalido: {split}"
            )

        if augmentation is None:
            augmentation = split == "train"

        if augmentation and split != "train":
            raise ValueError(
                "La aumentacion solo se permite en TRAIN."
            )

        registros, clases = load_split_manifest()

        self.split = split

        self.classes = clases

        self.class_to_idx = {
            carta: indice
            for indice, carta in enumerate(clases)
        }

        self.records = [
            r for r in registros
            if r["split"] == split
        ]

        self.samples = []

        for r in self.records:

            path = resolve_image_path(
                r["image_path"]
            )

            label = self.class_to_idx[
                r["label"]
            ]

            self.samples.append(
                (path, label)
            )

        self.transform = (
            get_train_transform()
            if augmentation
            else get_eval_transform()
        )

        self.augmentation = augmentation

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        path, label = self.samples[index]

        with Image.open(path) as image:

            tensor = self.transform(
                image.convert("RGB")
            )

        return tensor, label


def create_dataloaders(
    batch_size=16,
    seed=42
):

    import torch

    datasets = {
        "train": CardDatasetV71("train"),
        "val": CardDatasetV71("val"),
        "test": CardDatasetV71("test")
    }

    generator = torch.Generator()

    generator.manual_seed(seed)

    loaders = {}

    for nombre, dataset in datasets.items():

        loaders[nombre] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(nombre == "train"),
            num_workers=0,
            pin_memory=False,
            drop_last=False,
            generator=(
                generator
                if nombre == "train"
                else None
            )
        )

    return datasets, loaders


if __name__ == "__main__":

    import torch

    torch.manual_seed(42)

    print("===== CARGADOR DATASET V7.1 =====")

    datasets, loaders = create_dataloaders(
        batch_size=16
    )

    print("\n===== DISTRIBUCION =====")

    for nombre, dataset in datasets.items():

        print(f"\n{nombre.upper()}")

        print("Imagenes:", len(dataset))

        print("Clases:", len(dataset.classes))

        print("Aumentacion:", dataset.augmentation)

        print("Lotes:", len(loaders[nombre]))

        assert len(dataset) == EXPECTED_COUNTS[nombre]

        assert len(dataset.classes) == EXPECTED_CLASSES

    assert (
        datasets["train"].classes
        == datasets["val"].classes
        == datasets["test"].classes
    )

    print("\n===== MAPEO DE CLASES =====")

    for carta, indice in (
        datasets["train"].class_to_idx.items()
    ):

        print(f"{indice:2} -> {carta}")

    print("\n===== PRUEBA DE LOTES TRAIN Y VAL =====")

    for nombre in ["train", "val"]:

        imagenes, etiquetas = next(
            iter(loaders[nombre])
        )

        assert imagenes.shape == (
            16, 3, 128, 64
        )

        assert etiquetas.shape == (16,)

        assert imagenes.dtype == torch.float32

        assert etiquetas.dtype == torch.int64

        assert torch.isfinite(imagenes).all()

        assert etiquetas.min().item() >= 0

        assert etiquetas.max().item() < EXPECTED_CLASSES

        print(f"\n{nombre.upper()}")

        print("Imagenes:", tuple(imagenes.shape))

        print("Etiquetas:", tuple(etiquetas.shape))

        print("Tipo imagenes:", imagenes.dtype)

        print("Tipo etiquetas:", etiquetas.dtype)

        print("Rango:", imagenes.min().item(),
              imagenes.max().item())

    print("\n[OK] Manifiesto validado.")

    print("[OK] Separacion definitiva respetada.")

    print("[OK] Mapeo de clases consistente.")

    print("[OK] DataLoaders funcionales en TRAIN y VAL.")

    print("[OK] TEST reservado para evaluacion final.")

    print("[OK] Dataset original intacto.")
