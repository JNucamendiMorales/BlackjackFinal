
import csv
import json
import random
import sys
import zipfile
import cv2
import numpy as np
import torch

from PIL import Image
from pathlib import Path
from hashlib import sha256
from collections import Counter
from datetime import datetime
from time import monotonic

from torch import nn
from torch.utils.data import Dataset, DataLoader

from src.vision.vision_adapter import load_visual_components

ROOT = Path.cwd()

_, _, Recognizer = load_visual_components()

from cnn_architecture_v7 import CardCNNv7
from transforms_dataset_v7 import (
    get_train_transform,
    get_eval_transform
)

BACKUP = (
    Path.home()
    / ".blackjack_backups/CNN-08.1"
    / "20261208_142452_610923"
)

ORIGINAL = (
    ROOT / "models/v7_1_definitive_01/inference_model.pth"
)

ORIGINAL_HASH = (
    "fba20e543c012d270f1a4e6de83dd2c76"
    "c3b878a99d08c8f948c7761626026c5"
)

OLD_DATA = ROOT / "dataset/training_v7_hd"

NEW_DATA = ROOT / "dataset/training_v8_targeted"

TRAIN_MANIFEST = (
    NEW_DATA
    / "train/train_20261208_145136_483820/manifest.csv"
)

VAL_MANIFEST = (
    NEW_DATA
    / "val/val_20261208_152534_963917/manifest.csv"
)

BASELINE = (
    Path.home()
    / "BlackjackAutomaticCaptures"
    / "CNN-08.2_BASELINE_20261208_143534_532349"
)

TARGETS = {
    "3_D", "8_D", "K_D", "6_D",
    "10_C", "8_C", "Q_C", "5_C",
    "8_P", "Q_T"
}

SEED = 42
EPOCHS = 40
BATCH_SIZE = 16
LEARNING_RATE = 0.0001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(6)

DEVICE = torch.device("cpu")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_csv(path):

    with path.open(
        newline="", encoding="utf-8"
    ) as f:

        return list(csv.DictReader(f))


def verify_original():

    count = 0

    with (BACKUP / "sha256_inventory.txt").open() as f:

        for line in f:

            expected, relative = line.rstrip().split("  ", 1)

            assert digest(ROOT / relative) == expected, relative

            count += 1

    assert count == 1745

    assert digest(ORIGINAL) == ORIGINAL_HASH

    assert len(list((ROOT / "src").rglob("*.py"))) == 185

    for name in (
        "manifest_v7_1.csv",
        "split_v7_1.csv"
    ):

        assert digest(OLD_DATA / name) == digest(
            BACKUP / "dataset" / name
        )

    print("[OK] Integridad original verificada.")


print("="*70)
print("CNN-08.4 - AUDITORIA DEL DATASET")
print("="*70)

verify_original()

recognizer = Recognizer(cpu_threads=6)

classes = list(recognizer.classes)

class_to_idx = {
    label: i for i, label in enumerate(classes)
}

assert len(classes) == 52

assert TARGETS.issubset(classes)

checkpoint = torch.load(
    ORIGINAL,
    map_location=DEVICE,
    weights_only=True
)

assert checkpoint["pretrained"] is False


# ==========================================================
# 1. DATASET ORIGINAL
# ==========================================================

old_rows = read_csv(
    OLD_DATA / "split_v7_1.csv"
)

assert Counter(
    row["split"] for row in old_rows
) == {
    "train": 1035,
    "val": 234,
    "test": 291
}

records = []

for row in old_rows:

    path = (ROOT / row["image_path"]).resolve()

    assert path.is_file()

    assert path.is_relative_to(OLD_DATA)

    assert row["label"] in class_to_idx

    records.append({
        "split": row["split"],
        "origin": "original",
        "label": row["label"],
        "path": str(path),
        "sha256": digest(path),
        "capture_id": row.get("capture_id", "")
    })

print("[OK] 1560 imagenes originales verificadas.")


# ==========================================================
# 2. NUEVAS IMAGENES
# ==========================================================

new_rows = {}

for split, manifest, expected_total, per_position in (
    ("train", TRAIN_MANIFEST, 300, 15),
    ("val", VAL_MANIFEST, 40, 2)
):

    rows = read_csv(manifest)

    assert len(rows) == expected_total

    counts = Counter()

    paths = set()

    for row in rows:

        assert row["split"] == split

        assert row["label"] in TARGETS

        assert row["zone"] == "PLAYER_1"

        position = int(row["position"])

        assert position in (3, 4)

        assert int(row["hand_size"]) == 4

        layout = row["layout"].split(",")

        assert len(layout) == 4

        assert len(set(layout)) == 4

        assert layout[position-1] == row["label"]

        path = (ROOT / row["image_path"]).resolve()

        assert path.is_relative_to(NEW_DATA / split)

        assert path.is_file()

        assert path not in paths

        paths.add(path)

        assert digest(path) == row["sha256"]

        with Image.open(path) as img:

            img.verify()

        counts[(row["label"], position)] += 1

    expected_counts = {
        (label, position): per_position
        for label in TARGETS
        for position in (3,4)
    }

    assert dict(counts) == expected_counts

    capture_counts = Counter(
        row["capture_id"] for row in rows
    )

    assert len(capture_counts) == (
        50 if split == "train" else 20
    )

    assert set(capture_counts.values()) == {
        6 if split == "train" else 2
    }

    new_rows[split] = rows

    print(
        "[OK]", split,
        "| Imagenes:", len(rows),
        "| Colocaciones:", len(capture_counts)
    )


# ==========================================================
# 3. REVISION DE LA CAPTURA DUDOSA
# ==========================================================

suspect = [
    row for row in new_rows["train"]
    if row["capture_id"].endswith("_0009")
]

assert len(suspect) == 6

suspect.sort(
    key=lambda row: (
        int(row["sample"]),
        int(row["position"])
    )
)

panel = np.full(
    (690, 500, 3),
    25,
    dtype=np.uint8
)

for i, row in enumerate(suspect):

    y = (i // 2) * 230

    x = (i % 2) * 250

    image = cv2.imread(
        str(ROOT / row["image_path"])
    )

    assert image is not None

    h,w = image.shape[:2]

    scale = min(170/w, 160/h)

    resized = cv2.resize(
        image,
        (
            max(1,round(w*scale)),
            max(1,round(h*scale))
        ),
        interpolation=cv2.INTER_NEAREST
    )

    rh,rw = resized.shape[:2]

    panel[
        y+30:y+30+rh,
        x+15:x+15+rw
    ] = resized

    cv2.putText(
        panel,
        f"M{row['sample']} P{row['position']}",
        (x+12,y+20),
        cv2.FONT_HERSHEY_SIMPLEX,
        .5,(235,235,235),1
    )

    cv2.putText(
        panel,
        f"Etiqueta: {row['label']}",
        (x+12,y+205),
        cv2.FONT_HERSHEY_SIMPLEX,
        .55,(80,220,80),1
    )

    cv2.putText(
        panel,
        f"CNN: {row['prediction']}",
        (x+12,y+224),
        cv2.FONT_HERSHEY_SIMPLEX,
        .5,(0,220,255),1
    )

print()
print("REVISION DE LA CONFIGURACION 9 DEL CICLO 1")
print("Comprueba que las cartas sean realmente 8_P y Q_T.")
print("Ignora las predicciones incorrectas de la CNN.")
print("Y: etiquetas correctas.")
print("N: excluir las seis muestras.")
print("Q: cancelar sin entrenar.")

cv2.imshow("CNN-08.4 - AUDITORIA",panel)

while True:

    key = cv2.waitKey(50) & 0xFF

    if key in (ord("y"),ord("n"),ord("q"),27):
        break

cv2.destroyAllWindows()

if key in (ord("q"),27):

    raise SystemExit(
        "Auditoria cancelada. No se entreno."
    )

excluded_capture = (
    suspect[0]["capture_id"]
    if key == ord("n")
    else None
)

if excluded_capture:

    print(
        "[AVISO] Captura excluida del entrenamiento:",
        excluded_capture
    )

else:

    print("[OK] Etiquetas de captura 9 verificadas.")


for split, rows in new_rows.items():

    for row in rows:

        if row["capture_id"] == excluded_capture:
            continue

        records.append({
            "split": split,
            "origin": "targeted",
            "label": row["label"],
            "path": str(
                (ROOT / row["image_path"]).resolve()
            ),
            "sha256": row["sha256"],
            "capture_id": row["capture_id"]
        })


# ==========================================================
# 4. PRUEBA INDEPENDIENTE RESERVADA
# ==========================================================

test_samples = sorted(
    BASELINE.glob("trial_*/POS*.png")
)

assert len(test_samples) == 20

test_sequence_hashes = set()

for folder in sorted(BASELINE.glob("trial_*")):

    with zipfile.ZipFile(
        folder / "crops.zip"
    ) as archive:

        for name in archive.namelist():

            test_sequence_hashes.add(
                sha256(archive.read(name)).hexdigest()
            )

for path in test_samples:

    label = path.stem.split("_",1)[1]

    assert label in TARGETS

    records.append({
        "split": "test",
        "origin": "targeted",
        "label": label,
        "path": str(path.resolve()),
        "sha256": digest(path),
        "capture_id": path.parent.name
    })

print("[OK] 20 muestras independientes reservadas.")


# ==========================================================
# 5. COMPROBAR SEPARACION DE CONJUNTOS
# ==========================================================

hash_splits = {}
pixel_splits = {}

for row in records:

    h = row["sha256"]

    hash_splits.setdefault(
        h,set()
    ).add(row["split"])

    with Image.open(row["path"]) as image:

        pixels = np.asarray(image.convert("RGB"))

        pixel_hash = sha256(
            str(pixels.shape).encode()
            + pixels.tobytes()
        ).hexdigest()

    pixel_splits.setdefault(
        pixel_hash,set()
    ).add(row["split"])

cross_duplicates = [
    h for h,splits in hash_splits.items()
    if len(splits)>1
]

cross_pixel_duplicates = [
    h for h,splits in pixel_splits.items()
    if len(splits)>1
]

train_hashes = {
    row["sha256"]
    for row in records
    if row["split"] == "train"
}

assert not cross_duplicates, (
    "Archivos identicos entre conjuntos."
)

assert not cross_pixel_duplicates, (
    "Pixeles identicos entre conjuntos."
)

assert not (
    train_hashes & test_sequence_hashes
), "Coincidencia con secuencia independiente."

for split in ("train","val","test"):

    assert {
        row["label"]
        for row in records
        if row["split"] == split
    } == set(classes)

counts = Counter(
    row["split"] for row in records
)

print("[OK] Distribucion definitiva:",dict(counts))

print("[OK] 52 clases conservadas.")

print("[OK] Sin duplicados exactos entre conjuntos.")

print("[PASS] AUDITORIA COMPLETADA.")


# ==========================================================
# 6. CREAR EXPERIMENTO INDEPENDIENTE
# ==========================================================

destination = (
    ROOT / "models"
    / (
        "v8_targeted_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
)

destination.mkdir(
    parents=True,
    exist_ok=False
)

with (destination / "dataset_manifest.csv").open(
    "x",newline="",encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,fieldnames=list(records[0])
    )

    writer.writeheader()
    writer.writerows(records)

with (destination / "config.json").open(
    "x",encoding="utf-8"
) as f:

    json.dump({
        "experiment": destination.name,
        "architecture": "CardCNNv7",
        "source_model_sha256": ORIGINAL_HASH,
        "external_pretrained": False,
        "classes": classes,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "device": "cpu",
        "dataset_counts": dict(counts),
        "excluded_capture": excluded_capture
    },f,indent=2)


# ==========================================================
# 7. CARGADORES
# ==========================================================

class ExperimentDataset(Dataset):

    def __init__(self,split,origin=None,augment=False):

        self.rows = [
            row for row in records
            if row["split"] == split
            and (
                origin is None
                or row["origin"] == origin
            )
        ]

        self.transform = (
            get_train_transform()
            if augment
            else get_eval_transform()
        )

    def __len__(self):

        return len(self.rows)

    def __getitem__(self,index):

        row = self.rows[index]

        with Image.open(row["path"]) as image:

            tensor = self.transform(
                image.convert("RGB")
            )

        label = class_to_idx[row["label"]]

        return tensor,label


def loader(split,origin=None,augment=False):

    return DataLoader(
        ExperimentDataset(split,origin,augment),
        batch_size=BATCH_SIZE,
        shuffle=augment,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED)
    )


train_loader = loader("train",augment=True)

old_val = loader("val","original")

new_val = loader("val","targeted")


# ==========================================================
# 8. METRICAS
# ==========================================================

@torch.inference_mode()
def evaluate(model,data):

    model.eval()

    total = 0
    correct = 0
    qualified = 0
    true_confidence = 0.0
    loss_sum = 0.0

    for images,labels in data:

        logits = model(images)

        probabilities = torch.softmax(logits,dim=1)

        top_probs,top_indices = probabilities.topk(
            2,dim=1
        )

        right = top_indices[:,0] == labels

        margin = top_probs[:,0]-top_probs[:,1]

        valid = (
            right
            & (top_probs[:,0] >= .85)
            & (margin >= .15)
        )

        total += labels.size(0)

        correct += int(right.sum().item())

        qualified += int(valid.sum().item())

        true_confidence += float(
            probabilities.gather(
                1,labels.unsqueeze(1)
            ).sum().item()
        )

        loss_sum += float(
            nn.functional.cross_entropy(
                logits,labels,reduction="sum"
            ).item()
        )

    return {
        "samples": total,
        "accuracy": correct/total,
        "qualified": qualified/total,
        "true_confidence": true_confidence/total,
        "loss": loss_sum/total
    }


def print_metrics(name,m):

    print(
        name,
        f"| Exactitud={m['accuracy']:.2%}",
        f"| Aptas={m['qualified']:.2%}",
        f"| Conf.real={m['true_confidence']:.2%}",
        f"| Loss={m['loss']:.5f}"
    )


model = CardCNNv7(
    num_classes=len(classes)
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

assert sum(
    p.numel() for p in model.parameters()
) == 235588

base_old = evaluate(model,old_val)

base_new = evaluate(model,new_val)

print()
print("CNN ORIGINAL - VALIDACION")

print_metrics("Original",base_old)

print_metrics("Nuevas",base_new)

with (destination / "baseline_validation.json").open(
    "x",encoding="utf-8"
) as f:

    json.dump({
        "original": base_old,
        "targeted": base_new
    },f,indent=2)


# ==========================================================
# 9. ENTRENAMIENTO ADICIONAL
# ==========================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

criterion = nn.CrossEntropyLoss()

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=.5,
    patience=4,
    min_lr=0.000001
)

best_score = None

best_epoch = None

best_metrics = None

best_path = destination / "best_model.pth"

history_path = destination / "training_history.csv"

start = monotonic()

fields = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "old_accuracy",
    "old_qualified",
    "old_true_confidence",
    "new_accuracy",
    "new_qualified",
    "new_true_confidence",
    "learning_rate",
    "selected"
]

print()
print("="*70)
print("CNN-08.5 - ENTRENAMIENTO V8 TARGETED")
print("="*70)
print("Pesos iniciales: CNN propia V7.1")
print("Epocas:",EPOCHS)
print("Dispositivo:",DEVICE)
print("Destino:",destination)

with history_path.open(
    "x",newline="",encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,fieldnames=fields
    )

    writer.writeheader()

    for epoch in range(1,EPOCHS+1):

        model.train()

        total = 0
        correct = 0
        loss_sum = 0.0

        for images,labels in train_loader:

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(images)

            loss = criterion(
                logits,labels
            )

            loss.backward()

            optimizer.step()

            total += labels.size(0)

            loss_sum += (
                loss.item()*labels.size(0)
            )

            correct += int(
                (logits.argmax(1)==labels)
                .sum().item()
            )

        old = evaluate(model,old_val)

        new = evaluate(model,new_val)

        scheduler.step(
            .5*old["loss"]+.5*new["loss"]
        )

        # No seleccionar un modelo que pierda exactitud
        # en la validacion original.

        eligible = (
            old["accuracy"] >= base_old["accuracy"]
        )

        score = (
            new["accuracy"],
            new["qualified"],
            old["qualified"],
            new["true_confidence"],
            old["true_confidence"]
        )

        selected = (
            eligible
            and (
                best_score is None
                or score > best_score
            )
        )

        if selected:

            best_score = score

            best_epoch = epoch

            best_metrics = {
                "original":old,
                "targeted":new
            }

            temporary = destination / "best_model.tmp"

            torch.save({
                "architecture":"CardCNNv7",
                "experiment":destination.name,
                "epoch":epoch,
                "source_model_sha256":ORIGINAL_HASH,
                "classes":classes,
                "class_to_idx":class_to_idx,
                "model_state_dict":model.state_dict(),
                "validation":best_metrics
            },temporary)

            temporary.replace(best_path)

        writer.writerow({
            "epoch":epoch,
            "train_loss":loss_sum/total,
            "train_accuracy":correct/total,
            "old_accuracy":old["accuracy"],
            "old_qualified":old["qualified"],
            "old_true_confidence":old["true_confidence"],
            "new_accuracy":new["accuracy"],
            "new_qualified":new["qualified"],
            "new_true_confidence":new["true_confidence"],
            "learning_rate":optimizer.param_groups[0]["lr"],
            "selected":int(selected)
        })

        f.flush()

        print(
            f"Epoca {epoch:02d}/{EPOCHS}",
            f"| Train={correct/total:.2%}",
            f"| Val.original={old['accuracy']:.2%}",
            f"| Val.nueva={new['accuracy']:.2%}",
            f"| Aptas nuevas={new['qualified']:.2%}",
            "| MEJOR" if selected else ""
        )


# ==========================================================
# 10. EXPORTACION DEL CANDIDATO EXPERIMENTAL
# ==========================================================

if best_epoch is not None:

    best = torch.load(
        best_path,
        map_location=DEVICE,
        weights_only=True
    )

    export = dict(checkpoint)

    export["experiment"] = destination.name

    export["source_epoch"] = best_epoch

    export["source_checkpoint_sha256"] = digest(best_path)

    export["parent_model_sha256"] = ORIGINAL_HASH

    export["model_state_dict"] = best["model_state_dict"]

    export["pretrained"] = False

    inference = destination / "inference_model.pth"

    torch.save(export,inference)

    print()
    print("Mejor epoca adicional:",best_epoch)

    print_metrics(
        "V8 validacion original",
        best_metrics["original"]
    )

    print_metrics(
        "V8 validacion nueva",
        best_metrics["targeted"]
    )

    print("Modelo experimental:",inference)

    print("SHA256 experimental:",digest(inference))

else:

    print(
        "[AVISO] Ninguna epoca conservo",
        "la exactitud de validacion original."
    )


with (destination / "training_summary.json").open(
    "x",encoding="utf-8"
) as f:

    json.dump({
        "best_epoch":best_epoch,
        "baseline_original":base_old,
        "baseline_targeted":base_new,
        "best_validation":best_metrics,
        "elapsed_seconds":monotonic()-start,
        "dataset_counts":dict(counts)
    },f,indent=2)


verify_original()

print()
print("="*70)
print("RESULTADOS CNN-08.5")
print("="*70)

print("Duracion:",round(monotonic()-start,3),"s")
print("Mejor epoca:",best_epoch)
print("CNN original: INTACTA")
print("Dataset original: INTACTO")
print("V3 Gestual: INTACTA")
print("Prueba independiente: NO UTILIZADA PARA ENTRENAR")
print("Archivos fuente modificados: 0")
print("Dependencias nuevas: 0")
print("Directorio:",destination)
print("[FIN] ENTRENAMIENTO EXPERIMENTAL COMPLETADO.")

