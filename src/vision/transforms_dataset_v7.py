"""
Transformaciones para la CNN de BlackjackPrototype V7 HD.

Aumentacion dinamica exclusiva del entrenamiento.
Sin modelos preentrenados.
Sin modificaciones al dataset original.
"""

from torchvision import transforms
from torchvision.transforms import InterpolationMode

from preprocess_dataset_v7 import preprocess_index


NORMALIZATION_MEAN = (0.5, 0.5, 0.5)
NORMALIZATION_STD = (0.5, 0.5, 0.5)


def get_train_transform():
    """
    Preprocesamiento, aumentacion y normalizacion
    para el conjunto de entrenamiento.
    """

    return transforms.Compose([

        transforms.Lambda(preprocess_index),

        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10
        ),

        transforms.RandomAffine(
            degrees=6,
            translate=(0.03, 0.03),
            scale=(0.92, 1.05),
            interpolation=InterpolationMode.BILINEAR,
            fill=(255, 255, 255)
        ),

        transforms.RandomApply(
            [
                transforms.GaussianBlur(
                    kernel_size=3,
                    sigma=(0.1, 0.7)
                )
            ],
            p=0.10
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            NORMALIZATION_MEAN,
            NORMALIZATION_STD
        )
    ])


def get_eval_transform():
    """
    Preprocesamiento determinista para validacion,
    testing e inferencia.
    """

    return transforms.Compose([

        transforms.Lambda(preprocess_index),

        transforms.ToTensor(),

        transforms.Normalize(
            NORMALIZATION_MEAN,
            NORMALIZATION_STD
        )
    ])


if __name__ == "__main__":

    import torch
    from PIL import Image

    print("===== PRUEBA DE TRANSFORMACIONES V7 =====")

    imagen = Image.new(
        "RGB",
        (31, 54),
        (200, 180, 160)
    )

    train_transform = get_train_transform()
    eval_transform = get_eval_transform()

    train_a = train_transform(imagen)
    train_b = train_transform(imagen)

    eval_a = eval_transform(imagen)
    eval_b = eval_transform(imagen)

    for tensor in [
        train_a,
        train_b,
        eval_a,
        eval_b
    ]:

        assert tensor.shape == (3, 128, 64)
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
        assert tensor.min().item() >= -1.0
        assert tensor.max().item() <= 1.0

    assert torch.equal(eval_a, eval_b)

    print("Forma del tensor:", tuple(train_a.shape))
    print("Tipo de datos:", train_a.dtype)

    print(
        "Rango TRAIN:",
        train_a.min().item(),
        train_a.max().item()
    )

    print(
        "TRAIN genera variaciones:",
        not torch.equal(train_a, train_b)
    )

    print(
        "Evaluacion determinista:",
        torch.equal(eval_a, eval_b)
    )

    print("[OK] Pruebas superadas.")
