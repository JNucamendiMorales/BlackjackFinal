"""
Preprocesamiento de indices para BlackjackPrototype V7 HD.

Conserva la proporcion original de las imagenes.
No modifica ni sobrescribe el dataset original.
"""

from PIL import Image

IMAGE_WIDTH = 64
IMAGE_HEIGHT = 128
IMAGE_CHANNELS = 3

PADDING_COLOR = (255, 255, 255)


def preprocess_index(image):
    """
    Recibe una imagen PIL y devuelve una imagen RGB
    de 64x128 pixeles, conservando su proporcion.
    """

    image = image.convert("RGB")

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError("Dimensiones de imagen invalidas.")

    scale = min(
        IMAGE_WIDTH / width,
        IMAGE_HEIGHT / height
    )

    new_width = max(
        1,
        min(IMAGE_WIDTH, round(width * scale))
    )

    new_height = max(
        1,
        min(IMAGE_HEIGHT, round(height * scale))
    )

    interpolation = (
        Image.Resampling.BICUBIC
        if scale >= 1
        else Image.Resampling.LANCZOS
    )

    resized = image.resize(
        (new_width, new_height),
        interpolation
    )

    canvas = Image.new(
        "RGB",
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        PADDING_COLOR
    )

    offset_x = (IMAGE_WIDTH - new_width) // 2
    offset_y = (IMAGE_HEIGHT - new_height) // 2

    canvas.paste(
        resized,
        (offset_x, offset_y)
    )

    return canvas


def preprocess_file(path):
    """
    Abre una imagen desde disco y aplica
    el preprocesamiento V7.
    """

    with Image.open(path) as image:
        return preprocess_index(image)


if __name__ == "__main__":

    print("===== PRUEBA DE PREPROCESAMIENTO V7 =====")

    dimensiones = [
        (31, 54),
        (32, 61),
        (67, 171),
        (64, 128)
    ]

    for width, height in dimensiones:

        original = Image.new(
            "RGB",
            (width, height),
            (200, 200, 200)
        )

        resultado = preprocess_index(original)

        assert resultado.size == (64, 128)
        assert resultado.mode == "RGB"

        print(
            f"{width}x{height} -> "
            f"{resultado.width}x{resultado.height} | "
            f"{resultado.mode} | OK"
        )

    print("[OK] Todas las pruebas superadas.")
