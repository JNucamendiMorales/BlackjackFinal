"""
Arquitectura CNN propia para BlackjackPrototype V7 HD.

Entrenamiento desde cero.
Sin modelos preentrenados.
Compatible con inferencia en CPU.
"""

import torch
from torch import nn


class CardCNNv7(nn.Module):

    def __init__(self, num_classes=45):

        super().__init__()

        if num_classes < 2:
            raise ValueError("Numero de clases invalido.")

        self.num_classes = num_classes

        self.features = nn.Sequential(

            self.conv_block(3, 16),

            self.conv_block(16, 32),

            self.conv_block(32, 64),

            self.conv_block(64, 128),

            nn.AdaptiveAvgPool2d((4, 2))
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 4 * 2, 128),

            nn.ReLU(inplace=True),

            nn.Dropout(0.35),

            nn.Linear(128, num_classes)
        )

    @staticmethod
    def conv_block(in_channels, out_channels):

        return nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


if __name__ == "__main__":

    print("===== ARQUITECTURA CNN V7 HD =====")

    torch.manual_seed(42)

    for num_classes in [45, 52]:

        model = CardCNNv7(num_classes)

        model.eval()

        parametros = count_parameters(model)

        bytes_parametros = sum(
            p.numel() * p.element_size()
            for p in model.parameters()
        )

        print("\nNumero de clases:", num_classes)

        print(
            "Parametros entrenables:",
            f"{parametros:,}"
        )

        print(
            "Memoria de parametros:",
            f"{bytes_parametros / 1024**2:.4f} MB"
        )

        with torch.inference_mode():

            for batch_size in [1, 4, 12, 16, 17]:

                entrada = torch.rand(
                    batch_size, 3, 128, 64
                )

                salida = model(entrada)

                assert salida.shape == (
                    batch_size,
                    num_classes
                )

                assert torch.isfinite(salida).all()

                print(
                    f"Batch {batch_size:2} | "
                    f"Entrada: {tuple(entrada.shape)} | "
                    f"Salida: {tuple(salida.shape)} | OK"
                )

        assert parametros < 250000

    print("\n===== ESTRUCTURA DEL MODELO =====")

    print(CardCNNv7(45))

    print("\n[OK] Arquitectura validada.")
    print("[OK] Compatible con 45 y 52 clases.")
    print("[OK] Inferencia por lotes funcional.")
    print("[OK] Sin modelos preentrenados.")
