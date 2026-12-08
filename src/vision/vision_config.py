"""Configuracion visual independiente para GAME-09."""

import json

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from math import isfinite

from src.vision.vision_observation import VALID_ZONES


ROOT = Path(__file__).resolve().parents[2]

PROFILE_FILES = MappingProxyType({
    "home": "game_zones_hd_home_v3.json",
    "school": "game_zones_hd_school_v3.json",
    "school_alt": "game_zones_hd_school_alt_v1.json",
})


@dataclass(frozen=True, slots=True)
class CameraConfig:

    index: int
    width: int
    height: int
    fourcc: str
    fps: int

    def __post_init__(self):

        for name in ("index", "width", "height", "fps"):

            value = getattr(self, name)

            if type(value) is not int:

                raise ValueError(
                    f"Parametro de camara invalido: {name}"
                )

        if self.index < 0:

            raise ValueError("Indice de camara invalido.")

        if (self.width, self.height) != (1280, 720):

            raise ValueError(
                "GAME-09 requiere resolucion HD 1280x720."
            )

        if self.fourcc != "MJPG":

            raise ValueError("Formato de camara incompatible.")

        if self.fps != 30:

            raise ValueError("Se requieren 30 FPS solicitados.")


@dataclass(frozen=True, slots=True)
class ZoneConfig:

    name: str
    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self):

        if self.name not in VALID_ZONES:

            raise ValueError("Nombre de zona invalido.")

        if any(
            type(value) is not int
            for value in self.bounds
        ):

            raise ValueError(
                "Las coordenadas ROI deben ser enteras."
            )

        if not (
            0 <= self.x1 < self.x2
            and 0 <= self.y1 < self.y2
        ):

            raise ValueError("Limites ROI invalidos.")

    @property
    def bounds(self):

        return (
            self.x1,
            self.y1,
            self.x2,
            self.y2,
        )

    @property
    def width(self):

        return self.x2 - self.x1

    @property
    def height(self):

        return self.y2 - self.y1

    def overlaps(self, other):

        return (
            self.x1 < other.x2
            and other.x1 < self.x2
            and self.y1 < other.y2
            and other.y1 < self.y2
        )

    def contains(self, x, y):

        return (
            self.x1 <= x < self.x2
            and self.y1 <= y < self.y2
        )

    def local_to_global(self, corner):

        if (
            not isinstance(corner, tuple)
            or len(corner) != 2
        ):

            raise ValueError(
                "Se requieren dos coordenadas locales."
            )

        x, y = corner

        for value in corner:

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):

                raise ValueError("Coordenada invalida.")

        if not (
            0 <= x < self.width
            and 0 <= y < self.height
        ):

            raise ValueError(
                "Coordenada local fuera de la zona."
            )

        return (
            float(self.x1 + x),
            float(self.y1 + y),
        )


@dataclass(frozen=True, slots=True)
class VisionConfig:

    profile: str
    camera: CameraConfig
    zones: tuple[ZoneConfig, ...]
    source_path: Path

    def __post_init__(self):

        if self.profile not in PROFILE_FILES:

            raise ValueError("Perfil visual invalido.")

        if not isinstance(self.camera, CameraConfig):

            raise ValueError("Configuracion de camara invalida.")

        if not isinstance(self.zones, tuple):

            raise ValueError("Las zonas deben ser una tupla.")

        if not all(
            isinstance(zone, ZoneConfig)
            for zone in self.zones
        ):

            raise ValueError("Configuracion de zona invalida.")

        names = tuple(
            zone.name
            for zone in self.zones
        )

        if names != VALID_ZONES:

            raise ValueError(
                "Se requieren las cuatro zonas oficiales."
            )

        for index, zone in enumerate(self.zones):

            if (
                zone.x2 > self.camera.width
                or zone.y2 > self.camera.height
            ):

                raise ValueError(
                    f"Zona fuera de imagen: {zone.name}"
                )

            for other in self.zones[index + 1:]:

                if zone.overlaps(other):

                    raise ValueError(
                        f"Zonas superpuestas: "
                        f"{zone.name} y {other.name}"
                    )

    def zone(self, name):

        for zone in self.zones:

            if zone.name == name:

                return zone

        raise ValueError(f"Zona desconocida: {name}")

    def active_zones(self, player_count):

        if (
            type(player_count) is not int
            or not 1 <= player_count <= 3
        ):

            raise ValueError(
                "La cantidad de jugadores debe ser de 1 a 3."
            )

        names = tuple(
            f"PLAYER_{i}"
            for i in range(1, player_count + 1)
        ) + ("DEALER",)

        return tuple(
            self.zone(name)
            for name in names
        )


def load_vision_config(profile, config_dir=None):

    if not isinstance(profile, str):

        raise ValueError("Perfil visual invalido.")

    profile = profile.strip().lower()

    if profile not in PROFILE_FILES:

        raise ValueError(
            "Selecciona home, school o school_alt."
        )

    directory = (
        ROOT / "config"
        if config_dir is None
        else Path(config_dir)
    )

    path = directory / PROFILE_FILES[profile]

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(data, dict):

        raise ValueError("Configuracion JSON invalida.")

    if data.get("profile") != profile:

        raise ValueError(
            "El perfil declarado no coincide."
        )

    camera_data = data.get("camera")

    if not isinstance(camera_data, dict):

        raise ValueError("Configuracion de camara ausente.")

    expected_camera = {
        "index", "width", "height", "fourcc", "fps"
    }

    if set(camera_data) != expected_camera:

        raise ValueError(
            "Campos de configuracion de camara incorrectos."
        )

    camera = CameraConfig(**camera_data)

    raw_zones = data.get("zones")

    if (
        not isinstance(raw_zones, dict)
        or set(raw_zones) != set(VALID_ZONES)
    ):

        raise ValueError(
            "Configuracion de zonas incompleta o invalida."
        )

    zones = []

    for name in VALID_ZONES:

        coordinates = raw_zones[name]

        if (
            not isinstance(coordinates, list)
            or len(coordinates) != 4
        ):

            raise ValueError(
                f"Coordenadas invalidas: {name}"
            )

        zones.append(
            ZoneConfig(name, *coordinates)
        )

    return VisionConfig(
        profile=profile,
        camera=camera,
        zones=tuple(zones),
        source_path=path.resolve(),
    )
