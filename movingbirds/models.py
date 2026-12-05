from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    west: float
    south: float
    east: float
    north: float

    def __post_init__(self):
        if not (-180 <= self.west < self.east <= 180 and -90 <= self.south < self.north <= 90):
            raise ValueError(f"Érvénytelen földrajzi keret: {self}")

    @property
    def center(self):
        return (self.south + self.north) / 2, (self.west + self.east) / 2

    def contains(self, latitude, longitude):
        return self.south <= latitude <= self.north and self.west <= longitude <= self.east

    def grid(self, rows, cols):
        lat_step = (self.north - self.south) / rows
        lon_step = (self.east - self.west) / cols
        return [
            (self.north - (row + 0.5) * lat_step, self.west + (col + 0.5) * lon_step)
            for row in range(rows)
            for col in range(cols)
        ]

    def to_dict(self):
        return {"west": self.west, "south": self.south, "east": self.east, "north": self.north}
