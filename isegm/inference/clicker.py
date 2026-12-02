from dataclasses import dataclass


@dataclass(frozen=True)
class Click:
    is_positive: bool
    coords: tuple[int, int]
    indx: int

    @property
    def coords_and_indx(self):
        return (*self.coords, self.indx)
