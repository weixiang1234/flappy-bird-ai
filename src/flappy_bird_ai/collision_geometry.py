"""Shared square-bird/rectangular-pipe geometry; touching is collision."""

from collections.abc import Iterable


def boundary_clearances(y: float, half_size: float, height: float) -> tuple[float, float]:
    return y-half_size, height-(y+half_size)


def pipe_clearances(y: float, bird_x: float, half_size: float, pipe_x: float,
                    pipe_width: float, gap_center: float, gap_size: float) -> tuple[float, float] | None:
    if pipe_x <= bird_x+half_size and pipe_x+pipe_width >= bird_x-half_size:
        return (y-half_size)-(gap_center-gap_size/2), (gap_center+gap_size/2)-(y+half_size)
    return None


def collision_reason(y: float, bird_x: float, half_size: float, height: float,
                     pipes: Iterable[tuple[float, float]], pipe_width: float, gap_size: float) -> str | None:
    upper, lower = boundary_clearances(y, half_size, height)
    if upper <= 0:
        return 'upper_boundary'
    if lower <= 0:
        return 'lower_boundary'
    for x, center in pipes:
        clearances = pipe_clearances(y, bird_x, half_size, x, pipe_width, center, gap_size)
        if clearances is not None:
            if clearances[0] <= 0:
                return 'upper_pipe'
            if clearances[1] <= 0:
                return 'lower_pipe'
    return None
