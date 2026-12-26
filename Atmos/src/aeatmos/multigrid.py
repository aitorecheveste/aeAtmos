"""Geometric multigrid V-cycle used as the preconditioner of the slab pressure solve (MGPCG, McAdams et al. 2010).

The operator is the unscaled 7-point Laplacian of the slab: closed faces between fluid and solid or at the domain
sides, and an open (pressure 0) top. Coarse levels are re-discretised from the coarsened fluid mask; with
piecewise-constant prolongation the Galerkin operator is 4x the re-discretised one, hence the 1/4 in the restriction.
Pre- and post-smoothing use the same damped Jacobi sweeps, so the V-cycle is symmetric, as CG requires.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def _pad_open(mask: torch.Tensor, dim: int, high_open: bool) -> torch.Tensor:
    shape = list(mask.shape)
    shape[dim] = 1
    low = torch.zeros(shape, dtype=torch.bool, device=mask.device)
    high = torch.full(shape, high_open, dtype=torch.bool, device=mask.device)
    return torch.cat([low, mask, high], dim=dim)


@dataclass
class PoissonLevel:
    fluid: torch.Tensor
    face_x: torch.Tensor
    face_y: torch.Tensor
    face_z: torch.Tensor
    count: torch.Tensor
    inverse_diagonal: torch.Tensor

    @classmethod
    def from_fluid(cls, fluid: torch.Tensor, top_open: bool) -> PoissonLevel:
        padded_x = _pad_open(fluid, 2, False)
        padded_y = _pad_open(fluid, 0, top_open)
        padded_z = _pad_open(fluid, 1, False)
        face_x = padded_x[:, :, :-1] & padded_x[:, :, 1:]
        face_y = padded_y[:-1] & padded_y[1:]
        face_z = padded_z[:, :-1] & padded_z[:, 1:]
        count = (face_x[:, :, :-1].float() + face_x[:, :, 1:].float() + face_y[:-1].float() + face_y[1:].float()
                 + face_z[:, :-1].float() + face_z[:, 1:].float())
        inverse_diagonal = torch.where(fluid, 1.0 / count.clamp(min=1.0), torch.zeros_like(count))
        return cls(fluid, face_x, face_y, face_z, count, inverse_diagonal)

    def apply(self, pressure: torch.Tensor) -> torch.Tensor:
        # At a fluid centre a shared face is open iff the neighbour is fluid.
        # The outer pressure is zero, including above an open top (still in count).
        padded = torch.nn.functional.pad(pressure * self.fluid, (1, 1, 1, 1, 1, 1))
        neighbours = (
            padded[1:-1, 1:-1, :-2] + padded[1:-1, 1:-1, 2:]
            + padded[:-2, 1:-1, 1:-1] + padded[2:, 1:-1, 1:-1]
            + padded[1:-1, :-2, 1:-1] + padded[1:-1, 2:, 1:-1]
        )
        return torch.where(self.fluid, self.count * pressure - neighbours, torch.zeros_like(pressure))


def _blocks(field: torch.Tensor) -> torch.Tensor:
    size_y, size_z, size_x = field.shape
    padded = torch.nn.functional.pad(field, (0, size_x % 2, 0, size_z % 2, 0, size_y % 2))
    return padded.reshape(padded.shape[0] // 2, 2, padded.shape[1] // 2, 2, padded.shape[2] // 2, 2)


def restrict(field: torch.Tensor) -> torch.Tensor:
    return _blocks(field).sum(dim=(1, 3, 5)) * 0.25


def coarsen_mask(mask: torch.Tensor) -> torch.Tensor:
    return _blocks(mask.float()).amax(dim=(1, 3, 5)) > 0.0


def prolong(coarse: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    size_y, size_z, size_x = shape
    fine = coarse.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    return fine[:size_y, :size_z, :size_x]


class MultigridPreconditioner:
    def __init__(self, fluid: torch.Tensor, top_open: bool, sweeps: int = 2, coarse_sweeps: int = 30,
                 omega: float = 2.0 / 3.0, min_size: int = 3) -> None:
        self.levels = [PoissonLevel.from_fluid(fluid, top_open)]
        while min(self.levels[-1].fluid.shape) > min_size:
            self.levels.append(PoissonLevel.from_fluid(coarsen_mask(self.levels[-1].fluid), top_open))
        self.sweeps = sweeps
        self.coarse_sweeps = coarse_sweeps
        self.omega = omega

    def __call__(self, residual: torch.Tensor) -> torch.Tensor:
        return self._cycle(0, residual)

    def _smooth(self, level: PoissonLevel, solution: torch.Tensor, target: torch.Tensor, sweeps: int) -> torch.Tensor:
        for _ in range(sweeps):
            solution = solution + self.omega * level.inverse_diagonal * (target - level.apply(solution))
        return solution

    def _cycle(self, index: int, target: torch.Tensor) -> torch.Tensor:
        level = self.levels[index]
        coarsest = index == len(self.levels) - 1
        sweeps = self.coarse_sweeps if coarsest else self.sweeps
        solution = self._smooth(level, self.omega * level.inverse_diagonal * target, target, sweeps - 1)
        if coarsest:
            return solution
        coarse = self.levels[index + 1]
        coarse_target = torch.where(coarse.fluid, restrict(target - level.apply(solution)), 0.0)
        correction = self._cycle(index + 1, coarse_target)
        solution = solution + torch.where(level.fluid, prolong(correction, solution.shape), 0.0)
        return self._smooth(level, solution, target, sweeps)
