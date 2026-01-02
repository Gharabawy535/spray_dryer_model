
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from params import SConstantParameters, SGridParameters, ModelResults
from streams import GasPhaseFlow, ParticlePhaseFlow
from model_equations import ModelIteration

def pack(R: ModelResults) -> np.ndarray:
    Mp = np.ravel(R.Mflow_P)
    Me = np.ravel(R.Mflow_P_evap)
    tail = np.array([R.Hflow_P, R.Mflow_V_solv, R.Mflow_V_out, R.Hflow_V, R.Qflow_GP, R.Qflow_GW], dtype=float)
    return np.concatenate([Mp, Me, tail])

def unpack(z: np.ndarray, nD: int, nW: int, el_id: int) -> ModelResults:
    n = nD * nW
    Mp = z[:n].reshape((nD, nW))
    Me = z[n:2*n].reshape((nD, nW))
    tail = z[2*n:]
    return ModelResults(
        Mflow_P=Mp,
        Mflow_P_evap=Me,
        Hflow_P=float(tail[0]),
        Mflow_V_solv=float(tail[1]),
        Mflow_V_out=float(tail[2]),
        Hflow_V=float(tail[3]),
        Qflow_GP=float(tail[4]),
        Qflow_GW=float(tail[5]),
        ID=int(el_id),
    )

def solve_cell(G_in: GasPhaseFlow, P_in: ParticlePhaseFlow, el_id: int, Cp: SConstantParameters, Gp: SGridParameters,
               init: ModelResults | None = None) -> ModelResults:
    nD, nW = Gp.NumSizeClasses, Gp.NumSolventClasses
    n = nD * nW

    if init is None:
        Mflow_P0 = P_in.x * P_in.m
        Mflow_ev0 = np.zeros((nD, nW), dtype=float)
        init = ModelResults(
            Mflow_P=Mflow_P0,
            Mflow_P_evap=Mflow_ev0,
            Hflow_P=float(P_in.H),
            Mflow_V_solv=float(G_in.w_solv * G_in.mflow),
            Mflow_V_out=float(G_in.mflow),
            Hflow_V=float(G_in.Hflow),
            Qflow_GP=0.0,
            Qflow_GW=0.0,
            ID=int(el_id),
        )

    z0 = pack(init)

    lb = np.full_like(z0, -np.inf)
    ub = np.full_like(z0, np.inf)
    lb[:2*n] = 0.0
    lb[2*n + 2] = 1e-12  # Mflow_V_out

    def residual(z):
        temp = unpack(z, nD, nW, el_id)
        upd = ModelIteration(G_in, P_in, temp, el_id, Cp, Gp, 1.0, 1.0)
        return pack(upd) - z

    sol = least_squares(residual, z0, bounds=(lb, ub), max_nfev=400)
    R = unpack(sol.x, nD, nW, el_id)
    R.Iter = int(sol.nfev)
    R.residuum = float(np.linalg.norm(sol.fun))
    return R
