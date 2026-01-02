
from __future__ import annotations
import numpy as np
from params import SConstantParameters, SGridParameters, ModelResults
from streams import GasPhaseFlow, ParticlePhaseFlow, ParticlePhaseHoldup, WallElement

def GridMassFlows(mflow_evap: np.ndarray, Gp: SGridParameters) -> np.ndarray:
    # exact port of ModelEquations.h GridMassFlows
    NumSize = Gp.NumSizeClasses
    NumSolv = Gp.NumSolventClasses
    grid = np.zeros((NumSize, NumSolv), dtype=float)
    mflow_evap = np.asarray(mflow_evap, dtype=float)

    for i in range(NumSize):
        m_solid = float(Gp.m_P_single_solid[i])
        for j in range(1, NumSolv):
            m_ev = float(mflow_evap[i, j])
            if m_ev <= 0:
                continue
            m_send = float(Gp.m_P_single_solv[i, j])
            m_recv = float(Gp.m_P_single_solv[i, j - 1])
            denom = (m_send - m_recv)
            if denom <= 0:
                continue

            Nflow = m_ev / denom
            mflow_out = Nflow * (m_send + m_solid)
            mflow_in = mflow_out - m_ev

            grid[i, j] -= mflow_out
            grid[i, j - 1] += mflow_in
    return grid

def ModelIteration(G_in: GasPhaseFlow, P_in: ParticlePhaseFlow, temp: ModelResults, el_id: int,
                   Cp: SConstantParameters, Gp: SGridParameters, scale_MT: float = 1.0, scale_HT: float = 1.0) -> ModelResults:
    Qflow_add = float(Cp.geometry.Qflow_add_el[el_id])

    temp_Pflow_out = ParticlePhaseFlow(m=float(np.sum(temp.Mflow_P)),
                                       x=temp.Mflow_P / max(1e-30, np.sum(temp.Mflow_P)),
                                       T=P_in.T, P=Cp, G=Gp)
    temp_Gflow_out = GasPhaseFlow(mflow=float(temp.Mflow_V_out),
                                  w_solv=float(temp.Mflow_V_solv / max(1e-30, temp.Mflow_V_out)),
                                  T=G_in.T, D_inner=float(Cp.geometry.D_i_el[el_id]), P=Cp)
    temp_Pholdup = ParticlePhaseHoldup(temp_Pflow_out, el_id, Cp, Gp)
    temp_Wall = WallElement(el_id, Cp)

    temp_Qflow_GP = float(temp.Qflow_GP)
    temp_Qflow_GW = float(temp.Qflow_GW)

    temp_mflow_grid = GridMassFlows(temp.Mflow_P_evap, Gp)

    temp_mflow_P_evap = float(temp_Pholdup.Distribution.Sum(temp.Mflow_P_evap))
    temp_Hflow_P_evap = float(temp_Pholdup.EvaporationEnthalpyFlow(temp.Mflow_P_evap))

    update_mflow_P_evap = temp_Pholdup.EvaporationMassFlows(temp_Gflow_out, scale_HT)
    update_Qflow_PG = temp_Pholdup.HeatFlows(temp_Gflow_out, scale_HT)
    update_Qflow_GP = float(temp_Pholdup.Distribution.Sum(update_Qflow_PG))

    update_mflow_V_solv_out = G_in.w_solv * G_in.mflow + temp_mflow_P_evap
    update_mflow_V_out = G_in.w_gas * G_in.mflow + update_mflow_V_solv_out
    update_Hflow_V_out = G_in.Hflow + temp_Hflow_P_evap - temp_Qflow_GP - temp_Qflow_GW - Qflow_add

    update_Qflow_GW = float(temp_Wall.WallHeatFlow(temp_Gflow_out, scale_HT))

    update_mflow_P = P_in.x * P_in.m + temp_mflow_grid
    update_Hflow_P = P_in.H - temp_Hflow_P_evap + temp_Qflow_GP

    return ModelResults(
        Mflow_P=np.asarray(update_mflow_P, dtype=float),
        Mflow_P_evap=np.asarray(update_mflow_P_evap, dtype=float),
        Hflow_P=float(update_Hflow_P),
        Mflow_V_solv=float(update_mflow_V_solv_out),
        Mflow_V_out=float(update_mflow_V_out),
        Hflow_V=float(update_Hflow_V_out),
        Qflow_GP=float(update_Qflow_GP),
        Qflow_GW=float(update_Qflow_GW),
        ID=int(el_id), Iter=0, residuum=0.0
    )
