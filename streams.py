
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from params import (
    MATH_PI, STANDARD_ACCELERATION_OF_GRAVITY,
    SConstantParameters, SGridParameters,
    EGranule, EModel2nd, EOuterWall
)
from props import GasProperties, ParticleProperties
from grids import clamp01, DistributionProperties

@dataclass
class ParticlePhaseFlow:
    m: float
    x: np.ndarray
    T: float
    P: SConstantParameters
    G: SGridParameters

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        self.Properties = ParticleProperties(self.P)
        self.Distribution = DistributionProperties(self.G)

        # normalize like C++ constructor (negative to 0 then normalize)
        self.x = np.maximum(self.x, 0.0)
        s = float(np.sum(self.x))
        if s > 0:
            self.x = self.x / s
        self.w_solv = self.Distribution.MeanOverallSolvMassFraction(self.x)
        self.w_solid = 1.0 - self.w_solv
        self.h = self.Properties.SpecificEnthalpy(self.T, clamp01(self.w_solv))
        self.H = self.m * self.h

    def Cp(self) -> float:
        return self.Properties.HeatCapacity(self.w_solv)

    def D10(self) -> float: return self.Distribution.D10(self.x)
    def D50(self) -> float: return self.Distribution.D50(self.x)
    def D90(self) -> float: return self.Distribution.D90(self.x)

@dataclass
class GasPhaseFlow:
    mflow: float
    w_solv: float
    T: float
    D_inner: float
    P: SConstantParameters

    def __post_init__(self):
        self.Properties = GasProperties(self.P)
        self.p = self.P.misc.p
        self.w_solv = clamp01(self.w_solv)
        self.w_gas = 1.0 - self.w_solv

        self.h = self.Properties.SpecificEnthalpy(self.T, self.w_solv)
        self.Hflow = self.mflow * self.h

        self.rho = self.Properties.Density(self.T, self.p, self.w_solv)
        self.Y_solv = self.Properties.SolventConcentration(self.T, self.p, self.w_solv)
        A = MATH_PI / 4.0 * self.D_inner * self.D_inner
        self.v = self.mflow / (self.rho * A) if (self.rho > 0 and A > 0) else 0.0
        self.phi = self.Properties.RelativeHumidity(self.T, self.w_solv)

    def Alpha(self, T, d, v): return self.Properties.Alpha(T, self.p, d, v, self.w_solv)
    def Beta(self, T, d, v): return self.Properties.Beta(T, self.p, d, v, self.w_solv)
    def SolventSaturationConcentration(self, T): return self.Properties.SolventSaturationConcentration(T, self.p)

class ParticlePhaseHoldup:
    def __init__(self, Pflow: ParticlePhaseFlow, el_id: int, P: SConstantParameters, G: SGridParameters):
        self.P = P
        self.G = G
        self.id = el_id
        self.Properties = ParticleProperties(P)
        self.GProperties = GasProperties(P)
        self.Distribution = DistributionProperties(G)

        x = np.asarray(Pflow.x, dtype=float)
        self.x = x
        self.T = float(Pflow.T)

        tau = np.asarray(P.geometry.tau, dtype=float)  # [i][el]
        M_ij_min = P.material.M_ij_min

        self.N = np.zeros_like(x)
        self.A = np.zeros_like(x)
        self.m = 0.0

        for i in range(G.NumSizeClasses):
            tau_i = float(tau[i, el_id])
            for j in range(G.NumSolventClasses):
                M_ij = x[i, j] * Pflow.m * tau_i
                if M_ij > M_ij_min:
                    N_ij = M_ij / (G.rho_P[i, j] * G.V_P[i, j])
                else:
                    N_ij = 0.0
                self.N[i, j] = N_ij
                self.A[i, j] = N_ij * MATH_PI * (G.d_P[i, j] ** 2)
                self.m += M_ij

    def EvaporationMassFlowNDCModel(self, Gflow: GasPhaseFlow, d, A, w_solv, v_rel):
        beta = Gflow.Beta(self.T, d, v_rel)
        Y_sat = Gflow.SolventSaturationConcentration(self.T)
        nu = self.Properties.NormalizedDryingCurve(w_solv)
        return nu * beta * A * (Y_sat - Gflow.Y_solv) if (Y_sat - Gflow.Y_solv) > 0 else 0.0

    def EvaporationMassFlows(self, Gflow: GasPhaseFlow, scale: float = 1.0) -> np.ndarray:
        v_rel = np.asarray(self.P.geometry.v_rel, dtype=float)  # [i][el]
        C_evap = self.P.misc.C_evap
        model2 = self.P.material.model_2nd_drying_stage

        mflow_evap = np.zeros((self.G.NumSizeClasses, self.G.NumSolventClasses), dtype=float)

        for i in range(self.G.NumSizeClasses):
            vrel = float(v_rel[i, self.id])
            for j in range(self.G.NumSolventClasses):
                A_ij = self.A[i, j]
                if A_ij <= 1e-18:
                    continue

                d_ij = self.G.d_P[i, j]
                wj = float(self.G.SolventClasses[j])
                state = self.G.states[i, j]

                if state in (EGranule.Pure, EGranule.Liquid):
                    beta = Gflow.Beta(self.T, d_ij, vrel)
                    Ysat = Gflow.SolventSaturationConcentration(self.T)
                    val = beta * A_ij * (Ysat - Gflow.Y_solv) if (Ysat - Gflow.Y_solv) > 0 else 0.0

                elif state == EGranule.Wet:
                    if model2 == EModel2nd.NDC:
                        val = self.EvaporationMassFlowNDCModel(Gflow, d_ij, A_ij, wj, vrel)
                    else:
                        beta = Gflow.Beta(self.T, d_ij, vrel)
                        Ysat = Gflow.SolventSaturationConcentration(self.T)
                        val = beta * A_ij * (Ysat - Gflow.Y_solv) if (Ysat - Gflow.Y_solv) > 0 else 0.0
                else:
                    val = 0.0

                mflow_evap[i, j] = max(0.0, C_evap * scale * val)

        return mflow_evap

    def HeatFlows(self, Gflow: GasPhaseFlow, scale: float = 1.0) -> np.ndarray:
        v_rel = np.asarray(self.P.geometry.v_rel, dtype=float)
        C_heat = self.P.misc.C_heat

        Q = np.zeros((self.G.NumSizeClasses, self.G.NumSolventClasses), dtype=float)
        for i in range(self.G.NumSizeClasses):
            vrel = float(v_rel[i, self.id])
            for j in range(self.G.NumSolventClasses):
                A_ij = self.A[i, j]
                alpha = max(Gflow.Alpha(self.T, self.G.d_P[i, j], vrel), 0.0)
                Q[i, j] = C_heat * scale * A_ij * alpha * (Gflow.T - self.T)
        return Q

    def EvaporationEnthalpyFlow(self, mflow_evap_2d: np.ndarray) -> float:
        m = float(np.sum(mflow_evap_2d))
        return m * self.GProperties.SpecificEnthalpy(self.T, 1.0)

class WallElement:
    def __init__(self, el_id: int, P: SConstantParameters):
        self.P = P
        self.ID = el_id
        self.D_i = float(P.geometry.D_i_el[el_id])
        self.D_o = float(P.geometry.D_o_el[el_id])
        self.H = float(P.geometry.h_el[el_id])
        self.t = float(P.geometry.t)
        self.lambda_W = float(P.lambda_W)
        self.T_amb = float(P.misc.T_amb)

    def Rayleigh(self, T1, T2, L):
        if T2 == 0:
            return 0.0
        eta_amb = 18.21e-6
        rho_amb = 1.149
        nu = eta_amb / rho_amb
        kappa = 2.3e-5
        beta = 1.0 / T2
        return STANDARD_ACCELERATION_OF_GRAVITY * (L**3) * beta * abs(T1 - T2) / (nu * kappa)

    def ResistanceInnerWall(self, Gflow: GasPhaseFlow):
        Re = Gflow.Properties.Reynolds(Gflow.T, Gflow.p, self.D_i, Gflow.v, Gflow.w_solv)
        Pr = Gflow.Properties.Prandtl(Gflow.T, Gflow.p, Gflow.w_solv)
        if Re <= 0 or Pr <= 0:
            return 1e30
        Zeta = (1.8 * np.log10(Re) - 1.5) ** -2
        Nu = (Re * Pr * Zeta / 8.0) / (1 + 12.7 * np.sqrt(Zeta / 8.0) * ((Pr ** (2/3)) - 1)) * (1 + (self.D_i / self.H) ** (2/3))
        w_gas = 1.0 - Gflow.w_solv
        lam = Gflow.w_solv * self.P.material.lambda_solv + w_gas * self.P.material.lambda_gas
        alpha_i = Nu * lam / self.D_i
        return 1.0 / (alpha_i * self.D_i)

    def ResistanceMiddleWall(self):
        return np.log(self.D_o / self.D_i) / (self.lambda_W * 2.0)

    def HeatTransferOuterWall(self):
        if self.P.misc.outer_wall.name == "ConstAlpha":
            return self.P.misc.alpha_W_o

        lambda_amb = 25.87e-3
        Pr_amb = 0.7081
        T_W_o = self.T_amb
        Ra = self.Rayleigh(T_W_o, self.T_amb, self.H)
        f1 = (1 + (0.492 / Pr_amb) ** (9/16)) ** (-16/9)
        Nu_slab = (0.825 + 0.387 * (Ra * f1) ** (1/6)) ** 2
        Nu = Nu_slab + 0.435 * self.H / self.D_o
        return Nu * lambda_amb / self.H

    def ResistanceOuterWall(self):
        alpha_o = self.HeatTransferOuterWall()
        return 1.0 / (alpha_o * self.D_o)

    def ResistanceTotalWall(self, Gflow: GasPhaseFlow):
        return self.ResistanceInnerWall(Gflow) + self.ResistanceMiddleWall() + self.ResistanceOuterWall()

    def WallHeatFlowGuess(self, Gflow: GasPhaseFlow):
        R = self.ResistanceTotalWall(Gflow)
        return self.P.misc.C_heat * np.pi * self.H * (Gflow.T - self.T_amb) / R

    def WallHeatFlow(self, Gflow: GasPhaseFlow, scale: float = 1.0):
        return scale * self.WallHeatFlowGuess(Gflow)
