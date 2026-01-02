
from __future__ import annotations
import numpy as np
from params import MOLAR_GAS_CONSTANT, SConstantParameters

def CalcSpecificEnthalpy(T, x1, cp1, h01, x2, cp2, h02, cp3, h03, T0):
    x3 = 1.0 - x1 - x2
    dh1 = cp1 * (T - T0) + h01
    dh2 = cp2 * (T - T0) + h02
    dh3 = cp3 * (T - T0) + h03
    return x1 * dh1 + x2 * dh2 + x3 * dh3

def CalcTemperature(h, x1, cp1, h01, x2, cp2, h02, cp3, h03, T0):
    x3 = 1.0 - x1 - x2
    nom = h - x1 * (h01 - cp1 * T0) - x2 * (h02 - cp2 * T0) - x3 * (h03 - cp3 * T0)
    denom = x1 * cp1 + x2 * cp2 + x3 * cp3
    return nom / denom if denom != 0 else 0.0

class GasProperties:
    def __init__(self, P: SConstantParameters):
        self.P = P

    def SolventSaturationPressure(self, T):
        if T < 273.15:
            return 0.0
        # Stull 1947 constants in C++ header
        A, B, C = 4.6543, 1435.264, -64.848
        return (10 ** (A - (B / (T + C)))) * 100000.0

    def RelativeHumidity(self, T, w_solv):
        MM_gas = self.P.material.MM_gas
        MM_solv = self.P.material.MM_solv
        x_solv = (w_solv / MM_solv) / ((w_solv / MM_solv) + ((1.0 - w_solv) / MM_gas))
        p_solv = x_solv * self.P.material.p
        p_sat = self.SolventSaturationPressure(T)
        return p_solv / p_sat if p_sat > 0 else 0.0

    def SpecificEnthalpy(self, T, w_solv):
        dh0 = self.P.material.h_evap_solv
        return CalcSpecificEnthalpy(
            T, w_solv, self.P.material.cp_solv_vap, dh0,
            (1.0 - w_solv), self.P.material.cp_gas, 0.0,
            0.0, 0.0, self.P.material.T_ref_gas
        )

    def Temperature(self, h, w_solv):
        dh0 = self.P.material.h_evap_solv
        return CalcTemperature(
            h, w_solv, self.P.material.cp_solv_vap, dh0,
            (1.0 - w_solv), self.P.material.cp_gas, 0.0,
            0.0, 0.0, self.P.material.T_ref_gas
        )

    def Density(self, T, p, w_solv):
        MM = 1.0 / (w_solv / self.P.material.MM_solv + (1.0 - w_solv) / self.P.material.MM_gas)
        return p * MM / (MOLAR_GAS_CONSTANT * T) if T > 0 else 0.0

    def SolventDiffusion(self, T):
        if self.P.misc.diffusivity.name == "Const":
            return self.P.misc.D_vap
        A, B, C, D = 0.211e-4, 0.0, 273.15, 1.94
        return A * ((T + B) / C) ** D

    def Prandtl(self, T, p, w_solv):
        w_gas = 1.0 - w_solv
        cp = w_solv * self.P.material.cp_solv_vap + w_gas * self.P.material.cp_gas
        eta = w_solv * self.P.material.eta_solv + w_gas * self.P.material.eta_gas
        lam = w_solv * self.P.material.lambda_solv + w_gas * self.P.material.lambda_gas
        return (cp * eta) / lam if lam > 0 else 0.0

    def Schmidt(self, T, p, w_solv):
        w_gas = 1.0 - w_solv
        eta = w_solv * self.P.material.eta_solv + w_gas * self.P.material.eta_gas
        rho = self.Density(T, p, 0.0)
        D = self.SolventDiffusion(T)
        return eta / (D * rho) if (D > 0 and rho > 0) else 0.0

    def Reynolds(self, T, p, D_char, v, w_solv):
        w_gas = 1.0 - w_solv
        eta = w_solv * self.P.material.eta_solv + w_gas * self.P.material.eta_gas
        rho = self.Density(T, p, w_solv)
        return (D_char * v * rho) / eta if eta > 0 else 0.0

    def Nusselt(self, T, p, D_char, v, w_solv):
        Re = self.Reynolds(T, p, D_char, v, w_solv)
        Pr = self.Prandtl(T, p, w_solv)
        if Re <= 0 or Pr <= 0:
            return 0.0
        return 2.0 + 0.6 * (Re ** 0.5) * (Pr ** (1.0 / 3.0))

    def Sherwood(self, T, p, D_char, v, w_solv):
        Re = self.Reynolds(T, p, D_char, v, w_solv)
        Sc = self.Schmidt(T, p, w_solv)
        if Re <= 0 or Sc <= 0:
            return 0.0
        return 2.0 + 0.6 * (Re ** 0.5) * (Sc ** (1.0 / 3.0))

    def SolventSaturationConcentration(self, T, p):
        # simplified branch; header has extended behavior above 373.15; add that here
        if T < 0:
            return 0.0
        T_max = 373.15
        if T > T_max:
            T1 = T_max + 0.2
            ps1 = self.SolventSaturationPressure(T1)
            rho1 = self.Density(T1, p, 0.0)
            Y1 = self.P.material.MM_solv / self.P.material.MM_gas * ps1 / (p - ps1) * rho1

            T0 = T_max
            ps0 = self.SolventSaturationPressure(T0)
            rho0 = self.Density(T0, p, 0.0)
            Y0 = self.P.material.MM_solv / self.P.material.MM_gas * ps0 / (p - ps0) * rho0

            T = min(T, 378.15)
            return Y0 + (Y1 - Y0) * (T - T_max)

        ps = self.SolventSaturationPressure(T)
        if ps <= 0 or ps >= p:
            return 0.0
        rho = self.Density(T, p, 0.0)
        return self.P.material.MM_solv / self.P.material.MM_gas * ps / (p - ps) * rho

    def SolventConcentration(self, T, p, w_solv):
        w_solv = min(max(w_solv, 0.0), 0.999999999)
        rho_gas = self.Density(T, p, 0.0)
        return (w_solv / (1.0 - w_solv)) * rho_gas

    def Alpha(self, T, p, D_char, v, w_solv):
        if D_char <= 0:
            return 0.0
        Nu = self.Nusselt(T, p, D_char, v, w_solv)
        w_gas = 1.0 - w_solv
        lam = w_solv * self.P.material.lambda_solv + w_gas * self.P.material.lambda_gas
        return Nu * lam / D_char

    def Beta(self, T, p, D_char, v, w_solv):
        if D_char <= 0:
            return 0.0
        Sh = self.Sherwood(T, p, D_char, v, w_solv)
        D = self.SolventDiffusion(T)
        return Sh * D / D_char

class ParticleProperties:
    def __init__(self, P: SConstantParameters):
        self.P = P

    def HeatCapacity(self, w_solv):
        return w_solv * self.P.material.cp_solv_liq + (1.0 - w_solv) * self.P.material.cp_solid

    def SpecificEnthalpy(self, T, w_solv):
        return CalcSpecificEnthalpy(
            T, w_solv, self.P.material.cp_solv_liq, 0.0,
            (1.0 - w_solv), self.P.material.cp_solid, 0.0,
            self.P.material.cp_gas_in_particle, 0.0, self.P.material.T_ref_particle
        )

    def Temperature(self, h, w_solv):
        return CalcTemperature(
            h, w_solv, self.P.material.cp_solv_liq, 0.0,
            (1.0 - w_solv), self.P.material.cp_solid, 0.0,
            self.P.material.cp_gas_in_particle, 0.0, self.P.material.T_ref_particle
        )

    def NormalizedDryingCurve(self, w_solv):
        dk = self.P.material.k
        X_cr = self.P.material.w_solv_crit / (1.0 - self.P.material.w_solv_crit)
        X_eq = self.P.material.X_eq
        X = w_solv / (1.0 - w_solv)

        if X >= X_cr:
            return 1.0
        if dk == 0:
            return 0.0
        if X <= X_eq:
            return 0.0

        eta = (X - X_eq) / (X_cr - X_eq)
        return dk * eta / (1.0 + eta * (dk - 1.0))
