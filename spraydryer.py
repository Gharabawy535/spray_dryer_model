
from __future__ import annotations
import numpy as np
from params import SConstantParameters, SGridParameters
from streams import GasPhaseFlow, ParticlePhaseFlow
from solver import solve_cell

class SprayDryer:
    def __init__(self, Cp: SConstantParameters, Gp: SGridParameters):
        self.Cp = Cp
        self.Gp = Gp
        # Ensure tau and v_rel exist as C++ expects
        if self.Cp.geometry.tau is None:
            self.Cp.geometry.tau = np.ones((Gp.NumSizeClasses, Cp.geometry.NumElements), dtype=float)
        if self.Cp.geometry.v_rel is None:
            self.Cp.geometry.v_rel = np.ones((Gp.NumSizeClasses, Cp.geometry.NumElements), dtype=float)

    def run_steady(self, G0: GasPhaseFlow, P0: ParticlePhaseFlow):
        Cp, Gp = self.Cp, self.Gp
        results = []
        R_prev = None

        for el in range(Cp.geometry.NumElements):
            if R_prev is None:
                G_in = G0
                P_in = P0
            else:
                G_in = GasPhaseFlow(
                    mflow=R_prev.Mflow_V_out,
                    w_solv=R_prev.Mflow_V_solv / max(1e-30, R_prev.Mflow_V_out),
                    T=G0.T,
                    D_inner=float(Cp.geometry.D_i_el[el]),
                    P=Cp,
                )
                P_in = ParticlePhaseFlow(
                    m=float(np.sum(R_prev.Mflow_P)),
                    x=R_prev.Mflow_P / max(1e-30, np.sum(R_prev.Mflow_P)),
                    T=P0.T,
                    P=Cp,
                    G=Gp,
                )

            R_prev = solve_cell(G_in, P_in, el, Cp, Gp, init=R_prev)
            results.append(R_prev)

        return results
