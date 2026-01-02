
import numpy as np
from params import SConstantParameters, SGridParameters
from streams import GasPhaseFlow, ParticlePhaseFlow
from spraydryer import SprayDryer

def main():
    Cp = SConstantParameters()
    Cp.geometry.NumElements = 5
    Cp.geometry.h_el = np.ones(5) * 1.0
    Cp.geometry.D_i_el = np.ones(5) * 1.0
    Cp.geometry.D_o_el = np.ones(5) * 1.05
    Cp.geometry.Qflow_add_el = np.zeros(5)

    # droplet size classes (DISTR_SIZE)
    size_classes = np.linspace(20e-6, 180e-6, 10)
    # moisture classes (USER_DEFINED_04)
    solv_classes = np.linspace(0.0, 0.6, 8)

    Gp = SGridParameters(
        SizeClasses=size_classes,
        SolventClasses=solv_classes,
        rho_solv=Cp.material.rho_solv,
        rho_solid=Cp.material.rho_solid,
        w_solv_crit=Cp.material.w_solv_crit,
        w_solv_eq=Cp.material.w_solv_eq,
    )

    # tau and v_rel arrays (you should compute these like SprayDryer.cpp; here constant example)
    Cp.geometry.tau = np.ones((Gp.NumSizeClasses, Cp.geometry.NumElements)) * 1.0
    Cp.geometry.v_rel = np.ones((Gp.NumSizeClasses, Cp.geometry.NumElements)) * 1.0

    # inlet gas
    G0 = GasPhaseFlow(mflow=1.0, w_solv=0.02, T=450.0, D_inner=float(Cp.geometry.D_i_el[0]), P=Cp)

    # inlet particles: PSD in wettest solvent class (same as C++ inlet handling)
    x = np.zeros((Gp.NumSizeClasses, Gp.NumSolventClasses), dtype=float)
    x[:, -1] = 1.0 / Gp.NumSizeClasses
    x[0, 0] = 1e-6
    x /= x.sum()

    P0 = ParticlePhaseFlow(m=0.2, x=x, T=298.15, P=Cp, G=Gp)

    dryer = SprayDryer(Cp, Gp)
    res = dryer.run_steady(G0, P0)
    for r in res:
        print(f"El {r.ID}: resid={r.residuum:.3e}, it={r.Iter}, evap={np.sum(r.Mflow_P_evap):.3e} kg/s")

if __name__ == '__main__':
    main()
