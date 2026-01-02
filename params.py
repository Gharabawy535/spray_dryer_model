
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

MATH_PI = float(np.pi)
MOLAR_GAS_CONSTANT = 8.31446261815324
STANDARD_ACCELERATION_OF_GRAVITY = 9.80665

class EGranule(Enum):
    None_ = 0
    Dry = 1
    Wet = 2
    Liquid = 3
    Pure = 4

class EModel2nd(Enum):
    None_ = 0
    NDC = 1
    Pore = 2
    CFD = 3

class ESmooth(Enum):
    None_ = 0
    MovingAverage = 1

class EOuterWall(Enum):
    Convection = 0
    ConstAlpha = 1

class EDiffusivity(Enum):
    Correlation = 0
    Const = 1

@dataclass
class Material:
    # Gas phase
    p: float = 101325.0
    # molar masses [kg/mol]
    MM_solv: float = 0.018015
    MM_gas: float = 0.02897

    # gas cp [J/kg/K]
    cp_solv_vap: float = 1850.0
    cp_gas: float = 1005.0
    # latent heat [J/kg]
    h_evap_solv: float = 2.26e6
    T_ref_gas: float = 298.15

    # viscosities [Pa*s]
    eta_solv: float = 1.0e-5
    eta_gas: float = 1.8e-5

    # thermal conductivities [W/m/K]
    lambda_solv: float = 0.025
    lambda_gas: float = 0.026

    # Particle phase
    rho_solv: float = 1000.0
    rho_solid: float = 1400.0

    cp_solv_liq: float = 4180.0
    cp_solid: float = 1400.0
    cp_gas_in_particle: float = 0.0
    T_ref_particle: float = 298.15

    # drying parameters (van Meel NDC)
    w_solv_crit: float = 0.2
    w_solv_eq: float = 0.02
    X_eq: float = 0.0
    k: float = 1.0
    rho_crit: float = 1400.0

    # holdup numerical threshold
    M_ij_min: float = 1e-12
    model_2nd_drying_stage: EModel2nd = EModel2nd.NDC

    # optional organic content (used in Dyssol; keep for completeness)
    X_organic: float = 0.0

@dataclass
class Misc:
    C_evap: float = 1.0
    C_heat: float = 1.0
    p: float = 101325.0
    T_amb: float = 293.15

    outer_wall: EOuterWall = EOuterWall.Convection
    alpha_W_o: float = 10.0

    diffusivity: EDiffusivity = EDiffusivity.Correlation
    D_vap: float = 2e-5  # if diffusivity == Const

@dataclass
class Geometry:
    NumElements: int = 10
    # per element arrays
    h_el: np.ndarray = field(default_factory=lambda: np.ones(10))
    D_i_el: np.ndarray = field(default_factory=lambda: np.ones(10))
    D_o_el: np.ndarray = field(default_factory=lambda: np.ones(10) * 1.05)
    t: float = 0.005
    Qflow_add_el: np.ndarray = field(default_factory=lambda: np.zeros(10))

    # computed arrays [NumSizeClasses, NumElements]
    tau: np.ndarray | None = None
    v_rel: np.ndarray | None = None

@dataclass
class SConstantParameters:
    material: Material = field(default_factory=Material)
    misc: Misc = field(default_factory=Misc)
    geometry: Geometry = field(default_factory=Geometry)
    lambda_W: float = 15.0  # wall conductivity

@dataclass
class SGridParameters:
    # Equivalent to C++ SGridParameters used by unit
    SizeClasses: np.ndarray        # mean diameters (DISTR_SIZE)
    SolventClasses: np.ndarray     # mean moisture/solvent mass fraction (USER_DEFINED_04)
    rho_solv: float
    rho_solid: float
    w_solv_crit: float
    w_solv_eq: float
    smoothing_options: ESmooth = ESmooth.None_

    NumSizeClasses: int = field(init=False)
    NumSolventClasses: int = field(init=False)

    # computed like C++
    m_P_single_solid: np.ndarray = field(init=False)  # [i]
    m_P_single_solv: np.ndarray = field(init=False)   # [i,j]
    d_P: np.ndarray = field(init=False)               # [i,j]
    V_P: np.ndarray = field(init=False)               # [i,j]
    rho_P: np.ndarray = field(init=False)             # [i,j]
    states: np.ndarray = field(init=False)            # [i,j] of EGranule

    def __post_init__(self):
        self.SizeClasses = np.asarray(self.SizeClasses, dtype=float)
        self.SolventClasses = np.asarray(self.SolventClasses, dtype=float)

        self.NumSizeClasses = int(self.SizeClasses.size)
        self.NumSolventClasses = int(self.SolventClasses.size)

        # Single solid mass is fixed from inlet (wettest) class like C++
        w_in = float(self.SolventClasses[self.NumSolventClasses - 1])
        if w_in >= 1.0:
            w_in = 0.999999999

        rho_in = 1.0 / (w_in / self.rho_solv + (1.0 - w_in) / self.rho_solid)
        V_in = MATH_PI / 6.0 * (self.SizeClasses ** 3)
        m_solid_single = V_in * rho_in * (1.0 - w_in)

        m_solv_single = np.zeros((self.NumSizeClasses, self.NumSolventClasses), dtype=float)
        for i in range(self.NumSizeClasses):
            for j in range(self.NumSolventClasses):
                wj = float(self.SolventClasses[j])
                if wj >= 1.0:
                    wj = 0.999999999
                m_solv_single[i, j] = m_solid_single[i] / (1.0 - wj) * wj

        self.m_P_single_solid = m_solid_single
        self.m_P_single_solv = m_solv_single

        # Derived per-class geometry/density and state
        self.d_P = np.zeros_like(m_solv_single)
        self.V_P = np.zeros_like(m_solv_single)
        self.rho_P = np.zeros_like(m_solv_single)
        self.states = np.empty((self.NumSizeClasses, self.NumSolventClasses), dtype=object)

        for i in range(self.NumSizeClasses):
            for j in range(self.NumSolventClasses):
                wj = float(self.SolventClasses[j])
                if wj >= 1.0:
                    wj = 0.999999999
                rho_ij = 1.0 / (wj / self.rho_solv + (1.0 - wj) / self.rho_solid)
                self.rho_P[i, j] = rho_ij
                m_tot = self.m_P_single_solid[i] + self.m_P_single_solv[i, j]
                V_ij = m_tot / rho_ij
                self.V_P[i, j] = V_ij
                self.d_P[i, j] = (6.0 * V_ij / MATH_PI) ** (1.0 / 3.0)

                if j == 0:
                    self.states[i, j] = EGranule.Dry
                elif wj > self.w_solv_crit:
                    self.states[i, j] = EGranule.Liquid
                else:
                    self.states[i, j] = EGranule.Wet

@dataclass
class ModelResults:
    # Particle side
    Mflow_P: np.ndarray
    Mflow_P_evap: np.ndarray
    Hflow_P: float

    # Gas side
    Mflow_V_solv: float
    Mflow_V_out: float
    Hflow_V: float

    # Heat
    Qflow_GP: float
    Qflow_GW: float

    # bookkeeping
    ID: int = 0
    Iter: int = 0
    residuum: float = 0.0
