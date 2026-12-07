"""
Structural Organization and Section-by-Section Revision Guide for Pseudo-3-stage.py
=================================================================================

This is a companion framework for the original draft, not a simulator with all
physical corrections completed. It can be imported and can print the phase order;
unimplemented physics modules explicitly raise NotImplementedError.
Keep the original draft's two solvers for reference; do not connect both to the
production execution path.

Established model boundaries
----------------------------
* One ideal high-voltage bus V_bus and three flying capacitors C1/C2/C3.
* This is a candidate circuit supplied by a high-voltage bus, not the paper's
  boost architecture powered by a single low-voltage input.
* The ideal cycle freezes x during electrical phases. The isolated MNA
  cycle integrates motion during precharge, isolated travel and return.
* The ideal return uses zero voltage. The isolated MNA grounded control
  keeps S0 closed. Optional spring recovery partially unloads, isolates,
  collects into the parallel flying bank, then grounds the remainder.
* Execute startup outside the cycle. Each cycle's reset is a real circuit action
  and must be included in the energy accounting.
* Keep capacitor positive-terminal labels fixed; q_g=C_load(x)*Vg, so positive
  output voltage corresponds to positive q_g.

Priority issues in the original draft
------------------------------------
1. Missing data definitions/imports: State, Topology, build_topology, and charge
   dictionary conversion helpers.
2. Two cycle entry points coexist; the appended functions using self are outside
   the class and have not become instance methods.
3. RCNetwork._components unions the positive source terminal with ground;
   a voltage source must instead impose a voltage constraint.
4. The old _build_net p/n orientation conflicts with the positive-voltage
   interpretation of q/C; terminal polarity must be consistent.
5. The appended electrical_step fully equalizes charges first, then computes
   only the source-branch transient; this is not a complete finite-RC model.
6. With i_out=(vp-vn-V)/R in that transient function, C*dv/dt must use -i_out.
7. Significant negative E_RC/E_disp values must not be hidden by max(..., 0).
8. The old summary and new assess still use open-capacitance normalization and
   raw source energy.
9. External work is missing from the complete energy accounting; the old
   zero-voltage return function internally fixes Fext=0.
10. The old run_cycle includes startup, omits forward damping and return impact,
    and can return valid even when returned=False.

Suggested implementation order
------------------------------
Data structures -> connection table -> fully settled solver -> fixed-capacitance
electrical cycle -> energy checks -> mechanical adapter -> complete cycle
-> finite R_on/t_on -> multiple cycles and parameter sweeps.

The fully settled model can use charge conservation to determine the final state
and energy differences to calculate total equalization loss; it does not provide
RC waveforms. The finite_rc model must explicitly retain on-resistances and
integrate all branches. At duration=0, no dissipative charge transfer may occur.
The two models share an interface but must not be mixed without explanation.

Numerical tolerance convention (finite_rc)
------------------------------------------
The integrator state is [q_1..q_m (C); E_R (J) per branch; E_src (J)]. A single
scalar atol therefore cannot be dimensionally correct. elec_atol is now a
*relative* full-scale tolerance: atol_q = elec_atol*q_scale in coulombs and
atol_E = elec_atol*E_scale in joules, with q_scale/E_scale derived from the
topology and entry state. The old scalar 1e-6 was 1000x the charge signal in a
1 nF/22 V design while being only 1e-4 of the energy signal; it corrupted E_R
(up to 4% in T3) even though q had settled and looked exact.

Single-phase acceptance contract
--------------------------------
Long-time q convergence alone is not sufficient. `_phase_vs_settled` now
requires all three of:
  q_ok       : final charges equal the settled equilibrium;
  energy_ok  : E_src - ΔU_store - E_R = 0, normalized by the network's stored
               energy scale (not by |E_bus|, which is zero in source-free
               phases);
  transfer_ok: finite_rc transfer_complete is True (not False/None).
T10 adds multi-point finite-time analytic checks (0.1τ..30τ) so a machine-precision
equilibrium cannot hide a transient/heat error; T11 checks the negative-source
work path of reset.  The initial-value MNA is row-equilibrated as well, so its
current rows [A] and voltage rows [V] no longer share one residual norm.

Completion and ranking scopes
-----------------------------
`_compute_transfer_fraction` treats "started already settled" as a 0/0 case;
completion there is judged from the ENDPOINT, not from the entry state
(T15 is the regression counterexample).

`assess_flyingcap_cycle(..., acceptance_mode=...)` has two explicit scopes:
  'equilibrated'   (default): L2 is a hard gate.  Strict phases must be
                   transfer-complete, and GCA V_g is read at the END of the
                   gca_ground/gca_ground_topup phase.  Failure gives
                   classification='equilibrium_incomplete', rank_eligible=False,
                   saving=NaN.
  'finite_transfer': base state/energy validity only; L2 is reported but not
                   gated.  Such cycles may be ranked with rank_scope tagged
                   'finite_transfer', so they are never mixed with fully
                   equilibrated cycles.
Both scopes report layer_1..5; the gate is explicit, not implicit.

Parasitic / switch interface
-----------------------------
`ParasiticConfig` separates load-to-ground, floating-node M1/M2, and
switch-terminal capacitances.  Every C (and R_parasitic) defaults to exactly
0; zero-C entries remain as node/recovery metadata but are not inserted into
the electrical network.  C>0 load/floating parasitics become explicit RC
branches with their own plate and series R (otherwise their individual charge
is underdetermined); switch parasitics are placed across the actual closed
branch terminals.  `Topology.parasitics` and `Topology.switches` expose the
per-phase mapping.  Disconnected parasitics keep their charge in State
q_extra/C_extra and reconnect when the phase includes their node again.

This draft does not establish the candidate circuit's PRF or optimal C_F.
Defaults such as 100 nF are inherited from the original draft.
"""

from __future__ import annotations
# Limit tiny dense circuit solves to one BLAS thread in the command-line run.
# P3_BLAS_THREADS overrides this default for other workloads.
if __name__ == "__main__":
    import os
    for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                             "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_thread_variable] = os.environ.get("P3_BLAS_THREADS", "1")

import numpy as np
from dataclasses import dataclass, field, replace
from typing import NamedTuple


# 1. Parameters, states, and results: define these before functions that use them.
# The original draft did not import namedtuple/dataclass or define State.
# Retain the _replace() interface to simplify migration of existing state updates.

class State(NamedTuple):
    x: float = 0.0
    xdot: float = 0.0
    q_g: float = 0.0
    q_1: float = 0.0
    q_2: float = 0.0
    q_3: float = 0.0
    # Generic capacitor block: (name, charge) for every capacitor that is not
    # one of the four legacy names C1/C2/C3/Cg.  A parasitic capacitor keeps
    # its own name and charge history across phases; it is never folded into
    # C_load or merged with another capacitor.
    q_extra: tuple[tuple[str, float], ...] = ()
    # (name, capacitance) for the extra capacitors.  C is a parameter, but
    # carrying it in the state makes the state self-describing for energy
    # accounting after a capacitor leaves the connected topology.
    C_extra: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class ParasiticConfig:
    """Interface placeholders for parasitics.  Every default is exactly 0.

    The fields are deliberately separated by physical role:
      * load_to_ground: capacitance from the moving load node H to GND;
      * floating_node: capacitance from intermediate flying nodes M1/M2 to GND;
      * switch: capacitance across a closed switch/resistor branch.

    Zero means "not populated yet".  A zero-C spec is kept in the topology
    metadata (name/nodes/recovery path) but omitted from the electrical
    network, so the existing zero-parasitic results are unchanged.
    """
    # Permanent GCA shunt in switch MNA (G-L), absolute farads. Its charge is
    # Cpar_load_gnd in State.q_extra; it is not included in the moving Cg.
    C_load_to_ground: float = 0.0
    C_floating_M1: float = 0.0
    C_floating_M2: float = 0.0
    C_switch_bus: float = 0.0
    C_switch_C1: float = 0.0
    C_switch_C2: float = 0.0
    C_switch_C3: float = 0.0
    C_switch_gca: float = 0.0
    # Series resistance for legacy q-DAE load/floating parasitics only. A
    # switch-MNA C_load_to_ground is directly parallel and ignores this R.
    # Legacy C>0 requires R>0 to define its independent branch current.
    R_parasitic: float = 0.0


@dataclass(frozen=True)
class ParasiticSpec:
    """One named parasitic capacitor in a concrete phase.

    kind: 'load_to_ground' | 'floating_node' | 'switch'
    node_p/node_n are actual node names for this phase.  A switch parasitic
    also names its branch in ``switch``; ``recovery`` records where its charge
    can return/discharge (or 'retain' when the phase leaves it isolated).
    """
    name: str
    kind: str
    C: float
    node_p: str
    node_n: str
    switch: str = ""
    recovery: str = ""
    series_node: str = ""
    series_R: float = 0.0


@dataclass(frozen=True)
class SwitchSpec:
    """Actual closed switch branch for a phase (terminal mapping + R)."""
    name: str
    node_p: str
    node_n: str
    phase: str
    closed: bool = True
    R: float = 0.0


@dataclass(frozen=True)
class TopologyConfig:
    V_bus: float = 100.0
    C1: float = 100e-9
    C2: float = 100e-9
    C3: float = 100e-9
    R_on: float = 1e3
    R_bus: float = 10.0
    t_on: float = 1e-5
    t_precharge_1: float | None = None
    t_precharge_2: float | None = None
    t_precharge_3: float | None = None
    T_pullin: float = 1e-3
    T_return: float = 1e-3
    Fext: float = 0.0  # Backward-compatible forward-load fallback [N].
    electrical_model: str = "settled"
    R1: float = 1e3      # series R on C1
    R2: float = 1e3      # series R on C2
    R3: float = 1e3      # series R on C3
    R_g: float = 1e3     # series R on GCA branch
    elec_rtol: float = 1e-9
    # elec_atol is DIMENSIONLESS.  It is applied to the same dimensionless
    # full-scale fraction for both state families:
    #     atol_q = elec_atol * q_scale          [C]
    #     atol_E = elec_atol * E_scale          [J]
    # q_scale/E_scale are derived from the actual topology and entry state
    # (see _finite_rc_state_scales).  A single SI number cannot be an absolute
    # tolerance for both coulombs and joules: with C_F=1 nF and V_bus=22.2 V,
    # q~1e-9 C and E~1e-10 J, so the old scalar 1e-6 was 1000x the charge
    # signal while remaining 1e-4 of the energy signal.  The dimensionless
    # value 1e-9 means "1 ppb of full scale" for every component.
    # Practical range: 1e-12..1e-6; values below 1e-13 are rejected because
    # they request accuracy at double-precision roundoff and can stall Radau.
    elec_atol: float = 1e-9
    elec_max_step: float = 1e-9
    transfer_tol: float = 1e-6
    # All parasitic placeholders default to 0; see ParasiticConfig.
    parasitics: ParasiticConfig = field(default_factory=ParasiticConfig)
    # Switch-level model (opt-in): the physical S1..S6,SB,SG,S0 netlist from
    # the group table.  R_on/R_off sit at the switch contacts and replace the
    # equivalent series resistances that _add_series_RC adds in the legacy
    # topology. All contacts use the same switch capacitance for a given C_F.
    topology_model: str = "legacy"       # "legacy" | "switches"
    R_on_switch: float = 1e4             # ON resistance [ohm]
    R_off_switch: float = 1e10           # OFF leakage resistance [ohm]
    # Absolute per-contact switch parasitic capacitance [F].
    # 1 pF is the current group default.  Set None to fall back to
    # switch_C_frac * C1 (the old 5%-of-C_F scaling).
    C_switch: float | None = 0.5e-12
    switch_C_frac: float = 0.05
    # Only used by the switch-level q-DAE fallback to resolve capacitor
    # branch currents. The MNA topology has no such resistor.
    R_switch_cap_series: float = 1.0
    # Wait IVP step limit for q-DAE. MNA propagates each phase analytically.
    wait_elec_max_step: float = 1e-5
    # In settled mode, t_on is only a scheduling assumption, not verified settling time.
    # Only in finite_rc mode do all branch resistances and duration determine final charges.
    # Map R_bus and R_on to their physical switches explicitly in build_topology.
    switch_motion_method: str = "LSODA"  # "LSODA" | "Radau"
    switch_solver: str = "mna"           # "mna" | "qdae" (switches only)
    # Integrate the switch network and actuator during pull-in.
    coupled_pullin: bool = False
    # Phase-table options: execution and completeness both read cycle_phases.
    include_reset: bool = True
    hold_parallel_in_idle: bool = False
    # Optional break-before-make gap between SG opening and S0 closing.
    switch_dead_time: float = 1e-8
    # Dwell at the pull-in stop before recovery in isolated MNA mode.
    isolated_hold_time: float | None = None  # None uses t_on
    # Optional spring-to-electrical return; the grounded control is unchanged.
    return_mode: str = "grounded"  # "grounded" | "spring_recovery"
    return_release_voltage: float = 6.0  # S0 opens after partial unloading [V]
    return_recovery_margin: float = 0.05  # VG must exceed actual parallel HF [V]
    return_segment_max_time: float = 200e-6  # Reserve time for grounded completion
    return_recovery_exit_policy: str = "late"  # late | voltage | time | position
    return_recovery_exit_voltage: float = 0.001  # VG-HF cutoff [V]
    return_recovery_exit_time: float = 20e-6  # SG-on cap [s]
    return_recovery_exit_fraction: float = 0.25  # Remaining stroke at SG-off
    return_tail_hold: float | None = None  # Held-target S0 duration; None uses t_on
    bus_energy_diagnostics: bool = False  # Track SB source-path charge in motion
    # A pawl carries the external load during forward actuation and disengages
    # for return. Positive force opposes increasing x; an explicitly positive
    # return force therefore assists decreasing x. Fext remains a forward-only
    # compatibility alias when Fext_pullin is omitted.
    Fext_pullin: float | None = None
    Fext_return: float = 0.0


def _phase_external_force(config: TopologyConfig, direction: str) -> float:
    """Resolve independent, signed forward and return loads in newtons."""
    if direction in ("pullin", "forward", "precharge", "hold"):
        value = getattr(config, "Fext_pullin", None)
        if value is None:
            value = config.Fext
    elif direction in ("return", "discharge", "unload"):
        value = getattr(config, "Fext_return", 0.0)
    else:
        raise ValueError(f"unknown external-force direction: {direction!r}")
    try:
        force = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{direction} external force must be finite") from exc
    if not np.isfinite(force):
        raise ValueError(f"{direction} external force must be finite")
    return force


def _vpullin_voltage(gca, drv, Fext: float | None = None) -> float:
    """Quasi-static voltage barrier for the actual spring and forward load.

    For this voltage-independent spring law, the reference is
    max_x sqrt(2 * (Fk(x) + Fext) / dCg_dx(x)) over the complete stroke.
    It is a loaded static reference, rather than a finite-time pull-in test.
    Include x=0: a resisting pawl load can put the largest barrier there.
    """
    from scipy.optimize import minimize_scalar

    force = float(getattr(drv, "Fext", 0.0) if Fext is None else Fext)
    xg = float(gca.x_GCA)
    if not np.isfinite(force) or not np.isfinite(xg) or xg <= 0.0:
        raise ValueError("pull-in reference requires finite load and positive finite stroke")

    def required_voltage_squared(x):
        derivative = float(drv.dCg_dx(float(x)))
        restoring = float(gca.Fk([float(x), 0.0], np.array([0.0, force]))) + force
        if not np.isfinite(derivative) or not np.isfinite(restoring):
            raise ValueError("nonfinite capacitance derivative or restoring force in pull-in reference")
        if restoring <= 0.0:
            return 0.0
        if derivative <= 0.0:
            return float("inf")
        return 2.0 * restoring / derivative

    samples = list(np.linspace(0.0, xg, 257))
    impact = getattr(gca, "x_impact", None)
    if impact is not None and 0.0 < float(impact) < xg:
        samples.append(float(impact))
    samples = np.array(sorted(set(samples)))
    values = np.array([required_voltage_squared(x) for x in samples])
    maximum = float(np.max(values))
    if not np.isfinite(maximum):
        return float("inf")
    # Refine every sampled local maximum, rather than assuming that a loaded
    # nonlinear spring has the single interior extremum of k*x alone.
    for index in range(1, len(samples) - 1):
        if values[index] >= values[index - 1] and values[index] >= values[index + 1]:
            optimum = minimize_scalar(
                lambda x: -required_voltage_squared(x),
                bounds=(samples[index - 1], samples[index + 1]), method="bounded",
                options={"xatol": xg * 1e-12})
            if optimum.success:
                maximum = max(maximum, required_voltage_squared(optimum.x))
    return float(np.sqrt(maximum))


def _load_reference_fields(gca, drv, config: TopologyConfig) -> dict:
    """Use the same loaded reference in scans, collection and plot exports."""
    forward = _phase_external_force(config, "pullin")
    returning = _phase_external_force(config, "return")
    loaded = _vpullin_voltage(gca, drv, Fext=forward)
    unloaded = _vpullin_voltage(gca, drv, Fext=0.0)
    return dict(pullin_load_N=forward, return_load_N=returning,
                C_gca_par_F=_gca_parasitic_capacitance(config),
                V_PI_loaded_V=loaded, V_PI_unloaded_V=unloaded,
                overdrive_loaded=(config.V_bus / loaded
                                  if np.isfinite(loaded) and loaded > 0.0 else float("nan")))


class EnergyBudget(NamedTuple):
    U_C1: float
    U_C2: float
    U_C3: float
    U_GCA: float
    U_extra: float
    U_spring: float
    U_kinetic: float
    total: float


@dataclass(frozen=True)
class CapSpec:
    name: str
    C_value: float
    node_p: str
    node_n: str


@dataclass(frozen=True)
class ResistorSpec:
    name: str
    R: float
    node_p: str
    node_n: str
    # 'capacitor' | 'gca' | 'bus' | 'switch' | user kinds such as 'leak'.
    # _add_series_RC preserves every existing resistor.  A non-switch/bus
    # resistor placed exactly across a capacitor's original plates is treated
    # as capacitor-parallel (leakage) and follows the new cap plate; use
    # 'switch' or 'bus' to keep it on the original terminals.
    kind: str = "switch"


@dataclass(frozen=True)
class SourceSpec:
    name: str
    V: float
    node_p: str
    node_n: str
    # Represent source series resistance separately as ResistorSpec, not as a voltage constraint.


@dataclass(frozen=True)
class Topology:
    phase: str
    caps: tuple[CapSpec, ...]
    sources: tuple[SourceSpec, ...]
    ground: str = "GND"
    resistors: tuple[ResistorSpec, ...] = ()
    # Set by _add_series_RC: the unexpanded topology this RC network came from.
    # It preserves user-added capacitors that build_topology() cannot
    # reconstruct, and lets transfer_fraction use the exact same circuit.
    unexpanded: "Topology | None" = None
    # Zero-valued entries are kept as metadata; only C>0 entries are inserted
    # into `caps` and therefore into State/energy accounting.
    parasitics: tuple[ParasiticSpec, ...] = ()
    switches: tuple[SwitchSpec, ...] = ()
    @property
    def loss_bucket(self) -> str:
        """Return the loss category used for source-branch energy dissipation."""
        return 'ground_dump' if self.phase == "gca_ground" else "R_transfer"


@dataclass(frozen=True)
class PhaseSpec:
    name: str
    kind: str
    connection: str


class MotionChargeTrace(NamedTuple):
    """Capacitor branch and electrode node charges at motion_trace timestamps."""
    q_g: np.ndarray  # Oriented Cg branch charge [C]
    Q_G: np.ndarray  # Sum of capacitor plate charges incident on G [C]


@dataclass
class PhaseResult:
    phase: str
    state_end: State
    status: str
    event: str | None = None
    # --- energy accounting (unchanged) ---
    E_bus: float = 0.0
    E_R_transfer: float = 0.0
    E_ground_dump: float = 0.0
    W_damp: float = 0.0
    W_ext: float = 0.0
    E_impact: float = 0.0
    duration: float = 0.0
    node_voltages: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    # --- finite_rc diagnostics ---
    # finite_rc populates the tolerance fields below; the settled solver
    # leaves them None but reports transfer_complete=True by construction.
    # Downstream can branch on `elec_rtol is not None`.
    elec_rtol: float | None = None           # relative tolerance used
    elec_atol: float | None = None           # dimensionless full-scale tolerance
    elec_atol_q: float | None = None         # actual q absolute tolerance [C]
    elec_atol_E: float | None = None         # actual energy absolute tolerance [J]
    elec_q_scale: float | None = None        # full-scale charge used for atol [C]
    elec_E_scale: float | None = None        # full-scale energy used for atol [J]
    n_ivp_steps: int = 0
    n_event_calls: int = 0
    transfer_fraction: float | None = None   # 0..1; settled model reports 1.0
    transfer_complete: bool | None = None    # settled model reports True
    E_R_branch: dict[str, float] = field(default_factory=dict)
    # Motion diagnostics specific to the selected pull-in model.
    motion_diagnostics: dict[str, float | str | bool] = field(
        default_factory=dict)
    # Unmodeled electrostatic potential-energy change during a zero-voltage
    # return with residual q_g.  Diagnostic only; the mechanical solver still
    # uses u=[0,0], so this is the term that would be missing from the work
    # balance if V_g != 0.
    W_es_residual: float = 0.0
    motion_trace: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    motion_velocity_trace: np.ndarray | None = None
    # Integrated resistor current [C], positive from node_p to node_n.
    Q_R_branch: dict[str, float] = field(default_factory=dict)
    motion_charge_trace: MotionChargeTrace | None = None
    motion_node_voltages: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class CycleResult:
    initial_state: State
    final_state: State
    phases: list[PhaseResult] = field(default_factory=list)
    status: str = "not_run"
    pulled_in: bool = False
    returned: bool = False
    mechanics_mode: str = "full"
    # Optional externally-integrated wait phase.  assess() uses its end state
    # when present, so energy and state closure include the slot boundary.
    wait_phase: PhaseResult | None = None
    pullin_mode: str = "constant_voltage"
    cycle_diagnostics: dict[str, float | bool | dict[str, float]] = field(
        default_factory=dict)
    recovery_mode: str = "two_stage"


# 2. State conversion: preserve uninvolved capacitor charges; never reset them to a default zero.

LEGACY_CAP_TO_FIELD = {"Cg": "q_g", "C1": "q_1", "C2": "q_2", "C3": "q_3"}
LEGACY_FIELD_TO_CAP = {v: k for k, v in LEGACY_CAP_TO_FIELD.items()}


def state_to_qdict(state: State) -> dict[str, float]:
    """Return {capacitor_name: charge} including generic/parasitic capacitors."""
    q = {cap: float(getattr(state, field))
         for cap, field in LEGACY_CAP_TO_FIELD.items()}
    for name, value in state.q_extra:
        if name in q:
            raise ValueError(
                f"extra capacitor {name!r} duplicates a legacy capacitor name")
        q[str(name)] = float(value)
    return q


def qdict_into_state(state: State, q_caps: dict[str, float],
                     cap_C: dict[str, float] | None = None) -> State:
    """Merge charges (and optional capacitances) into a State.

    Legacy C1/C2/C3/Cg keep their dedicated fields; every other name goes to
    ``q_extra``/``C_extra``.  Unmentioned capacitors keep their previous charge
    and capacitance, which is what preserves charge history across phases that
    do not connect them.
    """
    merged = state_to_qdict(state)
    merged.update({str(k): float(v) for k, v in q_caps.items()})

    legacy_values = {
        field: merged[cap] for cap, field in LEGACY_CAP_TO_FIELD.items()}
    extra = tuple(sorted(
        (name, value) for name, value in merged.items()
        if name not in LEGACY_CAP_TO_FIELD))

    C_map = {str(name): float(C) for name, C in state.C_extra}
    if cap_C is not None:
        for name, C in cap_C.items():
            if name in LEGACY_CAP_TO_FIELD:
                continue
            C = float(C)
            if not np.isfinite(C) or C <= 0.0:
                raise ValueError(
                    f"capacitor {name!r} needs a positive finite C, got {C!r}")
            C_map[str(name)] = C
    # Keep only capacitances that have a charge entry; this avoids stale names
    # accumulating forever.
    C_extra = tuple(sorted(
        (name, C_map[name]) for name, _ in extra if name in C_map))
    return state._replace(q_extra=extra, C_extra=C_extra, **legacy_values)


# 3. Single phase table: startup is not part of CYCLE_PHASES.
# These entries describe intended connections, not a completed physical switch network.
# Equal, initially uncharged capacitors settled in series across the source each reach V_bus/3.
# In later cycles, solve each voltage from its actual charge; do not reset it to V_bus/3.
# Parallel/series-parallel connections give nominal steps; finite C_F does not ensure exact 1/3 or 2/3.

STARTUP = PhaseSpec("startup", "electrical",
    "C1-C2-C3 串联接高压母线；GCA 单独接地；启动能量单独记录")

CYCLE_PHASES = (
    PhaseSpec("precharge_1", "electrical", "母线断开；C1||C2||C3 与 GCA 并联"),
    PhaseSpec("precharge_2", "electrical", "母线断开；C1 串 (C2||C3)，GCA 跨接整个组合"),
    PhaseSpec("precharge_3", "electrical", "C1-C2-C3 串联接母线；GCA 也跨接母线"),
    PhaseSpec("pull_in", "mechanical_cv", "按所选推进模式拉入并累计机械能量"),
    PhaseSpec("impact_pullin", "impact", "仅在真实 pull-in 到达 stop 事件后执行"),
    PhaseSpec("recovery_1", "electrical", "先断开母线；C1 串 (C2||C3)，接 GCA 回收"),
    PhaseSpec("recovery_2", "electrical", "母线断开；C1||C2||C3 与 GCA 并联回收"),
    PhaseSpec("gca_ground", "electrical", "GCA 与 flying caps 隔离，再接地放电"),
    PhaseSpec("return", "mechanical_zero", "GCA 保持零电压；弹簧回程"),
    PhaseSpec("impact_return", "impact", "按旧模型的近零位置回程终止事件处理剩余动能"),
    PhaseSpec("reset", "electrical", "GCA 保持接地；三只 flying caps 串联接母线补能或回馈"),
)

SWITCH_GAP = PhaseSpec(
    "switch_gap", "switch_dead",
    "SG 先断、S0 尚未合：飞电容保持并联，GCA 隔离")
ISOLATED_PULL_IN = PhaseSpec(
    "isolated_pull_in", "mechanical_isolated",
    "所有开关置于 OFF，联立求解推进、寄生电容和漏电")
ISOLATED_HOLD = PhaseSpec(
    "isolated_hold", "stop_hold",
    "隔离接线保持，检查止挡接触力")

# 4. Circuit definition and solution: one public interface with separate responsibilities.

def _build_topology_core(phase: str, config: TopologyConfig,
                         C_load_value: float) -> Topology:
    """Map a phase name to physical terminal, switch, and source connections.

    Inputs
    ------
    phase         : A name from STARTUP or CYCLE_PHASES.
    config        : Fixed V_bus / C1..C3 / R_on / R_bus fields.
    C_load_value  : C_load(x) at the current x, used only to populate Cg.
                    Do not inspect State or reuse a cache; the caller evaluates
                    this value from state.x on every call.

    Output
    ------
    A Topology satisfying the following requirements:
    1. Terminal polarity
       Every capacitor's node_p points toward the GND/L side of the chain.
       Cg.node_p is always L (the moving upper plate). Do not reverse this
       convention; see the Topology class docstring.
    2. Include all three storage capacitors
       C1/C2/C3 must appear in caps in every phase, whether connected or not.
       A disconnected capacitor still exists: its plate charge remains in
       State.q_1/q_2/q_3 and electrical_step must treat it as an unsourced
       node pair. Omitting it from caps would discard charge and is forbidden.
       Exception: Cg may be omitted when not connected, such as during startup,
       reset, or return. This means it is outside the network and retains its
       charge, unlike the required treatment of C1/C2/C3.
    3. Include resistances only for closed switches
       resistors contains only closed R_on branches (internal switches) and the
       R_bus branch (bus connection). An open switch contributes no ResistorSpec;
       do not represent it with R=infinity or R=0.
       Distinguish the physical branches by ResistorSpec.name so subsequent
       solution steps do not merge their identities.
    4. Voltage sources impose ideal constraints
       sources imposes V(node_p)-V(node_n)=V_bus without implicit series R.
       Represent the bus connection resistance R_bus explicitly with a
       ResistorSpec as in item 3, using adjacent nodes for source and resistor.
    5. Loss classification
       This function does not classify dissipation. Topology.loss_bucket alone
       determines the category: 'gca_ground' -> E_ground_dump; otherwise
       E_R_transfer. build_topology does not assign this field.
    6. Startup versus reset
       Both connect three capacitors in series across the bus, but their
       Topology.phase values differ:
       - 'startup' begins from State() (x=0, all q=0), with Cg disconnected.
       - 'reset' continues from the cycle's final state (x may be nonzero),
         also with Cg disconnected; the GCA remains grounded afterward.
       The physical connections are nearly identical and both use
       loss_bucket='R_transfer'. Do not relabel reset as startup;
       preserve the actual phase identity.
    """
    L, M1, M2, H = "L", "M1", "M2", "H"
    V_bus = config.V_bus
    C1v, C2v, C3v = config.C1, config.C2, config.C3
    Cgv = float(C_load_value)
    def C1(p, n): return CapSpec("C1", C1v, p, n)
    def C2(p, n):  return CapSpec("C2", C2v, p, n)
    def C3(p, n):  return CapSpec("C3", C3v, p, n)
    def Cg(p, n):  return CapSpec("Cg", Cgv, p, n)
    def bus():     return SourceSpec("bus", V_bus, H, L)
    def gnd():     return SourceSpec("gnd", 0.0, H, L)
    if phase == "startup":
        return Topology(
            phase=phase,
            caps=(C1(M1, L), C2(M2, M1), C3(H, M2), Cg(L, L)),
            resistors=(),
            sources=(bus(),),
            ground=L,
        )
    if phase == "precharge_1":
        return Topology(
            phase=phase,
            caps=(C1(H, L), C2(H, L), C3(H, L), Cg(H, L)),
            resistors=(),
            sources=(),
            ground=L,
        )
    if phase == "precharge_2":
        return Topology(
            phase=phase,
            caps=(C1(M1, L), C2(H, M1), C3(H, M1), Cg(H, L)),
            resistors=(),
            sources=(),
            ground=L,
        )
    if phase in ("precharge_3", "pull_in"):
        return Topology(
            phase=phase,
            caps=(C1(M1, L), C2(M2, M1), C3(H, M2), Cg(H, L)),
            resistors=(),
            sources=(bus(),),
            ground=L,
        )
    if phase == 'pullin_topup':
            return Topology(
                phase=phase,
                caps=(Cg(H, L),),
                resistors=(),
                sources=(bus(),),
                ground=L,
            )
    if phase == "recovery_1":
        return Topology(
            phase=phase,
            caps=(C1(M1, L), C2(H, M1), C3(H, M1), Cg(H, L)),
            resistors=(),
            sources=(),
            ground=L,
        )
    if phase == "recovery_2":
        return Topology(
            phase=phase,
            caps=(C1(H, L), C2(H, L), C3(H, L), Cg(H, L)),
            resistors=(),
            sources=(),
            ground=L,
        )
    if phase == "gca_ground":
        return Topology(
            phase=phase,
            caps=(Cg(H, L),),
            resistors=(),
            sources=(gnd(),),
            ground=L,
        )
    if phase == "return":
        return Topology(
            phase=phase,
            caps=(),
            resistors=(),
            sources=(),
            ground=L,
        )
    if phase == "reset":
        return Topology(
            phase=phase,
            caps=(C1(M1, L), C2(M2, M1), C3(H, M2), Cg(L, L)),
            resistors=(),
            sources=(bus(),),
            ground=L,
        )
    raise NotImplementedError("待完成 phase -> 实际端子/开关连接表")


# Physical switch netlist from the group table.  Nodes:
#   B = supply positive, L = ground, HF = flying-cap high output,
#   G = GCA moving electrode, P1/P2 = C1/C2 high plates,
#   N2/N3 = C2/C3 low plates.
# C1 is P1-L, C2 is P2-N2, C3 is HF-N3, Cg is G-L.
_SWITCH_ENDPOINTS = {
    "S1": ("P1", "HF"),
    "S2": ("P2", "HF"),
    "S3": ("N2", "L"),
    "S4": ("N2", "N3"),
    "S5": ("P1", "N2"),
    "S6": ("P2", "N3"),
    "SB": ("B", "HF"),
    "SG": ("HF", "G"),
    "S0": ("G", "L"),
}

_PHASE_CLOSED_SWITCHES = {
    "startup": ("S5", "S6", "SB", "S0"),
    "reset": ("S5", "S6", "SB", "S0"),
    "precharge_1": ("S1", "S2", "S3", "S4", "SG"),
    "recovery_2": ("S1", "S2", "S3", "S4", "SG"),
    "precharge_2": ("S2", "S4", "S5", "SG"),
    "recovery_1": ("S2", "S4", "S5", "SG"),
    "precharge_3": ("S5", "S6", "SB", "SG"),
    "pullin_topup": ("SB", "SG"),
    "pull_in": ("SB", "SG"),
    "isolated_pull_in": (),
    "isolated_hold": (),
    "switch_gap": ("S1", "S2", "S3", "S4"),
    "gca_ground": ("S0",),
    "gca_ground_topup": ("S0",),
    "return": ("S0",),
    "return_unload": ("S1", "S2", "S3", "S4", "S0"),
    "return_isolated": ("S1", "S2", "S3", "S4"),
    "return_recover": ("S1", "S2", "S3", "S4", "SG"),
}


def _switch_uses_mna(config: TopologyConfig) -> bool:
    if config.switch_solver not in ("mna", "qdae"):
        raise ValueError(f"unknown switch_solver={config.switch_solver!r}")
    return config.switch_solver == "mna"


def _resolve_pullin_mode(config: TopologyConfig, requested: str | None) -> str:
    """Canonical physical switch modes; retain the ideal legacy interfaces."""
    mode = requested
    if mode is None:
        mode = "coupled_mna" if config.coupled_pullin else "constant_voltage"
    if mode == "constant_charge":
        mode = "isolated_mna"
    if (mode == "constant_voltage" and config.topology_model == "switches"
            and _switch_uses_mna(config)):
        mode = "coupled_mna"
    if mode not in ("constant_voltage", "isolated_mna", "coupled_mna",
                    "ideal_constant_charge"):
        raise ValueError(f"unknown pullin_mode: {requested!r}")
    if mode in ("isolated_mna", "coupled_mna") and (
            config.topology_model != "switches" or not _switch_uses_mna(config)):
        raise ValueError(f"{mode} requires switch MNA; use ideal_constant_charge "
                         "only for a legacy circuit without parasitic capacitors")
    if mode == "ideal_constant_charge" and config.topology_model != "legacy":
        raise ValueError("ideal_constant_charge is a legacy no-parasitic validation; "
                         "use isolated_mna for the switch-level circuit")
    return mode


def _resolve_recovery_mode(mode: str, requested: str | None) -> str:
    recovery = requested
    if recovery is None:
        recovery = ("skip" if mode in ("isolated_mna", "ideal_constant_charge")
                    else "two_stage")
    if recovery not in ("skip", "two_stage"):
        raise ValueError(f"unsupported recovery_mode: {recovery!r}")
    return recovery


def _switch_hold_time(config: TopologyConfig) -> float:
    duration = config.t_on if config.isolated_hold_time is None else config.isolated_hold_time
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("switch MNA requires a finite nonnegative hold")
    return float(duration)


def _precharge_duration(config: TopologyConfig, phase: str) -> float:
    """Resolve a phase dwell with the legacy t_on default."""
    duration = (getattr(config, f"t_{phase}")
                if phase in ("precharge_1", "precharge_2", "precharge_3") else None)
    duration = config.t_on if duration is None else duration
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"{phase} duration must be positive and finite")
    return float(duration)


def _s0_discharge_return_heat(phases) -> dict[str, float]:
    ground = sum(p.E_R_branch.get("switch:R_S0", 0.0) for p in phases
                 if p.phase in ("gca_ground", "gca_ground_topup", "hard_discharge", "return_unload"))
    returning = sum(p.E_R_branch.get("switch:R_S0", 0.0) for p in phases
                    if p.phase in ("return", "return_isolated", "return_recover"))
    return dict(E_S0_ground=ground, E_S0_return=returning,
                E_S0_discharge_return=ground + returning)


def _switch_capacitance(config: TopologyConfig) -> float:
    C_sw = config.C_switch
    if C_sw is None:
        C_sw = config.switch_C_frac * config.C1
    if not np.isfinite(C_sw) or C_sw < 0.0:
        raise ValueError(f"invalid switch capacitance: {C_sw!r}")
    return float(C_sw)


def _gca_parasitic_capacitance(config: TopologyConfig) -> float:
    """Absolute, displacement-independent capacitance across the GCA [F].

    Reuse the established load-to-ground configuration field. Unlike the
    legacy q-DAE parasitic branch, switch MNA connects this capacitor directly
    between G and L; it never contributes to dCg/dx or electrostatic force.
    """
    try:
        capacitance = float(config.parasitics.C_load_to_ground)
    except (TypeError, ValueError) as exc:
        raise ValueError("GCA parasitic capacitance must be finite and nonnegative") from exc
    if not np.isfinite(capacitance) or capacitance < 0.0:
        raise ValueError(f"invalid GCA parasitic capacitance: {capacitance!r}")
    return capacitance


def _append_gca_parasitic(caps: list, parasitics: list,
                           config: TopologyConfig) -> None:
    """Stamp the permanent GCA shunt; keep its charge separate from Cg."""
    capacitance = _gca_parasitic_capacitance(config)
    if capacitance > 0.0:
        if not _switch_uses_mna(config):
            raise ValueError("direct GCA parasitic capacitance requires switch_solver='mna'; "
                             "the switch q-DAE fallback cannot represent direct parallel capacitors")
        caps.append(CapSpec("Cpar_load_gnd", capacitance, "G", "L"))
    parasitics.append(ParasiticSpec(
        "Cpar_load_gnd", "load_to_ground", capacitance, "G", "L",
        recovery="permanently across GCA; SG recovery or S0 discharge"))


def _switch_branches(phase: str, contacts, config: TopologyConfig):
    """Build the contact resistors and their parallel capacitances."""
    C_sw = _switch_capacitance(config)
    mna = _switch_uses_mna(config)
    caps: list[CapSpec] = []
    resistors: list[ResistorSpec] = []
    switches: list[SwitchSpec] = []
    parasitics: list[ParasiticSpec] = []
    for name, p, n, is_on in contacts:
        R = float(config.R_on_switch if is_on else config.R_off_switch)
        resistors.append(ResistorSpec(f"R_{name}", R, p, n, kind="switch"))
        switches.append(SwitchSpec(name, p, n, phase, is_on, R))
        if C_sw == 0.0:
            continue
        series_node = ""
        series_R = 0.0
        if not mna:
            # The q-DAE fallback requires an independent cap-branch current.
            series_node = f"C_{name}_n"
            series_R = float(config.R_switch_cap_series)
            resistors.append(ResistorSpec(
                f"R_C_{name}", series_R, series_node, n, kind="switch_cap"))
        caps.append(CapSpec(f"C_{name}", C_sw, p, series_node or n))
        parasitics.append(ParasiticSpec(
            f"C_{name}", "switch", C_sw, p, n, switch=name,
            series_node=series_node, series_R=series_R,
            recovery=f"across {name}; charge retained when opened"))
    return caps, resistors, switches, parasitics


def build_topology_switches(phase: str, config: TopologyConfig,
                            C_load_value: float) -> Topology:
    """Build the explicit ON/OFF switch-level netlist."""
    if phase not in _PHASE_CLOSED_SWITCHES:
        raise NotImplementedError(f"switch-level phase not mapped: {phase}")
    closed = set(_PHASE_CLOSED_SWITCHES[phase])
    if (config.hold_parallel_in_idle or config.return_mode == "spring_recovery") and phase in (
            "gca_ground", "gca_ground_topup", "return"):
        closed = {"S1", "S2", "S3", "S4", "S0"}
    contacts = ((name, p, n, name in closed)
                for name, (p, n) in _SWITCH_ENDPOINTS.items())
    caps, resistors, switches, parasitics = _switch_branches(
        phase, contacts, config)
    caps[:0] = [
        CapSpec("C1", config.C1, "P1", "L"),
        CapSpec("C2", config.C2, "P2", "N2"),
        CapSpec("C3", config.C3, "HF", "N3"),
        CapSpec("Cg", C_load_value, "G", "L"),
    ]
    _append_gca_parasitic(caps, parasitics, config)
    return Topology(
        phase=phase,
        caps=tuple(caps),
        sources=(SourceSpec("bus", config.V_bus, "B", "L"),),
        resistors=tuple(resistors),
        ground="L",
        switches=tuple(switches),
        parasitics=tuple(parasitics),
    )


def _topology_nodes(topo: Topology) -> set[str]:
    nodes: set[str] = {topo.ground}
    for c in topo.caps:
        nodes.add(c.node_p); nodes.add(c.node_n)
    for s in topo.sources:
        nodes.add(s.node_p); nodes.add(s.node_n)
    for r in topo.resistors:
        nodes.add(r.node_p); nodes.add(r.node_n)
    return nodes


def _base_parasitic_specs(phase: str, topo: Topology,
                          config: TopologyConfig) -> tuple[ParasiticSpec, ...]:
    """Map load-to-ground and floating-node parasitics to actual nodes.

    All C values come from config.parasitics and default to 0.  A spec is
    emitted even when C=0 so the node/recovery mapping remains inspectable;
    _active_parasitic_caps() is the only place that inserts C>0 caps.
    """
    p = config.parasitics
    nodes = _topology_nodes(topo)
    specs: list[ParasiticSpec] = []
    if "H" in nodes and "L" in nodes:
        specs.append(ParasiticSpec(
            "Cpar_load_gnd", "load_to_ground",
            float(p.C_load_to_ground), "H", "L",
            recovery="gca_ground via SW_gnd if closed; otherwise retain"))
    if "M1" in nodes and "L" in nodes:
        specs.append(ParasiticSpec(
            "Cpar_float_M1", "floating_node",
            float(p.C_floating_M1), "M1", "L",
            recovery="retain while M1 is absent; reconnect at precharge_3/reset"))
    if "M2" in nodes and "L" in nodes:
        specs.append(ParasiticSpec(
            "Cpar_float_M2", "floating_node",
            float(p.C_floating_M2), "M2", "L",
            recovery="retain while M2 is absent; reconnect at precharge_3/reset"))
    return tuple(specs)


def _apply_active_parasitics(
    base: Topology, specs: tuple[ParasiticSpec, ...],
    config: TopologyConfig, split_rc: bool,
) -> Topology:
    """Insert active load/floating parasitics.

    split_rc=False is the settled topology: a series R has no DC drop at
    equilibrium, so the parasitic cap is connected directly between its
    physical terminals.  split_rc=True is the finite-RC topology: the cap gets
    its own internal plate and series R.  Without that R an ideal parasitic
    directly parallel to another ideal capacitor leaves the individual charge
    split underdetermined (S_q current-redundancy).
    """
    caps = list(base.caps)
    resistors = list(base.resistors)
    updated: list[ParasiticSpec] = []
    for s in specs:
        if not np.isfinite(s.C) or s.C < 0.0:
            raise ValueError(
                f"parasitic {s.name!r} has invalid C={s.C!r}")
        if s.C <= 0.0:
            updated.append(s)
            continue
        if not split_rc:
            caps.append(CapSpec(s.name, float(s.C), s.node_p, s.node_n))
            updated.append(s)
            continue
        R = float(config.parasitics.R_parasitic)
        if not np.isfinite(R) or R <= 0.0:
            raise ValueError(
                f"parasitic {s.name!r} has C>0 but R_parasitic={R!r}; "
                f"set R_parasitic>0 so its charge is uniquely defined")
        plate_n = f"{s.name}_n"
        caps.append(CapSpec(s.name, float(s.C), s.node_p, plate_n))
        resistors.append(ResistorSpec(
            name=f"R_{s.name}", R=R, node_p=plate_n, node_n=s.node_n,
            kind="parasitic"))
        updated.append(replace(s, series_node=plate_n, series_R=R))
    return replace(base,
                   caps=tuple(caps),
                   resistors=tuple(resistors),
                   parasitics=tuple(updated))


def build_topology(phase: str, config: TopologyConfig,
                   C_load_value: float) -> Topology:
    """Core topology plus zero-default parasitic metadata / active caps."""
    if config.topology_model == "switches":
        return build_topology_switches(phase, config, C_load_value)
    if config.topology_model != "legacy":
        raise ValueError(f"unknown topology_model={config.topology_model!r}")
    base = _build_topology_core(phase, config, C_load_value)
    specs = _base_parasitic_specs(phase, base, config)
    return _apply_active_parasitics(base, specs, config, split_rc=False)


def electrical_step(topology: Topology, state: State,
                    duration: float, model: str,
                    config: TopologyConfig | None = None) -> PhaseResult:
    """Dispatch to the settled or finite_rc solver.
        Both models return a PhaseResult with the same field contract.
        settled:
            Equalize charges to the connected-node-group equilibrium;
            E_loss = E_bus - Delta_U electric.
        finite_rc:
            Integrate the DAE with explicit branch resistances over [0, duration];
            accumulate per-branch E_R independently.
        The two models share the interface but must not be mixed without
        explanation. `model` must match the topology provided:
            model == 'settled'    -> topology from build_topology()
            model == 'finite_rc'  -> topology from build_topology_rc()
        Switch-level topologies use the configured switch solver; their
        finite contact resistances are part of the circuit in every phase.
    """
    if model not in ("settled", "finite_rc"):
        raise ValueError(f"Unknown electrical model: {model!r}")
    if (config is not None and config.topology_model == "switches"
            and (model == "finite_rc" or _switch_uses_mna(config))):
        return _solve_switch_electrical(topology, state, duration, config)
    # Empty network: no capacitors, nothing to solve.
    if not topology.caps:
        return PhaseResult(
            phase=topology.phase,
            state_end=state,
            status="completed",
            E_bus=0.0, E_R_transfer=0.0, E_ground_dump=0.0,
            duration=float(duration),
            warnings=("network has no capacitors; no charge transfer",),
        )
    if model == "settled":
        return _solve_settled(topology, state, duration)
    else:
        if config is None:
            raise ValueError(
                "_solve_finite_rc requires config "
                "(elec_rtol / elec_atol / elec_max_step)")
        return _solve_finite_rc(topology, state, duration, config)
    
def _solve_switch_electrical(topology: Topology, state: State,
                             duration: float, config: TopologyConfig) -> PhaseResult:
    if _switch_uses_mna(config):
        return _solve_switch_mna(
            topology, state, duration, config,
            cold_source_step=topology.phase in ("startup", "hard_charge"))
    return _solve_finite_rc(topology, state, duration, config)


def _switch_mna_pullin_entry(topology: Topology, state: State,
                             config: TopologyConfig) -> PhaseResult:
    """Apply the ideal motion rail at fixed Cg and account for its charge."""
    clamped = replace(topology, sources=topology.sources + (
        SourceSpec("pullin_clamp", config.V_bus, "G", topology.ground),))
    return _solve_switch_mna(clamped, state, 0.0, config)


def _solve_settled(topology: Topology, state: State,
                duration: float,
                skip_q_g_self_check: bool = False) -> PhaseResult:
    """Fully settled solver: charge conservation to the connected-node-group
    equilibrium, energy differences compute the total equalization loss.
    No RC waveforms, no dependence on R."""
    warnings_acc: list[str] = []
    # --- q_g entry self-consistency check (same as the former entry point) ---
    q_old_dict = state_to_qdict(state)
    if not skip_q_g_self_check:
        Cg_spec = next((c for c in topology.caps if c.name == "Cg"), None)
        if Cg_spec is not None and Cg_spec.C_value > 0:
            V_ref = 0.0
            for s in topology.sources:
                if s.name == "bus":
                    V_ref = max(V_ref, abs(s.V))
            if V_ref == 0.0:
                v_per_cap_max = 0.0
                for i in (1, 2, 3):
                    cspec = next(
                        (c for c in topology.caps if c.name == f"C{i}"), None)
                    if cspec is not None and cspec.C_value > 0:
                        v_per_cap_max = max(
                            v_per_cap_max,
                            abs(getattr(state, f"q_{i}")) / cspec.C_value)
                V_ref = 3.0 * v_per_cap_max
            if V_ref > 0.0:
                V_bus_val = 0.0
                for s in topology.sources:
                    if s.name == "bus":
                        V_bus_val = max(V_bus_val, abs(s.V))
                V_cap_physical = max(V_bus_val, V_ref)
                q_g_limit = Cg_spec.C_value * V_cap_physical * 10.0
                if abs(state.q_g) > q_g_limit:
                    raise ValueError(
                        f"electrical_step entry self-check failed "
                        f"(phase={topology.phase}): "
                        f"|q_g|={abs(state.q_g):.3e} > Cg·V_ref·(1+eps)="
                        f"{q_g_limit:.3e}. q_g was not updated after changing x?"
                    )
    
    # --- 3. Collect nodes and build indices ---
    nodes = set()
    for c in topology.caps:
        nodes.add(c.node_p); nodes.add(c.node_n)
    for s in topology.sources:
        nodes.add(s.node_p); nodes.add(s.node_n)
    if topology.ground not in nodes:
        raise ValueError(
            f"ground='{topology.ground}' 不在网络节点集中；"
            f"build_topology 需包含 topology.ground"
        )
    ref_node = topology.ground
    free_list = sorted(nd for nd in nodes if nd != ref_node)
    node_list = [ref_node] + free_list
    idx = {nd: i for i, nd in enumerate(node_list)}
    N = len(node_list)
    n_f = len(free_list)
    
    # --- 4. Nodal capacitance matrix C_mat (N x N) ---
    C_mat = np.zeros((N, N))
    for c in topology.caps:
        i, j = idx[c.node_p], idx[c.node_n]
        C_mat[i, i] += c.C_value
        C_mat[j, j] += c.C_value
        C_mat[i, j] -= c.C_value
        C_mat[j, i] -= c.C_value
    # --- 5. Initial plate charge at each node, Q_init ---
    Q_init = np.zeros(N)
    for c in topology.caps:
        q_prev = q_old_dict.get(c.name, 0.0)
        Q_init[idx[c.node_p]] += q_prev
        Q_init[idx[c.node_n]] -= q_prev
    # --- 6. Voltage-source constraint matrix B (N x k) ---
    k = len(topology.sources)
    B = np.zeros((N, k))
    V_src_vec = np.zeros(k)
    for s_i, s in enumerate(topology.sources):
        B[idx[s.node_p], s_i] += 1.0
        B[idx[s.node_n], s_i] -= 1.0
        V_src_vec[s_i] = s.V
        
    # --- 7. Assemble the MNA system [C_FF B_F; B_F^T 0] ---
    free_rows = [idx[nd] for nd in free_list]
    C_FF = C_mat[np.ix_(free_rows, free_rows)]
    B_F = B[free_rows, :]
    A_mat = np.zeros((n_f + k, n_f + k))
    A_mat[:n_f, :n_f] = C_FF
    A_mat[:n_f, n_f:] = B_F
    A_mat[n_f:, :n_f] = B_F.T        # Keep the lower-right k x k block zero.
    rhs = np.zeros(n_f + k)
    rhs[:n_f] = Q_init[free_rows]
    rhs[n_f:] = V_src_vec
    
    # --- 8. Column scaling: make columns with different physical units comparable ---
    if n_f + k > 0:
        col_scale = np.max(np.abs(A_mat), axis=0)
        col_scale[col_scale < 1e-30] = 1.0
        A_scaled = A_mat / col_scale[np.newaxis, :]
    else:
        col_scale = np.ones(0)
        A_scaled = A_mat

    # --- 8b. Diagnose the scaled condition number (now independent of units) ---
    if n_f + k > 0:
        try:
            cond_scaled = float(np.linalg.cond(A_scaled))
            if cond_scaled > 1e12:
                warnings_acc.append(
                    f"scaled cond={cond_scaled:.2e} > 1e12; "
                    "comparable-magnitude columns，结果可能丢精度")
        except np.linalg.LinAlgError:
            warnings_acc.append(
                "cond(scaled) failed; matrix 可能完全奇异")

    # --- 8c. Detect floating networks and pin reference potentials ---
    n_pins = 0
    pin_info: list = []
    if n_f + k > 0:
        try:
            A_solve, rhs_solve, n_pins, pin_info = _resolve_floating_network(
                A_scaled, rhs, n_f, k)
        except ValueError as exc:
            return PhaseResult(
                phase=topology.phase, state_end=state,
                status="singular_network",
                warnings=tuple(warnings_acc) + (
                    f"无法消除奇异: {exc}",),
            )
        if n_pins > 0:
            pins_desc = ", ".join(
                f"node[{p['ref_node']}]→0V" for p in pin_info)
            warnings_acc.append(
                f"浮空网络检测：{n_pins} 个浮空块，已 pin 参考电位 ({pins_desc})。"
                "块内节点电压附加 0V 常量；q_i 与 q_g 均不受影响")
    else:
        A_solve, rhs_solve = A_scaled, rhs

    # --- 9. Solve without an lstsq fallback ---
    try:
        sol_scaled_aug = np.linalg.solve(A_solve, rhs_solve)
    except np.linalg.LinAlgError as exc:
        return PhaseResult(
            phase=topology.phase, state_end=state,
            status="singular_network",
            warnings=tuple(warnings_acc) + (
                f"np.linalg.solve failed: {exc}；不做 lstsq 兜底，"
                "请先检查拓扑是否浮空或源约束是否矛盾",),
        )

    # Extract the original solution, discard pin multipliers lambda_pin, and undo scaling.
    sol_scaled = sol_scaled_aug[:n_f + k]
    sol = sol_scaled / col_scale if col_scale.size > 0 else sol_scaled

    # --- 9a. Check finiteness ---
    if not np.all(np.isfinite(sol)):
        return PhaseResult(
            phase=topology.phase, state_end=state,
            status="nonfinite_solution",
            warnings=tuple(warnings_acc) + (
                "Solve 得到 NaN/Inf；数值不稳定，拒绝继续",),
        )

    V_free = sol[:n_f] if n_f > 0 else np.zeros(0)
    lam = sol[n_f:] if k > 0 else np.zeros(0)

    # --- 9b. Node charge-conservation residual: atol + rtol * (CV + |lambda| + |Q_init|) ---
    if n_f > 0:
        charge_res = C_FF @ V_free + B_F @ lam - Q_init[free_rows]
        charge_res_max = float(np.abs(charge_res).max())

        V_peak_ref = max(
            float(np.abs(V_free).max()) if V_free.size else 0.0,
            float(np.abs(V_src_vec).max()) if V_src_vec.size else 0.0,
            1e-30,
        )
        Q_cap_sum      = sum(abs(c.C_value) * V_peak_ref
                            for c in topology.caps)
        Q_src_exchange = (float(np.abs(lam).sum())
                        if lam.size else 0.0)
        Q_init_max     = float(np.abs(Q_init[free_rows]).max())

        Q_scale  = max(Q_cap_sum, Q_src_exchange, Q_init_max, 1e-30)
        Q_atol   = 1e-15 * max(Q_cap_sum, 1e-30)     # Absolute floor on the order of EPS*CV.
        Q_rtol   = 1e-8
        Q_thresh = Q_atol + Q_rtol * Q_scale

        if charge_res_max > Q_thresh:
            return PhaseResult(
                phase=topology.phase, state_end=state,
                status="charge_residual_violated",
                warnings=tuple(warnings_acc) + (
                    f"Node Charge Residual |res|={charge_res_max:.3e} C > "
                    f"{Q_thresh:.3e} C "
                    f"(atol {Q_atol:.3e} + rtol {Q_rtol:.0e} × scale "
                    f"{Q_scale:.3e}); "
                    f"Fraction: CV={Q_cap_sum:.3e}, |λ|={Q_src_exchange:.3e}, "
                    f"Q_init={Q_init_max:.3e}",),
            )
        if charge_res_max > 0.1 * Q_thresh:
            warnings_acc.append(
                f"Node Charge Residual |res|={charge_res_max:.3e} C接近阈值 "
                f"{Q_thresh:.3e} C（>10%）")

    # --- 9c. Source voltage-constraint residual: atol + rtol * |V| ---
    if k > 0 and n_f > 0:
        v_res = B_F.T @ V_free - V_src_vec
        v_res_max = float(np.abs(v_res).max())

        V_scale = max(
            float(np.abs(V_free).max()) if V_free.size else 0.0,
            float(np.abs(V_src_vec).max()) if V_src_vec.size else 0.0,
            1e-30,
        )
        V_atol   = 1e-15 * V_scale
        V_rtol   = 1e-8
        V_thresh = V_atol + V_rtol * V_scale

        if v_res_max > V_thresh:
            return PhaseResult(
                phase=topology.phase, state_end=state,
                status="voltage_constraint_violated",
                warnings=tuple(warnings_acc) + (
                    f"源电压约束残差 |res|={v_res_max:.3e} V > "
                    f"{V_thresh:.3e} V "
                    f"(atol {V_atol:.3e} + rtol {V_rtol:.0e} × scale "
                    f"{V_scale:.3e})",),
            )
        if v_res_max > 0.1 * V_thresh:
            warnings_acc.append(
                f"电压残差 |res|={v_res_max:.3e} V 接近阈值 "
                f"{V_thresh:.3e} V（>10%）")
            
    # --- 10. Voltages at all nodes ---
    V_full = np.zeros(N)
    V_full[idx[ref_node]] = 0.0
    for nd, vi in zip(free_list, V_free):
        V_full[idx[nd]] = float(vi)
        
    # --- 11. Updated charges ---
    q_new: dict[str, float] = {}
    for c in topology.caps:
        v = V_full[idx[c.node_p]] - V_full[idx[c.node_n]]
        q_new[c.name] = c.C_value * v
    # --- 12. Energy accounting ---
    U_before = 0.0
    U_after = 0.0
    for c in topology.caps:
        q_prev = q_old_dict.get(c.name, 0.0)
        U_before += 0.5 * q_prev ** 2 / c.C_value
        U_after  += 0.5 * q_new[c.name] ** 2 / c.C_value
    E_src_total = 0.0
    E_src_per_source: dict[str, float] = {}
    for s_i, s in enumerate(topology.sources):
        # See derivation below: lambda = -(charge injected by the source into node_p); E_s = V_src * (-lambda).
        E_s = -s.V * float(lam[s_i])
        E_src_per_source[s.name] = E_s
        E_src_total += E_s
    delta_U = U_after - U_before
    E_loss = E_src_total - delta_U
    # Flag significantly negative values; do not conceal them with max(..., 0).
    scale = max(abs(E_src_total), abs(delta_U), 1e-30)
    
    if E_loss < -1e-8 * scale:
        return PhaseResult(
            phase=topology.phase, state_end=state,
            status="negative_loss",
            warnings=tuple(warnings_acc) + (
                f"E_loss={E_loss:.3e} < −1e-8·scale={-1e-8 * scale:.3e}；"
                "求解器与能量账不自洽，拒绝作为有效结果",),
        )
    if E_loss < -1e-10 * scale:
        warnings_acc.append(
            f"E_loss={E_loss:.3e}（10^-10 ~ 10^-8 量级负值；可容忍，"
            "来源于双精度求解残差）")
    # --- 13. Mutually exclusive classification by loss_bucket ---
    if topology.phase == "gca_ground":
        E_R_transfer = 0.0
        E_ground_dump = E_loss
    else:
        E_R_transfer = E_loss
        E_ground_dump = 0.0
    # --- 14. Merge back into State ---
    merged = dict(q_old_dict)
    for name, qv in q_new.items():
        merged[name] = qv
    state_end = qdict_into_state(
        state, merged,
        cap_C={c.name: c.C_value for c in topology.caps})
    # --- 15. Node-voltage output ---
    node_v = {nd: float(V_full[idx[nd]]) for nd in node_list}
    # --- 16. Meaning of duration in settled mode ---
    warnings_acc.append(
        "settled model: transfer is complete by construction; duration is a "
        "scheduling assumption")
    return PhaseResult(
        phase=topology.phase,
        state_end=state_end,
        status="completed",
        E_bus=float(E_src_total),
        E_R_transfer=float(E_R_transfer),
        E_ground_dump=float(E_ground_dump),
        duration=float(duration),
        node_voltages=node_v,
        # The settled solver lands exactly on the algebraic equilibrium, so
        # transfer completion is a construction property.  This lets
        # assess_flyingcap_cycle(acceptance_mode='equilibrated') treat settled
        # and finite_rc cycles consistently instead of reading None as failure.
        transfer_fraction=1.0,
        transfer_complete=True,
        warnings=tuple(warnings_acc),
    )

@dataclass(frozen=True)
class _AssembledCGB:
    """Matrix assembly result, purely algebraic (no state, no solve)."""
    node_list: tuple[str, ...]          # (ref, *sorted(free))
    free_list: tuple[str, ...]          # all nodes except ground, sorted
    idx: dict[str, int]                 # node -> index in node_list
    n_f: int                            # number of free nodes
    k: int                              # number of sources
    m_R: int                            # number of resistors
    C_FF: np.ndarray                    # (n_f, n_f)
    G_FF: np.ndarray                    # (n_f, n_f)
    B_F: np.ndarray                     # (n_f, k)
    V_src_vec: np.ndarray               # (k,)
    resistor_list: tuple[ResistorSpec, ...]
    resistor_node_idx: tuple[tuple[int, int], ...]  # (i_p, i_n) in free_list; -1 = ref
    source_list: tuple[SourceSpec, ...]


def _assemble_CGB(topology: Topology) -> _AssembledCGB:
    """Assemble C_FF, G_FF, B_F, V_src_vec from a topology.

    Does NOT solve; purely matrix construction.
    Shares the node-collection logic with _solve_settled but is independent
    of state — call this from any finite_rc entry point.

    Raises
    ------
    ValueError
        * topology.ground not in node set (build_topology must include it)
        * a ResistorSpec has R <= 0 (use absence of ResistorSpec for 'open';
          if you intentionally want ~0 R, model it as a near-short by a
          small-but-nonzero value, or add a dedicated ideal-short branch —
          don't silently treat R=0 as a connection)
    """
    # ---- 1. Collect nodes ----
    nodes: set[str] = set()
    for c in topology.caps:
        nodes.add(c.node_p); nodes.add(c.node_n)
    for r in topology.resistors:
        nodes.add(r.node_p); nodes.add(r.node_n)
    for s in topology.sources:
        nodes.add(s.node_p); nodes.add(s.node_n)

    if topology.ground not in nodes:
        raise ValueError(
            f"ground='{topology.ground}' not in node set; "
            f"build_topology must include topology.ground")

    ref = topology.ground
    free_list = tuple(sorted(nd for nd in nodes if nd != ref))
    node_list = (ref,) + free_list
    idx = {nd: i for i, nd in enumerate(node_list)}
    N = len(node_list)
    n_f = len(free_list)
    k = len(topology.sources)
    m_R = len(topology.resistors)

    # ---- 2. C_mat (full N x N, matching _solve_settled's assembly) ----
    C_mat = np.zeros((N, N))
    for c in topology.caps:
        i, j = idx[c.node_p], idx[c.node_n]
        C_mat[i, i] += c.C_value
        C_mat[j, j] += c.C_value
        C_mat[i, j] -= c.C_value
        C_mat[j, i] -= c.C_value

    # ---- 3. G_mat (from ResistorSpec; new vs settled) ----
    G_mat = np.zeros((N, N))
    for r in topology.resistors:
        if r.R <= 0.0:
            raise ValueError(
                f"Resistor {r.name!r} has R={r.R}; "
                f"omit it from topology.resistors for an open branch")
        g = 1.0 / r.R
        i, j = idx[r.node_p], idx[r.node_n]
        G_mat[i, i] += g
        G_mat[j, j] += g
        G_mat[i, j] -= g
        G_mat[j, i] -= g

    # ---- 4. B and V_src_vec (same as _solve_settled) ----
    B = np.zeros((N, k))
    V_src_vec = np.zeros(k)
    for s_i, s in enumerate(topology.sources):
        B[idx[s.node_p], s_i] += 1.0
        B[idx[s.node_n], s_i] -= 1.0
        V_src_vec[s_i] = s.V

    # ---- 5. Full-matrix free-block slices ----
    free_rows = [idx[nd] for nd in free_list]
    C_FF = C_mat[np.ix_(free_rows, free_rows)]
    G_FF = G_mat[np.ix_(free_rows, free_rows)]
    B_F = B[free_rows, :]

    # ---- 6. Resistor node indices in free-list coordinates ----
    rnode_idx: list[tuple[int, int]] = []
    for r in topology.resistors:
        i_p = free_list.index(r.node_p) if r.node_p != ref else -1
        i_n = free_list.index(r.node_n) if r.node_n != ref else -1
        rnode_idx.append((i_p, i_n))

    return _AssembledCGB(
        node_list=node_list,
        free_list=free_list,
        idx=idx,
        n_f=n_f, k=k, m_R=m_R,
        C_FF=C_FF, G_FF=G_FF, B_F=B_F, V_src_vec=V_src_vec,
        resistor_list=tuple(topology.resistors),
        resistor_node_idx=tuple(rnode_idx),
        source_list=tuple(topology.sources),
    )
     
def _compute_transfer_fraction(
    topology: Topology, state: State, state_end: State,
    config: TopologyConfig,
) -> tuple[float | None, bool | None, tuple[str, ...]]:
    """Compute (transfer_fraction, transfer_complete, warnings).

    For each capacitor C in the current topology:
        frac_C = 1 - |q_end - q_settled| / |q_init - q_settled|
    transfer_fraction = min(frac_C)  (worst cap)

    When |q_init - q_settled| is negligible (the capacitor starts already
    settled), the fraction is 0/0.  In that branch completion is judged from
    the ENDPOINT: |q_end - q_settled| <= transfer_tol * q_scale.  Entry
    equilibrium alone is not evidence of a valid end state.

    transfer_complete is the conjunction of per-capacitor evidence; it is not
    a threshold on the worst-case fraction alone, because the settled-at-entry
    branch has a different natural scale.

    q_settled is obtained by running _solve_settled on the UNEXPANDED
    topology for the same phase with the same initial State. If that
    reference is not available (settled status != 'completed', or the
    reference solve raises), return (None, None, warnings) — do not
    block the finite_rc result.
    """
    warnings_acc: list[str] = []

    # Use the exact unexpanded topology stored by _add_series_RC when present.
    # This keeps user-added capacitors/leakage that build_topology() cannot
    # reconstruct; the old fallback is kept for hand-built Topology objects.
    if topology.unexpanded is not None:
        ref_topo = topology.unexpanded
    else:
        Cg_spec = next(
            (c for c in topology.caps if c.name == "Cg"), None)
        if Cg_spec is None:
            return None, None, (
                "transfer_fraction: topology has no Cg and no unexpanded "
                "reference; cannot reconstruct unexpanded phase",)
        try:
            ref_topo = build_topology(
                topology.phase, config, Cg_spec.C_value)
        except NotImplementedError as exc:
            return None, None, (
                f"transfer_fraction: {type(exc).__name__}: {exc}",)

    try:
        ref = _solve_settled(ref_topo, state, 0.0,
                             skip_q_g_self_check=True)
    except ValueError as exc:
        return None, None, (
            f"transfer_fraction: settled reference raised "
            f"{type(exc).__name__}: {exc}",)
    if ref.status != "completed":
        return None, None, (
            f"transfer_fraction: settled reference status="
            f"{ref.status!r}",)

    q_init = state_to_qdict(state)
    q_end  = state_to_qdict(state_end)
    q_set  = state_to_qdict(ref.state_end)
    fractions: dict[str, float] = {}
    complete_by_cap: dict[str, bool] = {}
    ref_names = {c.name for c in ref_topo.caps}
    
    for cap in topology.caps:
        if cap.name not in ref_names:
            # Switch-terminal parasitics exist only after RC expansion; the
            # unexpanded reference has no equivalent state.  Exclude them from
            # transfer_fraction rather than comparing against a fake q_set=0.
            warnings_acc.append(
                f"transfer_fraction: {cap.name} has no settled reference "
                f"in the unexpanded topology; excluded from completion")
            continue
        # A capacitor newly introduced by this phase legitimately has q_i=0;
        # a capacitor not connected here retains its previous charge.
        n_i = q_init.get(cap.name, 0.0)
        n_e = q_end.get(cap.name, 0.0)
        n_s = q_set.get(cap.name, 0.0)
        denom = abs(n_i - n_s)
        err_end = abs(n_e - n_s)
        # Include a physical full-scale floor so an uncharged capacitor with
        # q_set=0 and a 1e-20 C numerical endpoint error is not judged against
        # a 1e-30 scale.
        q_scale = max(abs(n_i), abs(n_s), abs(n_e),
                      cap.C_value * abs(config.V_bus), 1e-30)
        if denom < 1e-9 * q_scale:
            # No measurable transfer was required.  Completion must still be
            # evidenced by the ENDPOINT: "already settled at entry" does not
            # say anything about where the integrator ended up.  This is the
            # counterexample that previously returned transfer_complete=True
            # for an initially equilibrated capacitor with a wrong q_end.
            cap_ok = err_end <= config.transfer_tol * q_scale
            fractions[cap.name] = 1.0 if cap_ok else 0.0
            complete_by_cap[cap.name] = bool(cap_ok)
            continue
        frac = 1.0 - err_end / denom
        fractions[cap.name] = max(0.0, min(1.0, frac))
        complete_by_cap[cap.name] = bool(
            fractions[cap.name] >= (1.0 - config.transfer_tol))
        
    if not fractions:
        return None, None, tuple(warnings_acc) + (
            "transfer_fraction: no capacitor has a settled reference",)
    worst_name = min(fractions, key=lambda k: fractions[k])
    tf = float(fractions[worst_name])
    # Complete is evidence per capacitor, not a threshold on the worst-case
    # fraction alone (the 0/0 case has a different natural scale).
    complete = bool(all(complete_by_cap.values()))
    
    detail = ", ".join(
        f"{k}:{v:.3e}{'' if complete_by_cap[k] else '!'}"
        for k, v in fractions.items())
    warnings_acc.append(
        f"transfer_fraction={tf:.6e} (worst cap={worst_name}, "
        f"tol={config.transfer_tol:.0e}, complete={complete}); "
        f"per-cap: {detail}")

    return tf, complete, tuple(warnings_acc)
  
def _mna_rank(singular_values: np.ndarray, shape: tuple[int, ...]) -> int:
    """Rank of a projected, dimensionless branch incidence matrix."""
    scale = max(1.0, float(singular_values[0])) if singular_values.size else 1.0
    tol = 8.0 * max(*shape, 1) * np.finfo(float).eps * scale
    return int(np.count_nonzero(singular_values > tol))


def _mna_decay_integral(rate: np.ndarray, duration: float) -> np.ndarray:
    """Integral of exp(-rate*t), including the zero-rate limit."""
    integral = np.full_like(rate, duration)
    np.divide(-np.expm1(-rate * duration), rate, out=integral, where=rate > 0.0)
    return integral


def _mna_bracketed_zeros(function, times, values) -> list[float]:
    """Find zero crossings on monotone intervals with known endpoints."""
    from scipy.optimize import brentq

    roots = [float(t) for t, value in zip(times, values) if value == 0.0]
    for t0, t1, value0, value1 in zip(times[:-1], times[1:], values[:-1], values[1:]):
        if value0 != 0.0 and value1 != 0.0 and np.signbit(value0) != np.signbit(value1):
            roots.append(brentq(function, t0, t1, xtol=np.finfo(float).tiny,
                                rtol=8 * np.finfo(float).eps, maxiter=256))
    return sorted(roots)


def _mna_exponential_zeros(rates: np.ndarray, amplitudes: np.ndarray,
                           duration: float) -> list[float]:
    """Bracket the zeros of a finite sum of decaying exponentials."""
    keep = amplitudes != 0.0
    rates = rates[keep]
    amplitudes = amplitudes[keep]
    if rates.size < 2:
        return []
    # Factor out the slowest exponential, which cannot change the sign.
    # Its coefficient becomes a constant. The derivative drops that term;
    # its zeros partition this sum into monotone intervals.
    rates = rates - rates[0]
    if rates[-1] == 0.0:
        return []
    derivative = -(rates[1:] / rates[-1]) * amplitudes[1:]
    roots = _mna_exponential_zeros(rates[1:], derivative, duration)
    times = sorted({0.0, duration, *roots})

    def evaluate(t):
        return float(amplitudes @ np.exp(-rates * t))

    return _mna_bracketed_zeros(evaluate, times, [evaluate(t) for t in times])


def _mna_stop_diagnostics(drv, x: float, duration: float, voltage_start: float,
                          rates: np.ndarray, amplitudes: np.ndarray):
    """Evaluate the minimum compressive contact force over a fixed-Cg phase."""
    # Combine equal decay rates before recursive zero bracketing.
    positive = rates > 0.0
    rates, groups = np.unique(rates[positive], return_inverse=True)
    weights = np.zeros(rates.size)
    np.add.at(weights, groups, amplitudes[positive])
    dc_voltage = voltage_start - float(np.sum(weights))
    fastest_rate = float(rates[-1]) if rates.size else 0.0

    def voltage(t):
        if t * fastest_rate < 0.5:
            return voltage_start + float(weights @ np.expm1(-rates * t))
        return dc_voltage + float(weights @ np.exp(-rates * t))

    roots = (_mna_exponential_zeros(rates, -(rates / fastest_rate) * weights, duration)
             if fastest_rate else [])
    times = sorted({0.0, duration, *roots})
    voltage_zeros = _mna_bracketed_zeros(voltage, times, [voltage(t) for t in times])
    times = np.array(sorted({*times, *voltage_zeros}))
    voltages = np.array([voltage(t) for t in times])
    coefficient = 0.5 * drv.dCg_dx(x)
    # The motion law evaluates Fk at the current electrode voltage. GCA's
    # spring is voltage-independent, so the stop force is affine in Vg².
    required = float(drv.gca.Fk([x, 0.0], np.array([voltage_start, drv.Fext]))
                     + drv.Fext)

    def force_margin(t):
        return coefficient * voltage(t)**2 - required

    margins = coefficient * voltages**2 - required
    minimum = int(np.argmin(margins))
    scale = max(abs(required), np.max(np.abs(coefficient * voltages**2)),
                np.finfo(float).tiny)
    tolerance = 64.0 * np.finfo(float).eps * scale
    below = np.flatnonzero(margins < -tolerance)
    release_time = float("nan")
    if below.size:
        first = int(below[0])
        if first == 0:
            release_time = 0.0
        else:
            release_candidates = _mna_bracketed_zeros(
                force_margin, times[:first + 1], margins[:first + 1])
            # The first substantial negative interval marks release. An
            # earlier zero-force tangent can still maintain contact.
            release_time = (release_candidates[-1] if release_candidates
                            else float(times[first - 1]))

    return {
        "V_g_start": float(voltages[0]),
        "V_g_end": float(voltages[-1]),
        "V_g_min": float(np.min(voltages)),
        "V_g_max": float(np.max(voltages)),
        "stop_force_margin_start": float(margins[0]),
        "stop_force_margin_end": float(margins[-1]),
        "stop_force_margin_min": float(margins[minimum]),
        "stop_force_min_time": float(times[minimum]),
        "stop_release_time": float(release_time),
        "Fext_applied": float(drv.Fext),
    }, (times, np.full(times.size, x), voltages)


def _mna_charge_node(load: CapSpec, ground: str) -> str:
    """Locate the actuator electrode, including a reversed Cg orientation."""
    return load.node_n if load.node_n == "G" or load.node_p == ground else load.node_p


def _motion_charge_diagnostics(q_samples: np.ndarray, load_index: int,
                               cap_at_electrode: np.ndarray,
                               resistor_charge: float,
                               source_constrained: bool):
    """Separate the load branch from the sum of oriented electrode plates."""
    trace = MotionChargeTrace(q_samples[load_index], cap_at_electrode @ q_samples)
    q_g, Q_G = trace
    diagnostics = {
        "q_g_start": float(q_g[0]), "q_g_end": float(q_g[-1]),
        "q_g_min": float(np.min(q_g)), "q_g_max": float(np.max(q_g)),
        "Q_G_start": float(Q_G[0]), "Q_G_end": float(Q_G[-1]),
        "Q_G_min": float(np.min(Q_G)), "Q_G_max": float(np.max(Q_G)),
        "Q_G_delta": float(Q_G[-1] - Q_G[0]),
        "Q_G_max_deviation": float(np.max(np.abs(Q_G - Q_G[0]))),
        "Q_G_resistor_net": resistor_charge,
    }
    if not source_constrained:
        diagnostics["Q_G_kcl_residual"] = diagnostics["Q_G_delta"] - resistor_charge
    return trace, diagnostics


def _solve_switch_mna(topology: Topology, state: State, duration: float,
                      config: TopologyConfig, *,
                      cold_source_step: bool = False,
                      stop_driver=None) -> PhaseResult:
    """Solve the fixed-x nodal MNA with exact linear RC modes.

    With source current positive into the network, the equations are
    C dv/dt + G v = B i and B.T v = V. Eliminate the voltage constraints
    and the capacitance-free nodes before propagating the dynamic voltages.
    Capacitor charges are recovered from their plate voltages at the endpoint.
    A cold source step accounts for the ideal bus connection from zero charge.
    A stop driver requests contact-force diagnostics along the RC trajectory.
    """
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError(f"invalid MNA duration {duration!r}")
    try:
        return _switch_mna_phase(
            topology, state, float(duration), config, cold_source_step, stop_driver)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return PhaseResult(topology.phase, state, "unsupported_topology",
                           warnings=(f"switch MNA: {exc}",))


def _switch_mna_phase(topology: Topology, state: State, duration: float,
                      config: TopologyConfig, cold_source_step: bool,
                      stop_driver) -> PhaseResult:
    warnings_acc: list[str] = []
    reference = topology.ground
    branches = (*topology.caps, *topology.resistors, *topology.sources)
    nodes = {node for branch in branches
             for node in (branch.node_p, branch.node_n)}
    if not nodes:
        return PhaseResult(topology.phase, state, "completed", duration=duration,
                           node_voltages={reference: 0.0})
    if reference not in nodes:
        topology = replace(topology, ground=min(nodes))
        warnings_acc.append(f"switch MNA: floating reference at {topology.ground}")

    # The incidence factors stamp C=A_c diag(C_cap) A_c.T and
    # G=A_r diag(1/R) A_r.T. Factoring the stamps keeps heat and source work
    # well conditioned when ON and OFF conductances differ by many decades.
    cgb = _assemble_CGB(topology)
    node_idx = {name: i for i, name in enumerate(cgb.free_list)}

    def incidence(elements):
        matrix = np.zeros((cgb.n_f, len(elements)))
        for j, element in enumerate(elements):
            if element.node_p in node_idx:
                matrix[node_idx[element.node_p], j] += 1.0
            if element.node_n in node_idx:
                matrix[node_idx[element.node_n], j] -= 1.0
        return matrix

    capacitors = np.array([c.C_value for c in topology.caps], dtype=float)
    if np.any(~np.isfinite(capacitors)) or np.any(capacitors <= 0.0):
        raise ValueError("all capacitor values must be positive and finite")
    if len({c.name for c in topology.caps}) != len(capacitors):
        raise ValueError("capacitor names must be unique")
    resistance = np.array([r.R for r in topology.resistors], dtype=float)
    if np.any(np.isnan(resistance)):
        raise ValueError("resistor values cannot be NaN")
    if not np.all(np.isfinite(cgb.V_src_vec)):
        raise ValueError("source voltages must be finite")
    cap_inc = incidence(topology.caps)
    res_inc = incidence(topology.resistors)
    weighted_res = res_inc.T / np.sqrt(resistance)[:, None]

    # v = bias + source_free @ z. Redundant consistent ideal sources can
    # share current arbitrarily, but the sum of their delivered work is unique.
    u_source, s_source, vh_source = np.linalg.svd(cgb.B_F, full_matrices=True)
    source_rank = _mna_rank(s_source, cgb.B_F.shape)
    constrained = u_source[:, :source_rank]
    source_free = u_source[:, source_rank:]
    bias = constrained @ ((vh_source[:source_rank] @ cgb.V_src_vec)
                          / s_source[:source_rank])
    source_scale = max(1.0, float(np.max(np.abs(cgb.V_src_vec), initial=0.0)))
    if np.max(np.abs(cgb.B_F.T @ bias - cgb.V_src_vec), initial=0.0) > 1e-12 * source_scale:
        raise ValueError("inconsistent ideal-voltage source constraints")

    # Use unweighted incidence for structural rank. The weighted SVD then
    # gives C-orthonormal voltage coordinates and capacitance-free directions.
    cap_free = source_free.T @ cap_inc
    cap_rank = _mna_rank(np.linalg.svd(cap_free, compute_uv=False), cap_free.shape)
    u_cap, s_cap, _ = np.linalg.svd(cap_free * np.sqrt(capacitors),
                                   full_matrices=True)
    dynamic = source_free @ (u_cap[:, :cap_rank] / s_cap[:cap_rank])
    algebraic = source_free @ u_cap[:, cap_rank:]
    cap_bias = cap_inc.T @ bias

    # Eliminate the capacitance-free nodes via their resistive KCL. Null
    # directions here change no branch voltage and take the minimum-norm gauge.
    res_algebraic = weighted_res @ algebraic
    conducting = np.isfinite(resistance)
    algebraic_inc = res_inc[:, conducting].T @ algebraic
    algebraic_rank = _mna_rank(np.linalg.svd(algebraic_inc, compute_uv=False),
                               algebraic_inc.shape)
    u_res, s_res, vh_res = np.linalg.svd(res_algebraic, full_matrices=False)
    res_bias = weighted_res @ bias
    res_dynamic = weighted_res @ dynamic
    res_basis = u_res[:, :algebraic_rank]
    correction = (vh_res[:algebraic_rank].T / s_res[:algebraic_rank]) @ res_basis.T
    offset = bias - algebraic @ (correction @ res_bias)
    dynamic = dynamic - algebraic @ (correction @ res_dynamic)
    res_offset = res_bias - res_basis @ (res_basis.T @ res_bias)
    res_dynamic -= res_basis @ (res_basis.T @ res_dynamic)

    # Capacitor history imposes net nodal charge on directions with no
    # source current. Infer omitted branch voltages from known plates when
    # adopting a partially populated state. A cold start has no plate charge
    # before the ideal bus is connected, so it takes the source-step limit.
    q_map = state_to_qdict(state)
    q_prev = np.array([q_map.get(c.name, 0.0) for c in topology.caps])
    if not np.all(np.isfinite(q_prev)):
        raise ValueError("initial capacitor charges must be finite")
    known = np.array([c.name in q_map for c in topology.caps], dtype=bool)
    missing = ~known
    cold_start = cold_source_step and not state.q_extra and not np.any(q_prev)
    if np.any(missing) and not cold_start:
        known_inc = cap_free[:, known].T
        u, singular, vh = np.linalg.svd(known_inc, full_matrices=True)
        rank = _mna_rank(singular, known_inc.shape)
        known_drop = q_prev[known] / capacitors[known] - cap_bias[known]
        known_coord = vh[:rank].T @ ((u[:, :rank].T @ known_drop) / singular[:rank])
        inferred_v = bias + source_free @ known_coord
        unobserved = source_free @ vh[rank:].T
        missing_inc = cap_inc[:, missing].T
        # Resolve undetermined differences by minimizing the stored energy
        # of the inferred capacitors, independent of floating voltage gauges.
        unobserved_inc = missing_inc @ unobserved
        inferred_rank = _mna_rank(np.linalg.svd(unobserved_inc, compute_uv=False),
                                  unobserved_inc.shape)
        weight = np.sqrt(capacitors[missing])
        u, singular, vh = np.linalg.svd(weight[:, None] * unobserved_inc,
                                        full_matrices=False)
        inferred_v -= unobserved @ (vh[:inferred_rank].T @ (
            (u[:, :inferred_rank].T @ (weight * (missing_inc @ inferred_v)))
            / singular[:inferred_rank]))
        q_prev[missing] = capacitors[missing] * (missing_inc @ inferred_v)
        U_inferred = 0.5 * float(np.sum(q_prev[missing] ** 2 / capacitors[missing]))
        warnings_acc.append(
            f"switch MNA: inferred missing capacitor history at branch "
            f"voltages (entry stored energy {U_inferred:.6e} J)")

    # The remaining KCL is y' = -Rmode.T (Roffset + Rmode y).
    # Its normal modes decay independently at the squared singular values.
    res_free_inc = res_inc[:, conducting].T @ source_free
    dissipative_rank = (_mna_rank(
        np.linalg.svd(res_free_inc, compute_uv=False), res_free_inc.shape)
        - algebraic_rank)
    u_mode, singular, vh_mode = np.linalg.svd(res_dynamic, full_matrices=True)
    rates = np.zeros(cap_rank)
    rates[:dissipative_rank] = singular[:dissipative_rank]**2
    modes = dynamic @ vh_mode.T
    cap_modes = cap_inc.T @ modes
    res_modes = np.zeros((len(resistance), cap_rank))
    res_modes[:, :dissipative_rank] = (
        u_mode[:, :dissipative_rank] * singular[:dissipative_rank])
    x_start = cap_modes.T @ (q_prev - capacitors * cap_bias)
    q_start = capacitors * (cap_inc.T @ offset + cap_modes @ x_start)
    x_eq = np.zeros_like(x_start)
    x_eq[:dissipative_rank] = (-u_mode[:, :dissipative_rank].T @ res_offset
                              / singular[:dissipative_rank])
    transient = x_start - x_eq
    scaled_rates = rates * duration
    x_end = np.where(scaled_rates < 0.5,
                     x_start + transient * np.expm1(-scaled_rates),
                     x_eq + transient * np.exp(-scaled_rates))
    v_end = offset + modes @ x_end
    q_end = capacitors * (cap_inc.T @ v_end)

    # Integrate each weighted resistor drop and its square analytically.
    # A weighted drop is the actual branch voltage times sqrt(1/R).
    res_dc = res_offset + res_modes @ x_eq
    amplitudes = res_modes * transient
    integral = _mna_decay_integral(rates, duration)
    pair_integral = _mna_decay_integral(rates[:, None] + rates, duration)
    res_transient_integral = amplitudes @ integral
    heat = (duration * res_dc**2 + 2.0 * res_dc * res_transient_integral
            + np.sum((amplitudes @ pair_integral) * amplitudes, axis=1))
    roundoff = (64.0 * np.finfo(float).eps * duration
                * (np.abs(res_dc) + np.sum(np.abs(amplitudes), axis=1))**2)
    if np.any(heat < -roundoff):
        raise ValueError("negative resistor energy beyond roundoff")
    heat = np.maximum(heat, 0.0)

    # Multiply the integrated KCL by the source-bias voltage to recover
    # V.T integral(i). Using q_prev here includes ideal source-connection
    # impulses as well as the finite-time current through the source.
    E_bus = float(cap_bias @ (q_end - q_prev)
                  + res_bias @ (duration * res_dc + res_transient_integral))
    delta_q_init = q_start - q_prev
    initial_heat = 0.5 * float(np.sum(delta_q_init**2 / capacitors))
    voltage_scale = max(source_scale, float(np.max(
        np.abs(q_prev / capacitors), initial=0.0)))
    if np.max(np.abs(delta_q_init / capacitors), initial=0.0) > 1e-12 * voltage_scale:
        warnings_acc.append(
            f"switch MNA: charge-conserving entry redistribution "
            f"(source work {float(cap_bias @ delta_q_init):+.6e} J, "
            f"loss {initial_heat:.6e} J)")
    else:
        initial_heat = 0.0

    energy_branch = {f"{r.kind}:{r.name}": float(e)
                     for r, e in zip(topology.resistors, heat)}
    resistor_charges = (duration * res_dc + res_transient_integral) / np.sqrt(resistance)
    charge_branch = {
        f"{r.kind}:{r.name}": float(q)
        for r, q in zip(topology.resistors, resistor_charges)
    }
    if initial_heat:
        energy_branch["initial:charge_redistribution"] = initial_heat
    E_R = float(np.sum(heat)) + initial_heat
    ground_dump = topology.loss_bucket == "ground_dump"
    node_v = {reference: 0.0, topology.ground: 0.0}
    node_v.update(zip(cgb.free_list, map(float, v_end)))
    state_end = qdict_into_state(
        state, {c.name: float(q) for c, q in zip(topology.caps, q_end)},
        cap_C={c.name: c.C_value for c in topology.caps})

    motion_diagnostics = {}
    motion_trace = None
    motion_charge_trace = None
    if stop_driver is not None:
        load_index = next((i for i, cap in enumerate(topology.caps)
                           if cap.name == "Cg"), None)
        if load_index is None:
            raise ValueError("stop force diagnostics require Cg")
        motion_diagnostics, motion_trace = _mna_stop_diagnostics(
            stop_driver, state.x, duration, q_start[load_index] / capacitors[load_index],
            rates, cap_modes[load_index] * transient)
        electrode = _mna_charge_node(topology.caps[load_index], topology.ground)
        if electrode in node_idx:
            elec_idx = node_idx[electrode]
            cap_at_electrode = cap_inc[elec_idx]
            res_at_electrode = res_inc[elec_idx]
        else:
            # The ground row of an incidence matrix is omitted from MNA.
            cap_at_electrode = -np.sum(cap_inc, axis=0)
            res_at_electrode = -np.sum(res_inc, axis=0)
        scaled_times = rates[:, None] * motion_trace[0]
        modes_at_times = np.where(
            scaled_times < 0.5,
            x_start[:, None] + transient[:, None] * np.expm1(-scaled_times),
            x_eq[:, None] + transient[:, None] * np.exp(-scaled_times))
        charges_at_times = capacitors[:, None] * (
            (cap_inc.T @ offset)[:, None] + cap_modes @ modes_at_times)
        charges_at_times[:, 0] = q_start
        charges_at_times[:, -1] = q_end
        motion_charge_trace, charge_diagnostics = _motion_charge_diagnostics(
            charges_at_times, load_index, cap_at_electrode,
            -float(res_at_electrode @ resistor_charges),
            any(electrode in (s.node_p, s.node_n) for s in topology.sources))
        motion_diagnostics.update(charge_diagnostics)

    fraction = complete = None
    if capacitors.size and duration > 0.0:
        q_dc = capacitors * (cap_inc.T @ offset
                             + cap_modes @ np.where(rates > 0.0, x_eq, x_start))
        delta_q = np.abs(q_start - q_dc)
        error = np.abs(q_end - q_dc)
        q_scale = np.maximum.reduce((np.abs(q_start), np.abs(q_end),
                                     np.abs(q_dc), capacitors * voltage_scale))
        transfer_scale = np.where(delta_q > 1e-9 * q_scale, delta_q, q_scale)
        progress = np.clip(1.0 - error / transfer_scale, 0.0, 1.0)
        fraction = float(np.min(progress))
        complete = bool(np.all(error <= config.transfer_tol * transfer_scale))

    return PhaseResult(
        topology.phase, state_end, "completed", duration=duration,
        E_bus=E_bus, E_R_transfer=0.0 if ground_dump else E_R,
        E_ground_dump=E_R if ground_dump else 0.0, E_R_branch=energy_branch,
        Q_R_branch=charge_branch,
        node_voltages=node_v, warnings=tuple(warnings_acc),
        motion_trace=motion_trace, motion_diagnostics=motion_diagnostics,
        motion_velocity_trace=(np.zeros_like(motion_trace[0])
                               if motion_trace is not None and state.xdot == 0.0 else None),
        motion_charge_trace=motion_charge_trace,
        transfer_fraction=fraction, transfer_complete=complete)


def _solve_switch_mna_at_stop(topology: Topology, state: State, duration: float,
                              cfg: TopologyConfig, drv, *,
                              release_expected: bool = False) -> PhaseResult:
    """Advance the RC network until the phase ends or stop contact opens."""
    step = _solve_switch_mna(topology, state, duration, cfg, stop_driver=drv)
    release_time = step.motion_diagnostics.get("stop_release_time", float("nan"))
    if step.status != "completed":
        return step
    if not np.isfinite(release_time):
        if release_expected:
            step.status = "ground_release_failed"
            step.warnings += ("grounding did not release the stop within the period",)
        return step
    step = _solve_switch_mna(
        topology, state, release_time, cfg, stop_driver=drv)
    if step.status == "completed":
        step.event = "stop_released"
        step.motion_diagnostics["stop_release_time"] = release_time
        if not release_expected:
            step.status = "stop_released"
            step.warnings += ("stop contact lost before the end of the phase",)
    return step


def _switch_motion_physics(drv):
    """Hoist constants for the existing parallel-plate and method-2 damping laws."""
    from GCA import GCA
    from adiabatic_sim_DoubleTank import AdiabaticDriverSim

    gca = drv.gca
    original_methods = (
        (getattr(drv, "Cg", None), AdiabaticDriverSim.Cg),
        (getattr(drv, "C_load", None), AdiabaticDriverSim.C_load),
        (getattr(drv, "dCg_dx", None), AdiabaticDriverSim.dCg_dx),
        (getattr(gca, "Fb", None), GCA.Fb),
        (getattr(gca, "Fk", None), GCA.Fk),
    )
    if not all(getattr(bound, "__func__", None) is original
               for bound, original in original_methods):
        def physics(x, velocity, voltage):
            u = np.array([voltage, drv.Fext])
            return (drv.C_load(x), drv.dCg_dx(x),
                    gca.Fb([x, velocity], u, calc_method=2)[0],
                    gca.Fk([x, velocity], u))
        return physics

    gf0, gb0 = float(gca.gf), float(gca.gb)
    C_factor = float(gca.Nfing * gca.process.eps0
                     * gca.process.t_SOI * gca.fingerL)
    C_parallel = float(drv.C_node_par)
    finger_width = (float(gca.fingerW) if hasattr(gca, "fingerW")
                    else float((gca.fingerWtip + gca.fingerWbase) / 2.0))
    t_SOI = float(gca.process.t_SOI)
    larger, smaller = max(float(gca.fingerL), t_SOI), min(float(gca.fingerL), t_SOI)
    damping_factor = float(gca.process.mu * gca.Nfing * larger
                           * smaller**3 * (1.0 - 0.58 * smaller / larger))
    substrate_factor = float(2.0 * gca.process.t_ox**3 * t_SOI)
    couette = float(gca.process.mu * gca.spineA / gca.process.t_ox)
    Fbcon = float(gca.Fbcon)
    k_support = float(gca.Fkcon * gca.k_support)
    x_impact = getattr(gca, "x_impact", None)
    k_impact = 0.0
    if x_impact is not None:
        Estar = gca.process.E / (1.0 - gca.process.v**2)
        inertia = gca.pawlW**3 * t_SOI / 12.0
        k_impact = float(gca.Fkcon * (3.0 * Estar * inertia / gca.pawlL**3)
                         / np.sin(gca.alpha))

    def physics(x, velocity, _voltage):
        x, velocity = float(x), float(velocity)
        gf, gb = gf0 - x, gb0 + x
        # Preserve the independent gap guards of Cg and dCg_dx.
        cf, cb = max(gf, 1e-9), max(gb, 1e-9)
        C = C_factor / cf + C_factor / cb + C_parallel
        dCdx = C_factor * (1.0 / cf**2 - 1.0 / cb**2)
        gf3, gb3 = gf**3, gb**3
        forward_adjust = ((4.0 * gf3 * finger_width + substrate_factor)
                          / (gf3 * finger_width + substrate_factor))
        backward_adjust = ((4.0 * gb3 * finger_width + substrate_factor)
                           / (gb3 * finger_width + substrate_factor))
        squeeze = damping_factor / gf3 * forward_adjust + damping_factor / gb3 * backward_adjust
        damping = Fbcon * (squeeze + couette) * velocity
        spring = k_support * x
        if x_impact is not None and x > x_impact:
            spring += k_impact * (x - x_impact)
        return C, dCdx, damping, spring

    return physics


def _solve_switch_mna_pullin(topology: Topology, entry: PhaseResult, drv,
                             duration: float, config: TopologyConfig, *,
                             direction: str = "pullin",
                             transition: tuple[str, str, float, int, str] | None = None,
                             stop_position: float | None = None) -> PhaseResult:
    """Integrate a switch network during precharge, pull-in or spring return.

    A precharge segment runs for its allotted time or until
    contact at the pull-in stop. A velocity reversal alone does not end
    precharge, because continued electrical charging can restart motion.

    The bus voltage is fixed. For the remaining nodes, KCL includes both
    C(x) dv/dt and the moving capacitor's Vg (dCg/dx) dx/dt contribution.
    """
    from scipy.integrate import solve_ivp

    if direction not in ("pullin", "return", "precharge"):
        raise ValueError(f"unknown actuator motion direction: {direction!r}")
    precharging = direction == "precharge"
    returning = direction == "return"
    travel_sign = -1 if returning else 1
    circuit = _assemble_CGB(topology)
    source, = topology.sources
    if source.node_n != topology.ground or source.node_p == topology.ground:
        raise ValueError("switch motion requires a bus source referenced to ground")
    bus = circuit.idx[source.node_p] - 1
    cap_pos = np.array([circuit.idx[cap.node_p] - 1 for cap in topology.caps])
    cap_neg = np.array([circuit.idx[cap.node_n] - 1 for cap in topology.caps])
    cap_idx = np.arange(len(topology.caps))
    cap_incidence = np.zeros((circuit.n_f + 1, cap_idx.size))
    cap_incidence[cap_pos, cap_idx] += 1.0
    cap_incidence[cap_neg, cap_idx] -= 1.0
    cap_incidence = cap_incidence[:-1]
    load_cap_idx = next(i for i, cap in enumerate(topology.caps)
                        if cap.name == "Cg")
    load = topology.caps[load_cap_idx]
    load_incidence = cap_incidence[:, load_cap_idx]
    electrode = _mna_charge_node(load, topology.ground)
    elec_idx = circuit.idx[electrode] - 1
    cap_at_electrode = (cap_incidence[elec_idx] if elec_idx >= 0
                        else -np.sum(cap_incidence, axis=0))

    # A flying-cap island can have a common-mode null direction even if
    # every node has a nonzero diagonal capacitance.
    free = np.flatnonzero(np.arange(circuit.n_f) != bus)
    cap_free = cap_incidence[free]
    basis, singular, _ = np.linalg.svd(cap_free, full_matrices=True)
    n_dynamic = _mna_rank(singular, cap_free.shape)
    projection = np.zeros((circuit.n_f, n_dynamic))
    projection[free] = (np.eye(free.size) if n_dynamic == free.size
                        else basis[:, :n_dynamic])
    fixed = np.zeros(circuit.n_f)
    fixed[bus] = source.V
    lift = projection.copy()
    G = circuit.G_FF
    G_electrode = G[elec_idx] if elec_idx >= 0 else -np.sum(G, axis=0)
    if n_dynamic < free.size:
        algebraic = np.zeros((circuit.n_f, free.size - n_dynamic))
        algebraic[free] = basis[:, n_dynamic:]
        G_a = algebraic.T @ G
        # Zero-conductance gauge directions take the minimum-norm value.
        correction = np.linalg.lstsq(
            G_a @ algebraic, G_a @ np.column_stack((fixed, lift)), rcond=None)[0]
        fixed -= algebraic @ correction[:, 0]
        lift -= algebraic @ correction[:, 1:]
    C_initial = projection.T @ circuit.C_FF @ projection
    G_dynamic = projection.T @ G
    load_direction = projection.T @ load_incidence
    # C(x) differs from the entry matrix by one Cg stamp. Solve the
    # fixed capacitance matrix once, then apply its rank-one inverse update.
    electric_map = np.linalg.solve(
        C_initial, np.column_stack((
            -G_dynamic @ fixed, -G_dynamic @ lift, load_direction)))
    electric_offset = electric_map[:, 0]
    electric_modes = electric_map[:, 1:1 + n_dynamic]
    inverse_load = electric_map[:, -1]
    load_inverse_load = float(load_direction @ inverse_load)
    load_offset = float(load_incidence @ fixed)
    load_modes = load_incidence @ lift
    bus_offset = float(G[bus] @ fixed)
    bus_modes = G[bus] @ lift
    electrode_offset = float(G_electrode @ fixed)
    electrode_modes = G_electrode @ lift

    cap_at_bus = (cap_pos == bus).astype(float) - (cap_neg == bus).astype(float)
    cap_C = np.array([cap.C_value for cap in topology.caps])
    r_pos, r_neg = np.array(circuit.resistor_node_idx).T
    conductance = 1.0 / np.array([r.R for r in topology.resistors])
    reference_fixed = np.append(fixed, 0.0)
    reference_modes = np.vstack((lift, np.zeros(n_dynamic)))
    drop_offset = reference_fixed[r_pos] - reference_fixed[r_neg]
    drop_modes = reference_modes[r_pos] - reference_modes[r_neg]

    gca = drv.gca
    physics = _switch_motion_physics(drv)
    external_force = float(drv.Fext)
    inverse_mass = 1.0 / gca.m_total
    heat_start = 5 + n_dynamic
    heat_end = heat_start + circuit.m_R
    q_g_integral = heat_end
    track_sg = returning and config.return_mode == "spring_recovery"
    sg_index = next((i for i, r in enumerate(topology.resistors)
                     if r.name == "R_SG"), None)
    if track_sg and sg_index is None:
        raise ValueError("spring return requires an explicit SG resistor branch")
    track_sb = config.bus_energy_diagnostics
    sb_index = next((i for i, r in enumerate(topology.resistors)
                     if r.name == "R_SB"), None)
    if track_sb and sb_index is None:
        raise ValueError("bus energy decomposition requires an explicit SB resistor")
    q_sb_integral = q_g_integral + 1 + int(track_sg)
    state_size = q_sb_integral + int(track_sb)
    st = entry.state_end

    x_target = (1e-3 if returning else 1.0) * gca.x_GCA
    stop_roundoff = 8.0 * np.spacing(x_target)
    starts_at_stop = (precharging and st.xdot <= 0.0
                      and abs(st.x - x_target) <= stop_roundoff)

    def reached_target(_t, y):
        offset = y[0] - x_target
        # Upon unloading, an inward-moving position can round to x_target.
        if starts_at_stop and abs(offset) <= stop_roundoff and y[1] <= 0.0:
            return -stop_roundoff
        return offset

    reached_target.terminal = True
    reached_target.direction = travel_sign

    def stall(_t, y):
        return y[1]

    # S0-on completion must be allowed to unload an initially stalled or
    # briefly rebounding actuator instead of terminating again at t=0.
    stall.terminal = not (returning and config.return_mode == "spring_recovery"
                          and topology.phase == "return")
    stall.direction = -travel_sign

    def dynamics(_t, y):
        x, velocity = float(y[0]), float(y[1])
        coordinates = y[2:2 + n_dynamic]
        Vg = float(load_offset + load_modes @ coordinates)
        capacitance, dCdx, damping, spring = physics(x, velocity, Vg)
        delta_C = capacitance - load.C_value
        uncorrected = (electric_offset + electric_modes @ coordinates
                       - inverse_load * (Vg * dCdx * velocity))
        correction = delta_C * float(load_direction @ uncorrected) / (
            1.0 + delta_C * load_inverse_load)
        dvdt = uncorrected - inverse_load * correction
        Fes = 0.5 * Vg**2 * dCdx
        drops = drop_offset + drop_modes @ coordinates
        result = np.empty(state_size)
        result[0] = velocity
        result[1] = (Fes - damping - spring - external_force) * inverse_mass
        result[2:2 + n_dynamic] = dvdt
        result[2 + n_dynamic] = source.V * (bus_offset + bus_modes @ coordinates)
        result[3 + n_dynamic] = Fes * velocity
        result[4 + n_dynamic] = damping * velocity
        result[heat_start:heat_end] = conductance * drops**2
        result[q_g_integral] = -(electrode_offset + electrode_modes @ coordinates)
        if track_sg:
            result[q_g_integral + 1] = conductance[sg_index] * drops[sg_index]
        if track_sb:
            result[q_sb_integral] = conductance[sb_index] * drops[sb_index]
        return result

    entry_v = np.array([entry.node_voltages[node] for node in circuit.free_list])
    y0 = np.concatenate(([st.x, st.xdot], projection.T @ entry_v,
                         np.zeros(4 + circuit.m_R + int(track_sg) + int(track_sb))))
    mech_rtol, mech_atol = drv._get_solver_tolerances(2)
    voltage_scale = max(abs(source.V), np.max(np.abs(entry_v)), 1e-12)
    C_stroke = drv.C_load(gca.x_GCA)
    energy_scale = max(C_stroke * voltage_scale**2, 1e-30)
    charge_scale = max(C_stroke, float(np.abs(cap_at_electrode) @ cap_C)) * voltage_scale
    atol = np.concatenate((
        np.minimum(mech_atol, config.elec_atol * mech_atol / mech_rtol),
        np.full(n_dynamic, config.elec_atol * voltage_scale),
        np.full(3 + circuit.m_R, config.elec_atol * energy_scale),
        np.full(1 + int(track_sg) + int(track_sb), config.elec_atol * charge_scale),
    ))
    events = [reached_target] if precharging else [reached_target, stall]
    transition_index = None
    if transition is not None:
        p, n, threshold, event_direction, _ = transition
        pi, ni = circuit.idx[p] - 1, circuit.idx[n] - 1
        event_offset = reference_fixed[pi] - reference_fixed[ni] - threshold
        event_modes = reference_modes[pi] - reference_modes[ni]

        def voltage_transition(_t, y):
            return float(event_offset + event_modes @ y[2:2 + n_dynamic])

        voltage_transition.direction = event_direction
        voltage_transition.terminal = True
        transition_index = len(events)
        events.append(voltage_transition)
    position_index = None
    if stop_position is not None:
        def position_exit(_t, y):
            return y[0] - stop_position
        position_exit.direction = -1
        position_exit.terminal = True
        position_index = len(events)
        events.append(position_exit)
    method = config.switch_motion_method
    if method not in ("LSODA", "Radau"):
        raise ValueError(f"unknown switch motion method: {method!r}")
    # The multistep solver needs tighter local tolerances for the same
    # accumulated source-work and branch-heat accuracy as Radau.
    tolerance_factor = 0.003 if method == "LSODA" else 1.0
    sol = solve_ivp(
        dynamics, (0.0, duration), y0, method=method,
        rtol=min(mech_rtol, config.elec_rtol) * tolerance_factor,
        atol=atol * tolerance_factor, max_step=2e-6, events=events)
    y_end = sol.y[:, -1]
    x, velocity = map(float, y_end[:2])
    v_end = fixed + lift @ y_end[2:2 + n_dynamic]
    end_v_with_ground = np.append(v_end, 0.0)
    end_cap_C = cap_C.copy()
    end_cap_C[load_cap_idx] = drv.C_load(x)
    end_q = end_cap_C * (
        end_v_with_ground[cap_pos] - end_v_with_ground[cap_neg])
    initial_q = state_to_qdict(st)
    q_start = np.array([initial_q[cap.name] for cap in topology.caps])
    E_bus_res, W_es, W_damp = map(float, y_end[2 + n_dynamic:5 + n_dynamic])
    heat = y_end[heat_start:heat_end]
    Q_G_resistor_net = float(y_end[q_g_integral])
    # Integrated source KCL includes the displacement charge on the bus plates.
    E_bus = E_bus_res + source.V * float(cap_at_bus @ (end_q - q_start))
    E_R = float(np.sum(heat))
    dU_caps = 0.5 * float(np.sum(end_q**2 / end_cap_C - q_start**2 / cap_C))
    dU_mech = drv.U_s(x) - drv.U_s(st.x) + (
        0.5 * gca.m_total * (velocity**2 - st.xdot**2))
    W_ext = drv.Fext * (x - st.x)
    elec_residual = E_bus - dU_caps - E_R - W_es
    mech_residual = W_es - dU_mech - W_damp - W_ext
    # Keep single-point traces for a zero-time coupled phase.
    samples = slice(0, 1) if sol.t[-1] == 0.0 else slice(None)
    times = sol.t[samples]
    positions = sol.y[0, samples]
    voltages = fixed[:, None] + lift @ sol.y[2:2 + n_dynamic, samples]
    cap_voltages = cap_incidence.T @ voltages
    voltage_samples = cap_voltages[load_cap_idx]
    charge_samples = cap_C[:, None] * cap_voltages
    charge_samples[load_cap_idx] = (
        np.array([drv.C_load(position) for position in positions]) * voltage_samples)
    charge_samples[:, 0] = q_start
    charge_samples[:, -1] = end_q
    charge_trace, charge_diagnostics = _motion_charge_diagnostics(
        charge_samples, load_cap_idx, cap_at_electrode, Q_G_resistor_net,
        electrode in (source.node_p, source.node_n))
    reached = bool(sol.t_events[0].size)
    transitioned = bool(transition_index is not None and sol.t_events[transition_index].size)
    positioned = bool(position_index is not None and sol.t_events[position_index].size)
    stalled = bool(not precharging and sol.t_events[1].size)
    complete = reached or (precharging and sol.status == 0) or transitioned or positioned
    # A custom return phase may end at a real stall so S0 can take over.
    complete = complete or (transition is not None and returning and (stalled or sol.status == 0))
    status = "completed" if complete else f"{direction}_failed"
    event = ("returned" if returning else "pulled_in") if reached else None
    if transitioned:
        event = transition[-1]
    elif positioned:
        event = "recovery_position_exit"
    elif stalled and transition is not None:
        event = "return_stalled"
    elif transition is not None and sol.status == 0 and not reached:
        event = "transition_timeout"
    warnings = () if sol.success else (str(sol.message),)
    if not sol.success:
        status = "solver_failed"
    state_end = qdict_into_state(
        st._replace(x=x, xdot=velocity),
        {cap.name: float(q) for cap, q in zip(topology.caps, end_q)},
        {cap.name: float(C) for cap, C in zip(topology.caps, end_cap_C)},
    )
    return PhaseResult(
        phase=topology.phase, state_end=state_end, status=status,
        event=event, duration=float(sol.t[-1]),
        E_bus=E_bus, E_R_transfer=E_R, W_damp=W_damp, W_ext=W_ext,
        E_R_branch={f"{r.kind}:{r.name}": float(e)
                    for r, e in zip(topology.resistors, heat)},
        Q_R_branch={**({"switch:R_SG": float(y_end[q_g_integral + 1])} if track_sg else {}),
                    **({"switch:R_SB": float(y_end[q_sb_integral])} if track_sb else {})},
        node_voltages={topology.ground: 0.0,
                       **dict(zip(circuit.free_list, map(float, v_end)))},
        warnings=warnings, n_ivp_steps=sol.t.size - 1,
        motion_trace=(times, positions, voltage_samples),
        motion_velocity_trace=sol.y[1, samples].copy(),
        motion_charge_trace=charge_trace,
        motion_node_voltages=(dict(zip(circuit.free_list, voltages)) if track_sg else {}),
        motion_diagnostics={
            **charge_diagnostics,
            "W_es": W_es,
            "V_g_start": float(voltage_samples[0]),
            "V_g_end": float(voltage_samples[-1]),
            "V_g_min": float(np.min(voltage_samples)),
            "V_g_max": float(np.max(voltage_samples)),
            "electrical_residual": elec_residual,
            "electrical_residual_rel": abs(elec_residual) / max(
                abs(E_bus), abs(dU_caps), E_R, abs(W_es), 1e-30),
            "mechanical_residual": mech_residual,
            "Fext_applied": external_force,
            "mechanical_residual_rel": abs(mech_residual) / max(
                abs(W_es), abs(dU_mech), abs(W_damp), abs(W_ext), 1e-30),
        },
    )


def _solve_finite_rc(topology: Topology, state: State,
                     duration: float,
                     config: TopologyConfig) -> PhaseResult:
    """Finite-RC solver, q-formulation.

    State integrated: y = [q_1..q_m ; E_R ; E_src].
    _init_from_state is used only as a t=0+ consistency check;
    if it raises, we surface incompatible/unsupported status.
    """
    phase = topology.phase
    warnings_acc: list[str] = []

    # ---- 1. Assemble matrices ----
    try:
        cgb = _assemble_CGB(topology)
    except ValueError as exc:
        return PhaseResult(
            phase=phase, state_end=state, status="unsupported_topology",
            duration=float(duration),
            warnings=(str(exc),))

    # ---- 2. t=0+ consistency check from State.q_i ----
    try:
        init = _init_from_state(topology, state, cgb)
    except ValueError as exc:
        msg = str(exc)
        if "incompatible" in msg:
            status = "incompatible_initial_state"
        elif "unsupported" in msg:
            status = "unsupported_initial_state"
        else:
            status = "init_failed"
        return PhaseResult(
            phase=phase, state_end=state, status=status,
            duration=float(duration), warnings=(msg,))
    warnings_acc.extend(init.warnings)

    # ---- 2b. Physical scales for the dimensional atol vector ----
    V_scale, q_scale, E_scale = _finite_rc_state_scales(topology, state)
    atol_q = float(config.elec_atol) * q_scale
    atol_E = float(config.elec_atol) * E_scale

    # ---- 3. Duration <= 0: no time evolution ----
    if duration <= 0.0:
        node_v = {
            nd: (0.0 if i == 0 else float(init.v_F_init[i - 1]))
            for i, nd in enumerate(cgb.node_list)}
        return PhaseResult(
            phase=phase, state_end=state, status="completed",
            E_bus=0.0, E_R_transfer=0.0, E_ground_dump=0.0,
            duration=0.0,
            node_voltages=node_v,
            elec_rtol=config.elec_rtol, elec_atol=config.elec_atol,
            elec_atol_q=atol_q, elec_atol_E=atol_E,
            elec_q_scale=q_scale, elec_E_scale=E_scale,
            n_ivp_steps=0, n_event_calls=0,
            transfer_fraction=None, transfer_complete=None,
            warnings=tuple(warnings_acc) + (
                "duration == 0: no dissipative charge transfer",))

    # ---- 4. Integrate (q-formulation) ----
    # Pin pure floating-voltage gauges once; the same matrix is reused for the
    # end-of-step voltage reconstruction, so integrator and output share a gauge.
    S_q, C_vec = _init_S_q(cgb, topology)
    S_q_pin, gauge_warn = _pin_S_q_gauge(
        S_q, cgb.n_f, node_names=cgb.free_list)
    if S_q_pin is None:
        return PhaseResult(
            phase=phase, state_end=state, status="unsupported_topology",
            duration=float(duration),
            warnings=tuple(warnings_acc) + gauge_warn)
    S_q = S_q_pin
    for w in gauge_warn:
        if w not in warnings_acc:
            warnings_acc.append(w)

    y_end, err, sol = _integrate_dae_q(
        cgb, topology, state, duration, config, S_q=S_q, C_vec=C_vec)
    if err is not None or y_end is None:
        t_end = (float(sol.t[-1])
                 if sol is not None and sol.t.size else 0.0)
        status = ("unsupported_topology"
                  if "unsupported_topology" in (err or "")
                  else "dae_failed")
        return PhaseResult(
            phase=phase, state_end=state, status=status,
            duration=t_end,
            warnings=tuple(warnings_acc) + (err or "integration failed",))

    # ---- 5. Unpack ----
    m_caps = len(topology.caps)
    q_end     = y_end[:m_caps]
    E_R_end   = y_end[m_caps:m_caps + cgb.m_R]
    E_src_end = float(y_end[m_caps + cgb.m_R])

    # ---- 6. Reconstruct v(end) for node_voltages output ----
    rhs_q_end = np.zeros(cgb.n_f + m_caps + cgb.k)
    rhs_q_end[cgb.n_f:cgb.n_f + m_caps] = q_end / C_vec
    rhs_q_end[cgb.n_f + m_caps:] = cgb.V_src_vec
    sol_end = np.linalg.solve(S_q, rhs_q_end)
    v_end = sol_end[:cgb.n_f]

    V_full = np.zeros(len(cgb.node_list))
    for i, nd in enumerate(cgb.free_list):
        V_full[i + 1] = v_end[i]

    # algebraic residual diagnostic
    if cgb.k > 0:
        src_res = float(np.linalg.norm(
            cgb.B_F.T @ v_end - cgb.V_src_vec))
        scale_v = max(1.0, float(np.abs(cgb.V_src_vec).max()))
        if src_res > 1e-6 * scale_v:
            warnings_acc.append(
                f"end algebraic-constraint residual = "
                f"{src_res:.3e} V (> 1e-6·V_src)")

    # ---- 7. Update State directly from q_end ----
    merged = dict(state_to_qdict(state))
    for j, cap in enumerate(topology.caps):
        merged[cap.name] = float(q_end[j])
    state_end = qdict_into_state(
        state, merged,
        cap_C={c.name: c.C_value for c in topology.caps})

    # ---- 8. Per-branch energy dict ----
    E_R_branch: dict[str, float] = {}
    for p, rspec in enumerate(cgb.resistor_list):
        E_R_branch[f"{rspec.kind}:{rspec.name}"] = float(E_R_end[p])

    # ---- 9. Energy classification ----
    E_R_total = float(np.sum(E_R_end))
    if topology.phase == "gca_ground":
        E_R_transfer = 0.0
        E_ground_dump = E_R_total
    else:
        E_R_transfer = E_R_total
        E_ground_dump = 0.0

    # ---- 10. Transfer completion ----
    tf_fraction, tf_complete, tf_warn = _compute_transfer_fraction(
        topology, state, state_end, config)
    warnings_acc.extend(tf_warn)

    # ---- 11. Node voltages dict ----
    node_v = {nd: float(V_full[cgb.idx[nd]]) for nd in cgb.node_list}

    warnings_acc.append(
        f"finite_rc(q): {len(sol.t)} steps, "
        f"rtol={config.elec_rtol:.0e}, "
        f"atol={config.elec_atol:.0e} (dimensionless full scale) -> "
        f"atol_q={atol_q:.2e} C, atol_E={atol_E:.2e} J")

    return PhaseResult(
        phase=phase, state_end=state_end, status="completed",
        E_bus=float(E_src_end),
        E_R_transfer=E_R_transfer,
        E_ground_dump=E_ground_dump,
        duration=(float(sol.t[-1])
                  if sol is not None and sol.t.size else 0.0),
        node_voltages=node_v,
        elec_rtol=config.elec_rtol,
        elec_atol=config.elec_atol,
        elec_atol_q=atol_q,
        elec_atol_E=atol_E,
        elec_q_scale=q_scale,
        elec_E_scale=E_scale,
        n_ivp_steps=len(sol.t),
        n_event_calls=0,
        transfer_fraction=tf_fraction,
        transfer_complete=tf_complete,
        E_R_branch=E_R_branch,
        warnings=tuple(warnings_acc),
    )
    
def _resolve_floating_network(A_scaled: np.ndarray, rhs: np.ndarray,
                              n_f: int, k: int
                              ) -> tuple[np.ndarray, np.ndarray, int, list]:
    """Pin one reference potential to V=0 per floating block when A is rank deficient.

    Return (A_pinned, rhs_pinned, n_pins, pin_info).
    - No floating blocks: n_pins=0, pin_info=[]; return the original matrix and rhs.
    - Resolvable floating blocks: n_pins>0; pin_info[i] describes the node set
      associated with the ith reference pin.
    - Unresolvable cases (conflicting constraints or mixed null vectors):
      raise ValueError.
    """
    if n_f + k == 0:
        return A_scaled, rhs, 0, []
    rank = np.linalg.matrix_rank(A_scaled)
    if rank == n_f + k:
        return A_scaled, rhs, 0, []

    u, s, vh = np.linalg.svd(A_scaled, full_matrices=True)
    null_basis = vh[rank:]
    floating_blocks: list[frozenset[int]] = []
    for nv in null_basis:
        lam_part = nv[n_f:]
        if np.linalg.norm(lam_part) > 1e-8 * np.linalg.norm(nv):
            raise ValueError(
                "null vector 含 λ 分量；源约束冗余或互相矛盾，不能靠 "
                "参考 pin 解决")
        nodes_in_block = frozenset(
            int(i) for i in np.where(np.abs(nv[:n_f]) > 1e-8)[0])
        if not nodes_in_block:
            raise ValueError(
                "null vector 全零但在列空间外；矩阵退化异常")
        if nodes_in_block not in floating_blocks:
            floating_blocks.append(nodes_in_block)

    n_pins = len(floating_blocks)
    n_old = n_f + k
    new_A = np.zeros((n_old + n_pins, n_old + n_pins))
    new_A[:n_old, :n_old] = A_scaled
    new_rhs = np.zeros(n_old + n_pins)
    new_rhs[:n_old] = rhs
    pin_info = []
    for p_i, block in enumerate(floating_blocks):
        ref_node = min(block)
        new_A[n_old + p_i, ref_node] = 1.0
        new_A[ref_node, n_old + p_i] = 1.0
        new_rhs[n_old + p_i] = 0.0
        pin_info.append({
            "nodes": sorted(block),
            "ref_node": ref_node,
            "pinned_voltage": 0.0,
        })
    return new_A, new_rhs, n_pins, pin_info


def _add_series_RC(topo: Topology, config: TopologyConfig) -> Topology:
    """Expand each capacitor (and each bus source) into an explicit RC branch.

    For each capacitor C in topo.caps, name n:
        positive plate : existing C.node_p              (kept)
        negative plate : n_n = f"{n}_n"                 (new node)
        switch far end : existing C.node_n              (kept)
        CapSpec(n, C_value, node_p=C.node_p, node_n=n_n)
        ResistorSpec(f"R_{n}", R=R_n, node_p=n_n, node_n=C.node_n, kind=...)

    For the bus source:
        ideal terminal : ideal_p = f"{src.name}_ideal_p"   (new node)
        bus physical   : existing src.node_p               (kept)
        SourceSpec("bus", V, node_p=ideal_p, node_n=src.node_n)
        ResistorSpec("R_bus", R=config.R_bus,
                     node_p=ideal_p, node_n=src.node_p, kind="bus")

    If a resistor value is <= 0, the branch stays at zero resistance and the
    capacitor's negative plate connects directly to the original node.

    Existing resistors are preserved, not replaced:
      * a resistor whose endpoints span exactly one capacitor's original
        plates and whose kind is not 'switch'/'bus' is treated as a
        capacitor-parallel element (leakage) and moved to the new cap plate;
      * a 'switch'/'bus' resistor keeps its original terminals;
      * every other resistor keeps its original terminals;
      * new series resistors get a unique name if ``R_<cap>``/``R_bus`` is
        already taken.
    """
    cap_R = {"C1": config.R1, "C2": config.R2,
             "C3": config.R3, "Cg": config.R_g}

    new_caps: list[CapSpec] = []
    # Never rebuild this list from scratch: real/leakage resistors already in
    # the topology must survive the series-RC expansion.
    new_resistors: list[ResistorSpec] = list(topo.resistors)
    used_names = {r.name for r in new_resistors}

    def unique_name(base: str) -> str:
        if base not in used_names:
            used_names.add(base)
            return base
        k = 2
        while f"{base}_{k}" in used_names:
            k += 1
        name = f"{base}_{k}"
        used_names.add(name)
        return name

    for cap in topo.caps:
        R_val = cap_R.get(cap.name, 0.0)
        if R_val <= 0.0:
            new_caps.append(cap)
            continue
        plate_n = f"{cap.name}_n"
        new_caps.append(replace(cap, node_n=plate_n))
        # Leakage across the capacitor (same two original plates, kind not
        # 'switch'/'bus') follows the capacitor's negative plate; a resistor
        # explicitly marked as a switch stays on the switch side.
        for ri, r in enumerate(new_resistors):
            if r.kind in ("switch", "bus"):
                continue
            same_plates = (
                {r.node_p, r.node_n} == {cap.node_p, cap.node_n})
            if not same_plates:
                continue
            if r.node_p == cap.node_n and r.node_p != cap.node_p:
                new_resistors[ri] = replace(r, node_p=plate_n)
            elif r.node_n == cap.node_n and r.node_n != cap.node_p:
                new_resistors[ri] = replace(r, node_n=plate_n)
        new_resistors.append(ResistorSpec(
            name=unique_name(f"R_{cap.name}"),
            R=R_val,
            node_p=plate_n,
            node_n=cap.node_n,
            kind="gca" if cap.name == "Cg" else "capacitor",
        ))

    new_sources: list[SourceSpec] = []
    for src in topo.sources:
        if src.name == "bus" and config.R_bus > 0.0:
            ideal_p = f"{src.name}_ideal_p"
            new_resistors.append(ResistorSpec(
                name=unique_name("R_bus"),
                R=config.R_bus,
                node_p=ideal_p,
                node_n=src.node_p,
                kind="bus",
            ))
            new_sources.append(replace(src, node_p=ideal_p))
        else:
            new_sources.append(src)

    return replace(topo,
                   caps=tuple(new_caps),
                   sources=tuple(new_sources),
                   resistors=tuple(new_resistors),
                   unexpanded=(topo.unexpanded
                               if topo.unexpanded is not None else topo))


_SWITCH_C_FIELD = {
    "R_bus": "C_switch_bus",
    "R_C1": "C_switch_C1",
    "R_C2": "C_switch_C2",
    "R_C3": "C_switch_C3",
    "R_Cg": "C_switch_gca",
}


def _apply_switch_parasitics(expanded: Topology,
                             config: TopologyConfig) -> Topology:
    """Add switch-terminal parasitics across the actual closed branches.

    The switch terminals are the endpoints of the explicit series resistor
    created by _add_series_RC (R_C1, R_bus, R_Cg, ...).  A zero-C spec is kept
    for the mapping table but not inserted; only C>0 becomes a CapSpec.
    Open switches have no resistor branch in this phase and are therefore not
    inserted (their charge history is retained by State if they were active in
    an earlier phase).
    """
    p = config.parasitics
    specs = list(expanded.parasitics)
    switches: list[SwitchSpec] = []
    active: list[CapSpec] = []
    for r in expanded.resistors:
        switches.append(SwitchSpec(
            name=f"SW_{r.name}", node_p=r.node_p, node_n=r.node_n,
            phase=expanded.phase, closed=True, R=float(r.R)))
        field_name = _SWITCH_C_FIELD.get(r.name)
        C = float(getattr(p, field_name)) if field_name else 0.0
        spec_name = f"Cpar_switch_{r.name}"
        specs.append(ParasiticSpec(
            name=spec_name, kind="switch", C=C,
            node_p=r.node_p, node_n=r.node_n, switch=r.name,
            recovery=f"same branch as {r.name}; closed in this phase"))
        if np.isfinite(C) and C > 0.0:
            active.append(CapSpec(spec_name, C, r.node_p, r.node_n))
        elif not np.isfinite(C) or C < 0.0:
            raise ValueError(
                f"parasitic {spec_name!r} has invalid C={C!r}")
    return replace(expanded,
                   caps=expanded.caps + tuple(active),
                   parasitics=tuple(specs),
                   switches=tuple(switches))


def build_topology_rc(phase: str, config: TopologyConfig,
                      C_load_value: float) -> Topology:
    """finite_rc topology: every capacitor and the bus source is an explicit
    RC branch with independent element-terminal nodes.

    Call only when config.electrical_model == 'finite_rc' — the settled path
    uses build_topology() directly.
    """
    if config.topology_model == "switches":
        # Switch resistors are already at the contacts; do NOT add series RC.
        return build_topology_switches(phase, config, C_load_value)
    if config.topology_model != "legacy":
        raise ValueError(f"unknown topology_model={config.topology_model!r}")
    core = _build_topology_core(phase, config, C_load_value)
    specs = _base_parasitic_specs(phase, core, config)
    # Settled reference: series R is a DC short, so active parasitics connect
    # directly between their physical terminals.
    settled_base = _apply_active_parasitics(
        core, specs, config, split_rc=False)
    # RC network: legacy caps/sources first, then active parasitics with their
    # own plate + series R, then switch-terminal parasitics.
    expanded = _add_series_RC(
        replace(core, parasitics=specs), config)
    expanded = _apply_active_parasitics(
        expanded, specs, config, split_rc=True)
    expanded = _apply_switch_parasitics(expanded, config)
    return replace(expanded, unexpanded=settled_base)

# ---------------------------------------------------------------
# DAE rhs and mass matrix for the finite_rc solver.
# State order: [v_F | i_s | E_R (per branch) | E_src].
# ---------------------------------------------------------------

def _init_S_q(cgb: _AssembledCGB,
              topology: Topology) -> tuple[np.ndarray, np.ndarray]:
    """Precompute the q-formulation matrix S_q and the per-cap C vector.

    S_q = [[G_FF, M_cap, B_F], [M_cap^T, 0, 0], [B_F^T, 0, 0]]
    size (n_f + m + k). Caps ordered as topology.caps.
    """
    n_f, k, m = cgb.n_f, cgb.k, len(topology.caps)
    M_cap = np.zeros((n_f, m))
    C_vec = np.zeros(m)
    for j, cap in enumerate(topology.caps):
        pi = _node_idx(cgb, cap.node_p)
        ni = _node_idx(cgb, cap.node_n)
        if pi >= 0: M_cap[pi, j] += 1.0
        if ni >= 0: M_cap[ni, j] -= 1.0
        C_vec[j] = cap.C_value
    size = n_f + m + k
    S_q = np.zeros((size, size))
    S_q[:n_f, :n_f]              = cgb.G_FF
    S_q[:n_f, n_f:n_f+m]         = M_cap
    S_q[:n_f, n_f+m:]            = cgb.B_F
    S_q[n_f:n_f+m, :n_f]         = M_cap.T
    S_q[n_f+m:, :n_f]            = cgb.B_F.T
    return S_q, C_vec


def _pin_S_q_gauge(
    S_q: np.ndarray, n_f: int,
    node_names: tuple[str, ...] | None = None,
    tol: float = 1e-8,
) -> tuple[np.ndarray | None, tuple[str, ...]]:
    """Make S_q nonsingular for legal floating voltage blocks.

    A floating block contributes one purely capacitive null direction
    ``[v_const, 0, 0]``.  ``_init_from_state`` already pins such a block in its
    initial MNA; the time integrator must use the *same* gauge, otherwise a
    legal floating network initializes successfully and is then rejected as
    ``unsupported_topology``.

    The fix is the standard MNA gauge replacement: for one node per floating
    block, replace its KCL row by ``v_ref = 0``.  The omitted KCL row is the
    sum of the remaining rows in that block (no source/resistor to ground), so
    charge conservation is preserved.  The KCL right-hand side is zero, hence
    the RHS vector does not change.

    Returns (pinned S_q, warnings).  ``None`` means the rank deficiency is not
    a pure voltage gauge (e.g. a current-distribution redundancy), which this
    solver does not silently paper over.
    """
    S = np.array(S_q, dtype=float, copy=True)
    size = S.shape[0]
    pinned: list[int] = []
    warnings: list[str] = []

    for _ in range(n_f + 1):
        if np.linalg.matrix_rank(S) == size:
            return S, tuple(warnings)
        U, s, Vt = np.linalg.svd(S, full_matrices=False)
        rank = int(np.sum(
            s > max(S.shape) * np.finfo(float).eps * (s[0] if s.size else 1.0)))
        null_vectors = Vt[rank:]
        chosen: int | None = None
        for nv in null_vectors:
            norm_nv = float(np.linalg.norm(nv))
            tail = float(np.linalg.norm(nv[n_f:]))
            if tail > tol * max(norm_nv, 1e-300):
                return None, (
                    "unsupported_topology: S_q is rank-deficient but the "
                    "null vector has current components "
                    f"(|i|/|null|={tail / max(norm_nv, 1e-300):.2e}); "
                    "only pure floating-voltage gauges can be pinned",)
            v_part = nv[:n_f]
            vmax = float(np.abs(v_part).max()) if v_part.size else 0.0
            if vmax <= 0.0:
                continue
            for ref in np.argsort(-np.abs(v_part)):
                if abs(v_part[ref]) <= 1e-12 * vmax:
                    break
                if int(ref) not in pinned:
                    chosen = int(ref)
                    break
            if chosen is not None:
                break
        if chosen is None:
            return None, (
                "unsupported_topology: S_q rank-deficient, but no unpinned "
                "pure-voltage gauge direction was found",)
        pinned.append(chosen)
        S[chosen, :] = 0.0
        S[chosen, chosen] = 1.0
        name = (node_names[chosen]
                if node_names is not None and chosen < len(node_names)
                else str(chosen))
        warnings.append(
            f"gauge: pinned {name} = 0 V (S_q floating block; KCL row replaced)")

    return None, (
        "unsupported_topology: could not make S_q full rank after pinning "
        f"{len(pinned)} gauge direction(s)",)


def _dae_rhs_q(
    cgb: _AssembledCGB, S_q: np.ndarray, C_vec: np.ndarray,
    m_caps: int, y: np.ndarray,
) -> np.ndarray:
    """dy/dt for q-formulation. y = [q; E_R; E_src]."""
    n_f, k, m_R = cgb.n_f, cgb.k, cgb.m_R
    q = y[:m_caps]

    rhs_q = np.zeros(n_f + m_caps + k)
    rhs_q[n_f:n_f+m_caps] = q / C_vec
    rhs_q[n_f+m_caps:]    = cgb.V_src_vec

    sol = np.linalg.solve(S_q, rhs_q)
    v    = sol[:n_f]
    i_c  = sol[n_f:n_f+m_caps]     # = dq/dt
    i_s  = sol[n_f+m_caps:]

    E_R_dot = np.empty(m_R)
    for p, rspec in enumerate(cgb.resistor_list):
        ip, inn = cgb.resistor_node_idx[p]
        vp = 0.0 if ip < 0 else float(v[ip])
        vn = 0.0 if inn < 0 else float(v[inn])
        dv = vp - vn
        E_R_dot[p] = dv * dv / rspec.R

    E_src_dot = -float(cgb.V_src_vec @ i_s)

    return np.concatenate([i_c, E_R_dot, [E_src_dot]])


def _finite_rc_state_scales(
    topology: Topology, state: State,
) -> tuple[float, float, float]:
    """Physical full-scale values for dimensional tolerance matching.

    Returns (V_scale [V], q_scale [C], E_scale [J]).

    The integrator state mixes coulombs and joules.  A scalar ``atol`` in one
    SI unit cannot bound both, so every component is normalized by its own
    physical scale:

        V_scale = max(|V_src|, max_i |q_i|/C_i, tiny)
        q_scale = max(max_i C_i*V_scale, max_i |q_i|, tiny)
        E_scale = max(q_scale*V_scale, tiny)

    ``atol_q = elec_atol*q_scale`` and ``atol_E = elec_atol*E_scale`` are then
    the same dimensionless fraction of full scale, independent of whether the
    design uses 1 nF/22 V or 100 nF/100 V.
    """
    q_map = state_to_qdict(state)
    V_scale = 0.0
    for src in topology.sources:
        V_scale = max(V_scale, abs(float(src.V)))
    for cap in topology.caps:
        if cap.C_value > 0.0:
            V_scale = max(
                V_scale, abs(float(q_map.get(cap.name, 0.0))) / cap.C_value)
    if not np.isfinite(V_scale) or V_scale <= 0.0:
        V_scale = 1.0

    q_scale = 0.0
    for cap in topology.caps:
        q_scale = max(q_scale, cap.C_value * V_scale)
        q_scale = max(q_scale, abs(float(q_map.get(cap.name, 0.0))))
    if not np.isfinite(q_scale) or q_scale <= 0.0:
        q_scale = 1.0

    E_scale = q_scale * V_scale
    if not np.isfinite(E_scale) or E_scale <= 0.0:
        E_scale = 1.0
    return float(V_scale), float(q_scale), float(E_scale)


def _integrate_dae_q(
    cgb: _AssembledCGB, topology: Topology,
    state: State, duration: float, config: TopologyConfig,
    S_q: np.ndarray | None = None, C_vec: np.ndarray | None = None,
) -> tuple[np.ndarray | None, str | None, object]:
    """Integrate the q-formulation DAE over [0, duration].

    ``solve_ivp`` receives a *vector* atol: the q-block in coulombs and the
    E_R/E_src block in joules each get their own full-scale fraction.  Passing
    one scalar (the previous behaviour) silently applied, e.g., 1e-6 C to
    charges of order 1e-9 C while applying 1e-6 J to energies of order 1e-10 J.

    If ``S_q`` is not supplied, the algebraic matrix is gauge-pinned here (see
    ``_pin_S_q_gauge``); the caller normally pins once and passes the pinned
    matrix so the end-of-step voltage reconstruction uses the same gauge.
    """
    from scipy.integrate import solve_ivp

    m_caps = len(topology.caps)
    n_f, k, m_R = cgb.n_f, cgb.k, cgb.m_R

    if S_q is None or C_vec is None:
        S_q0, C_vec0 = _init_S_q(cgb, topology)
        S_q_pin, _gauge_warn = _pin_S_q_gauge(
            S_q0, n_f, node_names=cgb.free_list)
        if S_q_pin is None:
            return None, _gauge_warn[0], None
        S_q, C_vec = S_q_pin, C_vec0

    q_map = state_to_qdict(state)
    q0 = np.array([q_map.get(cap.name, 0.0) for cap in topology.caps])
    y0 = np.concatenate([q0, np.zeros(m_R), [0.0]])

    _, q_scale, E_scale = _finite_rc_state_scales(topology, state)
    atol_dimless = float(config.elec_atol)
    if not (np.isfinite(atol_dimless) and atol_dimless > 0.0):
        return None, (
            f"invalid elec_atol={config.elec_atol!r}; must be a positive "
            f"dimensionless full-scale fraction"), None
    if atol_dimless < 1e-13:
        # Below ~1e-13 of full scale the requested tolerance is at the level
        # of double-precision roundoff.  Radau then shrinks its step trying to
        # resolve noise (observed as an apparent hang), so reject explicitly.
        return None, (
            f"invalid elec_atol={config.elec_atol!r}: with dimensionless "
            f"full-scale scaling, values below 1e-13 are at roundoff level "
            f"and can stall Radau; use 1e-12..1e-6 (default 1e-9)"), None
    atol_q = atol_dimless * q_scale
    atol_E = atol_dimless * E_scale
    atol_vec = np.concatenate([
        np.full(m_caps, atol_q, dtype=float),
        np.full(m_R + 1, atol_E, dtype=float),
    ])

    def rhs(t, y):
        return _dae_rhs_q(cgb, S_q, C_vec, m_caps, y)

    try:
        sol = solve_ivp(
            rhs, (0.0, float(duration)), y0,
            method="Radau",
            rtol=float(config.elec_rtol),
            atol=atol_vec,
            max_step=float(config.elec_max_step),
            dense_output=False,
        )
    except Exception as exc:
        return None, f"integrate_dae_q raised: {exc}", None

    if not sol.success:
        return None, f"solve_ivp: {sol.message}", sol
    return sol.y[:, -1], None, sol


@dataclass(frozen=True)
class _InitResult:
    v_F_init: np.ndarray                # (n_f,)
    i_s_init: np.ndarray                # (k,)
    warnings: tuple[str, ...]


def _node_idx(cgb: _AssembledCGB, node: str) -> int:
    """Index in free_list; -1 if node is the (excluded) reference."""
    if node == cgb.node_list[0]:          # node_list[0] is ref
        return -1
    return cgb.free_list.index(node)


def _init_from_state(topology: Topology, state: State,
                     cgb: _AssembledCGB,
                     incompat_tol_rel: float = 1e-9,
                     gauge_tol_rel: float = 1e-9) -> _InitResult:
    """Compute v_F(0+) and i_s(0+) from State.q_i.

    Solves the initial-value MNA:
        [G_FF,  M_cap,  B_F] [v_F]   [0     ]
        [M^T,   0,      0  ] [i_c] = [q/C   ]
        [B^T,   0,      0  ] [i_s]   [V_src ]

    Gauge handling:
        If rank(K) < n_f + m + k, extracts the null space and pins one node
        per pure-reference direction. A null vector whose v_F part violates
        "no R-branch voltage change" is not a pure gauge → unsupported.

    Raises
    ------
    ValueError   with diagnostic in the message; the caller should map it
                 to a PhaseResult with status
                 'incompatible_initial_state' or 'unsupported_initial_state'.
    """
    warnings_acc: list[str] = []

    n_f, k, m = cgb.n_f, cgb.k, len(topology.caps)
    # Physical voltage scale for dimensionally meaningful residual checks.
    V_scale, q_scale, _E_scale = _finite_rc_state_scales(topology, state)
    if m == 0:
        if k == 0:
            # No caps, no sources: v_F is an unconstrained gauge; pin to 0.
            return _InitResult(
                v_F_init=np.zeros(n_f),
                i_s_init=np.zeros(0),
                warnings=(f"no caps/sources; v_F pinned to 0 "
                          f"({n_f} free node(s))",))
        # No capacitors → nothing to constrain v beyond sources.
        # Divide by V_scale so the residual is dimensionless [V/V].
        K = cgb.B_F.T / V_scale       # (k, n_f)
        b = cgb.V_src_vec / V_scale
        y, *_ = np.linalg.lstsq(K, b, rcond=None)
        res = float(np.linalg.norm(K @ y - b))
        if res > incompat_tol_rel * max(1.0, float(np.linalg.norm(b))):
            raise ValueError(
                f"incompatible_initial_state: source constraints "
                f"are inconsistent (scaled residual {res:.3e})")
        return _InitResult(v_F_init=y, i_s_init=np.zeros(k), warnings=())


    # ---- 1. M_cap and b_cap ----
    M_cap = np.zeros((n_f, m))
    b_cap = np.zeros(m)
    q_map = state_to_qdict(state)
    for i, cap in enumerate(topology.caps):
        pi = _node_idx(cgb, cap.node_p)
        ni = _node_idx(cgb, cap.node_n)
        if pi >= 0:
            M_cap[pi, i] += 1.0
        if ni >= 0:
            M_cap[ni, i] -= 1.0
        # A newly introduced parasitic capacitor starts uncharged unless the
        # caller already supplied its charge.
        b_cap[i] = q_map.get(cap.name, 0.0) / cap.C_value

    # ---- 2. K_lhs and b_q ----
    size = n_f + m + k
    K_lhs = np.zeros((size, size))
    K_lhs[:n_f, :n_f]           = cgb.G_FF
    K_lhs[:n_f, n_f:n_f+m]      = M_cap
    K_lhs[:n_f, n_f+m:]         = cgb.B_F
    K_lhs[n_f:n_f+m, :n_f]      = M_cap.T
    K_lhs[n_f+m:, :n_f]         = cgb.B_F.T

    b_q = np.zeros(size)
    b_q[n_f:n_f+m] = b_cap
    b_q[n_f+m:]    = cgb.V_src_vec

    # ---- 2b. Row equilibration: KCL rows are [A], cap/source rows are [V] ----
    # A single residual norm over mixed rows is meaningless (and can hide a
    # current inconsistency behind a large voltage scale).  Scale each unknown
    # by its physical full-scale value, then each row by the largest term it
    # contains, so every equation is O(1) and the residual is dimensionless.
    R_vals = [float(r.R) for r in topology.resistors if r.R > 0.0]
    if R_vals:
        I_scale = max(V_scale / min(R_vals), q_scale / 1e-6, 1e-12)
    else:
        I_scale = max(q_scale / 1e-6, 1e-12)
    u_scale = np.concatenate([
        np.full(n_f, V_scale, dtype=float),
        np.full(m, I_scale, dtype=float),
        np.full(k, I_scale, dtype=float),
    ])
    row_norm = np.abs(K_lhs) @ u_scale
    row_scale = 1.0 / np.maximum(row_norm, 1e-30)
    K_scaled = K_lhs * row_scale[:, np.newaxis]
    b_scaled = b_q * row_scale

    # ---- 3. Solve the equilibrated system; detect incompatibility and gauge ----
    y, _res_arr, rank, _sv = np.linalg.lstsq(K_scaled, b_scaled, rcond=None)
    residual = float(np.linalg.norm(K_scaled @ y - b_scaled))
    abs_tol = incompat_tol_rel * max(1.0, float(np.linalg.norm(b_scaled)))
    if residual > abs_tol:
        raise ValueError(
            f"incompatible_initial_state: instant MNA has no consistent "
            f"solution (dimensionless residual {residual:.3e} > "
            f"{abs_tol:.3e}; V_scale={V_scale:.3e} V, "
            f"I_scale={I_scale:.3e} A). "
            f"Likely two capacitors clamped across the same node pair "
            f"with different q_i/C_i and no series R between them.")

    if rank < size:
        # Null space exists. Classify each direction.  SVD on column-scaled
        # K (v in V, i in A) keeps the null-space metric dimensionally
        # consistent; null vectors are then mapped back to y coordinates.
        K_col = K_scaled * u_scale[np.newaxis, :]
        U, S, Vt = np.linalg.svd(K_col, full_matrices=False)
        null_vectors = [Vt[i] * u_scale for i in range(rank, size)]
        pin_rows: list[np.ndarray] = []
        n_current_null = 0
        for nv in null_vectors:
            v_part = nv[:n_f]
            scale = float(np.abs(v_part).max())
            if scale < 1e-10:
                # Current-distribution redundancy: i_c can vary without
                # changing v_F or i_s. Does not affect v_F uniqueness.
                n_current_null += 1
                continue
            # v_F-component non-zero: check pure-gauge against every R branch.
            for rspec, (i_p, i_n) in zip(cgb.resistor_list,
                                        cgb.resistor_node_idx):
                dv = ((0.0 if i_p < 0 else v_part[i_p])
                    - (0.0 if i_n < 0 else v_part[i_n]))
                if abs(dv) > gauge_tol_rel * scale:
                    raise ValueError(
                        f"unsupported_initial_state: null direction has "
                        f"non-gauge v_F component; resistor {rspec.name!r} "
                        f"sees Δv={dv:.3e} (v_F scale {scale:.3e}). "
                        f"A reference pin would change branch currents.")
            pin_node = int(np.argmax(np.abs(v_part)))
            row = np.zeros(size)
            row[pin_node] = 1.0 / V_scale      # dimensionless pin equation
            pin_rows.append(row)
            warnings_acc.append(
                f"gauge: pinned {cgb.free_list[pin_node]} = 0 V "
                f"(pure reference direction)")
        if n_current_null > 0:
            warnings_acc.append(
                f"{n_current_null} null direction(s) are current-distribution "
                f"redundancy in i_c only; v_F remains unique and lstsq returns "
                f"the minimum-norm i_c assignment")

        if pin_rows:
            K_pinned = np.vstack([K_scaled, np.vstack(pin_rows)])
            b_pinned = np.concatenate([b_scaled, np.zeros(len(pin_rows))])
            y_pinned, *_ = np.linalg.lstsq(K_pinned, b_pinned, rcond=None)
            res_p = float(np.linalg.norm(K_pinned @ y_pinned - b_pinned))
            if res_p > abs_tol:
                raise ValueError(
                    f"unsupported_initial_state: gauge pinning failed "
                    f"(dimensionless residual {res_p:.3e})")
            y = y_pinned
        # If no pure gauge, keep lstsq(K_scaled, b_scaled) as-is; its v_F is
        # unique even though i_c is underdetermined.

    v_F_init = y[:n_f]
    i_s_init = y[n_f + m : n_f + m + k]

    # Final consistency check (defensive; already implied by residual).
    if k > 0 and n_f > 0:
        src_res = float(
            np.linalg.norm(cgb.B_F.T @ v_F_init - cgb.V_src_vec)) / V_scale
        src_tol = incompat_tol_rel
        if src_res > src_tol:
            raise ValueError(
                f"incompatible_initial_state: source constraint residual "
                f"{src_res:.3e} V/V (tol {src_tol:.1e})")
    return _InitResult(v_F_init=v_F_init, i_s_init=i_s_init,
                       warnings=tuple(warnings_acc))
    
# 5. Single simulation class: place every function using self inside the class.
# Reuse mechanical functions through self.mech composition; do not inherit/call the double-tank run_cycle.

class ThreeStageSim:
    def __init__(self, gca, config: TopologyConfig | None = None, mech=None):
        self.config = config or TopologyConfig()
        self.gca = gca
        self.C1, self.C2, self.C3 = self.config.C1, self.config.C2, self.config.C3
        self.V_bus = self.config.V_bus
        self.Fext_pullin = _phase_external_force(self.config, "pullin")
        self.Fext_return = _phase_external_force(self.config, "return")
        self.Fext = self.Fext_pullin
        if mech is None:
            # Requires the existing canonically named module and its GCA/process/layout dependencies.
            from adiabatic_sim_DoubleTank import AdiabaticDriverSim
            mech = AdiabaticDriverSim(
                gca=gca, V_bus=self.V_bus, Fext=self.Fext,
                R_on=self.config.R_on, t_on=self.config.t_on,
                mode="constant_voltage", release_mode="zero_voltage")
        self.mech = mech
        if self.config.topology_model == "switches":
            capacitance = _gca_parasitic_capacitance(self.config)
            if capacitance > 0.0:
                if not _switch_uses_mna(self.config):
                    raise ValueError("direct GCA parasitic capacitance requires switch MNA")
                if float(getattr(self.mech, "C_node_par", 0.0)) != 0.0:
                    raise ValueError("GCA parasitic capacitance must be represented once: "
                                     "set mechanics.C_node_par=0 and use parasitics.C_load_to_ground")

    def _mechanical_driver(self, direction: str = "pullin"):
        """Select the pawl load without mutating the shared mechanics object.

        Positive force opposes increasing x. The pawl carries the forward
        load during actuation/stop recovery; its return load is independently
        configured and is zero by default. Changing load at a motionless stop
        does no mechanical work and supplies no energy credit.
        """
        force = _phase_external_force(self.config, direction)
        if float(getattr(self.mech, "Fext", 0.0)) == force:
            return self.mech
        from copy import copy
        driver = copy(self.mech)
        driver.Fext = force
        return driver

    @property
    def cycle_phases(self) -> tuple[PhaseSpec, ...]:
        return self._cycle_phases()

    def _cycle_phases(self, pullin_mode: str | None = None,
                      recovery_mode: str = "two_stage") -> tuple[PhaseSpec, ...]:
        phases = list(CYCLE_PHASES)
        if pullin_mode in ("isolated_mna", "coupled_mna"):
            pull = next(i for i, phase in enumerate(phases) if phase.name == "pull_in")
            if pullin_mode == "isolated_mna":
                phases[pull] = ISOLATED_PULL_IN
            phases.insert(pull + 2, ISOLATED_HOLD)
        if recovery_mode == "skip":
            phases = [p for p in phases if p.name not in ("recovery_1", "recovery_2")]
        if self.config.return_mode == "spring_recovery":
            index = next(i for i, p in enumerate(phases) if p.name == "return")
            phases[index:index] = [
                PhaseSpec("return_unload", "return_transition", "S0 保持导通至部分卸载电压"),
                PhaseSpec("return_isolated", "return_transition", "SG/S0 断开，弹簧回程升压"),
                PhaseSpec("return_recover", "return_transition", "VG 高于并联 HF 时接通 SG 送能"),
            ]
        if not self.config.include_reset:
            phases = [p for p in phases if p.name != "reset"]
        if self.config.hold_parallel_in_idle:
            idx = next((i for i, p in enumerate(phases)
                        if p.name == "recovery_2"), None)
            if idx is not None:
                phases.insert(idx + 1, SWITCH_GAP)
        return tuple(phases)

    def stored_energy(self, state: State) -> EnergyBudget:
        """Retain the original stored_energy calculation; unify placement and data definitions.

        Use consistent C_load, U_s, and m_total definitions. If mass factors or
        nonlinear springs are introduced later, check both the mechanical ODE
        and these energy definitions. Do not mix different GCA force models.
        """
        U1 = state.q_1 ** 2 / (2 * self.C1)
        U2 = state.q_2 ** 2 / (2 * self.C2)
        U3 = state.q_3 ** 2 / (2 * self.C3)
        Ug = state.q_g ** 2 / (2 * self.mech.C_load(state.x))
        # Generic/parasitic capacitors: each keeps its own C and q; never fold
        # them into C_load or into one another.
        C_extra = {name: C for name, C in state.C_extra}
        U_extra = 0.0
        for name, q in state.q_extra:
            if name not in C_extra:
                raise ValueError(
                    f"stored_energy: extra capacitor {name!r} has charge "
                    f"q={q!r} but no C_extra entry; use qdict_into_state(..., "
                    f"cap_C={{...}}) so the state is self-describing")
            U_extra += q * q / (2.0 * C_extra[name])
        if (self.config.topology_model == "switches" and _switch_uses_mna(self.config)
                and "Cpar_load_gnd" not in dict(state.q_extra)):
            # Adopting an old/partially populated state must use the known
            # parallel voltage, just as MNA's missing-history inference does.
            # It is initial stored energy, not energy supplied by a new source.
            capacitance = _gca_parasitic_capacitance(self.config)
            if capacitance > 0.0:
                voltage = state.q_g / self.mech.C_load(state.x)
                charge = capacitance * voltage
                U_extra += charge * charge / (2.0 * capacitance)
        Us = self.mech.U_s(state.x)
        Uk = 0.5 * self.gca.m_total * state.xdot ** 2
        return EnergyBudget(U1, U2, U3, Ug, U_extra,
                            Us, Uk,
                            U1 + U2 + U3 + Ug + U_extra + Us + Uk)

    def apply_impact(self, state: State) -> tuple[State, float]:
        """Retain the original perfectly inelastic impact model; call only after a successful event.

        Terminating the return near zero displacement is the old model's closure
        approximation. Preserve the actual x and remaining spring energy.
        Do not arbitrarily set x to zero or remove kinetic energy on failure/timeout.
        """
        loss = 0.5 * self.gca.m_total * state.xdot ** 2
        return state._replace(xdot=0.0), loss

    def _electric_phase(self, phase: str, state: State,
                        duration: float | None = None) -> PhaseResult:
        if self.config.electrical_model == "settled":
            topo = build_topology(phase, self.config,
                                self.mech.C_load(state.x))
        elif self.config.electrical_model == "finite_rc":
            topo = build_topology_rc(phase, self.config,
                                    self.mech.C_load(state.x))
        else:
            raise ValueError(self.config.electrical_model)
        phase_duration = (_precharge_duration(self.config, phase) if duration is None
                          else float(duration))
        res = electrical_step(topo, state, phase_duration,
                              self.config.electrical_model,
                              config=self.config)
        # Freeze-x boundary: report when t_on is no longer short compared with
        # the mechanical period.  This is diagnostic only; the phase still uses
        # the frozen-x topology.
        try:
            m_eff = float(getattr(self.gca, "m_total"))
            k_eff = getattr(self.gca, "k_support", None)
            if k_eff is None:
                k_eff = getattr(self.mech, "_k", None)
            if k_eff is not None and float(k_eff) > 0.0:
                T_mech = 2.0 * np.pi * np.sqrt(m_eff / float(k_eff))
                ratio = float(phase_duration) / T_mech
                if ratio > 0.2:
                    res.warnings = res.warnings + (
                        f"freeze-x: duration={phase_duration:.3e} s = "
                        f"{ratio:.2f} T_mech ({T_mech:.3e} s); x is held "
                        f"fixed for this electrical phase. Freeze-x is not "
                        f"validated in this regime (see "
                        f"audit_physical_boundaries.py).",)
        except Exception:
            pass
        return res

    def startup(self, initial_state: State | None = None) -> PhaseResult:
        """Call only at the start of an experiment; return the final state and actual startup energy.

        Continue later cycles from the preceding cycle's final state.
        Do not directly assign q_i=C_i*V_bus/3.
        """
        return self._electric_phase("startup", initial_state or State())

    def _motion_switch_mna(self, phase: str, state: State, duration: float,
                           *, direction: str = "pullin",
                           force_direction: str | None = None,
                           entry: PhaseResult | None = None,
                           transition: tuple[str, str, float, int, str] | None = None,
                           stop_position: float | None = None) -> PhaseResult:
        cfg = self.config
        if cfg.topology_model != "switches" or not _switch_uses_mna(cfg):
            raise ValueError("coupled motion requires the switch MNA model")
        topo = build_topology_switches(phase, cfg, self.mech.C_load(state.x))
        driver = self._mechanical_driver(
            force_direction or ("return" if direction == "return" else "pullin"))
        if entry is not None:
            # Grounding and return share the same closed S0 wiring.
            return _solve_switch_mna_pullin(
                topo, entry, driver, duration, cfg, direction=direction,
                transition=transition, stop_position=stop_position)
        entry = _solve_switch_mna(topo, state, 0.0, cfg)
        if entry.status != "completed":
            return entry
        motion = _solve_switch_mna_pullin(
            topo, entry, driver, duration, cfg, direction=direction,
            transition=transition, stop_position=stop_position)
        motion.E_bus += entry.E_bus
        motion.E_R_transfer += entry.E_R_transfer
        for name, energy in entry.E_R_branch.items():
            motion.E_R_branch[name] = motion.E_R_branch.get(name, 0.0) + energy
        for name, charge in entry.Q_R_branch.items():
            # A zero-time entry knows every branch's zero charge. It cannot
            # supply an untracked moving branch's integral for the whole phase.
            if name in motion.Q_R_branch or motion.duration == 0.0:
                motion.Q_R_branch[name] = motion.Q_R_branch.get(name, 0.0) + charge
        motion.warnings = entry.warnings + motion.warnings
        return motion

    def _precharge_switch_mna(self, phase: str, state: State,
                               at_stop: bool, *, duration: float | None = None,
                               force_direction: str = "pullin") -> PhaseResult:
        """Integrate a timed contact phase, including stop impact or release.

        The same contact-aware integration covers a short break-before-make
        interval after recovery releases the stop. It retains the actual
        position, velocity and capacitor history throughout that interval.
        """
        dwell = (_precharge_duration(self.config, phase) if duration is None
                 else float(duration))
        remaining = dwell
        segments = []
        elapsed = 0.0
        first_hit = None
        release_times = []
        for _ in range(64):
            if at_stop:
                part = self._mna_at_stop(
                    phase, state, remaining, force_direction=force_direction)
                if part.status == "stop_released":
                    release_times.append(elapsed + part.duration)
                    at_stop = False
                    part.status = "completed"
                    part.warnings = part.warnings[:-1]
            else:
                part = self._motion_switch_mna(
                    phase, state, remaining, direction="precharge",
                    force_direction=force_direction)
                if part.status == "completed" and part.event == "pulled_in":
                    if first_hit is None:
                        first_hit = elapsed + part.duration
                    part.state_end, part.E_impact = self.apply_impact(part.state_end)
                    at_stop = True
            segments.append(part)
            elapsed += part.duration
            remaining = max(0.0, dwell - elapsed)
            state = part.state_end
            if part.status != "completed" or remaining == 0.0:
                break
        else:
            part.status = "solver_failed"
            part.warnings += ("precharge stop contact failed to settle numerically",)

        offset = 0.0
        traces = []
        charge_traces = []
        velocity_traces = []
        node_traces = []
        branch_heat = {}
        branch_charge = {}
        tracked_charge = set.intersection(*(set(segment.Q_R_branch) for segment in segments))
        for segment in segments:
            if segment.motion_trace is not None:
                times, positions, voltage = segment.motion_trace
                traces.append((times + offset, positions, voltage))
                if segment.motion_charge_trace is not None:
                    charge_traces.append(segment.motion_charge_trace)
                if segment.motion_velocity_trace is not None:
                    velocity_traces.append(segment.motion_velocity_trace)
                node_traces.append(segment.motion_node_voltages)
            offset += segment.duration
            for name, energy in segment.E_R_branch.items():
                branch_heat[name] = branch_heat.get(name, 0.0) + energy
            for name, charge in segment.Q_R_branch.items():
                if name in tracked_charge:
                    branch_charge[name] = branch_charge.get(name, 0.0) + charge
        trace = (tuple(np.concatenate(values) for values in zip(*traces))
                 if traces else None)
        charge_trace = (MotionChargeTrace(*(np.concatenate(values)
                                           for values in zip(*charge_traces)))
                        if traces and len(traces) == len(charge_traces) else None)
        node_names = (set.intersection(*(set(values) for values in node_traces))
                      if node_traces else set())
        node_voltages = {
            name: np.concatenate([values[name] for values in node_traces])
            for name in node_names
            if all(len(values[name]) == len(trace_part[0])
                   for values, trace_part in zip(node_traces, traces))}
        diagnostics = dict(
            stop_contact=at_stop,
            W_es=sum(p.motion_diagnostics.get("W_es", 0.0) for p in segments))
        if trace is not None:
            diagnostics.update(x_min=float(np.min(trace[1])), x_max=float(np.max(trace[1])))
        if first_hit is not None:
            diagnostics["first_hit_time"] = first_hit
        if release_times:
            diagnostics["contact_release_times"] = release_times
        return replace(
            part, event="pulled_in" if first_hit is not None else None, duration=elapsed,
            E_bus=sum(p.E_bus for p in segments),
            E_R_transfer=sum(p.E_R_transfer for p in segments),
            E_R_branch=branch_heat, Q_R_branch=branch_charge,
            E_impact=sum(p.E_impact for p in segments),
            W_damp=sum(p.W_damp for p in segments), W_ext=sum(p.W_ext for p in segments),
            n_ivp_steps=sum(p.n_ivp_steps for p in segments),
            warnings=tuple(w for p in segments for w in p.warnings),
            motion_trace=trace, motion_charge_trace=charge_trace,
            motion_node_voltages=node_voltages,
            motion_velocity_trace=(np.concatenate(velocity_traces)
                                   if traces and len(traces) == len(velocity_traces) else None),
            motion_diagnostics=diagnostics)

    def _mna_at_stop(self, phase: str, state: State, duration: float,
                     *, release_expected: bool = False,
                     force_direction: str = "pullin") -> PhaseResult:
        cfg = self.config
        topology = build_topology_switches(phase, cfg, self.mech.C_load(state.x))
        return _solve_switch_mna_at_stop(
            topology, state, duration, cfg, self._mechanical_driver(force_direction),
            release_expected=release_expected)

    def _wait_phase(self, state: State, duration: float) -> PhaseResult:
        cfg = replace(self.config, elec_max_step=self.config.wait_elec_max_step)
        build = (build_topology_rc if cfg.electrical_model == "finite_rc"
                 else build_topology)
        topology = build("gca_ground", cfg, self.mech.C_load(state.x))
        wait = electrical_step(topology, state, duration, cfg.electrical_model, cfg)
        return replace(wait, phase="wait")

    def _normalized_charge_change(self, start: State, end: State) -> dict[str, float]:
        """Compare charges at adjacent slot boundaries using each capacitor's CV scale."""
        charges_before, charges_after = state_to_qdict(start), state_to_qdict(end)
        capacitances = dict(start.C_extra)
        capacitances.update(end.C_extra)
        capacitances.update(C1=self.C1, C2=self.C2, C3=self.C3,
                            Cg=self.mech.C_load(end.x))
        return {
            name: (charges_after.get(name, 0.0) - charges_before.get(name, 0.0))
            / max(capacitance * abs(self.V_bus), 1e-30)
            for name, capacitance in capacitances.items()
        }

    def _finish_slot(self, result: CycleResult, period: float) -> None:
        """Integrate the grounded wait and summarize the actual cycle boundary."""
        active = sum(phase.duration for phase in result.phases)
        result.cycle_diagnostics.update(T_active=active, T_wait=0.0, period=period)
        if active > period:
            result.status = "period_exceeded"
            return
        before = result.final_state
        wait = None
        if active < period:
            wait = self._wait_phase(before, period - active)
            result.wait_phase = wait
            result.final_state = wait.state_end
            if wait.status != "completed":
                result.status = wait.status

        assessment = self.assess_flyingcap_cycle(
            result, acceptance_mode="finite_transfer", energy_rel_tol=1e-7)
        end = result.final_state
        drift = max(abs(value) for value in
                    self._normalized_charge_change(result.initial_state, end).values())
        result.cycle_diagnostics.update(
            T_wait=wait.duration if wait is not None else 0.0,
            V_g_after_wait=end.q_g / self.mech.C_load(end.x),
            E_bus_wait=wait.E_bus if wait is not None else 0.0,
            E_leak_wait=(wait.E_R_transfer + wait.E_ground_dump
                         if wait is not None else 0.0),
            dU_store_wait=self.stored_energy(end).total - self.stored_energy(before).total,
            state_closed=assessment["state_closed"],
            ground_discharged=assessment["layer_2_gca_phys_ok"],
            energy_closed=assessment["energy_valid"],
            energy_residual_rel=assessment["residual_rel"],
            periodic_charge_drift=drift,
            charge_stationary=drift < 1e-6,
        )

    def _pullin_cv(self, state: State) -> PhaseResult:
        warnings_acc: list[str] = []
        cfg = self.config
        V_bus = cfg.V_bus

        # --- 1. Precondition: has V_g reached V_bus? ---
        Cg_x0 = self.mech.C_load(state.x)
        if Cg_x0 <= 0:
            return PhaseResult(
                phase="pull_in", state_end=state,
                status="precondition_failed",
                warnings=("C_load(state.x) <= 0; GCA geometry invalid",),
            )
        V_g_actual = state.q_g / Cg_x0
        V_g_tol = 1e-6 * V_bus
        if cfg.topology_model == "switches":
            # R_off / finite switch sequence leaves a small V_g error at
            # precharge_3 entry; 2e-5*V_bus is below the observed 2 mV
            # overcharge on later no-reset cycles.  Accept <2e-4*V_bus.
            V_g_tol = max(V_g_tol, 2e-4 * V_bus)
        if V_g_actual < V_bus - V_g_tol:
            return PhaseResult(
                phase="pull_in", state_end=state,
                status="bus_rail_not_reached",
                event=None,
                warnings=(f"V_g_actual={V_g_actual:.6f} V < "
                          f"V_bus−tol={V_bus - V_g_tol:.6f} V; "
                          f"显式 pullin_topup 补电阶段必需",),
            )
        if V_g_actual > V_bus + V_g_tol:
            return PhaseResult(
                phase="pull_in", state_end=state,
                status="precondition_failed",
                event=None,
                warnings=(f"V_g_actual={V_g_actual:.6f} V > "
                          f"V_bus+tol={V_bus + V_g_tol:.6f} V；过充状态",),
            )

        # --- 2. Mechanical integration in constant-voltage mode ---
        try:
            x_end, v_end, pulled_in, sol, mech_e = self._mechanical_driver("pullin")._mechanical_step(
                state.x, state.xdot, state.q_g,
                T_max=cfg.T_pullin,
                mode="constant_voltage",
                compute_energy=True,
            )
        except Exception as exc:
            return PhaseResult(
                phase="pull_in", state_end=state,
                status="solver_failed",
                event=None,
                warnings=(f"_mechanical_step failed: {exc}",),
            )

        # --- 3. Update state ---
        entry_state = state
        E_R_entry_branches = {}
        dQ_entry = Cg_x0 * (V_bus - V_g_actual)
        E_bus_entry = V_bus * dQ_entry
        E_R_transfer_entry = 0.5 * Cg_x0 * (V_bus - V_g_actual) ** 2
        if cfg.topology_model == "switches" and _switch_uses_mna(cfg):
            topo = build_topology_switches("pull_in", cfg, Cg_x0)
            entry = _switch_mna_pullin_entry(topo, state, cfg)
            if entry.status != "completed":
                return entry
            entry_state = entry.state_end
            E_bus_entry = entry.E_bus
            E_R_transfer_entry = entry.E_R_transfer
            E_R_entry_branches = entry.E_R_branch
            warnings_acc.extend(entry.warnings)
        Cg_x_end = self.mech.C_load(x_end)
        q_g_new = Cg_x_end * V_bus
        state_out = entry_state._replace(x=x_end, xdot=v_end, q_g=q_g_new)

        # --- 4. Energy accounting ---
        E_bus_mech = V_bus ** 2 * (Cg_x_end - Cg_x0)
        E_bus_total = E_bus_entry + E_bus_mech
        W_damp = float(mech_e.get("W_damp", 0.0))
        W_ext  = float(mech_e.get("W_ext", 0.0))
        duration = float(mech_e.get("t_end", 0.0))

        # --- 4b. Motion R-loss diagnostic (ideal constant-V model only) ---
        # Old code used |v_end| and the average ΔC/Δx.  Neither bounds the
        # trajectory peak, so the result was an estimate, not an upper bound.
        # Here we sample the actual trajectory and use max|v| * max|dC/dx|.
        # This IS a conservative bound on the ideal-model current
        # i_ideal=V_bus*dC/dx*v, hence on R*∫i_ideal²dt.  It is NOT a bound on
        # the R-aware current (voltage droop is excluded); C8 cannot prove that.
        motion_diag: dict[str, float | str | bool] = {}
        if cfg.electrical_model == "finite_rc":
            if cfg.topology_model == "switches":
                # SB and SG are the two series contacts in the pull-in path.
                R_total_motion = 2.0 * cfg.R_on_switch
            else:
                R_total_motion = cfg.R_bus + cfg.R_g
            bound_kind = "ideal_peak_bound"
            try:
                t_eval = np.linspace(sol.t[0], sol.t[-1], 2000)
                y_eval = sol.sol(t_eval)
                x_t = y_eval[0]
                v_t = y_eval[1]
                v_peak = float(np.max(np.abs(v_t)))
                try:
                    dCdx_t = np.array(
                        [self.mech.dCg_dx(float(xi)) for xi in x_t])
                except Exception:
                    C_t = np.array(
                        [self.mech.C_load(float(xi)) for xi in x_t])
                    dCdx_t = np.gradient(C_t, x_t)
                dCdx_peak = float(np.max(np.abs(dCdx_t)))
                dur_eval = float(t_eval[-1] - t_eval[0])
                i_peak_bound = V_bus * dCdx_peak * v_peak
                E_R_bound = (R_total_motion * i_peak_bound ** 2
                             * max(dur_eval, 0.0))
                i_ideal = V_bus * dCdx_t * v_t
                E_R_est = (R_total_motion
                           * float(np.trapz(i_ideal ** 2, t_eval)))
            except Exception:
                # Fallback: old terminal/average estimate, explicitly labelled.
                bound_kind = "fallback_estimate"
                v_peak = max(abs(v_end), 1e-12)
                dx_motion = abs(x_end - state.x)
                dCdx_peak = abs(
                    (self.mech.C_load(x_end) - self.mech.C_load(state.x))
                    / max(dx_motion, 1e-30))
                i_peak_bound = V_bus * dCdx_peak * v_peak
                E_R_bound = (R_total_motion * i_peak_bound ** 2
                             * max(duration, 0.0))
                E_R_est = E_R_bound
            ratio_bound = E_R_bound / max(E_bus_total, 1e-30)
            ratio_est = E_R_est / max(E_bus_total, 1e-30)
            ideal_consistent = bool(ratio_bound < 1e-2)
            motion_diag = {
                "bound_kind": bound_kind,
                "R_total": float(R_total_motion),
                "v_peak": float(v_peak),
                "dCdx_peak": float(dCdx_peak),
                "i_peak_bound": float(i_peak_bound),
                "E_R_bound": float(E_R_bound),
                "E_R_estimate": float(E_R_est),
                "ratio_bound": float(ratio_bound),
                "ratio_estimate": float(ratio_est),
                "W_es": float(0.5 * V_bus ** 2 * (Cg_x_end - Cg_x0)),
                "ideal_consistent": ideal_consistent,
                "duration": float(duration),
            }
            if bound_kind == "ideal_peak_bound":
                qual = "ideal-model conservative bound"
            else:
                qual = "FALLBACK estimate (no dense trajectory)"
            note = ("ideal-V self-consistent at this point (bound < 1% E_bus); "
                    "R-aware check still required"
                    if ideal_consistent else
                    "ideal-V bound >= 1% E_bus; constant-V assumption NOT validated")
            warnings_acc.append(
                f"R_on motion ({qual}): v_peak={v_peak:.2e} m/s, "
                f"max|dCg/dx|={dCdx_peak:.2e} F/m, "
                f"i_peak_bound={i_peak_bound:.2e} A, "
                f"E_R_bound={E_R_bound:.2e} J "
                f"({ratio_bound:.2e} of E_bus), "
                f"E_R_estimate={E_R_est:.2e} J ({ratio_est:.2e}); "
                f"{note}. The bound excludes R-aware voltage droop, so it "
                f"does NOT prove that motion R loss is negligible (C8 cannot "
                f"establish that either).")

        warnings_acc.append(
            "ideal constant-voltage boundary: R_on drop during motion is ignored")

        # --- 5. Determine status; impact handled elsewhere ---
        if pulled_in:
            status = "completed"
            event = "pulled_in"
        else:
            status = "pullin_failed"
            event = None

        return PhaseResult(
            phase="pull_in",
            state_end=state_out,
            status=status,
            event=event,
            E_bus=E_bus_total,
            E_R_transfer=E_R_transfer_entry,
            E_R_branch=E_R_entry_branches,
            W_damp=W_damp,
            W_ext=W_ext,
            duration=duration,
            motion_diagnostics=motion_diag,
            warnings=tuple(warnings_acc),
        )
        
    def _pullin_cc(self, state: State) -> PhaseResult:
        """Ideal no-parasitic mechanical validation, outside the switch model."""
        if (self.config.topology_model != "legacy"
                or any(C > 0.0 for _, C in state.C_extra)
                or any(value > 0.0 for name, value in vars(self.config.parasitics).items()
                       if name.startswith("C_"))):
            return PhaseResult(
                "pull_in", state, "precondition_failed",
                warnings=("ideal_constant_charge requires a legacy circuit without "
                          "physical extra capacitors; use isolated_mna to evolve "
                          "the shared node voltage and all capacitor charges",))
        q_g = state.q_g
        C_start = self.mech.C_load(state.x)
        if not np.isfinite(C_start) or C_start <= 0.0 or not np.isfinite(q_g):
            return PhaseResult(
                "pull_in", state, "precondition_failed",
                warnings=("constant-charge pull-in needs finite q_g and positive Cg",))
        try:
            x_end, v_end, pulled_in, sol, energy = self._mechanical_driver("pullin")._mechanical_step(
                state.x, state.xdot, q_g,
                T_max=self.config.T_pullin,
                mode="constant_charge", compute_energy=True)
        except Exception as exc:
            return PhaseResult(
                "pull_in", state, "solver_failed",
                warnings=(f"_mechanical_step failed: {exc}",))

        capacitance = np.array([self.mech.C_load(x) for x in sol.y[0]])
        if np.any(~np.isfinite(capacitance)) or np.any(capacitance <= 0.0):
            return PhaseResult(
                "pull_in", state, "solver_failed",
                warnings=("constant-charge trajectory contains invalid Cg",))
        C_end = capacitance[-1]
        voltage = q_g / capacitance
        W_es = float(energy["W_es"])
        W_es_from_storage = 0.5 * q_g ** 2 * (1.0 / C_start - 1.0 / C_end)
        duration = float(sol.t[-1])
        reached = bool(sol.success and pulled_in)
        status = "completed" if reached else "pullin_failed"
        warnings = ("ideal constant-charge mechanical validation without "
                    "independently stored parasitic capacitor charges",)
        if not sol.success:
            status = "solver_failed"
            warnings += (str(sol.message),)
        return PhaseResult(
            phase="pull_in",
            state_end=state._replace(x=x_end, xdot=v_end),
            status=status,
            event="pulled_in" if reached else None,
            W_damp=float(energy["W_damp"]),
            W_ext=float(energy["W_ext"]),
            duration=duration,
            warnings=warnings,
            motion_diagnostics={
                "x_start": state.x, "x_end": x_end,
                "displacement": x_end - state.x, "t_end": duration,
                "target_reached": reached, "q_g": q_g,
                "V_g_start": float(q_g / C_start), "V_g_end": float(voltage[-1]),
                "V_g_min": float(np.min(voltage)), "V_g_max": float(np.max(voltage)),
                "W_es": W_es, "W_es_from_storage": float(W_es_from_storage),
                "electrical_residual": float(W_es_from_storage - W_es),
            },
            motion_trace=(sol.t, sol.y[0], voltage),
            motion_velocity_trace=sol.y[1].copy(),
        )

    def _return_zero_voltage(self, state: State) -> PhaseResult:
        """TODO: Move the original P8 implementation here.

        Entry conditions
        ----------------
        * state.q_g must be approximately zero after gca_ground, using the same
          tolerance as electrical_step's q_tol. A significant residual returns
          status='precondition_failed'. Do not integrate the return with zero
          electrostatic force while retaining a nonzero Vg; that would make
          the energy accounting inconsistent.
        * Preserve all three flying-capacitor charges. Do not modify
          state.q_1/q_2/q_3; these capacitors are disconnected during return.

        Mechanical calculation
        ----------------------
        Call self.mech._return_step(state.x, T_max=config.T_return,
                                    compute_energy=True).
        This function internally uses u=[0,0], so the RETURN force must be zero.
        A separate nonzero forward load is allowed; nonzero return loading
        requires the coupled MNA path rather than this ideal boundary.
        Unify external-work integration
        before changing this assumption.
        A mechanical ODE exception returns status='solver_failed', event=None,
        and the original state.

        Electrical calculation
        ----------------------
        q_g remains zero after grounding. This function does not modify q_g
        or add electrical energy terms.
        Record ret_e['W_damp_return'] in PhaseResult.W_damp.
        E_bus=0, E_R_transfer=0, E_ground_dump=0; P7 already accounts for discharge.

        Impact and residual-energy accounting: required contract
        --------------------------------------------------------
        * If the return event is reached (returned=True):
            state_out.xdot = v_ret  # Usually negative; velocity on reaching zero.
            event='returned'
          The scheduler handles impact in the immediately following impact_return
          phase. Do not call apply_impact here. Preserve the nonzero velocity here,
          then set it to zero exactly once in impact_return.
        * If the return event is not reached (returned=False):
            state_out = state._replace(x=x_ret, xdot=v_ret)  # Preserve v_ret.
            event=None
          Do not record impact loss or set x to zero. Preserve x, xdot, and
          residual spring energy. The scheduler terminates the cycle:
          run_cycle_flyingcap3 detects a missing mechanical event and sets
          status='missing_mechanical_event', retaining complete failure diagnostics.
        * Even when returned=True, do not repeat the physical x=x_ret_tol check
          here; the event implementation in self.mech._return_step owns it.

        Return
        ------
        PhaseResult(
            phase='return',
            state_end=state_out,
            status='completed' | 'return_failed' | 'solver_failed'
                | 'precondition_failed',
            event='returned' if returned else None,
            E_bus=0.0, W_damp=W_damp_return,
            W_ext=0.0,           # No external work at Fext=0; add it if Fext is enabled.
            E_R_transfer=0.0, E_ground_dump=0.0,
            duration=the actual time from ret_e,
            warnings=(...)       # For example, "Fext forced 0 in zero-voltage return".
        )
        """
        # ---- Retain the previously revised docstring ----
        warnings_acc: list[str] = []
        cfg = self.config
        # --- 1. Precondition: ideal return requires zero return force ---
        if abs(_phase_external_force(cfg, "return")) > 1e-12:
            return PhaseResult(
                phase="return", state_end=state,
                status="precondition_failed",
                event=None,
                warnings=(f"_return_step 内部 u=[0,0] 固定 Fext=0；"
                        f"当前 Fext_return={_phase_external_force(cfg, 'return')}，拒绝执行",),
            )
        # --- 2. Preconditions: q_g approximately zero after grounding; xdot approximately zero after impact ---
        Cg = self.mech.C_load(state.x)
        if Cg <= 0:
            return PhaseResult(
                phase="return", state_end=state,
                status="precondition_failed", event=None,
                warnings=("C_load(state.x) <= 0",),
            )
        V_g_actual = state.q_g / Cg
        V_g_tol = 1e-3 * cfg.V_bus
        if abs(V_g_actual) > V_g_tol:
            return PhaseResult(
                phase="return", state_end=state,
                status="precondition_failed", event=None,
                warnings=(f"q_g 残留: V_g_actual={V_g_actual:.6f} V, "
                        f"tol={V_g_tol:.6f} V；gca_ground 可能未完成",),
            )
        xdot_tol = 1e-3 * self.gca.x_GCA / max(cfg.T_pullin, 1e-9)
        if abs(state.xdot) > xdot_tol:
            warnings_acc.append(
                f"非零入口速度 xdot={state.xdot:.3e} m/s；"
                f"_return_step 内部固定 v_start=0.0，此速度被忽略")
            
        warnings_acc.append(
            "return 相 q_g ≈ 0，无电气耗散；finite_rc 不适用")
        # --- 3. Mechanical integration ---
        try:
            x_ret, v_ret, returned, sol, ret_e = self.mech._return_step(
                state.x, T_max=cfg.T_return, compute_energy=True)
        except Exception as exc:
            return PhaseResult(
                phase="return", state_end=state,
                status="solver_failed", event=None,
                warnings=(f"_return_step failed: {exc}",),
            )
        # --- 4. Update state ---
        # Update x and xdot; preserve q_g (approximately zero) and q_1/q_2/q_3.
        state_out = state._replace(x=x_ret, xdot=v_ret)
        # --- 5. Energy accounting ---
        W_damp = float(ret_e.get("W_damp_return", 0.0))
        duration = float(sol.t[-1]) if len(sol.t) > 0 else 0.0
        # Zero-voltage return: the mechanical solver uses u=[0,0], so any
        # residual q_g leaves an unmodeled electrostatic energy change as C(x)
        # varies.  Quantify it instead of assuming it is zero.
        q_g_res = float(state.q_g)
        Cg_ret_end = float(self.mech.C_load(x_ret))
        U_g_start = 0.5 * q_g_res * q_g_res / max(Cg, 1e-30)
        U_g_end = 0.5 * q_g_res * q_g_res / max(Cg_ret_end, 1e-30)
        W_es_residual = U_g_end - U_g_start
        U_s_start = float(self.mech.U_s(state.x))
        U_s_end = float(self.mech.U_s(x_ret))
        es_scale = max(abs(U_s_start), abs(U_s_end),
                       abs(W_es_residual), 1e-30)
        es_rel = abs(W_es_residual) / es_scale
        V_g_start = q_g_res / max(Cg, 1e-30)
        es_note = ("negligible vs spring energy" if es_rel < 1e-6
                   else "MARGINAL; zero-voltage assumption needs review"
                   if es_rel < 1e-2 else
                   "NOT negligible; zero-voltage return is outside its range")
        warnings_acc.append(
            f"return residual q_g: V_g_start={V_g_start:.3e} V, "
            f"ΔU_g={W_es_residual:+.3e} J "
            f"(|ΔU_g|/spring={es_rel:.2e}); {es_note}. "
            f"The mechanical ODE still uses u=[0,0]; this term is diagnostic, "
            f"not included as work.")
        warnings_acc.append(
            "Fext forced to 0 in zero-voltage return; W_ext guaranteed 0")
        # --- 6. Determine status ---
        if returned:
            status = "completed"
            event = "returned"
        else:
            status = "return_failed"
            event = None
        return PhaseResult(
            phase="return",
            state_end=state_out,
            status=status,
            event=event,
            E_bus=0.0,
            E_R_transfer=0.0,
            E_ground_dump=0.0,
            W_damp=W_damp,
            W_ext=0.0,
            duration=duration,
            W_es_residual=W_es_residual,
            warnings=tuple(warnings_acc),
            motion_trace=(sol.t, sol.y[0], np.zeros_like(sol.t)),
            motion_velocity_trace=sol.y[1].copy(),
        )
        
    def _recovery_release_evidence(self, phase: PhaseResult) -> bool:
        """Verify a recovery handoff against the actual contact-end state."""
        if (phase.phase not in ("recovery_1", "recovery_2")
                or phase.status != "completed" or phase.event != "stop_released"):
            return False
        state = phase.state_end
        release = phase.motion_diagnostics.get("stop_release_time", float("nan"))
        if (state.xdot != 0.0
                or abs(state.x - self.gca.x_GCA) > 16.0 * np.spacing(self.gca.x_GCA)
                or not np.isfinite(release)
                or not np.isclose(release, phase.duration, rtol=1e-9, atol=1e-18)):
            return False
        driver = self._mechanical_driver("pullin")
        voltage = state.q_g / driver.C_load(state.x)
        electrostatic = 0.5 * voltage**2 * driver.dCg_dx(state.x)
        restoring = (self.gca.Fk([state.x, 0.0], [voltage, driver.Fext])
                     + driver.Fext)
        tolerance = 1e-9 * max(abs(electrostatic), abs(restoring), 1e-30)
        return bool(electrostatic - restoring <= tolerance)

    def _record_recovery_phase(self, before: State, phase: PhaseResult,
                                diagnostics: dict, *, skip_allowed: bool = False) -> None:
        """Measure each actual recovery phase; positive charge enters the bank."""
        if phase.phase not in ("recovery_1", "recovery_2"):
            return
        after = phase.state_end
        skipped = (skip_allowed
                   and phase.motion_diagnostics.get("recovery_skipped_after_release") is True
                   and phase.duration == 0.0 and after == before
                   and all(value == 0.0 for value in (
                       phase.E_bus, phase.E_R_transfer, phase.E_ground_dump,
                       phase.E_impact, phase.W_damp, phase.W_ext, phase.W_es_residual))
                   and not phase.Q_R_branch and not phase.E_R_branch)
        if skipped:
            diagnostics.setdefault("recovery_skipped_phases", []).append(phase.phase)
            charge = 0.0
            evidence = "not_executed_after_verified_stop_release"
        elif "switch:R_SG" in phase.Q_R_branch:
            # SG is HF -> G. Count both its resistor and capacitor current.
            q_before = dict(before.q_extra).get("C_SG", 0.0)
            q_after = dict(after.q_extra).get("C_SG", 0.0)
            charge = q_before - q_after - phase.Q_R_branch["switch:R_SG"]
            evidence = "SG_resistor_and_displacement_charge"
        elif (self.config.topology_model == "legacy"
              and not any(C > 0.0 for state in (before, after)
                          for _, C in state.C_extra)
              and not any(value > 0.0
                          for name, value in vars(self.config.parasitics).items()
                          if name.startswith("C_"))):
            # Legacy recovery is source-free and Cg has just one bank path.
            charge = before.q_g - after.q_g
            evidence = "legacy_single_path_Cg_charge_balance"
        else:
            charge = float("nan")
            evidence = "missing_branch_charge_evidence"
        gain = sum((getattr(after, f"q_{i}")**2 - getattr(before, f"q_{i}")**2)
                   / (2.0 * C) for i, C in enumerate((self.C1, self.C2, self.C3), 1))
        charges = diagnostics.setdefault("recovery_charge_to_flying", {})
        gains = diagnostics.setdefault("recovery_flying_energy_change", {})
        charges[phase.phase] = float(charge)
        gains[phase.phase] = float(gain)
        diagnostics.setdefault("recovery_charge_evidence", {})[phase.phase] = evidence
        diagnostics["recovery_charge_net"] = sum(charges.values())
        diagnostics["recovery_flying_energy_net"] = sum(gains.values())
        voltage_scale = max(abs(self.V_bus), 1e-12)
        rel_tol = max(self.config.elec_atol, 64.0 * np.finfo(float).eps)
        charge_tol = rel_tol * (self.C1 + self.C2 + self.C3) * voltage_scale
        energy_tol = charge_tol * voltage_scale
        skipped_names = set(diagnostics.get("recovery_skipped_phases", ()))
        expected = {"recovery_1", "recovery_2"} - skipped_names
        actual_charges = {name: value for name, value in charges.items()
                          if name not in skipped_names}
        actual_gains = {name: value for name, value in gains.items()
                        if name not in skipped_names}
        diagnostics["recovery_charge_tol"] = charge_tol
        diagnostics["recovery_energy_tol"] = energy_tol
        diagnostics["recovery_direction_ok"] = (
            set(actual_charges) == expected
            and all(np.isfinite(q) and q > charge_tol for q in actual_charges.values()))
        diagnostics["recovery_energy_ok"] = (
            set(actual_gains) == expected
            and all(np.isfinite(e) for e in actual_gains.values())
            and diagnostics["recovery_flying_energy_net"] > energy_tol)
        diagnostics["recovery_phase_energy_ok"] = (
            set(actual_gains) == expected
            and all(np.isfinite(e) and e >= -energy_tol for e in actual_gains.values()))

    def _recovery_diagnostics(self, result: CycleResult) -> dict:
        """Rebuild evidence from actual phase states, including historical modes."""
        diagnostics = {}
        before = result.initial_state
        released = False
        for phase in result.phases:
            self._record_recovery_phase(before, phase, diagnostics, skip_allowed=released)
            released = released or self._recovery_release_evidence(phase)
            before = phase.state_end
        return diagnostics

    def _spring_return_phase(self, name: str, state: State, remaining: float,
                               previous: PhaseResult, diagnostics: dict) -> PhaseResult:
        """Event-driven unloading, isolated return, bank collection and finish."""
        cfg = self.config
        target_x = 1e-3 * self.gca.x_GCA

        def checkpoint(event, reason):
            phase = PhaseResult(name, state, "completed", event=event,
                                node_voltages=dict(previous.node_voltages),
                                motion_diagnostics={"recovery_switch_enabled": False,
                                                    "transition_reason": reason})
            return phase

        if remaining <= 0.0:
            return PhaseResult(name, state, "period_exceeded")
        at_target = state.x <= target_x * (1.0 + 1e-9)
        if at_target:
            if name == "return":
                # The return target is the existing near-zero mechanical stop.
                # Once reached, retain its state while S0 completes discharge.
                hold = cfg.t_on if cfg.return_tail_hold is None else cfg.return_tail_hold
                phase = self._electric_phase(name, state, duration=min(hold, remaining))
                phase.event = "returned" if phase.status == "completed" else None
                return phase
            return checkpoint("returned", "mechanical return target already reached")

        limit = min(remaining, cfg.return_segment_max_time)
        stop_position = None
        if name == "return_unload":
            voltage = state.q_g / self.mech.C_load(state.x)
            target = min(cfg.return_release_voltage, 0.999 * voltage)
            diagnostics["return_unload_target_V"] = target
            transition = ("G", "L", target, -1, "partial_unload_complete")
        elif name == "return_isolated":
            gap = previous.node_voltages["G"] - previous.node_voltages["HF"]
            if gap >= cfg.return_recovery_margin:
                diagnostics["return_voltage_crossover"] = True
                return checkpoint("recovery_voltage_reached", "receiving bank is already below GCA")
            transition = ("G", "HF", cfg.return_recovery_margin, 1, "recovery_voltage_reached")
        elif name == "return_recover":
            gap = previous.node_voltages["G"] - previous.node_voltages["HF"]
            if (previous.event != "recovery_voltage_reached" or gap <= 0.0):
                diagnostics["return_recovery_skip_reason"] = (
                    "isolated return did not reach a forward bank voltage")
                return checkpoint(None, diagnostics["return_recovery_skip_reason"])
            policy = cfg.return_recovery_exit_policy
            gap_exit = cfg.return_recovery_exit_voltage if policy == "voltage" else 0.0
            if gap <= gap_exit:
                return checkpoint(None, "forward voltage is already below collection cutoff")
            transition = ("G", "HF", gap_exit, -1, "recovery_voltage_exhausted")
            if policy == "time":
                limit = min(limit, cfg.return_recovery_exit_time)
            elif policy == "position":
                stop_position = cfg.return_recovery_exit_fraction * self.gca.x_GCA
                if state.x <= stop_position:
                    return checkpoint(None, "actuator already passed collection exit position")
        else:
            return self._motion_switch_mna(name, state, min(cfg.T_return, remaining),
                                           direction="return")

        phase = self._motion_switch_mna(
            name, state, limit, direction="return", transition=transition,
            stop_position=stop_position)
        if (name == "return_recover" and cfg.return_recovery_exit_policy == "time"
                and phase.event == "transition_timeout"
                and abs(phase.duration - cfg.return_recovery_exit_time) <= 1e-12):
            phase.event = "recovery_time_exit"
        phase.motion_diagnostics["recovery_switch_enabled"] = name == "return_recover"
        if name == "return_isolated":
            diagnostics["return_voltage_crossover"] = phase.event == "recovery_voltage_reached"
        if phase.event == "returned":
            # Impact occurs at the event, before any subsequent held-stop discharge.
            phase.state_end, impact = self.apply_impact(phase.state_end)
            phase.E_impact += impact
        return phase

    def _return_recovery_diagnostics(self, result: CycleResult) -> dict:
        """Signed bank transfer and mechanical-to-field work, without bus credit."""
        measured = dict(return_recovery_checked=False, return_recovery_valid=True,
                        return_recovery_direction_ok=True, return_recovery_energy_ok=True,
                        return_recovery_charge_to_flying=0.0,
                        return_recovery_flying_energy_change=0.0,
                        return_bus_input=0.0, return_resistor_heat=0.0, return_impact=0.0)
        before = result.initial_state
        return_phases = []
        for phase in result.phases:
            if phase.phase == "gca_ground":
                measured["return_spring_energy_start"] = self.mech.U_s(before.x)
                start_store = self.stored_energy(before)
                measured["return_electric_energy_start"] = (
                    start_store.total - start_store.U_spring - start_store.U_kinetic)
                measured["return_flying_energy_start"] = sum(
                    getattr(before, f"q_{i}")**2 / (2.0 * C)
                    for i, C in enumerate((self.C1, self.C2, self.C3), 1))
            if phase.phase.startswith("return"):
                return_phases.append(phase)
            if phase.phase == "gca_ground" or phase.phase.startswith("return"):
                measured["return_bus_input"] += phase.E_bus
                measured["return_resistor_heat"] += phase.E_R_transfer + phase.E_ground_dump
                measured["return_impact"] += phase.E_impact
            if phase.phase == "return_unload":
                measured["return_Cg_energy_after_unload"] = (
                    phase.state_end.q_g**2 / (2.0 * self.mech.C_load(phase.state_end.x)))
            if phase.phase == "return_recover" and phase.duration > 0.0:
                measured["return_recovery_checked"] = True
                branch = phase.Q_R_branch.get("switch:R_SG", float("nan"))
                charge = (dict(before.q_extra).get("C_SG", 0.0)
                          - dict(phase.state_end.q_extra).get("C_SG", 0.0) - branch)
                gain = sum((getattr(phase.state_end, f"q_{i}")**2
                            - getattr(before, f"q_{i}")**2) / (2.0 * C)
                           for i, C in enumerate((self.C1, self.C2, self.C3), 1))
                tol_q = max(self.config.elec_atol, 64 * np.finfo(float).eps) * (
                    self.C1 + self.C2 + self.C3) * abs(self.V_bus)
                measured.update(
                    return_recovery_charge_to_flying=charge,
                    return_recovery_flying_energy_change=gain,
                    return_recovery_direction_ok=bool(np.isfinite(charge) and charge > tol_q),
                    return_recovery_energy_ok=bool(np.isfinite(gain) and gain > tol_q * abs(self.V_bus)),
                    return_recovery_valid=bool(np.isfinite(charge) and charge > tol_q
                                               and gain > tol_q * abs(self.V_bus)))
            before = phase.state_end
        if return_phases:
            measured["return_flying_energy_change"] = sum(
                getattr(return_phases[-1].state_end, f"q_{i}")**2 / (2.0 * C)
                for i, C in enumerate((self.C1, self.C2, self.C3), 1)
            ) - measured.get("return_flying_energy_start", 0.0)
            measured.update(
                return_electrostatic_work=sum(p.motion_diagnostics.get("W_es", 0.0)
                                             for p in return_phases),
                return_spring_energy_release=measured.get("return_spring_energy_start", 0.0)
                - self.mech.U_s(return_phases[-1].state_end.x),
                return_damping=sum(p.W_damp for p in return_phases))
            measured["return_mechanical_to_electric"] = -measured["return_electrostatic_work"]
            end_store = self.stored_energy(return_phases[-1].state_end)
            measured["return_capacitor_energy_change"] = (
                end_store.total - end_store.U_spring - end_store.U_kinetic
                - measured.get("return_electric_energy_start", 0.0))
            residual = (measured["return_bus_input"] - measured["return_capacitor_energy_change"]
                        - measured["return_resistor_heat"] - measured["return_electrostatic_work"])
            measured["return_electrical_residual_rel"] = abs(residual) / max(
                abs(measured["return_bus_input"]), abs(measured["return_capacitor_energy_change"]),
                measured["return_resistor_heat"], abs(measured["return_electrostatic_work"]), 1e-30)
        return measured

    def run_cycle_flyingcap3(self, state_start: State, mechanics: str = "full",
                            *, pullin_mode: str | None = None,
                            period: float | None = None,
                            recovery_mode: str | None = None) -> CycleResult:
        """Single cycle scheduler: connect modules without implementing circuit or mechanical physics.

        The old run_cycle/summary are outside the production call chain.
        Startup is outside the cycle loop.
        With mechanics="full", pullin_mode=None uses the configured default.
        "constant_charge" is a compatibility alias for "isolated_mna".
        "ideal_constant_charge" is a legacy/no-parasitic mechanical check.
        "constant_voltage" uses coupled_mna on the switch MNA path; the
        original ideal bus-driven legacy path is retained.
        "isolated_mna" allows motion during the timed precharges, opens the
        contacts for the remaining travel, and grounds after the stop hold.
        Isolation defaults to recovery_mode="skip". Explicit "two_stage"
        experiments must pass signed branch-charge and bank-energy checks.
        "coupled_mna" keeps the bus connected for the remaining travel and
        defaults to "two_stage" stop recovery, including with spring recovery.
        Loss of stop contact during recovery ends the actual recovery dwell
        and hands off to finite-resistance discharge/return. It is not a
        pull-in failure; unexecuted recovery stages carry explicit skip marks.
        Both finite-switch modes share precharge, stop hold, discharge and return.
        config.return_mode="spring_recovery" selects partial unloading,
        isolated spring return, forward-only bank collection and S0 completion.
        The finite-switch modes and ideal constant charge default to a 1 ms slot.
        An explicit period schedules the wait for any mode in this entry point.
        """
        if mechanics not in ("full", "none"):
            raise ValueError(f"mechanics 只接受 'full'/'none'，收到 {mechanics!r}")
        if pullin_mode not in (None, "constant_voltage", "constant_charge",
                               "ideal_constant_charge", "isolated_mna", "coupled_mna"):
            raise ValueError(f"unknown pullin_mode: {pullin_mode!r}")
        if mechanics == "none":
            if pullin_mode in ("isolated_mna", "coupled_mna"):
                raise ValueError("coupled switch motion requires full mechanics")
            pullin_mode = "none"
        requested_pullin_mode = pullin_mode
        if mechanics == "full":
            pullin_mode = _resolve_pullin_mode(self.config, pullin_mode)
        finite_motion = pullin_mode in ("isolated_mna", "coupled_mna")
        if finite_motion and (self.config.topology_model != "switches"
                              or not _switch_uses_mna(self.config)):
            raise ValueError(f"{pullin_mode} requires switch MNA")
        recovery_mode = _resolve_recovery_mode(pullin_mode, recovery_mode)
        cfg = self.config
        if cfg.return_mode not in ("grounded", "spring_recovery"):
            raise ValueError(f"unknown return_mode: {cfg.return_mode!r}")
        if cfg.return_mode == "spring_recovery":
            if not finite_motion:
                raise ValueError("spring_recovery requires finite switch MNA")
            if recovery_mode == "two_stage" and pullin_mode != "coupled_mna":
                raise ValueError("two_stage with spring_recovery requires coupled_mna; "
                                 "isolated_mna spring return uses skip stop recovery")
            if (not np.isfinite(cfg.return_release_voltage) or cfg.return_release_voltage <= 0.0
                    or not np.isfinite(cfg.return_recovery_margin) or cfg.return_recovery_margin <= 0.0
                    or not np.isfinite(cfg.return_segment_max_time) or cfg.return_segment_max_time <= 0.0):
                raise ValueError("spring return voltage, margin and segment limit must be positive and finite")
            if cfg.return_recovery_exit_policy not in ("late", "voltage", "time", "position"):
                raise ValueError("unknown spring return collection exit policy")
            if (not np.isfinite(cfg.return_recovery_exit_voltage)
                    or not 0.0 <= cfg.return_recovery_exit_voltage < cfg.return_recovery_margin
                    or not np.isfinite(cfg.return_recovery_exit_time) or cfg.return_recovery_exit_time <= 0.0
                    or not np.isfinite(cfg.return_recovery_exit_fraction)
                    or not 0.001 < cfg.return_recovery_exit_fraction < 1.0):
                raise ValueError("invalid spring return collection exit controls")
            if cfg.return_tail_hold is not None and (
                    not np.isfinite(cfg.return_tail_hold) or cfg.return_tail_hold <= 0.0):
                raise ValueError("return tail hold must be positive and finite")
        if period is None and (finite_motion or pullin_mode == "ideal_constant_charge"):
            period = 1e-3
        if period is not None and (not np.isfinite(period) or period <= 0.0):
            raise ValueError("period must be positive and finite")
        hold_time = _switch_hold_time(self.config) if finite_motion else 0.0
        result = CycleResult(state_start, state_start, mechanics_mode=mechanics,
                             pullin_mode=pullin_mode, recovery_mode=recovery_mode)
        diagnostics = result.cycle_diagnostics
        diagnostics["requested_pullin_mode"] = requested_pullin_mode
        diagnostics["Fext_pullin"] = _phase_external_force(cfg, "pullin")
        diagnostics["Fext_return"] = _phase_external_force(cfg, "return")
        at_stop = False
        recovery_release = None
        elapsed = 0.0
        state = state_start
        for spec in self._cycle_phases(pullin_mode, recovery_mode):
            if finite_motion and spec.name in ("precharge_1", "precharge_2", "precharge_3"):
                step = self._precharge_switch_mna(spec.name, state, at_stop)
                at_stop = step.motion_diagnostics["stop_contact"]
                if step.event == "pulled_in":
                    hit_time = elapsed + step.motion_diagnostics["first_hit_time"]
                    diagnostics.setdefault("precharge_first_hit_time", hit_time)
                    diagnostics.setdefault("first_stop_time", hit_time)
                if spec.name == "precharge_3":
                    diagnostics.update(
                        precharge_end_x=step.state_end.x,
                        precharge_end_xdot=step.state_end.xdot,
                        precharge_end_qg=step.state_end.q_g,
                        precharge_hit_stop="precharge_first_hit_time" in diagnostics,
                        precharge_at_stop=at_stop,
                    )
            elif spec.kind == "switch_dead":
                if finite_motion:
                    # A detached pawl may restore compressive contact at the
                    # stop. Re-evaluate it with the RETURN force; if already
                    # moving, integrate the entire real deadtime without
                    # pinning x or discarding velocity.
                    if (recovery_release is not None
                            or _phase_external_force(cfg, "pullin")
                            != _phase_external_force(cfg, "return")):
                        contact = (state.xdot == 0.0 and abs(state.x - self.gca.x_GCA)
                                   <= 16.0 * np.spacing(self.gca.x_GCA))
                        step = self._precharge_switch_mna(
                            spec.name, state, contact,
                            duration=self.config.switch_dead_time, force_direction="return")
                        at_stop = step.motion_diagnostics["stop_contact"]
                        step.event = "stop_released" if not at_stop else None
                    else:
                        step = self._mna_at_stop(
                            spec.name, state, self.config.switch_dead_time,
                            force_direction="return")
                        if step.status == "stop_released":
                            step = self._precharge_switch_mna(
                                spec.name, state, True,
                                duration=self.config.switch_dead_time, force_direction="return")
                            at_stop = step.motion_diagnostics["stop_contact"]
                            step.event = "stop_released" if not at_stop else None
                            recovery_release = spec.name
                            diagnostics["recovery_sequence_adjusted"] = True
                            diagnostics["recovery_release_phase"] = spec.name
                else:
                    step = self._electric_phase(
                        spec.name, state, duration=self.config.switch_dead_time)
            elif finite_motion and spec.name in ("pull_in", "isolated_pull_in"):
                if at_stop:
                    step = self._mna_at_stop(spec.name, state, 0.0)
                    if step.status == "completed":
                        step.event = "pulled_in"
                else:
                    step = self._motion_switch_mna(spec.name, state, self.config.T_pullin)
                if pullin_mode == "isolated_mna":
                    diagnostics["isolated_travel"] = step.state_end.x - state.x
                    diagnostics["isolated_duration"] = step.duration
                    diagnostics["isolated_travel_fraction"] = (
                        diagnostics["isolated_travel"] / self.gca.x_GCA)
            elif spec.kind == "stop_hold":
                step = self._mna_at_stop(spec.name, state, hold_time)
                diagnostics["stop_held"] = step.status == "completed"
            elif finite_motion and spec.name in ("recovery_1", "recovery_2"):
                if recovery_release is not None:
                    # No circuit is switched in for an intentionally skipped
                    # recovery stage. Keep the actual state and all energy
                    # accounts unchanged; assessment verifies this evidence.
                    step = PhaseResult(
                        spec.name, state, "completed", event="recovery_skipped_after_release",
                        node_voltages=dict(result.phases[-1].node_voltages),
                        motion_diagnostics={"recovery_skipped_after_release": True,
                            "connection_applied": False, "release_phase": recovery_release,
                            "transition_reason": "stop released; continue to S0 discharge and return"})
                else:
                    step = self._mna_at_stop(spec.name, state, self.config.t_on)
                    if step.status == "stop_released":
                        step.status = "completed"
                        step.warnings = tuple(w for w in step.warnings
                            if w != "stop contact lost before the end of the phase")
                        if not self._recovery_release_evidence(step):
                            step.status = "invalid_recovery_release"
                        else:
                            recovery_release = spec.name
                            at_stop = False
                            diagnostics.update(
                                recovery_sequence_adjusted=True,
                                recovery_release_phase=spec.name,
                                recovery_release_time=elapsed + step.duration,
                                recovery_handoff="finite_ground_and_return",
                                planned_stop_recovery_completed=False)
                            step.motion_diagnostics["sequence_transition"] = "finite_ground_and_return"
            elif finite_motion and spec.name == "gca_ground":
                active = sum(p.duration for p in result.phases)
                if active >= period:
                    diagnostics.update(T_active=active, T_wait=0.0, period=period)
                    result.status = "period_exceeded"
                    return result
                contact_at_entry = (state.xdot == 0.0
                    and abs(state.x - self.gca.x_GCA) <= 16.0 * np.spacing(self.gca.x_GCA))
                if not at_stop and not contact_at_entry:
                    # The actuator can move during break-before-make. This
                    # zero-time S0 entry preserves x/xdot; all subsequent
                    # discharge and motion belong to the coupled return.
                    step = self._electric_phase(spec.name, state, duration=0.0)
                    if step.status == "completed":
                        step.event = "stop_released"
                        step.motion_diagnostics["already_released_before_ground"] = True
                else:
                    step = self._mna_at_stop(
                        spec.name, state, period - active, release_expected=True,
                        force_direction="return")
            elif cfg.return_mode == "spring_recovery" and spec.name in (
                    "return_unload", "return_isolated", "return_recover", "return"):
                step = self._spring_return_phase(
                    spec.name, state, period - elapsed, result.phases[-1], diagnostics)
            elif finite_motion and spec.name == "return":
                step = self._motion_switch_mna(
                    "return", state, self.config.T_return, direction="return",
                    entry=result.phases[-1])
            elif spec.kind == "electrical":
                step = self._electric_phase(spec.name, state)
            elif spec.kind == "mechanical_cv":
                if mechanics == "none":
                    step = PhaseResult(
                        phase=spec.name, state_end=state, status="completed",
                        event="pulled_in",
                        warnings=("mechanics=off: P4 placeholder; "
                                "x/xdot/q_g frozen",),
                    )
                elif pullin_mode == "ideal_constant_charge":
                    step = self._pullin_cc(state)
                else:
                    step = self._pullin_cv(state)
                    if step.status == "bus_rail_not_reached":
                        first_fail_detail = (
                            step.warnings[0] if step.warnings
                            else "bus_rail_not_reached"
                        )
                        # 用 pullin_topup 专用拓扑（A2）：只补 Cg，不动 C1/C2/C3。
                        if self.config.electrical_model == "finite_rc":
                            topo_topup = build_topology_rc(
                                "pullin_topup", self.config,
                                self.mech.C_load(state.x))
                        else:
                            topo_topup = build_topology(
                                "pullin_topup", self.config,
                                self.mech.C_load(state.x))
                        topup = electrical_step(
                            topo_topup, state, self.config.t_on,
                            self.config.electrical_model, config=self.config)
                        result.phases.append(topup)
                        if topup.status != "completed":
                            result.status = topup.status
                            result.final_state = topup.state_end
                            return result
                        state = topup.state_end
                        step = self._pullin_cv(state)
                        step.warnings = step.warnings + (
                            f"pull_in retried after explicit pullin_topup; "
                            f"first-fail: {first_fail_detail}",)
            elif spec.kind == "mechanical_zero":
                if mechanics == "none":
                    step = PhaseResult(
                        phase=spec.name, state_end=state, status="completed",
                        event="returned",
                        warnings=("mechanics=off: P8 placeholder; "
                                "x/xdot/q_g frozen",),
                    )
                else:
                    step = self._return_zero_voltage(state)
                    # B1: q_g 残留超过 tol → 补跑一次 gca_ground
                    q_g_residual = (
                        step.status == "precondition_failed"
                        and step.warnings
                        and step.warnings[0].startswith("q_g 残留")
                    )
                    if q_g_residual:
                        first_fail_detail = (
                            step.warnings[0] if step.warnings
                            else "q_g residual"
                        )
                        if self.config.electrical_model == "finite_rc":
                            topo_topup = build_topology_rc(
                                "gca_ground", self.config,
                                self.mech.C_load(state.x))
                        else:
                            topo_topup = build_topology(
                                "gca_ground", self.config,
                                self.mech.C_load(state.x))
                        topup = electrical_step(
                            topo_topup, state, self.config.t_on,
                            self.config.electrical_model, config=self.config)
                        topup.phase = "gca_ground_topup"
                        result.phases.append(topup)
                        if topup.status != "completed":
                            result.status = topup.status
                            result.final_state = topup.state_end
                            return result
                        state = topup.state_end
                        step = self._return_zero_voltage(state)
                        step.warnings = step.warnings + (
                            f"return retried after explicit gca_ground_topup; "
                            f"first-fail: {first_fail_detail}",)
            else:
                expected = ("pulled_in" if spec.name == "impact_pullin"
                            else "returned")
                if not result.phases or result.phases[-1].event != expected:
                    raise RuntimeError(f"碰撞必须由 {expected} 事件触发")
                state_after, loss = self.apply_impact(state)
                step = PhaseResult(spec.name, state_after, "completed",
                                E_impact=loss)
            self._record_recovery_phase(
                state, step, diagnostics, skip_allowed=recovery_release is not None)
            if step.phase in ("recovery_1", "recovery_2"):
                step.motion_diagnostics.update(
                    recovery_charge_to_flying=diagnostics["recovery_charge_to_flying"][step.phase],
                    recovery_flying_energy_change=diagnostics["recovery_flying_energy_change"][step.phase],
                    recovery_charge_evidence=diagnostics["recovery_charge_evidence"][step.phase],
                    recovery_V_g_start=state.q_g / self.mech.C_load(state.x),
                    recovery_V_g_end=step.state_end.q_g / self.mech.C_load(step.state_end.x))
            result.phases.append(step)
            elapsed += step.duration
            state = step.state_end
            result.final_state = state
            if finite_motion and step.phase in ("gca_ground", "return"):
                phase = "ground" if step.phase == "gca_ground" else "return"
                diagnostics[f"V_g_after_{phase}"] = state.q_g / self.mech.C_load(state.x)
            if step.event == "pulled_in":
                at_stop = step.motion_diagnostics.get("stop_contact", True)
                result.pulled_in = True
                diagnostics.setdefault("first_stop_time", elapsed)
            elif step.event == "returned":
                at_stop = False
                result.returned = True
            elif step.phase == "gca_ground" and step.event == "stop_released":
                at_stop = False
            if step.status != "completed":
                result.status = step.status
                return result
            if spec.kind.startswith("mechanical") and step.event is None:
                result.status = "missing_mechanical_event"
                return result
        result.status = "cycle_complete_unassessed"
        if finite_motion:
            diagnostics.update(_s0_discharge_return_heat(result.phases))
        if cfg.return_mode == "spring_recovery":
            diagnostics.update(self._return_recovery_diagnostics(result))
        if period is not None:
            self._finish_slot(result, period)
        return result

    def assess_flyingcap_cycle(self, result: CycleResult,
                           x_rel_tol: float = 1e-3,
                           v_rel_tol: float = 1e-3,
                           q_rel_tol: float = 1e-6,
                           energy_rel_tol: float = 1e-3,
                           drift_rel_tol: float = 1e-6,
                           acceptance_mode: str = "equilibrated") -> dict:
        """Assess CycleResult in layers, separating actuator cycles from electrical-only tests.

        Two explicit acceptance scopes are supported; they answer different
        research questions and must not be mixed in one ranking table:

        ``acceptance_mode="equilibrated"`` (default)
            A cycle is rank-eligible only if every strict electrical phase is
            transfer-complete AND the GCA is discharged at the END of the
            gca_ground phase.  If base validity (state machine, mechanical
            events, state closure, energy closure) holds but this equilibrium
            gate fails, classification is ``equilibrium_incomplete`` and
            ``rank_eligible=False`` (tau_E/saving become NaN).

        ``acceptance_mode="finite_transfer"``
            A legal finite-transfer cycle: base validity is required, but
            per-phase transfer completion is reported as a diagnostic and is
            not a hard gate.  Such cycles may be ranked, but ``rank_scope``
            says ``finite_transfer`` so they are never silently compared with
            fully equilibrated cycles.

        Decision chain, in descending priority:
            1) mechanics_mode
               'none': classify as electrical_test_passed/failed; never include
                       the result in actuator efficiency rankings.
               'full': require a complete state machine, real mechanical events,
                       state closure, energy closure, and (in equilibrated
                       mode) the L2 equilibrium gate.
            2) State-machine completeness
               All phases must be present with status='completed', and
               result.status must be 'cycle_complete_unassessed' for
               stage_complete to be true.
            3) Authenticity of mechanical events
               P4/P8 events with mechanics='none' are artificial placeholders.
               Only pulled_in/returned in mechanics='full' count as real events.
            4) State closure and energy closure
               Actuator cycles require x->0, v->0, q_g->0, and residual_rel < tol.
            5) L2 equilibrium diagnostic
               Precharge and scheduled first recovery must be transfer-complete.
               Assess GCA discharge at the end of grounded return for isolated
               MNA and at the end of the last grounding phase for other modes.
        """
        if acceptance_mode not in ("equilibrated", "finite_transfer"):
            raise ValueError(
                f"unknown acceptance_mode: {acceptance_mode!r}; use "
                f"'equilibrated' or 'finite_transfer'")
        st0 = result.initial_state
        wait_phase = getattr(result, "wait_phase", None)
        stf = (wait_phase.state_end if wait_phase is not None
               else result.final_state)
        phases = list(result.phases)
        if wait_phase is not None:
            phases.append(wait_phase)

        # ---- 0. Execution mode ----
        mechanics_mode = getattr(result, "mechanics_mode", "full")
        if mechanics_mode not in ("full", "none"):
            raise ValueError(f"unknown mechanics_mode: {mechanics_mode!r}")
        is_electrical_test = (mechanics_mode == "none")

        # ---- 1. Tolerance scales ----
        x_scale = max(self.gca.x_GCA, 1e-12)
        v_scale = max(x_scale / 1e-3, 1e-12)
        Q_ref   = max(self.mech.C_load(0.0) * self.config.V_bus, 1e-30)
        reference_capacitance = self.mech.C_load(self.gca.x_GCA)
        if self.config.topology_model == "switches" and _switch_uses_mna(self.config):
            reference_capacitance += _gca_parasitic_capacitance(self.config)
        E_hard = reference_capacitance * self.config.V_bus ** 2
        x_tol = x_rel_tol * x_scale
        v_tol = v_rel_tol * v_scale
        q_tol = q_rel_tol * Q_ref

        # ---- 2. State-machine completeness ----
        expected_phase_names = {
            spec.name for spec in self._cycle_phases(
                getattr(result, "pullin_mode", None),
                getattr(result, "recovery_mode", "two_stage"))}
        actual_phase_names = {p.phase for p in phases}
        # Allow top-up and external wait phases; all other names must belong to
        # the same phase table used by run_cycle_flyingcap3.
        extra_phases = (actual_phase_names - expected_phase_names
                        - {"pullin_topup", "gca_ground_topup", "wait"})
        stage_complete = (
            expected_phase_names.issubset(actual_phase_names)
            and not extra_phases
            and all(p.status == "completed" for p in phases)
            and result.status == "cycle_complete_unassessed"
        )
        final_status = result.status

        # ---- 3. Authenticity of mechanical events ----
        pulled_in_raw = bool(result.pulled_in)
        returned_raw  = bool(result.returned)
        pulled_in_real = (not is_electrical_test) and pulled_in_raw
        returned_real  = (not is_electrical_test) and returned_raw

        # ---- 4. State closure ----
        x_closed   = abs(stf.x)    <= 1.5 * x_tol
        v_closed   = abs(stf.xdot) <= 1.5 * v_tol
        switch_mna = (self.config.topology_model == "switches"
                      and _switch_uses_mna(self.config))
        V_g_tol_phys = 1e-3 * abs(self.config.V_bus)
        Cg_cycle_end = self.mech.C_load(stf.x)
        V_g_cycle_end = abs(stf.q_g) / max(Cg_cycle_end, 1e-30)
        q_g_limit = 1.5 * q_tol
        if switch_mna:
            q_g_limit = V_g_tol_phys * Cg_cycle_end
        q_g_closed = abs(stf.q_g) <= q_g_limit

        # ---- 5. Aggregate energies in every execution mode ----
        E_src    = sum(p.E_bus for p in phases)
        E_loss   = sum(p.E_R_transfer + p.E_ground_dump for p in phases)
        E_impact = sum(p.E_impact for p in phases)
        W_damp   = sum(p.W_damp for p in phases)
        W_ext    = sum(p.W_ext  for p in phases)
        W_es_res = sum(getattr(p, "W_es_residual", 0.0)
                       for p in phases)
        E_irr    = E_loss + E_impact + W_damp

        U0 = self.stored_energy(st0).total
        Uf = self.stored_energy(stf).total
        delta_U_store = Uf - U0

        E_eq     = E_src - delta_U_store
        residual = E_src - delta_U_store - E_irr - W_ext
        E_scale  = max(abs(E_src), E_hard, 1e-30)
        residual_rel = abs(residual) / E_scale
        energy_valid = residual_rel < energy_rel_tol
        W_es_res_rel = abs(W_es_res) / E_scale
        zero_voltage_valid = W_es_res_rel < energy_rel_tol

        # ---- 6. Flying-capacitor charge drift ----
        dq1 = stf.q_1 - st0.q_1
        dq2 = stf.q_2 - st0.q_2
        dq3 = stf.q_3 - st0.q_3
        drift = np.array([dq1, dq2, dq3]) / Q_ref
        # Generic/parasitic capacitors drift on their own scale; never fold
        # them into Q_ref (that would hide a small parasitic charge change).
        q0_caps = state_to_qdict(st0)
        qf_caps = state_to_qdict(stf)
        C_extra = {name: C for name, C in st0.C_extra}
        C_extra.update({name: C for name, C in stf.C_extra})
        extra_names = sorted(
            (set(q0_caps) | set(qf_caps)) - set(LEGACY_CAP_TO_FIELD))
        drift_extra: dict[str, float] = {}
        for name in extra_names:
            C_name = C_extra.get(name)
            q_scale_name = (C_name * self.config.V_bus
                            if C_name is not None and C_name > 0.0 else Q_ref)
            drift_extra[name] = (
                (qf_caps.get(name, 0.0) - q0_caps.get(name, 0.0))
                / max(q_scale_name, 1e-30))
        drift_norm = float(np.max(np.abs(drift)))
        if drift_extra:
            drift_norm = max(drift_norm,
                             float(np.max(np.abs(list(drift_extra.values())))))
        if switch_mna:
            charge_change = self._normalized_charge_change(st0, stf)
            drift = np.array([charge_change[name] for name in ("C1", "C2", "C3")])
            drift_extra = {name: value for name, value in charge_change.items()
                           if name not in LEGACY_CAP_TO_FIELD}
            drift_g = charge_change["Cg"]
            drift_norm = max(abs(value) for value in charge_change.values())
        else:
            drift_g = (stf.q_g - st0.q_g) / Q_ref
        charge_stationary = drift_norm < drift_rel_tol

        # ---- 6.5 L2 equilibrium: strict phase transfer + GCA ground-end V ----
        layer_1_integration_ok = all(
            p.status == "completed" for p in phases)
        per_phase_tf = {
            p.phase: p.transfer_complete
            for p in phases
            if p.transfer_complete is not None
        }

        # Strict phases: transfer must be measurably complete, not merely
        # "no transfer required at entry".
        strict_tf_phases = {"precharge_1", "precharge_2", "recovery_1"} & expected_phase_names
        strict_phases_present = {
            p.phase for p in phases if p.phase in strict_tf_phases}
        strict_ok = (
            strict_phases_present == strict_tf_phases
            and all(
                p.transfer_complete is True
                for p in phases
                if p.phase in strict_tf_phases
            )
        )

        # GCA L2 must be evaluated at the END of the grounding phase, not at
        # the end of the whole cycle: return/impact/reset may keep q_g but a
        # future variant could reconnect Cg, and using stf would silently
        # grade the wrong state.
        # For coupled switch motion, grounding continues through the return.
        # Keep the raw release voltage and assess discharge after that return.
        gca_phases = [
            p for p in phases
            if p.phase in ("gca_ground", "gca_ground_topup")]
        gca_phase = gca_phases[-1] if gca_phases else None
        gca_present = gca_phase is not None
        if gca_phase is not None:
            Cg_ground = self.mech.C_load(gca_phase.state_end.x)
            V_g_ground = abs(gca_phase.state_end.q_g) / max(Cg_ground, 1e-30)
        else:
            Cg_ground = float("nan")
            V_g_ground = float("nan")
        discharge_phase = gca_phase
        if getattr(result, "pullin_mode", None) in ("isolated_mna", "coupled_mna"):
            discharge_phase = next(
                (p for p in phases if p.phase == "return" and p.status == "completed"),
                None)
        V_g_discharged = (abs(discharge_phase.state_end.q_g)
                          / self.mech.C_load(discharge_phase.state_end.x)
                          if discharge_phase is not None else float("nan"))
        gca_phys_ok = gca_present and (V_g_discharged < V_g_tol_phys)
        state_closed = x_closed and v_closed and q_g_closed
        if switch_mna and not is_electrical_test:
            state_closed = state_closed and gca_phys_ok

        layer_2_equilibrium_ok = strict_ok and gca_phys_ok
        layer_3_mechanical_ok = pulled_in_real and returned_real
        layer_4_closure_ok = state_closed
        layer_5_steady_ok = charge_stationary
        equilibrium_gate = (acceptance_mode == "equilibrated")
        recovery_checked = (
            getattr(result, "recovery_mode", "two_stage") == "two_stage"
            or any(p.phase in ("recovery_1", "recovery_2") for p in phases))
        # Rebuild from actual phase states and SG charge evidence. Old mode
        # labels and optimistic summary flags cannot bypass a failed stage.
        measured_recovery = self._recovery_diagnostics(result) if recovery_checked else {}
        recovery_direction_ok = measured_recovery.get("recovery_direction_ok", False)
        recovery_energy_ok = measured_recovery.get("recovery_energy_ok", False)
        recovery_phase_energy_ok = measured_recovery.get("recovery_phase_energy_ok", False)
        if result.cycle_diagnostics.get("recovery_direction_ok") is False:
            recovery_direction_ok = False
        if result.cycle_diagnostics.get("recovery_energy_ok") is False:
            recovery_energy_ok = False
        if result.cycle_diagnostics.get("recovery_phase_energy_ok") is False:
            recovery_phase_energy_ok = False
        # Individual bank-energy changes remain diagnostics: internal bank
        # redistribution may consume energy in one otherwise forward stage.
        # Require forward charge at EACH stage and a positive NET bank gain.
        recovery_valid = (not recovery_checked
                          or bool(recovery_direction_ok and recovery_energy_ok))
        return_recovery = self._return_recovery_diagnostics(result)
        if return_recovery["return_recovery_checked"]:
            recovery_direction_ok = ((recovery_direction_ok if recovery_checked else True)
                                     and return_recovery["return_recovery_direction_ok"])
            recovery_energy_ok = ((recovery_energy_ok if recovery_checked else True)
                                  and return_recovery["return_recovery_energy_ok"])
        recovery_checked = recovery_checked or return_recovery["return_recovery_checked"]
        recovery_valid = recovery_valid and return_recovery["return_recovery_valid"]
        sequence_adjusted = bool(result.cycle_diagnostics.get("recovery_sequence_adjusted", False))
        recovery_release_seen = any(
            p.phase in ("recovery_1", "recovery_2", "switch_gap")
            and p.event == "stop_released" for p in phases)
        sequence_transition_required = bool(
            pulled_in_real and not stage_complete
            and (recovery_release_seen or sequence_adjusted))

        # ---- 7. Classification and rank_eligible ----
        base_valid = False
        if is_electrical_test:
            # Electrical-only tests require no mechanical events and produce no actuator efficiency.
            if stage_complete and energy_valid:
                classification = "electrical_test_passed"
            else:
                classification = "electrical_test_failed"
            functional_valid = False
            operating_valid  = False
            usable_cycle     = False
            passive_steady   = False
            rank_eligible    = False
        else:
            # Complete actuator cycle.
            functional_valid = pulled_in_real and returned_real
            operating_valid  = (stage_complete and functional_valid
                                and state_closed)
            base_valid       = operating_valid and energy_valid
            # In strict mode L2 is a hard gate; in finite-transfer mode it is
            # reported but deliberately not gated.
            usable_cycle = base_valid and (
                layer_2_equilibrium_ok if equilibrium_gate else True)
            passive_steady = usable_cycle and charge_stationary

            if not stage_complete:
                classification = ("sequence_continuation_failed" if sequence_adjusted
                                  else "sequence_transition_required" if sequence_transition_required
                                  else "stage_incomplete")
            elif not functional_valid:
                classification = "mechanical_event_missing"   # Defensive branch.
            elif not state_closed:
                classification = "state_invalid"
            elif not energy_valid:
                classification = "energy_invalid"
            elif equilibrium_gate and not layer_2_equilibrium_ok:
                classification = "equilibrium_incomplete"
            elif not recovery_valid:
                classification = "recovery_invalid"
            elif passive_steady:
                classification = "passive_steady"
            else:
                classification = "regulated_valid"

            rank_eligible = classification in ("passive_steady", "regulated_valid")

        # ---- 8. Efficiency metrics: numerical values only when rank_eligible ----
        if rank_eligible and E_hard > 0:
            tau_E = E_eq / E_hard
            saving_ratio = 1.0 - tau_E
        else:
            tau_E = float("nan")
            saving_ratio = float("nan")

        # ---- 9. Return ----
        return {
            # Execution and classification.
            "mechanics_mode": mechanics_mode,
            "pullin_mode": getattr(result, "pullin_mode", "constant_voltage"),
            "recovery_mode": getattr(result, "recovery_mode", "two_stage"),
            "is_electrical_test": is_electrical_test,
            "acceptance_mode": acceptance_mode,
            "rank_scope": acceptance_mode,
            "equilibrium_gate_applied": equilibrium_gate,
            "classification": classification,
            "final_status": final_status,
            "stage_complete": stage_complete,
            "rank_eligible": rank_eligible,
            "recovery_checked": recovery_checked,
            "recovery_valid": recovery_valid,
            "recovery_direction_ok": recovery_direction_ok,
            "recovery_energy_ok": recovery_energy_ok,
            "recovery_phase_energy_ok": recovery_phase_energy_ok,
            "recovery_sequence_adjusted": sequence_adjusted,
            "sequence_transition_required": sequence_transition_required,
            "recovery_release_phase": result.cycle_diagnostics.get("recovery_release_phase", ""),
            "recovery_skipped_phases": measured_recovery.get("recovery_skipped_phases", []),
            "recovery_charge_to_flying": measured_recovery.get("recovery_charge_to_flying", {}),
            "recovery_flying_energy_change": measured_recovery.get("recovery_flying_energy_change", {}),
            "recovery_charge_evidence": measured_recovery.get("recovery_charge_evidence", {}),
            **return_recovery,

            # Individual validity checks.
            "functional_valid": functional_valid,
            "operating_valid": operating_valid,
            "energy_valid": energy_valid,
            "base_valid": base_valid,
            "equilibrium_valid": layer_2_equilibrium_ok,
            "usable_cycle": usable_cycle,
            "charge_stationary": charge_stationary,
            "passive_steady": passive_steady,
            
            # ---- 5-layer diagnostic booleans ----
            "layer_1_integration_ok": layer_1_integration_ok,
            "layer_2_equilibrium_ok": layer_2_equilibrium_ok,
            "layer_2_per_phase_tf": per_phase_tf,
            "layer_2_strict_tf_ok": strict_ok,
            "layer_3_mechanical_ok": layer_3_mechanical_ok,
            "layer_4_closure_ok": layer_4_closure_ok,
            "layer_5_steady_ok": layer_5_steady_ok,
            "layer_2_gca_V_g_final": V_g_discharged,
            "layer_2_gca_V_g_ground": V_g_ground,
            "layer_2_gca_V_g_cycle_end": V_g_cycle_end,
            "layer_2_gca_phase": (gca_phase.phase if gca_phase is not None
                                  else None),
            "layer_2_gca_present": gca_present,
            "layer_2_gca_phys_ok": gca_phys_ok,
            "layer_2_V_g_tol_phys": V_g_tol_phys,
            
            # Mechanical events: distinguish artificial placeholders from real events.
            "pulled_in_raw": pulled_in_raw,
            "returned_raw": returned_raw,
            "pulled_in_real": pulled_in_real,
            "returned_real": returned_real,

            # State closure.
            "x_tol": x_tol, "v_tol": v_tol, "q_g_tol": q_tol,
            "q_g_limit": q_g_limit,
            "x_final": float(stf.x), "v_final": float(stf.xdot),
            "q_g_final": float(stf.q_g),
            "x_closed": x_closed, "v_closed": v_closed,
            "q_g_closed": q_g_closed, "state_closed": state_closed,

            # Energy diagnostics for every execution mode.
            "U_stored_start": U0, "U_stored_end": Uf,
            "delta_U_store": delta_U_store,
            "E_src_total": E_src, "E_loss_total": E_loss,
            **_s0_discharge_return_heat(phases),
            "E_impact_total": E_impact, "W_damp_total": W_damp,
            "W_ext_total": W_ext, "E_irr_total": E_irr,
            "E_eq": E_eq, "E_hard": E_hard,
            "residual": residual, "residual_rel": residual_rel,
            "W_es_residual_total": W_es_res,
            "W_es_residual_rel": W_es_res_rel,
            "zero_voltage_valid": zero_voltage_valid,

            # Efficiency: NaN when rank_eligible=False.
            "tau_E": tau_E, "saving_ratio": saving_ratio,

            # Charge drift.
            "drift_q1": float(drift[0]),
            "drift_q2": float(drift[1]),
            "drift_q3": float(drift[2]),
            "drift_qg": float(drift_g),
            "drift_extra": drift_extra,
            "drift_norm": drift_norm,
        }
        
    def summary(self, result: CycleResult, assessment: dict) -> None:
        a = assessment
        mode_tag = ("ACTUATOR (mechanics=full)"
                    if a["mechanics_mode"] == "full"
                    else "ELECTRICAL TEST (mechanics=none)")

        print("\n" + "=" * 66)
        print(f"  Cycle Summary   mode = {mode_tag}")
        print(f"  acceptance_mode = {a.get('acceptance_mode', 'equilibrated')}"
              f"   (L2 gate applied = {a.get('equilibrium_gate_applied', True)})")
        print(f"  classification = {a['classification']}")
        print(f"  rank_eligible  = {a['rank_eligible']}"
              f"   scope = {a.get('rank_scope', 'equilibrated')}")
        print(f"  base_valid     = {a.get('base_valid', a.get('usable_cycle'))}"
              f"   equilibrium_valid = {a.get('equilibrium_valid')}")
        print("=" * 66)

        print(f"  status          : {a['final_status']}")
        print(f"  stage_complete  : {a['stage_complete']}")
        if a["mechanics_mode"] == "none":
            print(f"  pulled_in(raw)  : {a['pulled_in_raw']}   "
                f"(占位 event，仅用于调度连通)")
            print(f"  returned(raw)   : {a['returned_raw']}    "
                f"(占位 event)")
        else:
            print(f"  pulled_in(real) : {a['pulled_in_real']}")
            print(f"  returned(real)  : {a['returned_real']}")

        print("\n  -- 状态闭合 --")
        print(f"    x_final   = {a['x_final']*1e6:9.4f} µm   "
            f"tol {a['x_tol']*1e6:.4f} µm   "
            f"{'✓' if a['x_closed'] else '✗'}")
        print(f"    v_final   = {a['v_final']:.3e} m/s  "
            f"tol {a['v_tol']:.3e}   "
            f"{'✓' if a['v_closed'] else '✗'}")
        print(f"    q_g_final = {a['q_g_final']*1e12:9.4f} pC   "
            f"tol {a['q_g_limit']*1e12:.4f} pC  "
            f"{'✓' if a['q_g_closed'] else '✗'}")
        print(f"    L2 gca    = {a.get('layer_2_gca_V_g_final', float('nan')):.3e} V"
              f" (ground phase {a.get('layer_2_gca_phase')}, "
              f"tol {a.get('layer_2_V_g_tol_phys', float('nan')):.3e} V)"
              f"  {'✓' if a.get('layer_2_equilibrium_ok') else '✗'}")

        print("\n  -- 能量账（诊断，所有场景都输出）--")
        print(f"    E_src      = {a['E_src_total']*1e9:+.4e} nJ")
        print(f"    E_loss     = {a['E_loss_total']*1e9:+.4e} nJ")
        print(f"    E_impact   = {a['E_impact_total']*1e9:+.4e} nJ")
        print(f"    W_damp     = {a['W_damp_total']*1e9:+.4e} nJ")
        print(f"    W_ext      = {a['W_ext_total']*1e9:+.4e} nJ")
        print(f"    W_es_resid = {a.get('W_es_residual_total', 0.0)*1e9:+.4e} nJ"
              f"  (zero-voltage return residual, "
              f"valid={a.get('zero_voltage_valid')})")
        print(f"    ΔU_store   = {a['delta_U_store']*1e9:+.4e} nJ")
        print(f"    E_eq       = {a['E_eq']*1e9:+.4e} nJ   "
            f"(= E_src − ΔU_store)")
        print(f"    residual   = {a['residual']*1e9:+.4e} nJ   "
            f"(rel {a['residual_rel']:.2e})")

        print("\n  -- 效率 vs 硬开关基线 --")
        print(f"    E_hard     = {a['E_hard']*1e9:.4e} nJ  "
            f"(= C_load(x_GCA)·V_bus²)")
        if a["rank_eligible"]:
            print(f"    τ_E        = {a['tau_E']:.4f}")
            print(f"    saving     = {a['saving_ratio']*100:+.2f}%")
        else:
            print(f"    τ_E        = NaN  "
                f"(未通过 actuator 有效性判据，不参与效率排行)")
            print(f"    saving     = NaN  (同上)")

        print("\n  -- flying cap 周期漂移 --")
        print(f"    Δq1        = {a['drift_q1']:+.3e}")
        print(f"    Δq2        = {a['drift_q2']:+.3e}")
        print(f"    Δq3        = {a['drift_q3']:+.3e}")
        print(f"    drift_norm = {a['drift_norm']:.2e}   "
            f"{'stationary ✓' if a['charge_stationary'] else 'drifting ✗'}")
        print("=" * 66)

# 6. Entry point and next steps: currently illustrates structure; does not establish full simulation validation.
# Once complete: create GCA/config/sim -> startup -> state=startup final state
# -> run_cycle_flyingcap3(state) -> assess -> summary -> continue from the actual final state.
# Prioritize checks for a capacitor connected to a source, two-capacitor contact, passive equalization,
# duration=0, equal potentials, finite-time/fully settled limits, and per-phase source work/storage/heat; then add mechanics.

if __name__ == "__main__":
    # ==================================================================
    # 基础 mock（T1-T8 都用）
    # ==================================================================
    class MockGCA:
        x_GCA = 1e-6
        m_total = 1e-9

    class MockMech:
        """Minimal linear mechanical model.
        C_load(x) = C0 + (C1-C0)·x/x_GCA
        U_s(x)   = ½·k·x²
        F_spring = -k·x;  F_damp = -b·v;  F_es = ½·V²·dC/dx
        """
        def __init__(self, m=None, b=None, k=1e2, V_bus=22.2):
            self._C0 = 2.0e-12
            self._C1 = 4.0e-12
            self._xG = MockGCA.x_GCA
            self._k = float(k)
            self._V_bus = float(V_bus)
            self._m = float(m) if m is not None else float(MockGCA.m_total)
            b_crit = 2.0 * np.sqrt(self._k * self._m)
            self._b = float(b) if b is not None else 0.2 * b_crit

        def C_load(self, x):
            return self._C0 + (self._C1 - self._C0) * float(x) / self._xG

        def U_s(self, x):
            if x <= 0.0:
                return 0.0
            return 0.5 * self._k * float(x) ** 2

        def dCg_dx(self, x):
            return (self._C1 - self._C0) / self._xG

        def _mechanical_step(self, x_start, v_start, q_g, T_max=0.1,
                             mode='constant_charge', compute_energy=True):
            from scipy.integrate import solve_ivp, simpson
            x_pullin = self._xG

            def event_pullin(t, y):
                return y[0] - x_pullin
            event_pullin.direction = 1
            event_pullin.terminal = True

            def event_vzero(t, y):
                return y[1]
            event_vzero.direction = -1
            event_vzero.terminal = True

            def dyn(t, y):
                x, v = y
                if mode == 'constant_voltage':
                    V = self._V_bus
                else:
                    V = q_g / max(self.C_load(x), 1e-20)
                F_es = 0.5 * V ** 2 * self.dCg_dx(x)
                F_spring = -self._k * x if x > 0.0 else 0.0
                F_damp = -self._b * v
                a = (F_es + F_spring + F_damp) / self._m
                return [v, a]

            sol = solve_ivp(
                dyn, [0.0, float(T_max)],
                [float(x_start), float(v_start)],
                method="Radau", rtol=1e-8, atol=1e-12, max_step=1e-6,
                events=[event_pullin, event_vzero], dense_output=True,
            )
            pulled_in = len(sol.t_events[0]) > 0
            x_end, v_end = float(sol.y[0, -1]), float(sol.y[1, -1])

            if compute_energy:
                t_eval = np.linspace(sol.t[0], sol.t[-1], 2000)
                v_vals = sol.sol(t_eval)[1]
                W_damp = float(simpson(self._b * v_vals ** 2, x=t_eval))
                delta_E_spring = self.U_s(x_end) - self.U_s(x_start)
                delta_KE = 0.5 * self._m * (v_end ** 2 - v_start ** 2)
                E_bus_mech = (
                    self._V_bus ** 2 * (self.C_load(x_end) - self.C_load(x_start))
                    if mode == 'constant_voltage' else 0.0
                )
                V_g_min = self._V_bus if mode == 'constant_voltage' else 0.0
            else:
                W_damp = 0.0
                delta_E_spring = 0.0
                delta_KE = 0.0
                E_bus_mech = 0.0
                V_g_min = self._V_bus if mode == 'constant_voltage' else 0.0

            energy = {
                "W_damp": W_damp,
                "W_ext": 0.0,
                "W_es": 0.0,
                "delta_E_spring": delta_E_spring,
                "delta_KE": delta_KE,
                "E_bus_mech": E_bus_mech,
                "t_end": float(sol.t[-1]),
                "V_g_min": V_g_min,
            }
            return x_end, v_end, pulled_in, sol, energy

        def _return_step(self, x_start, T_max=0.1, compute_energy=True):
            from scipy.integrate import solve_ivp, simpson
            x_return_tol = 1e-4 * self._xG
            
            def event_return(t, y):
                return y[0] - x_return_tol
            event_return.direction = -1
            event_return.terminal = True

            def dyn(t, y):
                x, v = y
                F_spring = -self._k * x if x > 0.0 else 0.0
                F_damp = -self._b * v
                a = (F_spring + F_damp) / self._m
                return [v, a]

            sol = solve_ivp(
                dyn, [0.0, float(T_max)],
                [float(x_start), 0.0],
                method="Radau", rtol=1e-8, atol=1e-12, max_step=1e-6,
                events=[event_return], dense_output=True,
            )
            returned = len(sol.t_events[0]) > 0
            x_end, v_end = float(sol.y[0, -1]), float(sol.y[1, -1])

            if compute_energy:
                t_eval = np.linspace(sol.t[0], sol.t[-1], 2000)
                v_vals = sol.sol(t_eval)[1]
                W_damp_return = float(simpson(self._b * v_vals ** 2, x=t_eval))
                energy = {
                    "W_damp_return": W_damp_return,
                    "delta_E_spring_return": self.U_s(x_end) - self.U_s(x_start),
                    "KE_return_end": 0.5 * self._m * v_end ** 2,
                }
            else:
                energy = {"W_damp_return": 0.0,
                          "delta_E_spring_return": 0.0,
                          "KE_return_end": 0.0}
            return x_end, v_end, returned, sol, energy

    class MockMechFromGCA:
        """真实 GCA 的 C_load/dCgdx/k_support/x_GCA/m_total
        + 线性弹簧 U_s=½kx² + 线性阻尼 b·v。
        用于在 C6 中验证 Pseudo 的接口在真实 Cg(x) 曲线下能否跑通。"""

        def __init__(self, gca, drv, b_scale=0.2, V_bus=22.2):
            self.gca = gca
            self.drv = drv
            self._k = float(gca.k_support)
            self._m = float(gca.m_total)
            self._xG = float(gca.x_GCA)
            b_crit = 2.0 * np.sqrt(self._k * self._m)
            self._b = float(b_scale) * b_crit
            self._V_bus = float(V_bus)

        def C_load(self, x):
            return self.drv.C_load(float(x))

        def U_s(self, x):
            if x <= 0.0:
                return 0.0
            return 0.5 * self._k * float(x) ** 2

        def dCg_dx(self, x):
            return self.drv.dCg_dx(float(x))

        def _mechanical_step(self, x_start, v_start, q_g, T_max=0.1,
                             mode='constant_charge', compute_energy=True):
            from scipy.integrate import solve_ivp, simpson
            x_pullin = self._xG

            def event_pullin(t, y):
                return y[0] - x_pullin
            event_pullin.direction = 1
            event_pullin.terminal = True

            def event_vzero(t, y):
                return y[1]
            event_vzero.direction = -1
            event_vzero.terminal = True

            def dyn(t, y):
                x, v = y
                if mode == 'constant_voltage':
                    V = self._V_bus
                else:
                    V = q_g / max(self.C_load(x), 1e-20)
                F_es = 0.5 * V ** 2 * self.dCg_dx(x)
                F_spring = -self._k * x if x > 0.0 else 0.0
                F_damp = -self._b * v
                a = (F_es + F_spring + F_damp) / self._m
                return [v, a]

            sol = solve_ivp(
                dyn, [0.0, float(T_max)],
                [float(x_start), float(v_start)],
                method="Radau", rtol=1e-8, atol=1e-12,
                max_step=self._xG * 1e-3,
                events=[event_pullin, event_vzero], dense_output=True,
            )
            pulled_in = len(sol.t_events[0]) > 0
            x_end, v_end = float(sol.y[0, -1]), float(sol.y[1, -1])

            if compute_energy:
                t_eval = np.linspace(sol.t[0], sol.t[-1], 2000)
                v_vals = sol.sol(t_eval)[1]
                W_damp = float(simpson(self._b * v_vals ** 2, x=t_eval))
                delta_E_spring = self.U_s(x_end) - self.U_s(x_start)
                delta_KE = 0.5 * self._m * (v_end ** 2 - v_start ** 2)
                E_bus_mech = (
                    self._V_bus ** 2 * (self.C_load(x_end) - self.C_load(x_start))
                    if mode == 'constant_voltage' else 0.0
                )
                V_g_min = self._V_bus if mode == 'constant_voltage' else 0.0
            else:
                W_damp = 0.0
                delta_E_spring = 0.0
                delta_KE = 0.0
                E_bus_mech = 0.0
                V_g_min = self._V_bus if mode == 'constant_voltage' else 0.0

            energy = {
                "W_damp": W_damp,
                "W_ext": 0.0,
                "W_es": 0.0,
                "delta_E_spring": delta_E_spring,
                "delta_KE": delta_KE,
                "E_bus_mech": E_bus_mech,
                "t_end": float(sol.t[-1]),
                "V_g_min": V_g_min,
            }
            return x_end, v_end, pulled_in, sol, energy

        def _return_step(self, x_start, T_max=0.1, compute_energy=True):
            from scipy.integrate import solve_ivp, simpson
            x_return_tol = 1e-4 * self._xG

            def event_return(t, y):
                return y[0] - x_return_tol
            event_return.direction = -1
            event_return.terminal = True

            def dyn(t, y):
                x, v = y
                F_spring = -self._k * x if x > 0.0 else 0.0
                F_damp = -self._b * v
                a = (F_spring + F_damp) / self._m
                return [v, a]

            sol = solve_ivp(
                dyn, [0.0, float(T_max)],
                [float(x_start), 0.0],
                method="Radau", rtol=1e-8, atol=1e-12,
                max_step=self._xG * 1e-3,
                events=[event_return], dense_output=True,
            )
            returned = len(sol.t_events[0]) > 0
            x_end, v_end = float(sol.y[0, -1]), float(sol.y[1, -1])

            if compute_energy:
                t_eval = np.linspace(sol.t[0], sol.t[-1], 2000)
                v_vals = sol.sol(t_eval)[1]
                W_damp_return = float(simpson(self._b * v_vals ** 2, x=t_eval))
                energy = {
                    "W_damp_return": W_damp_return,
                    "delta_E_spring_return": self.U_s(x_end) - self.U_s(x_start),
                    "KE_return_end": 0.5 * self._m * v_end ** 2,
                }
            else:
                energy = {"W_damp_return": 0.0,
                          "delta_E_spring_return": 0.0,
                          "KE_return_end": 0.0}
            return x_end, v_end, returned, sol, energy
    # ==================================================================
    # 统一配置工厂（T1-T8 都用）
    # ==================================================================
    def _common_cfg(**overrides):
        base = dict(
            V_bus=22.2,
            C1=100e-9, C2=100e-9, C3=100e-9,
            R1=1e3, R2=1e3, R3=1e3, R_g=1e3, R_bus=10.0,
            elec_rtol=1e-10, elec_atol=1e-9,
            elec_max_step=1e-4,
            electrical_model="finite_rc",
        )
        if overrides.get("topology_model") == "switches":
            import os
            base["switch_solver"] = os.environ.get("P3_SWITCH_SOLVER", "mna")
        base.update(overrides)
        return TopologyConfig(**base)

    def _common_cfg_opt(V_bus=22.2, C_F=1e-9, n_pre=25):
        """阶段 7 的可行配置：C_F=1nF, t_on=20·τ_pre3。"""
        tau_pre3 = 3010.0 * (C_F / 3.0)
        return _common_cfg(
            V_bus=V_bus, C1=C_F, C2=C_F, C3=C_F,
            t_on=n_pre * tau_pre3,
            elec_max_step=min(tau_pre3 / 20.0, 1e-6),
        )
    # ==================================================================
    # 单相 rc-vs-settled 辅助（T1-T8 都用）
    # ==================================================================
    def _phase_vs_settled(phase, state_init, t_on, cfg=None,
                          tol=1e-3, energy_tol=1e-8):
        """构造 rc/settled 两份拓扑，长时积分，返回 dict 含 ok/rows。

        验收现在有三条独立判据，任意一条失败都会让 ok=False：
          1) q_ok      : 每个电容的末态电荷与 settled 平衡一致（长期极限）；
          2) energy_ok : E_src - ΔU_store - E_R = 0（独立能量闭合），用网络
                         存储能量 E_scale 归一化，而不是只用 |E_bus|；
          3) transfer_ok: finite_rc 的 transfer_complete 必须为 True
                         （None 也视为失败：说明转移完成度没算出来）。
        """
        cfg = cfg or _common_cfg()
        Cg_at_x = MockMech().C_load(state_init.x)
        topo_rc = build_topology_rc(phase, cfg, Cg_at_x)
        topo_st = build_topology(phase, cfg, Cg_at_x)
        res_rc = _solve_finite_rc(topo_rc, state_init, t_on, cfg)
        ref = _solve_settled(topo_st, state_init, 0.0,
                             skip_q_g_self_check=False)  # 用放宽后的上限
        
        if res_rc.status != "completed" or ref.status != "completed":
            return {"phase": phase, "ok": False,
                    "status_rc": res_rc.status,
                    "status_settled": ref.status,
                    "warnings": res_rc.warnings + ref.warnings}
        qname = {"C1":"q_1","C2":"q_2","C3":"q_3","Cg":"q_g"}
        rows = []
        q_ok = True
        for c in topo_rc.caps:
            attr = qname[c.name]
            qi = getattr(state_init, attr)
            qe = getattr(res_rc.state_end, attr)
            qs = getattr(ref.state_end, attr)
            denom = max(abs(qs), abs(qi), 1e-30)
            rel = abs(qe - qs) / denom
            rows.append((c.name, qi, qe, qs, rel))
            if rel > tol:
                q_ok = False
                            
        U0 = sum(0.5 * r[1]**2 / c.C_value
            for c, r in zip(topo_rc.caps, rows))
        U1 = sum(0.5 * r[2]**2 / c.C_value
            for c, r in zip(topo_rc.caps, rows))
        E_R = res_rc.E_R_transfer + res_rc.E_ground_dump
        residual = res_rc.E_bus - (U1 - U0) - E_R
        # Source-free phases (precharge_1/2, recovery_1/2) have E_bus=0;
        # normalizing by max(|E_bus|,1e-30) turned a harmless 1e-18 J residual
        # into a 1e12..1e18 "relative error".  Use the network's stored-energy
        # scale so the number is a real energy-closure ratio.
        E_scale = max(abs(U0), abs(U1), abs(res_rc.E_bus), abs(E_R), 1e-30)
        residual_rel = abs(residual) / E_scale
        energy_ok = residual_rel <= energy_tol
        # Require positive evidence of completion.  None means
        # _compute_transfer_fraction could not build a reference, which is a
        # diagnostic failure, not a pass.
        transfer_ok = res_rc.transfer_complete is True
        ok = q_ok and energy_ok and transfer_ok
                
        return {"phase": phase, "ok": ok,
                "q_ok": q_ok, "energy_ok": energy_ok,
                "transfer_ok": transfer_ok,
                "energy_tol": energy_tol,
                "status_rc": res_rc.status,
                "transfer_fraction": res_rc.transfer_fraction,
                "transfer_complete": res_rc.transfer_complete,
                "n_ivp_steps": res_rc.n_ivp_steps,
                "E_bus": res_rc.E_bus,
                "E_R": E_R,
                "residual": residual,
                "residual_abs": residual,
                "E_scale": E_scale,
                "residual_rel": residual_rel,
                "rows": rows}

    # ==================================================================
    # 表格打印
    # ==================================================================
    def _print_case_table(res):
        if not res.get("ok"):
            print(f"[{res['phase']}] FAILED  status_rc={res.get('status_rc')}")
            for w in res.get("warnings", ()):
                print(f"    {w}")
            if not res.get("rows"):
                return
        tf = res.get("transfer_fraction")
        tf_str = f"{tf:.4f}" if tf is not None else "n/a "
        flags = ""
        if "q_ok" in res:
            flags = (f"  [q={'Y' if res['q_ok'] else 'N'} "
                     f"E={'Y' if res['energy_ok'] else 'N'} "
                     f"transfer={'Y' if res['transfer_ok'] else 'N'}]")
        print(f"[{res['phase']}]{flags}  tf={tf_str}  "
            f"E_R={res.get('E_R', 0.0):.3e}  "
            f"res_abs={res.get('residual_abs', float('nan')):+.2e} J  "
            f"res_rel={res.get('residual_rel', float('nan')):.2e}  "
            f"n_steps={res.get('n_ivp_steps', 0)}")
        for name, qi, qe, qs, rel in res.get("rows", ()):
            print(f"    {name}: q_i={qi:.3e}  q_rc={qe:.3e}  "
                  f"q_set={qs:.3e}  rel={rel:.2e}")

    # ==================================================================
    # T1..T8：单相测试
    # ==================================================================
    def T1_startup():
        return _phase_vs_settled("startup", State(), t_on=5e-3)

    def T2_precharge_1():
        s = State(q_1=2e-7, q_2=1e-7, q_3=1e-7, q_g=0.0)   # 非平衡
        return _phase_vs_settled("precharge_1", s, t_on=5e-3)

    def T3_precharge_2():
        s = State(q_1=2e-7, q_2=1e-7, q_3=1e-7, q_g=1e-12)
        return _phase_vs_settled("precharge_2", s, t_on=5e-3)

    def T4_precharge_3():
        s = State(q_1=7.02e-8, q_2=7.02e-8, q_3=7.02e-8, q_g=1.4e-12)
        return _phase_vs_settled("precharge_3", s, t_on=5e-3)

    def T5_recovery_1():
        s = State(q_1=7.4e-7, q_2=7.4e-7, q_3=7.4e-7, q_g=4.44e-11)
        return _phase_vs_settled("recovery_1", s, t_on=5e-3)

    def T6_recovery_2():
        s = State(q_1=7.4e-7, q_2=7.4e-7, q_3=7.4e-7, q_g=4.44e-11)
        return _phase_vs_settled("recovery_2", s, t_on=5e-3)

    def T7_gca_ground():
        s = State(q_g=4.44e-11)
        cfg = _common_cfg(elec_max_step=2e-9)   # τ=2ns，用 ns 步长
        return _phase_vs_settled("gca_ground", s, t_on=1e-7, cfg=cfg)

    def T8_reset():
        s = State(q_1=7.4e-7, q_2=7.4e-7, q_3=7.4e-7, q_g=0.0)
        return _phase_vs_settled("reset", s, t_on=5e-3)
    
    def T9_duration_zero():
        """duration=0: 不得发生耗散电荷转移，状态必须冻结。"""
        cfg = _common_cfg()
        drv = MockMech()
        s = State(q_1=7e-7, q_2=1e-7, q_3=1e-7, q_g=1e-12)
        topo = build_topology_rc("precharge_1", cfg, drv.C_load(s.x))
        res = _solve_finite_rc(topo, s, duration=0.0, config=cfg)
        assert res.status == "completed", res.status
        assert res.E_bus == 0.0, f"E_bus={res.E_bus}"
        assert res.E_R_transfer == 0.0, f"E_R={res.E_R_transfer}"
        assert res.E_ground_dump == 0.0
        for f in ("q_1", "q_2", "q_3", "q_g"):
            q0 = getattr(s, f)
            qe = getattr(res.state_end, f)
            assert qe == q0, f"{f}: {q0:.3e} → {qe:.3e} 非冻结"
        print(f"[T9 duration=0] OK: 无耗散, 状态冻结")
        return {"phase": "T9 duration=0", "ok": True,
                "status_rc": res.status,
                "transfer_fraction": None,
                "transfer_complete": None,
                "n_ivp_steps": 0,
                "E_bus": res.E_bus,
                "E_R": res.E_R_transfer + res.E_ground_dump,
                "residual_abs": 0.0,
                "residual_rel": 0.0,
                "rows": []}

    def T10_finite_time_analytic():
        """有限时间验收：q(t)、E_src(t)、E_R(t) 对解析解。

        长期末态到机器精度，不代表 0.1τ..5τ 的瞬态和热量也有同样精度；
        这里在多个有限时刻独立对比，并把能量闭合作为 ok 的一部分。
        """
        def relerr(a, b, floor=0.0):
            return abs(a - b) / max(abs(b), floor, 1e-300)

        print(f"\n[T10 finite-time analytic RC]")
        C, Rb, R, V = 1e-9, 10.0, 1e3, 10.0
        tau = (Rb + R) * C
        topo = Topology(
            phase="T10_charge",
            caps=(CapSpec("C1", C, "H", "Hn"),),
            sources=(SourceSpec("bus", V, "src", "L"),),
            resistors=(
                ResistorSpec("R_bus", Rb, "src", "H", kind="bus"),
                ResistorSpec("R_C1", R, "Hn", "L", kind="capacitor"),
            ),
            ground="L",
        )
        cfg = _common_cfg(V_bus=V, C1=C, C2=C, C3=C,
                          R1=R, R2=R, R3=R, R_g=R, R_bus=Rb,
                          elec_atol=1e-9, elec_rtol=1e-10,
                          elec_max_step=tau / 200.0)
        max_q = max_e = max_r = max_res = max_res_abs = 0.0
        n_steps = 0
        print(f"  single-cap charge: {'t/tau':>6} {'q_rel':>9} "
              f"{'E_src_rel':>10} {'E_R_rel':>9} {'res_rel':>9}")
        for f in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
            res = _solve_finite_rc(topo, State(), f * tau, cfg)
            q = C * V * (1.0 - np.exp(-f))
            e_src = V * q
            e_r = e_src - 0.5 * q * q / C
            q_rel = relerr(res.state_end.q_1, q)
            e_rel = relerr(res.E_bus, e_src)
            r_rel = relerr(res.E_R_transfer, e_r)
            U0, U1 = 0.0, 0.5 * res.state_end.q_1 ** 2 / C
            residual = res.E_bus - (U1 - U0) - res.E_R_transfer
            e_scale = max(abs(e_src), abs(e_r), abs(U1), 1e-30)
            res_rel = abs(residual) / e_scale
            max_q = max(max_q, q_rel)
            max_e = max(max_e, e_rel)
            max_r = max(max_r, r_rel)
            max_res = max(max_res, res_rel)
            max_res_abs = max(max_res_abs, abs(residual))
            n_steps += res.n_ivp_steps
            print(f"  {'':>18s} {f:6.2f} {q_rel:9.1e} {e_rel:10.1e} "
                  f"{r_rel:9.1e} {res_rel:9.1e}")

        # Two equal caps equalizing through R: finite-time q(t) and heat.
        C2c, R2c = 1e-9, 1e3
        q1, q2 = 2e-9, 0.5e-9
        qf = 0.5 * (q1 + q2)
        e_loss = (q1 - q2) ** 2 / (4.0 * C2c)
        tau2 = R2c * C2c / 2.0
        topo2 = Topology(
            phase="T10_equalize",
            caps=(CapSpec("C1", C2c, "H1", "L"),
                  CapSpec("C2", C2c, "H2", "L")),
            sources=(),
            resistors=(ResistorSpec("R_eq", R2c, "H1", "H2",
                                    kind="switch"),),
            ground="L",
        )
        cfg2 = _common_cfg(V_bus=V, C1=C2c, C2=C2c, C3=C2c,
                           R1=R2c, R2=R2c, R3=R2c, R_g=R2c, R_bus=Rb,
                           elec_atol=1e-9, elec_rtol=1e-10,
                           elec_max_step=tau2 / 200.0)
        print(f"  two-cap equalize: {'t/tau':>6} {'q_rel':>9} "
              f"{'E_R_rel':>9} {'res_rel':>9}")
        for f in (0.5, 1.0, 3.0, 10.0, 30.0):
            res = _solve_finite_rc(topo2, State(q_1=q1, q_2=q2),
                                   f * tau2, cfg2)
            qe = qf + 0.5 * (q1 - q2) * np.exp(-f)
            ere = e_loss * (1.0 - np.exp(-2.0 * f))
            q_rel = relerr(res.state_end.q_1, qe)
            r_rel = relerr(res.E_R_transfer, ere)
            U0 = 0.5 * q1 * q1 / C2c + 0.5 * q2 * q2 / C2c
            U1 = 0.5 * res.state_end.q_1 ** 2 / C2c \
                + 0.5 * res.state_end.q_2 ** 2 / C2c
            residual = res.E_bus - (U1 - U0) - res.E_R_transfer
            e_scale = max(abs(U0), abs(U1), abs(res.E_R_transfer), 1e-30)
            res_rel = abs(residual) / e_scale
            max_q = max(max_q, q_rel)
            max_r = max(max_r, r_rel)
            max_res = max(max_res, res_rel)
            max_res_abs = max(max_res_abs, abs(residual))
            n_steps += res.n_ivp_steps
            print(f"  {'':>18s} {f:6.1f} {q_rel:9.1e} "
                  f"{r_rel:9.1e} {res_rel:9.1e}")

        q_ok = max_q < 1e-9
        energy_ok = max_res < 1e-8
        ok = q_ok and energy_ok and max_e < 1e-9 and max_r < 1e-9
        print(f"  max q_rel={max_q:.2e}, E_src_rel={max_e:.2e}, "
              f"E_R_rel={max_r:.2e}, energy_res_rel={max_res:.2e}")
        return {"phase": "T10 finite-time", "ok": ok,
                "q_ok": q_ok, "energy_ok": energy_ok,
                "transfer_ok": True,
                "status_rc": "completed",
                "transfer_fraction": None, "transfer_complete": None,
                "n_ivp_steps": n_steps,
                "E_bus": 0.0, "E_R": 0.0,
                "residual_abs": max_res_abs, "residual_rel": max_res,
                "rows": []}

    def T11_negative_source_work():
        """reset 相位：串联电压 > V_bus 时源功必须为负（能量回馈母线）。"""
        print(f"\n[T11 negative source work: reset with V_series > V_bus]")
        cfg = _common_cfg(elec_atol=1e-9, elec_max_step=1e-6)
        C, V = cfg.C1, cfg.V_bus
        q_eq = C * V / 3.0
        q0 = 1.2 * q_eq
        s0 = State(q_1=q0, q_2=q0, q_3=q0, q_g=0.0)
        topo = build_topology_rc("reset", cfg, 2e-12)
        res = _solve_finite_rc(topo, s0, 5e-3, cfg)
        U0 = 1.5 * q0 * q0 / C
        U1 = 1.5 * res.state_end.q_1 ** 2 / C
        residual = res.E_bus - (U1 - U0) - res.E_R_transfer
        e_scale = max(abs(U0), abs(U1), abs(res.E_bus),
                      abs(res.E_R_transfer), 1e-30)
        res_rel = abs(residual) / e_scale
        q_rel = abs(res.state_end.q_1 - q_eq) / q_eq
        # Independent analytic heat for three equal series caps discharging
        # from V0=3*q0/C to V_bus through the total series R:
        #     E_R = ½ C_eq (V0 - V_bus)²,  C_eq = C/3
        V0 = 3.0 * q0 / C
        C_eq = C / 3.0
        heat_exact = 0.5 * C_eq * (V0 - V) ** 2
        heat_rel = abs(res.E_R_transfer - heat_exact) / heat_exact
        # Independent algebraic-limit check: the settled solver must give the
        # same negative source work and the same heat.
        ref = _solve_settled(build_topology("reset", cfg, 2e-12), s0, 0.0)
        src_rel = (abs(res.E_bus - ref.E_bus) / abs(ref.E_bus)
                   if abs(ref.E_bus) > 0 else float("nan"))
        heat_settled_rel = (abs(res.E_R_transfer - ref.E_R_transfer)
                            / abs(ref.E_R_transfer)
                            if abs(ref.E_R_transfer) > 0 else float("nan"))
        ok = (res.status == "completed"
              and res.E_bus < 0.0
              and res.E_R_transfer > 0.0
              and res_rel < 1e-8
              and q_rel < 1e-9
              and heat_rel < 1e-8
              and ref.status == "completed"
              and src_rel < 1e-12
              and heat_settled_rel < 1e-8)
        print(f"  E_bus = {res.E_bus:+.6e} J   (must be < 0: bus absorbs)")
        print(f"  E_R   = {res.E_R_transfer:+.6e} J   (must be > 0: heat)")
        print(f"  E_R analytic = {heat_exact:+.6e} J   "
              f"(rel {heat_rel:.2e})")
        print(f"  settled: E_src={ref.E_bus:+.6e} J "
              f"(rel {src_rel:.2e}), E_R={ref.E_R_transfer:+.6e} J "
              f"(rel {heat_settled_rel:.2e})")
        print(f"  ΔU    = {U1-U0:+.6e} J   residual = {residual:+.3e} J "
              f"(rel {res_rel:.2e})")
        print(f"  q_end/q_eq - 1 = {res.state_end.q_1/q_eq - 1.0:+.2e}")
        return {"phase": "T11 negative E_src", "ok": ok,
                "q_ok": q_rel < 1e-9, "energy_ok": res_rel < 1e-8,
                "transfer_ok": res.transfer_complete is not False,
                "status_rc": res.status,
                "transfer_fraction": res.transfer_fraction,
                "transfer_complete": res.transfer_complete,
                "n_ivp_steps": res.n_ivp_steps,
                "E_bus": res.E_bus, "E_R": res.E_R_transfer,
                "residual_abs": residual, "residual_rel": res_rel,
                "rows": []}

    def T12_floating_network():
        """合法浮空电容块：init 与积分必须使用同一 gauge。"""
        print("\n[T12 legal floating network]")
        C = 1e-9
        topo = Topology(
            phase="T12_floating",
            caps=(CapSpec("C1", C, "A", "B"),
                  CapSpec("C_par", C, "B", "C")),
            sources=(),
            resistors=(ResistorSpec("R_dummy", 1e12, "GND", "GND"),),
            ground="GND")
        st = State(q_1=1e-9, q_extra=(("C_par", 2e-9),),
                   C_extra=(("C_par", C),))
        cfg = _common_cfg(V_bus=0.0, elec_atol=1e-9, elec_max_step=1e-7)
        res = _solve_finite_rc(topo, st, 1e-6, cfg)
        q = state_to_qdict(res.state_end)
        gauge_ok = any("gauge: pinned" in w and "S_q" in w
                       for w in res.warnings)
        q_ok = (abs(q["C1"] - 1e-9) < 1e-21
                and abs(q["C_par"] - 2e-9) < 1e-21)
        energy_ok = (res.E_bus == 0.0 and res.E_R_transfer == 0.0)
        ok = (res.status == "completed" and q_ok and energy_ok
              and gauge_ok
              and dict(res.state_end.C_extra).get("C_par") == C)
        print(f"  status={res.status}, q_C1={q['C1']:.3e}, "
              f"q_C_par={q['C_par']:.3e}, E_bus={res.E_bus:.1e}, "
              f"E_R={res.E_R_transfer:.1e}, gauge={gauge_ok}")
        return {"phase": "T12 floating", "ok": ok,
                "q_ok": q_ok, "energy_ok": energy_ok,
                "transfer_ok": True,
                "status_rc": res.status,
                "transfer_fraction": res.transfer_fraction,
                "transfer_complete": res.transfer_complete,
                "n_ivp_steps": res.n_ivp_steps,
                "E_bus": res.E_bus, "E_R": res.E_R_transfer,
                "residual_abs": 0.0, "residual_rel": 0.0,
                "rows": []}

    def T13_resistor_preservation():
        """_add_series_RC 不得丢掉原拓扑已有的漏电/真实电阻。"""
        print("\n[T13 existing resistor preservation]")
        cfg = _common_cfg(elec_atol=1e-9, elec_max_step=1e-6)
        topo0 = build_topology("precharge_1", cfg, 2e-12)
        leak = ResistorSpec("R_leak", 1e6, "H", "L", kind="leak")
        topo0 = replace(topo0, resistors=(leak,))
        topo = _add_series_RC(topo0, cfg)
        by_name = {r.name: r for r in topo.resistors}
        leak_out = by_name.get("R_leak")
        series = by_name.get("R_C1")
        expand_ok = (
            leak_out is not None and leak_out.R == 1e6
            and leak_out.node_p == "H" and leak_out.node_n == "C1_n"
            and series is not None and series.R == 1e3
            and topo.unexpanded is topo0)
        st = State(q_1=2e-7, q_2=1e-7, q_3=1e-7)
        res = _solve_finite_rc(topo, st, 5e-3, cfg)
        q0 = state_to_qdict(st)
        q1 = state_to_qdict(res.state_end)
        U0 = sum(0.5 * q0[c.name] ** 2 / c.C_value for c in topo.caps)
        U1 = sum(0.5 * q1[c.name] ** 2 / c.C_value for c in topo.caps)
        residual = res.E_bus - (U1 - U0) - res.E_R_transfer
        e_scale = max(abs(U0), abs(U1), abs(res.E_R_transfer), 1e-30)
        res_rel = abs(residual) / e_scale
        branch_ok = "leak:R_leak" in res.E_R_branch
        ok = (expand_ok and res.status == "completed"
              and res_rel < 1e-8 and branch_ok)
        print(f"  R_leak -> {None if leak_out is None else (leak_out.R, leak_out.node_p, leak_out.node_n)}")
        print(f"  status={res.status}, E_R={res.E_R_transfer:.3e}, "
              f"res_rel={res_rel:.2e}, branch={branch_ok}")
        print(f"  note: leak changes the DC target, so transfer_complete "
              f"({res.transfer_complete}) is not used as acceptance here")
        return {"phase": "T13 resistor keep", "ok": ok,
                "q_ok": True, "energy_ok": res_rel < 1e-8,
                # The leak intentionally changes the settled DC target, so
                # transfer completion is not the subject of this interface test.
                "transfer_ok": True,
                "status_rc": res.status,
                "transfer_fraction": res.transfer_fraction,
                "transfer_complete": res.transfer_complete,
                "n_ivp_steps": res.n_ivp_steps,
                "E_bus": res.E_bus, "E_R": res.E_R_transfer,
                "residual_abs": residual, "residual_rel": res_rel,
                "rows": []}

    def T14_generic_capacitor():
        """新增独立电容：进入 State、参与求解、跨相位保留、能量分项。"""
        print("\n[T14 generic capacitor state/history]")
        cfg = _common_cfg(elec_atol=1e-9, elec_max_step=1e-6)
        Cpar = 1e-9
        topo0 = build_topology("precharge_1", cfg, 2e-12)
        topo0 = replace(
            topo0, caps=topo0.caps + (CapSpec("C_par", Cpar, "H", "L"),))
        topo = _add_series_RC(topo0, cfg)
        st = State(q_1=2e-7, q_2=1e-7, q_3=1e-7,
                   q_extra=(("C_par", 0.0),),
                   C_extra=(("C_par", Cpar),))
        res = _solve_finite_rc(topo, st, 5e-3, cfg)
        q = state_to_qdict(res.state_end)
        q_par = q["C_par"]
        ref = _solve_settled(topo0, st, 0.0)
        q_set = state_to_qdict(ref.state_end)
        q_rel = abs(q_par - q_set["C_par"]) / abs(q_set["C_par"])
        # Phase that does not connect C_par must preserve its charge/C.
        res_g = _solve_finite_rc(
            build_topology_rc("gca_ground", cfg, 2e-12),
            res.state_end, 1e-7, cfg)
        q_g = state_to_qdict(res_g.state_end)
        retained = (abs(q_g["C_par"] - q_par) <= 1e-21
                    and dict(res_g.state_end.C_extra).get("C_par") == Cpar)
        sim = ThreeStageSim(gca=MockGCA(), config=cfg, mech=MockMech())
        eb = sim.stored_energy(res.state_end)
        u_exact = 0.5 * q_par * q_par / Cpar
        u_rel = abs(eb.U_extra - u_exact) / max(abs(u_exact), 1e-30)
        tf_ok = (res.transfer_complete is True
                 and any("C_par" in w and "per-cap" in w
                         for w in res.warnings))
        q_ok = q_par > 0.0 and retained
        energy_ok = q_rel < 1e-6 and u_rel < 1e-9
        ok = (res.status == "completed" and q_ok and energy_ok and tf_ok)
        print(f"  q_C_par={q_par:.6e} C, q_rel(vs settled)={q_rel:.1e}, "
              f"C_extra={dict(res.state_end.C_extra)}")
        print(f"  after gca_ground retained={retained}, "
              f"U_extra={eb.U_extra:.6e} J (rel {u_rel:.1e}), tf={tf_ok}")
        return {"phase": "T14 generic cap", "ok": ok,
                "q_ok": q_ok, "energy_ok": energy_ok,
                "transfer_ok": tf_ok,
                "status_rc": res.status,
                "transfer_fraction": res.transfer_fraction,
                "transfer_complete": res.transfer_complete,
                "n_ivp_steps": res.n_ivp_steps,
                "E_bus": res.E_bus, "E_R": res.E_R_transfer,
                "residual_abs": 0.0, "residual_rel": 0.0,
                "rows": []}

    def T15_transfer_fraction_endpoint():
        """初态已 settled 时，完成度必须由末态证明，不能直接记 1。"""
        print("\n[T15 transfer_fraction: settled entry, wrong endpoint]")
        cfg = _common_cfg(elec_atol=1e-9, elec_max_step=1e-4)
        Cg = 2e-12
        topo_st = build_topology("precharge_1", cfg, Cg)
        s0 = State(q_1=2e-7, q_2=1e-7, q_3=1e-7)
        settled = _solve_settled(topo_st, s0, 0.0)
        state = settled.state_end          # already at equilibrium
        topo_rc = build_topology_rc("precharge_1", cfg, Cg)
        tf_ok, complete_ok, _w_ok = _compute_transfer_fraction(
            topo_rc, state, state, cfg)
        bad = state._replace(q_1=0.5 * state.q_1)
        tf_bad, complete_bad, _w_bad = _compute_transfer_fraction(
            topo_rc, state, bad, cfg)
        ok = (settled.status == "completed"
              and complete_ok is True and abs(tf_ok - 1.0) < 1e-12
              and complete_bad is False and tf_bad < 1e-6)
        print(f"  good endpoint: tf={tf_ok:.3e}, complete={complete_ok}")
        print(f"  bad  endpoint: tf={tf_bad:.3e}, complete={complete_bad} "
              f"(must be False despite settled entry)")
        return {"phase": "T15 transfer endpoint", "ok": ok,
                "q_ok": True, "energy_ok": True, "transfer_ok": True,
                "status_rc": settled.status,
                "transfer_fraction": None, "transfer_complete": None,
                "n_ivp_steps": 0,
                "E_bus": 0.0, "E_R": 0.0,
                "residual_abs": 0.0, "residual_rel": 0.0,
                "rows": []}

    def T16_parasitic_interface():
        """零默认寄生接口：映射可查；C>0 时才进入状态/求解（合成测试值）。"""
        print("\n[T16 parasitic interface: zero defaults + synthetic activation]")
        cfg = _common_cfg()
        base = build_topology("precharge_3", cfg, 2e-12)
        rc = build_topology_rc("precharge_3", cfg, 2e-12)
        kinds = {s.kind for s in rc.parasitics}
        zero_ok = (
            len(base.caps) == 4 and len(rc.caps) == 4
            and all(s.C == 0.0 for s in rc.parasitics)
            and {"load_to_ground", "floating_node", "switch"} <= kinds
            and len(rc.switches) > 0
            and all(sw.closed for sw in rc.switches))
        # Synthetic test-only values; production defaults remain exactly 0.
        p = replace(cfg.parasitics,
                    C_load_to_ground=1e-12,
                    C_floating_M1=2e-12,
                    C_switch_C1=1e-12,
                    R_parasitic=1e3)
        cfg_a = replace(cfg, parasitics=p)
        rc_a = build_topology_rc("precharge_3", cfg_a, 2e-12)
        names = {c.name for c in rc_a.caps}
        active_ok = {
            "Cpar_load_gnd", "Cpar_float_M1",
            "Cpar_switch_R_C1"} <= names
        st = State()
        res = _solve_finite_rc(rc_a, st, 5e-3, cfg_a)
        q0 = state_to_qdict(st)
        q1 = state_to_qdict(res.state_end)
        q_extra = dict(res.state_end.q_extra)
        C_extra = dict(res.state_end.C_extra)
        q_ok = (res.status == "completed"
                and "Cpar_load_gnd" in q_extra
                and "Cpar_float_M1" in q_extra
                and "Cpar_load_gnd" in C_extra)
        U0 = sum(0.5 * q0.get(c.name, 0.0) ** 2 / c.C_value
                 for c in rc_a.caps)
        U1 = sum(0.5 * q1.get(c.name, 0.0) ** 2 / c.C_value
                 for c in rc_a.caps)
        residual = res.E_bus - (U1 - U0) - res.E_R_transfer
        res_rel = abs(residual) / max(abs(U0), abs(U1), 1e-30)
        energy_ok = res_rel < 1e-8
        transfer_ok = res.transfer_complete is True
        ok = zero_ok and active_ok and q_ok and energy_ok and transfer_ok
        print(f"  zero: caps={len(base.caps)}/{len(rc.caps)}, "
              f"kinds={sorted(kinds)}, switches={len(rc.switches)}")
        print(f"  synthetic: caps={sorted(n for n in names if 'Cpar' in n)}")
        print(f"  q_extra={sorted(q_extra)}, C_extra={sorted(C_extra)}")
        print(f"  status={res.status}, res_rel={res_rel:.2e}, "
              f"tf={res.transfer_fraction}")
        return {"phase": "T16 parasitic interface", "ok": ok,
                "q_ok": q_ok, "energy_ok": energy_ok,
                "transfer_ok": transfer_ok,
                "status_rc": res.status,
                "transfer_fraction": res.transfer_fraction,
                "transfer_complete": res.transfer_complete,
                "n_ivp_steps": res.n_ivp_steps,
                "E_bus": res.E_bus, "E_R": res.E_R_transfer,
                "residual_abs": residual, "residual_rel": res_rel,
                "rows": []}
        
    # ==================================================================
    # C1/C2：集成测试（旧测试改造）
    # ==================================================================
    def C1_cycle_mechanics_off():
        cfg = _common_cfg(elec_max_step=1e-6)   # cycle 用 10µs t_on
        sim = ThreeStageSim(gca=MockGCA(), config=cfg, mech=MockMech())
        state0 = sim.startup().state_end
        print(f"\n[C1 mechanics='none'] entry state: "
              f"q_1={state0.q_1:.3e}, q_g={state0.q_g:.3e}")
        result = sim.run_cycle_flyingcap3(state0, mechanics="none")
        print(f"result.status     = {result.status}")
        print(f"result.pulled_in  = {result.pulled_in}")
        print(f"result.returned   = {result.returned}")
        print(f"\n{'phase':<16s} {'status':<12s} {'tr_frac':>10s} "
              f"{'E_bus':>12s} {'E_R_transfer':>14s} {'E_ground':>12s}")
        for p in result.phases:
            tf = ("None" if p.transfer_fraction is None
                  else f"{p.transfer_fraction:.4f}")
            print(f"{p.phase:<16s} {p.status:<12s} {tf:>10s} "
                  f"{p.E_bus:>12.4e} {p.E_R_transfer:>14.4e} "
                  f"{p.E_ground_dump:>12.4e}")

        assert result.status == "cycle_complete_unassessed"
        expected_names = [s.name for s in sim.cycle_phases]
        got_names = [p.phase for p in result.phases]
        assert got_names == expected_names, \
            f"phase order mismatch:\n got={got_names}\n exp={expected_names}"
        for p in result.phases:
            assert p.status == "completed", \
                f"{p.phase} status={p.status} warnings={p.warnings}"

        for p in result.phases:
            spec = next(s for s in sim.cycle_phases if s.name == p.phase)
            if spec.kind == "electrical":
                assert p.transfer_fraction is not None, \
                    f"{p.phase}: missing transfer_fraction"
                assert p.transfer_complete is not None
            else:
                assert p.transfer_fraction is None
                assert p.transfer_complete is None

        gca = next(p for p in result.phases if p.phase == "gca_ground")
        assert gca.E_R_transfer == 0.0
        assert gca.E_ground_dump > 0.0
        return result, sim

    def C2_assess(cycle_res, sim):
        a = sim.assess_flyingcap_cycle(cycle_res)
        print(f"\n[C2 assess mechanics='none']")
        print(f"  classification    = {a['classification']}")
        print(f"  stage_complete    = {a['stage_complete']}")
        print(f"  energy_valid      = {a['energy_valid']}")
        print(f"  residual_rel      = {a['residual_rel']:.3e}")
        print(f"  charge_stationary = {a['charge_stationary']}")
        print(f"  drift_q1/2/3      = "
              f"{a['drift_q1']:.2e} / {a['drift_q2']:.2e} / "
              f"{a['drift_q3']:.2e}")
        print(f"  E_src_total       = {a['E_src_total']:.4e}")
        print(f"  E_loss_total      = {a['E_loss_total']:.4e}")
        print(f"  delta_U_store     = {a['delta_U_store']:.4e}")
        print(f"  rank_eligible     = {a['rank_eligible']}")

        assert a["is_electrical_test"] is True
        assert a["stage_complete"] is True
        assert a["energy_valid"] is True, \
            f"residual_rel={a['residual_rel']:.3e} > tol"
        assert a["classification"] in (
            "electrical_test_passed", "electrical_test_failed")
        assert a["rank_eligible"] is False
        return a

    def C3_cycle_mechanics_full():
        cfg = _common_cfg(elec_max_step=1e-6)
        sim = ThreeStageSim(gca=MockGCA(), config=cfg,
                            mech=MockMech(V_bus=cfg.V_bus))
        state0 = sim.startup().state_end
        print(f"\n[C3 mechanics='full'] entry state: "
              f"q_1={state0.q_1:.3e}, q_g={state0.q_g:.3e}")
        result = sim.run_cycle_flyingcap3(state0, mechanics="full")
        print(f"result.status    = {result.status}")
        print(f"result.pulled_in = {result.pulled_in}")
        print(f"result.returned  = {result.returned}")

        print(f"\n{'phase':<18s} {'status':<14s} {'event':<10s} "
              f"{'E_bus':>11s} {'E_R_tr':>11s} {'E_grnd':>11s} "
              f"{'E_impact':>11s} {'W_damp':>11s}")
        for p in result.phases:
            ev = p.event or "-"
            print(f"{p.phase:<18s} {p.status:<14s} {ev:<10s} "
                  f"{p.E_bus:>11.3e} {p.E_R_transfer:>11.3e} "
                  f"{p.E_ground_dump:>11.3e} {p.E_impact:>11.3e} "
                  f"{p.W_damp:>11.3e}")

        assert result.status == "cycle_complete_unassessed", \
            f"cycle status={result.status}"
        assert result.pulled_in is True
        assert result.returned is True
        phase_names = [p.phase for p in result.phases]
        assert "pull_in" in phase_names
        assert "pullin_topup" in phase_names, \
            "expected pullin_topup triggered by precharge_3 under-tolerant entry"

        pull_in = next(p for p in result.phases if p.phase == "pull_in")
        assert pull_in.status == "completed"
        assert pull_in.event == "pulled_in"
        assert pull_in.E_bus > 0, \
            f"pull_in.E_bus={pull_in.E_bus:.3e}"

        ret = next(p for p in result.phases if p.phase == "return")
        assert ret.status == "completed"
        assert ret.event == "returned"
        assert ret.W_damp > 0, f"return.W_damp={ret.W_damp:.3e}"

        impact_p = next(p for p in result.phases if p.phase == "impact_pullin")
        assert impact_p.E_impact > 0, \
            f"impact_pullin.E_impact={impact_p.E_impact:.3e}"
        impact_r = next(p for p in result.phases if p.phase == "impact_return")
        assert impact_r.E_impact > 0, \
            f"impact_return.E_impact={impact_r.E_impact:.3e}"

        a = sim.assess_flyingcap_cycle(result)
        print(f"\n[C3 assess mechanics='full']")
        print(f"  classification    = {a['classification']}")
        print(f"  functional_valid  = {a['functional_valid']}")
        print(f"  state_closed      = {a['state_closed']}  "
              f"(x={a['x_final']*1e9:.4f} nm vs tol {a['x_tol']*1e9:.4f} nm, "
              f"q_g={a['q_g_final']*1e15:.3f} fC vs tol {a['q_g_tol']*1e15:.3f} fC)")
        print(f"  energy_valid      = {a['energy_valid']}")
        print(f"  residual_rel      = {a['residual_rel']:.3e}")
        print(f"  charge_stationary = {a['charge_stationary']}")
        print(f"  E_src_total       = {a['E_src_total']:.4e}")
        print(f"  E_loss_total      = {a['E_loss_total']:.4e}")
        print(f"  E_impact_total    = {a['E_impact_total']:.4e}")
        print(f"  W_damp_total      = {a['W_damp_total']:.4e}")
        print(f"  delta_U_store     = {a['delta_U_store']:.4e}")

        assert a["functional_valid"] is True
        assert a["energy_valid"] is True, \
            f"energy_valid=False, residual_rel={a['residual_rel']:.3e}"
        return result, sim, a
    
    def C4_multi_cycle(n=10):
        """连续 n 个 cycle，观察 q_i 是否发散/收敛。"""
        cfg = _common_cfg(elec_max_step=1e-6)
        sim = ThreeStageSim(gca=MockGCA(), config=cfg,
                            mech=MockMech(V_bus=cfg.V_bus))
        state = sim.startup().state_end
        print(f"\n[C4 multi-cycle n={n}]")
        print(f"{'i':>3}  {'status':<26}  {'q1':>10}  {'q2':>10}  "
              f"{'q3':>10}  {'E_src':>10}  {'E_loss':>10}  {'res_rel':>9}")
        for i in range(n):
            res = sim.run_cycle_flyingcap3(state, mechanics="full")
            a = sim.assess_flyingcap_cycle(res)
            print(f"{i:>3}  {res.status:<26}  "
                  f"{res.final_state.q_1:>10.3e}  "
                  f"{res.final_state.q_2:>10.3e}  "
                  f"{res.final_state.q_3:>10.3e}  "
                  f"{a['E_src_total']:>10.3e}  "
                  f"{a['E_loss_total']:>10.3e}  "
                  f"{a['residual_rel']:>9.2e}")
            state = res.final_state
            if res.status != "cycle_complete_unassessed":
                bad = next((p for p in res.phases if p.status != "completed"),
                           None)
                print(f"  STOP at cycle {i}: status={res.status}")
                if bad is not None:
                    print(f"  first-failed phase={bad.phase} "
                          f"warnings={bad.warnings}")
                break
        return sim, state
    
    def C5_gca_probe():
        """读真实 GCA 关键参数，判断 22.2V 下能否拉入。不改任何接口。"""
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca = GCA("fawn.csv")
        drv = AdiabaticDriverSim(gca=gca, V_bus=22.2,
                                 mode='constant_voltage')

        print(f"\n[C5 GCA probe]")
        print(f"  x_GCA       = {gca.x_GCA:.4e} m")
        print(f"  m_total     = {gca.m_total:.4e} kg")
        print(f"  k_support   = {gca.k_support:.4e} N/m")
        print(f"  gf / gb     = {gca.gf:.3e} / {gca.gb:.3e} m")

        print(f"  {'x/x_GCA':>8} {'Cg(pF)':>10} {'dCg/dx(F/m)':>16} "
              f"{'F_es@22.2V(N)':>15} {'F_es@100V(N)':>15} "
              f"{'k·x(N)':>10}")
        for xr in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = xr * gca.x_GCA
            Cg = drv.Cg(x)
            dCgdx = drv.dCg_dx(x)
            F22 = 0.5 * 22.2 ** 2 * dCgdx
            F100 = 0.5 * 100.0 ** 2 * dCgdx
            Fk = gca.k_support * x
            print(f"  {xr:>8.2f} {Cg*1e12:>10.4f} "
                  f"{dCgdx:>16.4e} {F22:>15.4e} {F100:>15.4e} "
                  f"{Fk:>10.4e}")

        dCgdx_0 = drv.dCg_dx(0.0)
        F_spring_max = gca.k_support * gca.x_GCA
        print(f"\n  F_spring_max = k·x_GCA = {F_spring_max:.4e} N")
        # ---- 修正：V_crit = max_x sqrt(2·k·x / dCgdx(x)) ----
        # 准静态平衡：k·x = ½·V²·dCgdx(x)
        #   → 该 x 处平衡所需电压 V_bal(x) = sqrt(2·k·x / dCgdx(x))
        #   → pull-in 临界 = max_{x∈(0, x_GCA]} V_bal(x)
        # 原代码用 sqrt(2·k·x_GCA / dCgdx(0))：分子取 x_GCA、分母取 x=0 处导数，
        # 两个不同 x 处的量混用，结果 53.29V 与实际（~18V）差 3 倍。
        if dCgdx_0 > 0:
            _n_scan = 200
            _eps = gca.x_GCA * 1e-6
            _V_bal_max, _x_at_max = 0.0, 0.0
            for _xv in np.linspace(_eps, gca.x_GCA - _eps, _n_scan):
                _dC = drv.dCg_dx(_xv)
                if _dC > 1e-15:
                    _Vb = float(np.sqrt(
                        2.0 * gca.k_support * _xv / _dC))
                    if _Vb > _V_bal_max:
                        _V_bal_max, _x_at_max = _Vb, _xv
            V_crit = _V_bal_max
            print(f"  Pull-in 临界电压 V_crit ≈ {V_crit:.2f} V "
                  f"(扫描 x 取 max，峰值在 "
                  f"x/x_GCA = {_x_at_max / gca.x_GCA:.2f})")
            if V_crit < 22.2:
                print(f"  ✓ V_bus=22.2V ≥ V_crit 可拉入")
            elif V_crit < 100.0:
                print(f"  ✗ V_bus=22.2V < V_crit 不可拉入；"
                      f"V_bus=100V 可拉入")
            else:
                print(f"  ✗ 即使 V_bus=100V 也不可拉入")
        else:
            print(f"  ✗ dCg/dx(0) ≤ 0，静电驱动力方向错误")

        return gca, drv
    
    def C6_cycle_real_gca():
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca_obj = GCA("fawn.csv")
        drv = AdiabaticDriverSim(gca=gca_obj, V_bus=22.2,
                                 mode='constant_voltage')
        mech = MockMechFromGCA(gca_obj, drv, b_scale=0.2, V_bus=22.2)
        cfg = _common_cfg(V_bus=22.2, elec_max_step=1e-6)
        sim = ThreeStageSim(gca=gca_obj, config=cfg, mech=mech)

        state0 = sim.startup().state_end
        print(f"\n[C6 real GCA, 22.2V] entry state: "
              f"q_1={state0.q_1:.3e}, q_g={state0.q_g:.3e}")

        result = sim.run_cycle_flyingcap3(state0, mechanics="full")
        print(f"result.status    = {result.status}")
        print(f"result.pulled_in = {result.pulled_in}")
        print(f"result.returned  = {result.returned}")
        print(f"\n{'phase':<18s} {'status':<14s} {'event':<10s} "
              f"{'E_bus':>11s} {'E_R_tr':>11s} {'E_grnd':>11s} "
              f"{'E_impact':>11s} {'W_damp':>11s}")
        for p in result.phases:
            ev = p.event or "-"
            print(f"{p.phase:<18s} {p.status:<14s} {ev:<10s} "
                  f"{p.E_bus:>11.3e} {p.E_R_transfer:>11.3e} "
                  f"{p.E_ground_dump:>11.3e} {p.E_impact:>11.3e} "
                  f"{p.W_damp:>11.3e}")

        a = sim.assess_flyingcap_cycle(result)
        print(f"\n[C6 assess]")
        print(f"  classification    = {a['classification']}")
        print(f"  functional_valid  = {a['functional_valid']}")
        print(f"  state_closed      = {a['state_closed']}  "
              f"(x_final={a['x_final']*1e9:.4f} nm, "
              f"tol={a['x_tol']*1e9:.4f} nm; "
              f"q_g={a['q_g_final']*1e15:.4f} fC, "
              f"tol={a['q_g_tol']*1e15:.4f} fC)")
        print(f"  energy_valid      = {a['energy_valid']}")
        print(f"  residual_rel      = {a['residual_rel']:.3e}")
        print(f"  E_src_total       = {a['E_src_total']:.4e}")
        print(f"  E_loss_total      = {a['E_loss_total']:.4e}")
        print(f"  E_impact_total    = {a['E_impact_total']:.4e}")
        print(f"  W_damp_total      = {a['W_damp_total']:.4e}")
        print(f"  delta_U_store     = {a['delta_U_store']:.4e}")
        print(f"  E_hard            = {a['E_hard']:.4e}")
        print(f"  tau_E             = {a['tau_E']:.4f}")
        print(f"  saving_ratio      = {a['saving_ratio']*100:+.2f}%")

        assert result.status == "cycle_complete_unassessed", \
            f"cycle status={result.status}"
        assert result.pulled_in is True
        assert result.returned is True
        assert a["functional_valid"] is True
        return result, sim, a
    
    def C6_opt_real_gca():
        """C6 的可行配置版本：C_F=1nF, t_on=20µs；检验 saving 是否变正。"""
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca = GCA("fawn.csv")
        drv = AdiabaticDriverSim(gca=gca, V_bus=22.2, mode='constant_voltage')
        mech = MockMechFromGCA(gca, drv, b_scale=0.2, V_bus=22.2)
        cfg = _common_cfg_opt()

        print(f"\n[C6_opt real GCA, 22.2V, C_F=1nF, t_on={cfg.t_on*1e6:.2f}µs]")
        sim = ThreeStageSim(gca=gca, config=cfg, mech=mech)
        state0 = sim.startup().state_end
        res = sim.run_cycle_flyingcap3(state0, mechanics="full")
        a = sim.assess_flyingcap_cycle(res)

        # 精简打印（与 C6 相同的量，便于对照）
        print(f"  status={res.status}, "
              f"pulled_in={res.pulled_in}, returned={res.returned}")
        print(f"  classification    = {a['classification']}")
        print(f"  L1/L2/L3/L4/L5    = "
              f"{a['layer_1_integration_ok']}/{a['layer_2_equilibrium_ok']}/"
              f"{a['layer_3_mechanical_ok']}/{a['layer_4_closure_ok']}/"
              f"{a['layer_5_steady_ok']}")
        print(f"  E_src_total       = {a['E_src_total']:.4e}")
        print(f"  E_loss_total      = {a['E_loss_total']:.4e}")
        print(f"  E_impact_total    = {a['E_impact_total']:.4e}")
        print(f"  W_damp_total      = {a['W_damp_total']:.4e}")
        print(f"  residual_rel      = {a['residual_rel']:.3e}")
        print(f"  tau_E             = {a['tau_E']:.4f}")
        print(f"  saving_ratio      = {a['saving_ratio']*100:+.2f}%")
        print(f"  per-phase tf      = {a['layer_2_per_phase_tf']}")
        return a
    
    def C6_real_mech():
        """接入真实 AdiabaticDriverSim，跑 C6 等价 cycle；对照 C6_opt。

        接口探测先行：
          - 打印 hasattr 结果（C_load / U_s / dCg_dx / _mechanical_step / _return_step）
          - 单独调用一次 _mechanical_step 和 _return_step，dump 返回元组和能量键
        若 U_s 缺失，用 0.5·k_support·x² 临时补并打印警告。
        """
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca = GCA("fawn.csv")
        drv = AdiabaticDriverSim(gca=gca, V_bus=22.2,
                                 mode='constant_voltage',
                                 release_mode='zero_voltage')
        cfg = _common_cfg_opt()

        print(f"\n[C6_real_mech] 真实 AdiabaticDriverSim, "
              f"C_F=1nF, t_on={cfg.t_on*1e6:.2f}µs")
        print(f"  mech type = {type(drv).__name__}")

        # ---- A. 接口探测（不跑 cycle）----
        print(f"\n  [接口探测]")
        for attr in ("C_load", "U_s", "dCg_dx",
                     "_mechanical_step", "_return_step"):
            print(f"    has {attr:<18s}: {hasattr(drv, attr)}")

        if not hasattr(drv, "U_s"):
            k_s = getattr(gca, "k_support", None)
            if k_s is None:
                print(f"    U_s 缺失且 gca.k_support 不存在 → 无法补，中止")
                return None
            _k = float(k_s)
            drv.U_s = lambda x, _k=_k: (0.0 if x <= 0.0
                                        else 0.5 * _k * float(x) ** 2)
            print(f"    U_s 缺失 → 用 0.5·k_support·x² 临时补 "
                  f"(k_support={_k:.4e} N/m)")

        # ---- B. _mechanical_step probe ----
        print(f"\n  [_mechanical_step probe]")
        q_g_init = drv.C_load(0.0) * cfg.V_bus
        try:
            mret = drv._mechanical_step(
                0.0, 0.0, q_g_init,
                T_max=cfg.T_pullin, mode="constant_voltage",
                compute_energy=True)
            if not (isinstance(mret, tuple) and len(mret) == 5):
                print(f"    ⚠ 返回形状异常：len={len(mret) if isinstance(mret, tuple) else 'not tuple'}")
                print(f"    期望 5 元组 (x_end, v_end, pulled_in, sol, mech_e)")
                print(f"    实际 = {mret!r}"[:200])
                return None
            x_end, v_end, pulled_in, sol, mech_e = mret
            print(f"    x_end={x_end:.4e}  v_end={v_end:.4e}  "
                  f"pulled_in={pulled_in}  t_end={sol.t[-1]:.4e}")
            if isinstance(mech_e, dict):
                print(f"    mech_e keys = {sorted(mech_e.keys())}")
                for kk in ("W_damp", "W_ext", "t_end",
                           "delta_KE", "delta_E_spring",
                           "E_bus_mech", "W_es", "V_g_min"):
                    if kk in mech_e:
                        v = mech_e[kk]
                        if isinstance(v, (int, float)):
                            print(f"      {kk:<18s} = {v:.4e}")
                        else:
                            print(f"      {kk:<18s} = {v!r}")
                for kk in ("W_damp", "W_ext", "t_end"):
                    if kk not in mech_e:
                        print(f"    ⚠ mech_e 缺 '{kk}'；"
                              f"_pullin_cv 会静默取 0")
            else:
                print(f"    ⚠ mech_e 非 dict: {type(mech_e).__name__}")
                return None
        except Exception as e:
            print(f"    EXCEPTION: {type(e).__name__}: {e}")
            return None

        # ---- C. _return_step probe ----
        print(f"\n  [_return_step probe]")
        try:
            rret = drv._return_step(
                0.99 * gca.x_GCA, T_max=cfg.T_return,
                compute_energy=True)
            if not (isinstance(rret, tuple) and len(rret) == 5):
                print(f"    ⚠ 返回形状异常：len={len(rret) if isinstance(rret, tuple) else 'not tuple'}")
                print(f"    期望 5 元组 (x_end, v_end, returned, sol, ret_e)")
                print(f"    实际 = {rret!r}"[:200])
                return None
            x_ret, v_ret, returned, sol_r, ret_e = rret
            print(f"    x_ret={x_ret:.4e}  v_ret={v_ret:.4e}  "
                  f"returned={returned}  t_end={sol_r.t[-1] if sol_r.t.size else 0:.4e}")
            if isinstance(ret_e, dict):
                print(f"    ret_e keys = {sorted(ret_e.keys())}")
                for kk in ("W_damp_return", "delta_E_spring_return",
                           "KE_return_end"):
                    if kk in ret_e:
                        v = ret_e[kk]
                        if isinstance(v, (int, float)):
                            print(f"      {kk:<22s} = {v:.4e}")
                        else:
                            print(f"      {kk:<22s} = {v!r}")
                if "W_damp_return" not in ret_e:
                    print(f"    ⚠ ret_e 缺 'W_damp_return'；"
                          f"_return_zero_voltage 会静默取 0")
            else:
                print(f"    ⚠ ret_e 非 dict: {type(ret_e).__name__}")
                return None
        except Exception as e:
            print(f"    EXCEPTION: {type(e).__name__}: {e}")
            return None

        # ---- D. 构造 sim，跑 startup + cycle ----
        print(f"\n  [跑 cycle]")
        sim = ThreeStageSim(gca=gca, config=cfg, mech=drv)
        state0 = sim.startup().state_end
        print(f"  startup: q_1={state0.q_1:.3e}, q_g={state0.q_g:.3e}")

        result = sim.run_cycle_flyingcap3(state0, mechanics="full")
        print(f"  result.status    = {result.status}")
        print(f"  result.pulled_in = {result.pulled_in}")
        print(f"  result.returned  = {result.returned}")
        print(f"\n  {'phase':<18s} {'status':<14s} {'event':<10s} "
              f"{'E_bus':>11s} {'E_R_tr':>11s} {'E_grnd':>11s} "
              f"{'E_impact':>11s} {'W_damp':>11s}")
        for p in result.phases:
            ev = p.event or "-"
            print(f"  {p.phase:<18s} {p.status:<14s} {ev:<10s} "
                  f"{p.E_bus:>11.3e} {p.E_R_transfer:>11.3e} "
                  f"{p.E_ground_dump:>11.3e} {p.E_impact:>11.3e} "
                  f"{p.W_damp:>11.3e}")

        # ---- E. assess ----
        a = sim.assess_flyingcap_cycle(result)
        print(f"\n  [assess 真实力学]")
        print(f"    classification    = {a['classification']}")
        print(f"    functional_valid  = {a['functional_valid']}")
        print(f"    state_closed      = {a['state_closed']}")
        print(f"    energy_valid      = {a['energy_valid']}")
        print(f"    residual_rel      = {a['residual_rel']:.3e}")
        print(f"    E_src_total       = {a['E_src_total']:.4e}")
        print(f"    E_loss_total      = {a['E_loss_total']:.4e}")
        print(f"    E_impact_total    = {a['E_impact_total']:.4e}")
        print(f"    W_damp_total      = {a['W_damp_total']:.4e}")
        print(f"    delta_U_store     = {a['delta_U_store']:.4e}")
        print(f"    tau_E             = {a['tau_E']:.4f}")
        print(f"    saving_ratio      = {a['saving_ratio']*100:+.2f}%")
        print(f"    L1/L2/L3/L4/L5    = "
              f"{a['layer_1_integration_ok']}/{a['layer_2_equilibrium_ok']}/"
              f"{a['layer_3_mechanical_ok']}/{a['layer_4_closure_ok']}/"
              f"{a['layer_5_steady_ok']}")
        return result, sim, a
    
    def C6_real_mech_multi(n=5):
        """真实力学的多 cycle：看 reset 回馈累计、q_i 漂移、L5 稳定性。"""
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca = GCA("fawn.csv")
        drv = AdiabaticDriverSim(gca=gca, V_bus=22.2,
                                 mode='constant_voltage',
                                 release_mode='zero_voltage')
        cfg = _common_cfg_opt()
        sim = ThreeStageSim(gca=gca, config=cfg, mech=drv)
        state = sim.startup().state_end

        print(f"\n[C6_real_mech_multi n={n}] C_F=1nF, t_on={cfg.t_on*1e6:.2f}µs")
        print(f"  {'cyc':>3}  {'status':<26}  {'q1':>10}  {'q_g':>10}  "
              f"{'E_src':>10}  {'E_impact':>10}  {'W_damp':>10}  "
              f"{'saving':>7}  {'L5':>3}")

        for i in range(n):
            res = sim.run_cycle_flyingcap3(state, mechanics="full")
            a = sim.assess_flyingcap_cycle(res)
            print(f"  {i:>3}  {res.status:<26}  "
                  f"{res.final_state.q_1:>10.3e}  "
                  f"{res.final_state.q_g:>10.3e}  "
                  f"{a['E_src_total']:>10.3e}  "
                  f"{a['E_impact_total']:>10.3e}  "
                  f"{a['W_damp_total']:>10.3e}  "
                  f"{a['saving_ratio']*100:>+6.2f}%  "
                  f"{'T' if a['layer_5_steady_ok'] else 'F':>3}")
            state = res.final_state
            if res.status != "cycle_complete_unassessed":
                print(f"  STOP at cycle {i}: status={res.status}")
                bad = next((p for p in res.phases if p.status != "completed"), None)
                if bad is not None:
                    print(f"  first-failed phase={bad.phase}")
                    print(f"  warnings={bad.warnings}")
                break
        return sim, state
    
    def C7_real_cf_scan(cf_list=None, n_cycles=5,
                        acceptance_mode="equilibrated"):
        """真实力学版 C_F 扫描：每点 n_cycles，找 tau_E 最小的 passive_steady 点。

        与 C7b（MockMechFromGCA 版）的差异：
        1. mech 用真实 AdiabaticDriverSim（非线性挤压膜阻尼 + 非线性弹簧）
        2. t_on = 25·tau_pre3（C7b 用 20，保证 L5=True）
        3. 每点内部逐 cycle 检查 status，中途 break 保留诊断

        acceptance_mode:
          'equilibrated'   : 每点必须通过 L2（严格相 transfer + GCA 接地电压）
          'finite_transfer': 只要求 base validity；L2 作为诊断，排名带 scope tag
        """
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca = GCA("fawn.csv")

        if cf_list is None:
            cf_list = [100e-12, 200e-12, 500e-12,
                       1e-9, 2e-9, 5e-9]

        # ---- 用独立 DRV 算 E_hard 基线 ----
        drv_probe = AdiabaticDriverSim(
            gca=gca, V_bus=22.2, mode='constant_voltage')
        C_G0 = drv_probe.C_load(0.0)
        C_G1 = drv_probe.C_load(gca.x_GCA)
        E_hard = C_G1 * 22.2 ** 2

        print(f"\n[C7_real_cf_scan] 真实力学, {len(cf_list)} 点 × "
              f"{n_cycles} cycle")
        print(f"  E_hard = C_load(x_GCA)·V_bus² = {E_hard:.4e} J")
        print(f"  C_load(0)={C_G0*1e12:.3f} pF, "
              f"C_load(x_GCA)={C_G1*1e12:.3f} pF")
        print(f"  acceptance_mode = {acceptance_mode}")
        print(f"\n  {'C_F(pF)':>8s} {'t_on(µs)':>10s} {'cyc':>4s} "
              f"{'classification':<20s} {'q_1':>10s} "
              f"{'E_src':>10s} {'tau_E':>8s} {'saving':>8s} "
              f"{'impact':>10s} {'w_damp':>10s} {'topup?':>7s}")

        best = None
        for cf in cf_list:
            tau_pre3 = 3010.0 * (cf / 3.0)
            t_on = 25.0 * tau_pre3
            step = min(tau_pre3 / 20.0, 1e-6)
            cfg = _common_cfg(V_bus=22.2,
                              C1=cf, C2=cf, C3=cf,
                              t_on=t_on, elec_max_step=step)
            drv = AdiabaticDriverSim(
                gca=gca, V_bus=22.2,
                mode='constant_voltage',
                release_mode='zero_voltage')
            sim = ThreeStageSim(gca=gca, config=cfg, mech=drv)

            try:
                state = sim.startup().state_end
                last_a = None
                broke = False
                last_res = None
                for c in range(n_cycles):
                    res = sim.run_cycle_flyingcap3(
                        state, mechanics="full")
                    a = sim.assess_flyingcap_cycle(
                        res, acceptance_mode=acceptance_mode)
                    state = res.final_state
                    last_a = a
                    last_res = res
                    if res.status != "cycle_complete_unassessed":
                        broke = True
                        bad = next(
                            (p for p in res.phases
                             if p.status != "completed"), None)
                        print(f"  {cf*1e12:>8.2f} {t_on*1e6:>10.2f} "
                              f"{c:>4d} BROKE({res.status})")
                        if bad is not None:
                            print(f"    first-failed phase="
                                  f"{bad.phase}")
                            print(f"    warnings="
                                  f"{bad.warnings[:2]}")
                        break

                if not broke and last_a is not None:
                    topup = any(
                        p.phase == "pullin_topup"
                        for p in last_res.phases)
                    tau = last_a['tau_E']
                    saving_pct = (last_a['saving_ratio'] * 100
                                  if np.isfinite(tau) else float('nan'))
                    print(f"  {cf*1e12:>8.2f} {t_on*1e6:>10.2f} "
                          f"{n_cycles:>4d} "
                          f"{last_a['classification']:<20s} "
                          f"{state.q_1:>10.3e} "
                          f"{last_a['E_src_total']:>10.3e} "
                          f"{tau:>8.4f} "
                          f"{saving_pct:>+7.2f}% "
                          f"{last_a['E_impact_total']:>10.3e} "
                          f"{last_a['W_damp_total']:>10.3e} "
                          f"{'Y' if topup else 'N':>7s}")

                    if (last_a['classification'] == 'passive_steady'
                            and np.isfinite(tau)):
                        if best is None or tau < best['tau_E']:
                            best = {
                                'C_F': cf, 't_on': t_on,
                                'tau_E': tau,
                                'saving': last_a['saving_ratio'],
                                'E_src': last_a['E_src_total'],
                                'E_impact': last_a['E_impact_total'],
                                'W_damp': last_a['W_damp_total'],
                                'residual_rel':
                                    last_a['residual_rel'],
                                'classification':
                                    last_a['classification'],
                                'rank_scope': last_a['rank_scope'],
                                'equilibrium_ok':
                                    last_a['layer_2_equilibrium_ok'],
                            }
            except Exception as e:
                print(f"  {cf*1e12:>8.2f} {t_on*1e6:>10.2f}  "
                      f"EXCEPTION: {type(e).__name__}: {e}")

        # ---- 汇总 ----
        if best is not None:
            print(f"\n  ── 最优 passive_steady ──")
            print(f"    C_F       = {best['C_F']*1e12:.2f} pF")
            print(f"    t_on      = {best['t_on']*1e6:.2f} µs")
            print(f"    tau_E     = {best['tau_E']:.4f}")
            print(f"    saving    = {best['saving']*100:+.2f}%")
            print(f"    E_src     = {best['E_src']:.4e}")
            print(f"    E_impact  = {best['E_impact']:.4e}")
            print(f"    W_damp    = {best['W_damp']:.4e}")
            print(f"    residual_rel = {best['residual_rel']:.3e}")
            print(f"    classification = {best['classification']}")
            print(f"    rank_scope     = {best['rank_scope']}")
            print(f"    equilibrium_ok = {best['equilibrium_ok']}")
            print(f"\n  对照 C6_real_mech (C_F=1nF): "
                  f"saving = +42.40%, tau_E = 0.5760")
        else:
            print(f"\n  ✗ 无 passive_steady 点。请逐个查看上表的 "
                  f"classification 和 topup 标记")
        return best
    
    def C7b_cf_final(acceptance_mode="equilibrated"):
        """扩展 C_F 扫描到 10nF，每点跑 5 cycle 观察真稳态；找 tau_E 最小点。

        acceptance_mode 语义同 C7_real_cf_scan；strict 模式下 L2 失败的点
        不会进入 best，finite_transfer 模式下可以带 scope tag 排名。
        """
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca_obj = GCA("fawn.csv")
        drv = AdiabaticDriverSim(gca=gca_obj, V_bus=22.2,
                                 mode='constant_voltage')
        C_G0 = drv.C_load(0.0)
        C_G1 = drv.C_load(gca_obj.x_GCA)
        E_hard = C_G1 * 22.2 ** 2
        print(f"\n[C7b C_F final scan]")
        print(f"  E_hard = C_load(x_GCA)·V_bus² = {E_hard:.4e} J")
        print(f"  C_load(0)={C_G0*1e12:.3f} pF, "
              f"C_load(x_GCA)={C_G1*1e12:.3f} pF")
        print(f"  acceptance_mode = {acceptance_mode}")

        cf_list = [2e-12, 5e-12, 10e-12, 20e-12, 50e-12,
                   100e-12, 200e-12, 500e-12, 1e-9, 2e-9,
                   5e-9, 10e-9]
        n_cycles = 5

        print(f"\n  {'C_F':>8s} {'t_on(µs)':>10s} "
              f"{'cyc':>4s} {'status':<22s} "
              f"{'E_src(cyc_last)':>16s} {'tau_E':>9s} {'saving':>8s} "
              f"{'topup?':>7s}")

        best = None
        for cf in cf_list:
            tau_pre = 3010.0 * (cf / 3.0)
            t_on = max(20.0 * tau_pre, 1e-6)
            step = min(tau_pre / 20.0, 1e-6)
            cfg = _common_cfg(V_bus=22.2, C1=cf, C2=cf, C3=cf,
                              t_on=t_on, elec_max_step=step)
            mech = MockMechFromGCA(gca_obj, drv, b_scale=0.2, V_bus=22.2)
            sim = ThreeStageSim(gca=gca_obj, config=cfg, mech=mech)

            try:
                state = sim.startup().state_end
                last_E_src = None
                last_class = None
                last_tau = None
                last_topup = None
                last_scope = None
                last_eq = None
                for n in range(n_cycles):
                    res = sim.run_cycle_flyingcap3(state, mechanics="full")
                    a = sim.assess_flyingcap_cycle(
                        res, acceptance_mode=acceptance_mode)
                    state = res.final_state
                    if res.status != "cycle_complete_unassessed":
                        print(f"  {cf*1e12:>8.2f} {t_on*1e6:>10.2f} "
                              f"{n:>4d} BROKE({res.status})")
                        break
                    last_E_src = a["E_src_total"]
                    last_class = a["classification"]
                    last_tau = a["tau_E"]
                    last_scope = a["rank_scope"]
                    last_eq = a["layer_2_equilibrium_ok"]
                    last_topup = any(
                        p.phase == "pullin_topup" for p in res.phases)
                if last_E_src is not None:
                    saving = 100.0 * (1.0 - last_tau) if last_tau < 1e9 else 0.0
                    print(f"  {cf*1e12:>8.2f} {t_on*1e6:>10.2f} "
                          f"{n_cycles:>4d} {last_class:<22s} "
                          f"{last_E_src:>16.4e} {last_tau:>9.4f} "
                          f"{saving:>7.2f}% {'Y' if last_topup else 'N':>7s}")
                    if last_class == "passive_steady":
                        if best is None or last_tau < best["tau_E"]:
                            best = {"C_F": cf, "t_on": t_on,
                                    "tau_E": last_tau, "E_src": last_E_src,
                                    "classification": last_class,
                                    "rank_scope": last_scope,
                                    "equilibrium_ok": last_eq}
            except Exception as e:
                print(f"  {cf*1e12:>8.2f} {t_on*1e6:>10.2f} "
                      f"EXCEPTION: {type(e).__name__}: {e}")

        if best is not None:
            print(f"\n  最优 passive_steady: "
                  f"C_F={best['C_F']*1e12:.2f} pF, "
                  f"tau_E={best['tau_E']:.4f}, "
                  f"saving={(1-best['tau_E'])*100:+.2f}%")
            print(f"    classification={best['classification']}, "
                  f"rank_scope={best['rank_scope']}, "
                  f"equilibrium_ok={best['equilibrium_ok']}")
        else:
            print(f"\n  无 passive_steady 点；可能需要检查 charge_stationary 判据")
        return best
    
    def C8_settled_vs_finite_rc():
        """同一条 cycle，settled 和 finite_rc 对比。

        适用范围：只比较电气相（precharge/recovery/reset）的 R 敏感性。
        两个分支共用同一个理想恒压 pull_in，所以 C8 不能证明运动期间
        R_on 损耗可忽略；运动 R 边界见 pull_in.motion_diagnostics 和
        audit_physical_boundaries.py。
        """
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca = GCA("fawn.csv")
        E_hard = AdiabaticDriverSim(
            gca=gca, V_bus=22.2, mode='constant_voltage'
        ).C_load(gca.x_GCA) * 22.2**2

        print(f"\n[C8 settled vs finite_rc, C_F=1nF]")
        print(f"  E_hard = {E_hard:.4e} J")
        print(f"  acceptance_mode = equilibrated (both solvers must pass L2)")

        results = {}
        for model in ("finite_rc", "settled"):
            cfg = _common_cfg(V_bus=22.2, C1=1e-9, C2=1e-9, C3=1e-9,
                              electrical_model=model,
                              t_on=25.08e-6,
                              elec_max_step=5e-8)
            drv = AdiabaticDriverSim(
                gca=gca, V_bus=22.2,
                mode='constant_voltage',
                release_mode='zero_voltage')
            sim = ThreeStageSim(gca=gca, config=cfg, mech=drv)
            state = sim.startup().state_end
            res = sim.run_cycle_flyingcap3(state, mechanics="full")
            a = sim.assess_flyingcap_cycle(
                res, acceptance_mode="equilibrated")
            results[model] = (res, a)

        r_fr, a_fr = results["finite_rc"]
        r_st, a_st = results["settled"]

        print(f"\n  {'量':<18s} {'finite_rc':>14s} {'settled':>14s} "
              f"{'rel_diff':>12s}")
        pairs = [
            ("E_src_total",   a_fr['E_src_total'],   a_st['E_src_total']),
            ("E_loss_total",  a_fr['E_loss_total'],  a_st['E_loss_total']),
            ("delta_U_store", a_fr['delta_U_store'], a_st['delta_U_store']),
            ("tau_E",         a_fr['tau_E'],         a_st['tau_E']),
            ("saving_ratio",  a_fr['saving_ratio'],  a_st['saving_ratio']),
            ("residual_rel",  a_fr['residual_rel'],  a_st['residual_rel']),
        ]
        for name, v_fr, v_st in pairs:
            rel = (abs(v_fr - v_st) / abs(v_st)
                   if abs(v_st) > 1e-30 else float('nan'))
            print(f"  {name:<18s} {v_fr:>14.5e} {v_st:>14.5e} "
                  f"{rel:>12.2e}")

        print(f"\n  {'phase':<18s} {'E_bus_fr':>12s} {'E_bus_st':>12s} "
              f"{'E_R_fr':>12s} {'E_R_st':>12s}")
        for p_fr, p_st in zip(r_fr.phases, r_st.phases):
            print(f"  {p_fr.phase:<18s} "
                  f"{p_fr.E_bus:>12.4e} {p_st.E_bus:>12.4e} "
                  f"{p_fr.E_R_transfer + p_fr.E_ground_dump:>12.4e} "
                  f"{p_st.E_R_transfer + p_st.E_ground_dump:>12.4e}")

        d_save = abs(a_fr['saving_ratio'] - a_st['saving_ratio'])
        print(f"\n  |saving_fr − saving_st| = {d_save:.3e}")
        if d_save < 1e-4:
            print(f"  ✓ 电气相差 < 1e-4：t_on >> tau_RC，电气相 R 不影响")
        elif d_save < 1e-2:
            print(f"  ⚠ 电气相 1e-4 < 差 < 1e-2：t_on/tau_RC ≈ 10，R 有可见影响")
        else:
            print(f"  ✗ 电气相差 > 1e-2：R 显著影响，需查各相 tau_RC")
        print("  注意：以上只证明电气相 R 敏感性；两个分支的 pull_in 都是"
              "同一个理想恒压机械阶段，")
        print("       因此 C8 不能证明运动期间 R_on 损耗可忽略。")
        pull = next((p for p in r_fr.phases if p.phase == "pull_in"), None)
        md = getattr(pull, "motion_diagnostics", {}) if pull is not None else {}
        if md:
            print(f"  pull_in motion diagnostic: kind={md.get('bound_kind')}, "
                  f"E_R_bound={md.get('E_R_bound'):.3e} J "
                  f"({md.get('ratio_bound'):.2e} E_bus), "
                  f"E_R_est={md.get('E_R_estimate'):.3e} J "
                  f"({md.get('ratio_estimate'):.2e} E_bus)")
            print("        bound 只覆盖理想恒压模型的 i=V·dC/dx·v；"
                  "不含 R-aware 电压跌落。")
        return results
    
    def C9_atol_sensitivity():
        """扫无量纲 elec_atol，分开看 E_src/saving（终点）与 E_loss（路径）。

        判读：
          * E_src/saving 由周期终点电荷决定，对 atol 应几乎不变；
          * E_loss 是 ∫i²R dt，对 atol 敏感；1e-6 若未收敛，说明 atol 偏大；
          * 低于 1e-13 会被 _integrate_dae_q 显式拒绝（roundoff 区）。
        """
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim

        gca = GCA("fawn.csv")
        drv = AdiabaticDriverSim(
            gca=gca, V_bus=22.2,
            mode='constant_voltage',
            release_mode='zero_voltage')

        ATOLS = (1e-6, 1e-8, 1e-9, 1e-10, 1e-12)
        print(f"\n[C9 atol sensitivity, C_F=1nF, V_bus=22.2V]")
        print(f"  {'elec_atol':>10s} {'E_src':>13s} {'E_loss':>13s} "
              f"{'saving':>10s} {'residual_rel':>14s} "
              f"{'q1_end':>13s} {'qg_min':>13s}")

        rows = []
        for atol in ATOLS:
            cfg = _common_cfg(
                V_bus=22.2, C1=1e-9, C2=1e-9, C3=1e-9,
                t_on=25.08e-6, elec_max_step=5e-8,
                elec_atol=atol)
            sim = ThreeStageSim(gca=gca, config=cfg, mech=drv)
            state0 = sim.startup().state_end
            res = sim.run_cycle_flyingcap3(state0, mechanics="full")
            a = sim.assess_flyingcap_cycle(res)
            q1_end = res.phases[-1].state_end.q_1
            qg_min = min(p.state_end.q_g for p in res.phases)
            row = {
                "atol": atol,
                "E_src": a["E_src_total"],
                "E_loss": a["E_loss_total"],
                "saving": a["saving_ratio"],
                "residual_rel": a["residual_rel"],
            }
            rows.append(row)
            print(f"  {atol:>10.0e} {row['E_src']:>13.5e} "
                  f"{row['E_loss']:>13.5e} "
                  f"{row['saving']*100:>+9.4f}% "
                  f"{row['residual_rel']:>14.3e} "
                  f"{q1_end:>13.5e} {qg_min:>13.5e}")

        ref = rows[-1]
        def _rel(a, b):
            return abs(a - b) / max(abs(b), 1e-30)

        rel_src = max(_rel(r["E_src"], ref["E_src"]) for r in rows)
        rel_loss_1e6 = _rel(rows[0]["E_loss"], ref["E_loss"])
        rel_loss_1e9 = _rel(rows[2]["E_loss"], ref["E_loss"])
        rel_loss_1e10 = _rel(rows[3]["E_loss"], ref["E_loss"])

        print(f"\n  ── 敏感性判读（参考 atol={ref['atol']:.0e}）──")
        print(f"    max |ΔE_src|/E_src        = {rel_src:.2e}")
        print(f"    E_loss 1e-6  vs ref       = {rel_loss_1e6:.2e}")
        print(f"    E_loss 1e-9  vs ref       = {rel_loss_1e9:.2e}")
        print(f"    E_loss 1e-10 vs ref       = {rel_loss_1e10:.2e}")
        print(f"    residual_rel(1e-6)        = "
              f"{rows[0]['residual_rel']:.2e}")

        if rel_src < 1e-9:
            print("  ✓ E_src/saving 对 atol 不变（终点由电荷守恒决定）")
        else:
            print("  ⚠ E_src/saving 随 atol 变化，需检查是否未到稳态")
        if rel_loss_1e6 > 1e-3:
            print("  ⚠ E_loss 在 atol=1e-6 仍明显未收敛 (>1e-3)")
        elif rel_loss_1e9 > 1e-3:
            print("  ⚠ E_loss 在 atol=1e-9 仍明显未收敛 (>1e-3)")
        else:
            print("  ✓ E_loss 在 atol≤1e-9 已收敛 (rel<1e-3)")
        print("  注意：E_loss 是路径积分；E_src/saving 不变不能证明 E_loss 准。")

        return rows
    
    # ==================================================================
    # B1/B2: parameterized switch-level baseline + equal-cap coarse sweep
    # ==================================================================
    def _standby_leak_energy(sim, state, wait):
        """Estimate R_off leakage during the 1 kHz standby interval.

        Standby connection is gca_ground (S0 closed, flying caps open), i.e.
        the safe post-return state.  Only the switch-level topology has
        explicit R_off; legacy ideal switches return 0.
        """
        if wait <= 0.0 or sim.config.topology_model != "switches":
            return 0.0
        try:
            topo = build_topology_rc(
                "gca_ground", sim.config,
                sim.mech.C_load(state.x))
            cgb = _assemble_CGB(topo)
            ini = _init_from_state(topo, state, cgb)
            v = ini.v_F_init
            def vv(name):
                idx = _node_idx(cgb, name)
                return 0.0 if idx < 0 else float(v[idx])
            power = 0.0
            for r in topo.resistors:
                # A resistor in series with a capacitor has no DC leakage.
                if r.kind in ("switch_cap", "parasitic"):
                    continue
                dv = vv(r.node_p) - vv(r.node_n)
                power += dv * dv / float(r.R)
            return float(power * wait)
        except Exception:
            return 0.0

    def _flying_energy(sim, state):
        """Stored energy in the three flying capacitors C1/C2/C3 only."""
        c = sim.config
        return float(0.5 * (state.q_1 * state.q_1 / c.C1
                            + state.q_2 * state.q_2 / c.C2
                            + state.q_3 * state.q_3 / c.C3))

    def _run_wait_phase(sim, state, wait):
        """Actually integrate the 1 kHz standby interval as a phase.

        Standby connection is gca_ground (S0 closed, flying caps open).  The
        returned PhaseResult has its own E_bus, E_R/ground and state_end; the
        next cycle starts from state_end, so leakage is not counted twice.
        """
        if wait <= 0.0:
            return None
        topo = build_topology_rc(
            "gca_ground", sim.config, sim.mech.C_load(state.x))
        wcfg = replace(
            sim.config,
            elec_max_step=float(sim.config.wait_elec_max_step))
        return electrical_step(topo, state, wait, "finite_rc", config=wcfg)

    def _wait_energy(sim, state_in, wait_res):
        """Bus energy, dissipative leakage and stored-energy change in wait."""
        if wait_res is None:
            return {"E_bus": 0.0, "E_leak": 0.0, "dU_store": 0.0,
                    "status": "no_wait", "state_end": state_in}
        U0 = sim.stored_energy(state_in).total
        U1 = sim.stored_energy(wait_res.state_end).total
        return {
            "E_bus": float(wait_res.E_bus),
            "E_leak": float(wait_res.E_R_transfer + wait_res.E_ground_dump),
            "dU_store": float(U1 - U0),
            "status": wait_res.status,
            "state_end": wait_res.state_end,
        }

    def _hard_nonideal_topology2(phase, Cg, high, config):
        # high=None opens all three contacts for the isolated stop dwell.
        contacts = (("SB", "B", "HF", high is True),
                    ("SG", "HF", "G", high is True),
                    ("S0", "G", "L", high is False))
        caps, resistors, switches, parasitics = _switch_branches(
            phase, contacts, config)
        caps.insert(0, CapSpec("Cg", Cg, "G", "L"))
        _append_gca_parasitic(caps, parasitics, config)
        return Topology(
            phase=phase, caps=tuple(caps),
            sources=(SourceSpec("bus", config.V_bus, "B", "L"),),
            resistors=tuple(resistors), ground="L",
            switches=tuple(switches), parasitics=tuple(parasitics))

    def _hard_switch_nonideal(gca, V_bus, config, T_max, T_req=1e-3, *,
                             state_start=None):
        """Hard switch cycle with the same stop dwell and return as pseudo MNA.

        After the pull-in impact, open all contacts for the stop dwell. Then
        close S0, integrate at the stop until its contact force vanishes, and
        keep S0 closed during coupled return and standby.
        """
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        # The hard reference has no flying bank for spring-return collection.
        config = replace(config, return_mode="grounded")
        mna = _switch_uses_mna(config)
        forward_force = _phase_external_force(config, "pullin")
        return_force = _phase_external_force(config, "return")
        if not mna and (forward_force != 0.0 or return_force != 0.0):
            raise ValueError("loaded hard-switch reference requires switch MNA; "
                             "the q-DAE fallback retains its zero-load approximation")
        drv = AdiabaticDriverSim(
            gca=gca, V_bus=V_bus, mode="constant_voltage",
            Fext=forward_force if mna else 0.0, release_mode="zero_voltage")
        return_drv = drv
        if mna and return_force != forward_force:
            from copy import copy
            return_drv = copy(drv)
            return_drv.Fext = return_force
        start = State() if state_start is None else state_start
        C0 = float(drv.C_load(start.x))
        C1 = float(drv.C_load(gca.x_GCA))
        Csw = _switch_capacitance(config)
        Cpar = _gca_parasitic_capacitance(config)
        R = float(config.R_on_switch)
        phase_results = []

        def failed(status, pulled=False, phase=None):
            return {"status": status, "phases": [],
                    "phase_results": list(phase_results),
                    "initial_state": start,
                    "failure_phase": phase.phase if phase is not None else "",
                    "warnings": phase.warnings if phase is not None else (),
                    "T_active": 0.0, "T_wait": 0.0, "T_cycle": 0.0,
                    "E_hard": float("nan"), "E_hard_ideal": (C1 + Cpar) * V_bus ** 2,
                    "E_bus_run": float("nan"), "E_bus_wait": float("nan"),
                    "E_total": float("nan"), "E_leak_wait": float("nan"),
                    "E_S0_discharge_return": float("nan"),
                    "pull_event": bool(pulled), "return_event": False}

        h0 = _hard_nonideal_topology2("hard_charge", C0, True, config)
        t_ch = 10.0 * R * (C0 + Cpar + 2.0 * Csw)
        ch = _solve_switch_electrical(h0, start, t_ch, config)
        if mna:
            phase_results.append(replace(ch, phase="charge"))
        if ch.status != "completed":
            return failed(ch.status)

        hold = returning = pull = None
        pull_diag = {}
        if mna:
            pull = _solve_switch_mna_pullin(
                replace(h0, phase="pull_in"), ch, drv, T_max, config)
            phase_results.append(pull)
            if pull.status != "completed" or pull.event != "pulled_in":
                status = (pull.status if pull.status != "completed"
                          else "pullin_failed")
                return failed(status)
            st_dis = pull.state_end._replace(xdot=0.0)
            phase_results.append(PhaseResult(
                "impact_pullin", st_dis, "completed",
                E_impact=0.5 * gca.m_total * pull.state_end.xdot**2))
            xg, vg = pull.state_end.x, pull.state_end.xdot
            pulled = True
            t_pull = pull.duration
            E_pull = pull.E_bus
            E_R_pull = pull.E_R_transfer
            pull_diag = pull.motion_diagnostics
            W_es = pull_diag["W_es"]
            C_dis = float(drv.C_load(xg))
        else:
            # Original ideal constant-voltage pull-in for the q-DAE fallback.
            xg, vg, pulled, _sol, me = drv._mechanical_step(
                start.x, start.xdot, ch.state_end.q_g, T_max=T_max,
                mode="constant_voltage", compute_energy=True)
            if not pulled:
                return failed("pullin_failed")
            t_pull = float(me.get("t_end", 0.0))
            C_dis = C1
            qg_new = C_dis * V_bus
            st_dis = ch.state_end._replace(x=xg, xdot=0.0, q_g=qg_new)
            E_pull = V_bus * (qg_new - ch.state_end.q_g)
            E_R_pull = 0.0
            W_es = 0.5 * V_bus ** 2 * (C_dis - C0)

        l1 = _hard_nonideal_topology2("hard_discharge", C_dis, False, config)
        if mna:
            hold_topology = _hard_nonideal_topology2("hard_hold", C_dis, None, config)
            hold = _solve_switch_mna_at_stop(
                hold_topology, st_dis, _switch_hold_time(config), config, drv)
            phase_results.append(replace(hold, phase="hold"))
            if hold.status != "completed":
                return failed(hold.status, pulled=pulled, phase=hold)
            time_left = float(T_req) - t_ch - t_pull - hold.duration
            if time_left < 0.0:
                return failed("period_exceeded", pulled=pulled, phase=hold)
            dis = _solve_switch_mna_at_stop(
                l1, hold.state_end, time_left, config, return_drv, release_expected=True)
        else:
            t_dis = 10.0 * R * (C_dis + 2.0 * Csw)
            dis = _solve_switch_electrical(l1, st_dis, t_dis, config)
        if mna:
            phase_results.append(dis)
        if dis.status != "completed":
            return failed(dis.status, pulled=pulled, phase=dis)

        if mna:
            # The S0 connection and capacitor voltages are continuous at release.
            return_topology = _hard_nonideal_topology2("return", C_dis, False, config)
            returning = _solve_switch_mna_pullin(
                return_topology, dis, return_drv, config.T_return, config, direction="return")
            phase_results.append(returning)
            returned = returning.status == "completed" and returning.event == "returned"
            t_ret = returning.duration
            W_damp_return = returning.W_damp
            st_wait = (returning.state_end._replace(xdot=0.0)
                       if returned else returning.state_end)
            if returned:
                phase_results.append(PhaseResult(
                    "impact_return", st_wait, "completed",
                    E_impact=0.5 * gca.m_total * returning.state_end.xdot**2))
        else:
            _xr, _vr, returned, sol_r, re = drv._return_step(
                xg, T_max=T_max, compute_energy=True)
            t_ret = float(sol_r.t[-1]) if sol_r.t.size else 0.0
            W_damp_return = float(re.get("W_damp_return", 0.0))
            st_wait = dis.state_end._replace(x=0.0, xdot=0.0)

        t_hold = hold.duration if hold is not None else 0.0
        t_dis = dis.duration
        t_act = t_ch + t_pull + t_hold + t_dis + t_ret
        t_wait = max(0.0, float(T_req) - t_act) if returned or not mna else 0.0
        wait = None
        dU_store_wait = 0.0
        if t_wait > 0.0:
            C_wait = float(drv.C_load(st_wait.x)) if mna else C0
            l2 = _hard_nonideal_topology2("hard_wait", C_wait, False, config)
            wcfg = replace(
                config,
                elec_max_step=float(config.wait_elec_max_step))
            wait = _solve_switch_electrical(l2, st_wait, t_wait, wcfg)
            if mna:
                phase_results.append(replace(wait, phase="wait"))
            q_in = state_to_qdict(st_wait)
            q_end = state_to_qdict(wait.state_end)
            dU_store_wait = sum(
                0.5 * (q_end.get(c.name, 0.0) ** 2 - q_in.get(c.name, 0.0) ** 2)
                / c.C_value for c in l2.caps)
        E_bus_hold = hold.E_bus if hold is not None else 0.0
        E_bus_return = returning.E_bus if returning is not None else 0.0
        E_R_return = returning.E_R_transfer if returning is not None else 0.0
        s0_phases = (dis,) if returning is None else (dis, returning)
        s0_heat = _s0_discharge_return_heat(s0_phases)
        E_bus_run = float(ch.E_bus) + E_pull + E_bus_hold + float(dis.E_bus) + E_bus_return
        E_bus_wait = float(wait.E_bus) if wait is not None else 0.0
        E_leak_wait = (float(wait.E_R_transfer + wait.E_ground_dump)
                       if wait is not None else 0.0)
        phases = [
            ("charge", t_ch, float(ch.E_bus),
             float(ch.E_R_transfer + ch.E_ground_dump), 0.0),
            ("pull_in", t_pull, E_pull, E_R_pull, W_es),
        ]
        if hold is not None:
            phases.append(("hold", t_hold, E_bus_hold,
                           hold.E_R_transfer + hold.E_ground_dump, 0.0))
        phases.extend([
            ("discharge", t_dis, float(dis.E_bus),
             float(dis.E_R_transfer + dis.E_ground_dump), 0.0),
            ("return", t_ret, E_bus_return, E_R_return, W_damp_return),
            ("wait", t_wait,
             float(wait.E_bus) if wait is not None else 0.0,
             float(wait.E_R_transfer + wait.E_ground_dump)
             if wait is not None else 0.0, 0.0),
        ])
        W_mech = sum(em for _n, _t, _es, _er, em in phases)
        status = (wait.status if wait is not None else "completed")
        if not returned:
            status = (returning.status
                      if returning is not None and returning.status != "completed"
                      else "return_failed")
        elif mna and t_act > T_req:
            status = "period_exceeded"
        end = wait.state_end if wait is not None else st_wait
        V_g_after_wait = abs(end.q_g) / drv.C_load(end.x)
        V_g_after_return = (abs(returning.state_end.q_g) / drv.C_load(returning.state_end.x)
                            if returning is not None else float("nan"))
        if mna and status == "completed" and max(V_g_after_return, V_g_after_wait) > 1e-3 * abs(V_bus):
            status = "gca_ground_incomplete"
        E_impact = (0.5 * gca.m_total * (vg**2 + (returning.state_end.xdot**2 if returned else 0.0))
                    if returning is not None else 0.0)
        return {
            "W_es": W_es, "pullin_diagnostics": pull_diag,
            "hold_diagnostics": hold.motion_diagnostics if hold is not None else {},
            "ground_diagnostics": dis.motion_diagnostics,
            "return_diagnostics": returning.motion_diagnostics if returning is not None else {},
            **s0_heat,
            "T_hold": t_hold,
            "V_g_after_return": V_g_after_return, "V_g_after_wait": V_g_after_wait,
            "E_impact": E_impact,
            "W_damp": W_damp_return + (pull.W_damp if pull is not None else 0.0),
            "W_ext": (pull.W_ext + returning.W_ext
                      if pull is not None and returning is not None else 0.0),
            "status": status,
            "C0": C0, "C1": C1,
            "W_mech": W_mech,
            "E_hard": E_bus_run + E_bus_wait,
            "E_hard_ideal": (C1 + Cpar) * V_bus ** 2,
            "E_bus_run": E_bus_run, "E_bus_wait": E_bus_wait,
            "E_total": E_bus_run + E_bus_wait,
            "E_leak_wait": E_leak_wait, "dU_store_wait": dU_store_wait,
            "state_end": end,
            "T_active": t_act, "T_wait": t_wait,
            "T_cycle": t_act + t_wait,
            "phases": phases,
            "phase_results": phase_results,
            "initial_state": start,
            "state_before_wait": st_wait,
            "pull_event": bool(pulled), "return_event": bool(returned),
            "x_end": xg, "v_end": vg,
        }

    def _hard_switch_reference(gca, V_bus, R_on, T_max):
        """Hard-switch reference with the same GCA.

        Charge GCA at x=0, hold V_bus through pull-in, dump to ground, then
        return at zero voltage.  Source energy = C_load(x_GCA) V_bus^2.
        This is the same E_hard denominator used by assess().
        """
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        drv = AdiabaticDriverSim(
            gca=gca, V_bus=V_bus, mode="constant_voltage",
            release_mode="zero_voltage")
        C0 = float(drv.C_load(0.0))
        C1 = float(drv.C_load(gca.x_GCA))
        E_hard = C1 * V_bus ** 2
        t_charge = 10.0 * R_on * C0
        t_discharge = 10.0 * R_on * C1
        xg, vg, pulled, sol, me = drv._mechanical_step(
            0.0, 0.0, C0 * V_bus, T_max=T_max,
            mode="constant_voltage", compute_energy=True)
        t_pull = float(me.get("t_end", 0.0))
        xr, vr, returned, sol_ret, re = drv._return_step(
            xg, T_max=T_max, compute_energy=True)
        t_return = float(sol_ret.t[-1]) if sol_ret.t.size else 0.0
        t_active = t_charge + t_pull + t_discharge + t_return
        t_wait = max(0.0, 1e-3 - t_active)
        phases = [
            ("charge", t_charge, C0 * V_bus ** 2,
             0.5 * C0 * V_bus ** 2, 0.0),
            ("pull_in", t_pull, V_bus ** 2 * (C1 - C0),
             0.0, 0.5 * V_bus ** 2 * (C1 - C0)),
            ("discharge", t_discharge, 0.0,
             0.5 * C1 * V_bus ** 2, 0.0),
            ("return", t_return, 0.0, 0.0,
             float(re.get("W_damp_return", 0.0))),
            ("wait", t_wait, 0.0, 0.0, 0.0),
        ]
        return {
            "C0": C0, "C1": C1, "E_hard": E_hard,
            "E_bus_wait": 0.0, "E_leak_wait": 0.0, "dU_wait": 0.0,
            "T_active": t_active, "T_wait": t_wait,
            "T_cycle": t_active + t_wait,
            "phases": phases,
            "pull_event": bool(pulled),
            "return_event": bool(returned),
            "x_end": xg, "v_end": vg,
        }

    _HARD_NONIDEAL_CACHE: dict[tuple, dict] = {}

    def _hard_switch_nonideal_cached(gca, V_bus, config, T_max, T_req=1e-3):
        """Cache the hard baseline for this actuator, circuit and tolerances."""
        key = (
            id(gca), round(float(V_bus), 12),
            _switch_capacitance(config),
            _gca_parasitic_capacitance(config),
            round(float(config.R_on_switch), 12),
            round(float(config.R_off_switch), 12),
            config.switch_solver, config.switch_motion_method,
            ((_switch_hold_time(config), config.T_return,
              _phase_external_force(config, "pullin"),
              _phase_external_force(config, "return"))
             if _switch_uses_mna(config)
             else round(float(config.R_switch_cap_series), 12)),
            config.elec_rtol, config.elec_atol, config.elec_max_step,
            round(float(config.wait_elec_max_step), 18),
            round(float(T_max), 18), round(float(T_req), 18),
        )
        hit = _HARD_NONIDEAL_CACHE.get(key)
        if hit is not None:
            print(f"  [cache] hard nonideal reuse: "
                  f"CF={config.C1*1e12:.2f} pF V={V_bus:.3f} V", flush=True)
            return hit
        val = _hard_switch_nonideal(gca, V_bus, config, T_max, T_req)
        _HARD_NONIDEAL_CACHE[key] = val
        return val

    def _quick_cycle_energy(sim, res):
        """Energy/action summary without transfer_fraction or L2."""
        st0 = res.initial_state
        stf = res.phases[-1].state_end if res.wait_phase is not None else res.final_state
        E_src = sum(float(p.E_bus) for p in res.phases)
        E_loss = sum(float(p.E_R_transfer + p.E_ground_dump)
                     for p in res.phases)
        E_impact = sum(float(p.E_impact) for p in res.phases)
        W_damp = sum(float(p.W_damp) for p in res.phases)
        W_ext = sum(float(p.W_ext) for p in res.phases)
        U0 = sim.stored_energy(st0).total
        U1 = sim.stored_energy(stf).total
        E_hard = float(sim.mech.C_load(sim.gca.x_GCA)
                       * sim.config.V_bus ** 2)
        residual = E_src - (U1 - U0) - E_loss - E_impact - W_damp - W_ext
        scale = max(abs(E_src), E_hard, 1e-30)
        q_ref = max(abs(st0.q_1), abs(st0.q_2), abs(st0.q_3),
                    sim.config.C1 * sim.config.V_bus, 1e-30)
        q_drift = max(abs(stf.q_1 - st0.q_1),
                      abs(stf.q_2 - st0.q_2),
                      abs(stf.q_3 - st0.q_3)) / q_ref
        # A full cycle returns to x≈0; the action is complete when the
        # pull-in and return events both occurred, not when x is still x_GCA.
        action = bool(res.pulled_in and res.returned)
        W_mech = E_impact + W_damp + W_ext
        recovery_assessment = sim.assess_flyingcap_cycle(
            res, acceptance_mode="finite_transfer")
        return {
            "E_src": E_src, "E_loss": E_loss,
            "E_impact": E_impact, "W_damp": W_damp,
            "W_mech": W_mech,
            "E_hard": E_hard, "residual": residual,
            "residual_rel": abs(residual) / scale,
            "energy_valid": abs(residual) / scale < 1e-7,
            "q_drift": q_drift, "action": bool(action),
            "recovery_valid": recovery_assessment["recovery_valid"],
            "recovery_direction_ok": recovery_assessment["recovery_direction_ok"],
            "recovery_energy_ok": recovery_assessment["recovery_energy_ok"],
            "status": res.status,
        }

    def B1_baseline_check(n_cycles=2, *, dwell_tau=7.0):
        """22.2 V / 3x1 nF: pseudo-adiabatic vs hard-switch, same GCA.

        Reports:
          * startup timing/energy,
          * per-phase E_bus/E_R/time/event,
          * pull-in/return events,
          * per-cap cycle drift,
          * T_active, 1 kHz wait, standby leakage,
          * saving vs the same E_hard baseline.
        """
        from GCA import GCA
        gca = GCA("fawn.csv")
        CF = 1e-9
        sim = _switch_benchmark_sim(gca, CF, dwell_tau)
        cfg = sim.config
        V = cfg.V_bus
        T_req = 1e-3

        print("\n[B1 baseline: switch-level pseudo-adiabatic vs hard-switch]")
        print(f"  V={V} V, C1=C2=C3={CF*1e9:.3f} nF, "
              f"R_on={cfg.R_on_switch:.0f} ohm, R_off={cfg.R_off_switch:.0e} ohm")
        print(f"  C_sw={_switch_capacitance(cfg)*1e12:.2f} pF per switch, "
              f"t_on={cfg.t_on*1e6:.2f} us, solver={cfg.switch_solver}")
        st0 = sim.startup()
        state = st0.state_end
        state_before_cycles = state
        print(f"  startup: status={st0.status}, "
              f"T={st0.duration*1e6:.2f} us, E_bus={st0.E_bus:+.4e} J")

        cycles = []
        for i in range(n_cycles):
            fly_start = _flying_energy(sim, state)
            res = sim.run_cycle_flyingcap3(state, period=T_req)
            a = _quick_cycle_energy(sim, res)
            before_wait = res.phases[-1].state_end
            fly_run = _flying_energy(sim, before_wait)
            t_act = sum(float(p.duration) for p in res.phases)
            wr = res.wait_phase
            wait_t = wr.duration if wr is not None else 0.0
            w = _wait_energy(sim, before_wait, wr)
            fly_end = _flying_energy(sim, w["state_end"])
            cycles.append((res, a, t_act, wait_t, wr, w,
                           fly_run - fly_start, fly_end - fly_start))
            state = w["state_end"]
            if res.status != "cycle_complete_unassessed":
                print(f"  STOP cycle {i+1}: {res.status}")
                break

        if not cycles:
            print("  no completed cycle")
            return None
        res, a, T_active, T_wait, wr, w, dU_fly_run, dU_fly_slot = cycles[-1]
        T_active_max = max(c[2] for c in cycles)
        E_bus_wait = float(w["E_bus"])
        E_leak = float(w["E_leak"])
        dU_wait = float(w["dU_store"])
        E_bus_net = float(a["E_src"]) + E_bus_wait
        U_start = sim.stored_energy(res.initial_state).total
        E_run_consumed = float(a["E_src"]) - (sim.stored_energy(res.phases[-1].state_end).total
                                              - U_start)
        dU_store = sim.stored_energy(w["state_end"]).total - U_start
        E_pseudo = E_bus_net - dU_store
        W_es_pseudo = _outbound_electrostatic_work(res)
        eta_es_pseudo = (W_es_pseudo / E_bus_net
                         if E_bus_net > 0 else float("nan"))
        hard = _run_hard_benchmark(sim, T_req, len(cycles))[-1]
        E_hard = float(hard["E_hard"])
        E_hard_ideal = float(hard.get("E_hard_ideal", E_hard))
        E_hard_total = E_hard
        W_es_hard = float(hard.get("W_es", 0.0))
        eta_es_hard = (W_es_hard / E_hard_total
                       if E_hard_total > 0 else float("nan"))
        hard_ok = (hard["status"] == "completed"
                   and hard["pull_event"] and hard["return_event"]
                   and hard["T_active"] <= T_req and E_hard_total > 0.0)
        saving_fair = (100.0 * (1.0 - E_bus_net / E_hard_total)
                       if hard_ok and a["action"] and a["recovery_valid"] and T_active <= T_req
                       else float("nan"))
        saving_raw = (100.0 * (1.0 - E_run_consumed / E_hard_ideal)
                      if E_hard_ideal > 0 and a["recovery_valid"] else float("nan"))
        residual_total = (float(a["residual"])
                          + E_bus_wait - dU_wait - E_leak)
        scale_total = max(abs(E_bus_net), E_hard_total, 1e-30)
        residual_rel_total = abs(residual_total) / scale_total

        print(f"\n  pseudo cycle {len(cycles)}:")
        print(f"    status={res.status}  action={a['action']}  "
              f"one_cycle_q_drift={a['q_drift']:.2e}")
        print(f"    T_active={T_active*1e6:.2f} us  "
              f"T_wait={T_wait*1e6:.2f} us  "
              f"T_sum={(T_active+T_wait)*1e6:.2f} us  "
              f"T_active_max={T_active_max*1e6:.2f} us")
        print(f"    E_src_run={a['E_src']:+.6e} J  "
              f"E_bus_wait={E_bus_wait:+.6e} J")
        print(f"    E_leak_wait={E_leak:+.6e} J  "
              f"dU_store_wait={dU_wait:+.6e} J")
        print(f"    E_bus_net={E_bus_net:+.6e} J  dU_fly_end-start={dU_fly_slot:+.6e} J")
        print(f"    E_consumed=E_bus_net-dU_store={E_pseudo:+.6e} J")
        print(f"    W_es=0.5∫Vg²dCg={W_es_pseudo:+.6e} J  "
              f"eta_es={eta_es_pseudo:.3%}")
        print(f"    E_hard_nonideal={E_hard:+.6e} J  "
              f"E_hard_ideal={E_hard_ideal:+.6e} J  "
              f"W_es_hard={W_es_hard:+.6e} J  "
              f"eta_es_hard={eta_es_hard:.3%}")
        print(f"    saving_raw={saving_raw:+.3f}%  saving_fair={saving_fair:+.3f}%")
        print(f"    residual_rel_run={a['residual_rel']:.2e}  "
              f"residual_rel_total={residual_rel_total:.2e}  "
              f"wait_status={w['status']}")
        print(f"\n  per-phase (last cycle):")
        print(f"    {'phase':20s} {'status':12s} {'T(us)':>9s} "
              f"{'E_bus':>12s} {'E_R':>12s} {'E_ground':>12s} "
              f"{'q1':>11s} {'event':>10s}")
        for p in res.phases:
            print(f"    {p.phase:20s} {p.status:12s} "
                  f"{p.duration*1e6:9.2f} {p.E_bus:12.4e} "
                  f"{p.E_R_transfer:12.4e} {p.E_ground_dump:12.4e} "
                  f"{p.state_end.q_1:11.4e} {str(p.event):>10s}")
        if wr is not None:
            print(f"    {'wait':20s} {wr.status:12s} "
                  f"{T_wait*1e6:9.2f} {wr.E_bus:12.4e} "
                  f"{wr.E_R_transfer+wr.E_ground_dump:12.4e} "
                  f"{0.0:12.4e} {wr.state_end.q_1:11.4e} {'':>10s}")
        pull = next((p for p in res.phases if p.phase == "pull_in"), None)
        ret = next((p for p in res.phases if p.phase == "return"), None)
        print(f"    pull_in: event={getattr(pull, 'event', None)}, "
              f"T={getattr(pull, 'duration', 0.0)*1e6:.2f} us")
        print(f"    return : event={getattr(ret, 'event', None)}, "
              f"T={getattr(ret, 'duration', 0.0)*1e6:.2f} us")

        q0 = state_before_cycles
        qf = state
        print(f"\n  capacitor cycle drift (first cycle start -> last cycle end):")
        for name, qa, qb in (
                ("C1", q0.q_1, qf.q_1),
                ("C2", q0.q_2, qf.q_2),
                ("C3", q0.q_3, qf.q_3)):
            rel = abs(qb - qa) / max(abs(qa), 1e-30)
            print(f"    {name}: q_start={qa:+.4e}  q_end={qb:+.4e}  "
                  f"delta={qb-qa:+.3e}  rel={rel:.2e}")

        print(f"\n  hard-switch reference:")
        print(f"    E_hard_nonideal={hard['E_hard']:+.6e} J  "
              f"E_hard_ideal={hard['E_hard_ideal']:+.6e} J")
        print(f"    E_bus_run={hard['E_bus_run']:+.6e} J  "
              f"E_bus_wait={hard['E_bus_wait']:+.6e} J")
        print(f"    T_active={hard['T_active']*1e6:.2f} us  "
              f"T_wait={hard['T_wait']*1e6:.2f} us  "
              f"T_sum={hard['T_cycle']*1e6:.2f} us")
        print(f"    E_leak_wait={hard.get('E_leak_wait', float('nan')):+.6e} J  "
              f"dU_store_wait={hard.get('dU_store_wait', float('nan')):+.6e} J")
        print(f"    Switches SB/SG/S0 use the same R_on/R_off and C_sw.")
        print(f"    status={hard['status']}  "
              f"pull_event={hard['pull_event']}  return_event={hard['return_event']}")
        print(f"    {'phase':12s} {'T(us)':>9s} {'E_src':>12s} "
              f"{'E_R':>12s} {'E_mech':>12s}")
        for name, t, es, er, em in hard["phases"]:
            print(f"    {name:12s} {t*1e6:9.2f} {es:12.4e} "
                  f"{er:12.4e} {em:12.4e}")
        print(f"\n  comparison basis: same GCA, stroke, load, V_bus, 1 kHz; "
              f"fair denominator = nonideal hard E_bus_run+E_bus_wait.")
        return {"pseudo": dict(T_active=T_active, T_wait=T_wait,
                               E_src=a["E_src"], E_bus_wait=E_bus_wait,
                               E_leak=E_leak, dU_wait=dU_wait,
                               E_cycle=E_bus_net, E_consumed=E_pseudo,
                               saving_fair=saving_fair,
                               W_es=W_es_pseudo, eta_es=eta_es_pseudo,
                               residual_rel=residual_rel_total,
                               classification=a["status"]),
                "hard": hard}

    def B2_equal_cap_sweep(n_cycles=1, t_on_us=None, write_csv=True,
                           topology_model="legacy", quick=True):
        """Equal-cap coarse sweep.

        Default is the fast legacy topology (ideal series R) for trend finding.
        Pass topology_model="switches" for the parameterized switch-level
        circuit (R_on=1k, R_off=1G, C_sw=5% C_F); that path is much slower.

        quick=True (default): 6 C_F points, 6 voltages, 3 t_on values,
        n_cycles=1, MockMechFromGCA mechanics, coarser max_step.  This is a
        trend scan, not a final accuracy scan.  quick=False restores the full
        15 C_F x 8-12 V x 10 t_on grid with the real AdiabaticDriverSim.

        C1=C2=C3=CF, CF=100 pF..5 nF (15 log points).
        V from 1.0..1.5 V_PI (8-12 points), plus 22.2 V, denser near V_PI.
        One global t_on candidate set (absolute values) for every (CF,V).

        Feasibility and steady state are separate:
          feasible: action complete, cycle not timed out, energy closure valid;
          steady  : feasible + last-cycle flying-cap drift < 1e-6.
        A point may be feasible but not steady; it still has E100 if n_cycles>=100.
        """
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        import csv
        import sys

        gca = GCA("fawn.csv")
        drv0 = AdiabaticDriverSim(
            gca=gca, V_bus=22.2, mode="constant_voltage",
            release_mode="zero_voltage")
        Vpi = _vpullin_voltage(gca, drv0)
        if quick:
            cfs = np.geomspace(100e-12, 5e-9, 6)
            vals = sorted(set([round(float(v), 6) for v in
                               list(np.linspace(1.0, 1.5, 5) * Vpi)
                               + [22.2]]))
            if t_on_us is None:
                t_on_us = [0.5, 2.0, 10.0]
        else:
            cfs = np.geomspace(100e-12, 5e-9, 15)
            vals = list(np.linspace(1.0, 1.5, 9) * Vpi)
            vals += [1.005 * Vpi, 1.01 * Vpi, 1.02 * Vpi, 1.05 * Vpi]
            vals.append(22.2)
            vals = sorted(set(round(float(v), 6) for v in vals
                              if v >= Vpi * 0.999))
            if 22.2 not in vals:
                vals.append(22.2)
            vals = sorted(set(vals))
            if len(vals) > 12:
                vals = sorted(set(vals[:11] + [22.2]))
            if t_on_us is None:
                t_on_us = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0,
                           5.0, 10.0, 20.0, 50.0]
        T_req = 1e-3

        print(f"\n[B2 equal-cap coarse sweep: topology={topology_model}, "
              f"quick={quick}]")
        print(f"  V_PI={Vpi:.3f} V; {len(vals)} voltages: "
              f"{', '.join(f'{v:.2f}' for v in vals)}")
        print(f"  C_F: {len(cfs)} log points {cfs[0]*1e12:.1f}..{cfs[-1]*1e12:.1f} pF")
        print(f"  t_on candidates (us): {t_on_us}")
        n_points = len(cfs) * len(vals) * len(t_on_us)
        print(f"  n_cycles={n_cycles}; mechanics="
              f"{'MockMechFromGCA' if quick else 'AdiabaticDriverSim'}; "
              f"1 kHz limit T_active<=1 ms; cold start separate")
        print(f"  total operating points = {n_points}; "
              f"each point is startup + {n_cycles} full cycles")
        print(f"  printing every point so the first result is visible immediately")

        rows = []
        for cf in cfs:
            tau_pre3 = 3010.0 * (cf / 3.0)
            for V in vals:
                for ton in t_on_us:
                    print(f"  [point] CF={cf*1e12:8.3f} pF  V={V:7.3f} V  "
                          f"t_on={ton:8.3f} us", flush=True)
                    t_on = float(ton) * 1e-6
                    if quick:
                        # Coarse trend only: deliberately larger step.
                        step = min(tau_pre3 / 2.0, 1e-5,
                                   max(t_on / 2.0, 1e-9))
                    else:
                        step = min(tau_pre3 / 20.0, 1e-6,
                                   t_on / 10.0 if t_on > 0 else 1e-6)
                    cfg = _common_cfg(
                        V_bus=float(V), C1=cf, C2=cf, C3=cf,
                        t_on=t_on, elec_max_step=step,
                        topology_model=topology_model,
                        electrical_model="finite_rc")
                    drv = AdiabaticDriverSim(
                        gca=gca, V_bus=float(V),
                        mode="constant_voltage",
                        release_mode="zero_voltage")
                    mech = (MockMechFromGCA(gca, drv, b_scale=0.2,
                                            V_bus=float(V))
                            if quick else drv)
                    sim = ThreeStageSim(gca=gca, config=cfg, mech=mech)
                    row = dict(
                        C_F=cf, V=float(V), V_over_Vpi=float(V) / Vpi,
                        t_on_us=float(ton), feasible=False, steady=False,
                        status="startup_failed", classification="",
                        T_active=float("nan"), T_wait=float("nan"),
                        E_src=float("nan"), E_bus_wait=float("nan"),
                        E_leak=float("nan"), dU_wait=float("nan"),
                        dU_fly=float("nan"),
                        E_cycle=float("nan"), E_hard=float("nan"),
                        saving=float("nan"), residual_rel=float("nan"),
                        q_drift=float("nan"), startup_T=float("nan"),
                        startup_E=float("nan"), E100=float("nan"),
                        action=False)
                    try:
                        st = sim.startup()
                        state = st.state_end
                        row["startup_T"] = float(st.duration)
                        row["startup_E"] = float(st.E_bus)
                        if st.status != "completed":
                            row["status"] = f"startup:{st.status}"
                            rows.append(row)
                            continue
                        q_hist = []
                        e_hist = []
                        t_hist = []
                        last_a = None
                        last_res = None
                        last_w = None
                        last_wait_t = 0.0
                        for _ in range(int(n_cycles)):
                            fly_start = _flying_energy(sim, state)
                            res = sim.run_cycle_flyingcap3(
                                state, mechanics="full")
                            last_res = res
                            t_act = sum(float(p.duration)
                                        for p in res.phases)
                            wait_t = max(0.0, T_req - t_act)
                            wr = _run_wait_phase(
                                sim, res.final_state, wait_t)
                            w = _wait_energy(sim, res.final_state, wr)
                            if wr is not None:
                                res.wait_phase = replace(wr, phase="wait")
                            state = w["state_end"]
                            dU_fly = (_flying_energy(sim, state) - fly_start)
                            q_hist.append((state.q_1, state.q_2, state.q_3))
                            t_hist.append(t_act)
                            last_w = w
                            last_wait_t = wait_t
                            if res.status != "cycle_complete_unassessed":
                                break
                            a = _quick_cycle_energy(sim, res)
                            last_a = a
                            e_hist.append(float(a["E_src"])
                                          + float(w["E_bus"]) - dU_fly)
                        if last_res is None:
                            rows.append(row)
                            continue
                        row["status"] = last_res.status
                        if last_a is None:
                            rows.append(row)
                            continue
                        row["classification"] = str(last_a.get("status", ""))
                        row["residual_rel"] = float(last_a.get("residual_rel", np.nan))
                        T_active = max(t_hist) if t_hist else float("inf")
                        row["T_active"] = T_active
                        row["T_wait"] = last_wait_t
                        row["E_src"] = float(last_a["E_src"])
                        row["E_bus_wait"] = float(last_w["E_bus"])
                        row["E_leak"] = float(last_w["E_leak"])
                        row["dU_wait"] = float(last_w["dU_store"])
                        row["dU_fly"] = float(dU_fly)
                        row["E_hard"] = float(last_a["E_hard"])
                        row["action"] = bool(last_a["action"])
                        row["recovery_valid"] = bool(last_a["recovery_valid"])
                        if len(q_hist) >= 2:
                            qa = q_hist[-2]; qb = q_hist[-1]
                            row["q_drift"] = max(
                                abs(b - a) / max(abs(a), 1e-30)
                                for a, b in zip(qa, qb))
                        row["E_cycle"] = (row["E_src"] + row["E_bus_wait"]
                                          - row["dU_fly"])
                        residual_total = (
                            float(last_a.get("residual", 0.0))
                            + row["E_bus_wait"] - row["dU_wait"]
                            - row["E_leak"])
                        scale_total = max(abs(row["E_src"])
                                          + abs(row["E_bus_wait"]),
                                          row["E_hard"], 1e-30)
                        row["residual_rel"] = abs(residual_total) / scale_total
                        energy_valid_total = (
                            row["residual_rel"] < 1e-7
                            and last_w["status"] == "completed")
                        Ehard = row["E_hard"]
                        if np.isfinite(Ehard) and Ehard > 0 and row["recovery_valid"]:
                            row["saving"] = 100.0 * (
                                1.0 - row["E_cycle"] / Ehard)
                        row["feasible"] = bool(
                            row["status"] == "cycle_complete_unassessed"
                            and energy_valid_total
                            and row["recovery_valid"]
                            and row["action"]
                            and T_active <= T_req)
                        row["steady"] = bool(
                            row["feasible"]
                            and np.isfinite(row["q_drift"])
                            and row["q_drift"] < 1e-6)
                        if len(e_hist) >= 100:
                            row["E100"] = float(np.mean(e_hist[-100:]))
                        rows.append(row)
                    except Exception as exc:
                        row["status"] = f"exception:{type(exc).__name__}"
                        rows.append(row)
            print(f"  CF={cf*1e12:7.2f} pF: "
                  f"{sum(1 for r in rows if r['C_F']==cf and r['feasible'])}"
                  f"/{len(vals)*len(t_on_us)} feasible")
            sys.stdout.flush()

        # ---- per-voltage summary ----
        print("\n  per-voltage summary (steady points first, else feasible):")
        print(f"  {'V':>7s} {'V/Vpi':>6s} {'#feas':>6s} {'#steady':>7s} "
              f"{'CF_best(pF)':>11s} {'ton(us)':>8s} {'E(nJ)':>9s} "
              f"{'saving%':>8s} {'Tact(us)':>9s} {'CF_feasible(pF)':>18s} "
              f"{'plateau':>9s}")
        for V in vals:
            cand = [r for r in rows if r["V"] == V and r["feasible"]]
            steady = [r for r in cand if r["steady"]]
            pool = steady if steady else cand
            if not pool:
                print(f"  {V:7.2f} {V/Vpi:6.3f} {0:6d} {0:7d} "
                      f"{'--':>11s} {'--':>8s} {'--':>9s} {'--':>8s} "
                      f"{'--':>9s} {'--':>9s}")
                continue
            best = min(pool, key=lambda r: r["E_cycle"])
            ec = [r["E_cycle"] for r in steady] if steady else []
            plateau = "n/a"
            if len(ec) >= 2 and min(ec) > 0:
                spread = (max(ec) - min(ec)) / min(ec)
                plateau = f"{spread*100:.1f}%"
            cf_lo = min(r["C_F"] for r in cand) * 1e12
            cf_hi = max(r["C_F"] for r in cand) * 1e12
            print(f"  {V:7.2f} {V/Vpi:6.3f} {len(cand):6d} "
                  f"{len(steady):7d} {best['C_F']*1e12:11.2f} "
                  f"{best['t_on_us']:8.2f} {best['E_cycle']*1e9:9.2f} "
                  f"{best['saving']:8.2f} {best['T_active']*1e6:9.2f} "
                  f"{cf_lo:8.1f}-{cf_hi:<8.1f} {plateau:>9s}")

        # ---- low-startup-cost feasible candidates ----
        ok = [r for r in rows if r["feasible"]]
        ok.sort(key=lambda r: r["startup_E"])
        print("\n  low-startup-cost feasible candidates (top 10):")
        print(f"  {'CF(pF)':>8s} {'V':>7s} {'ton(us)':>8s} "
              f"{'startup_nJ':>11s} {'E_cycle_nJ':>11s} {'steady':>7s}")
        for r in ok[:10]:
            print(f"  {r['C_F']*1e12:8.2f} {r['V']:7.2f} "
                  f"{r['t_on_us']:8.2f} {r['startup_E']*1e9:11.3f} "
                  f"{r['E_cycle']*1e9:11.3f} {str(r['steady']):>7s}")

        if write_csv:
            path = "equal_cap_sweep.csv"
            fields = list(rows[0].keys()) if rows else []
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            print(f"\n  wrote {path} ({len(rows)} rows)")
        return rows

    def _switch_benchmark_sim(gca, cf, dwell_tau, *, V_bus=22.2,
                              precharge_times=None, hold_time=None, config_overrides=None):
        """Build an equal-capacitor switch-MNA benchmark case."""
        if not np.isfinite(V_bus) or V_bus <= 0.0:
            raise ValueError("V_bus must be positive and finite")
        if not np.isfinite(cf) or cf <= 0.0:
            raise ValueError("C_F must be positive and finite")
        if not np.isfinite(dwell_tau) or dwell_tau <= 0.0:
            raise ValueError("dwell_tau must be positive and finite")
        cfg = _common_cfg(
            V_bus=V_bus, C1=cf, C2=cf, C3=cf, C_switch=100e-15,
            include_reset=False, hold_parallel_in_idle=True,
            topology_model="switches", switch_solver="mna", coupled_pullin=True)
        # S5, S6 and SB charge the series stack. The switch netlist has no
        # separate R_bus branch. This RC estimate sets a dwell, not a
        # transfer-completion criterion for every phase.
        tau_stack = 3.0 * cfg.R_on_switch * (cf / 3.0)
        cfg = replace(cfg, t_on=dwell_tau * tau_stack,
                      elec_max_step=min(tau_stack / 20.0, 1e-6))
        if config_overrides:
            cfg = replace(cfg, **config_overrides)
        if precharge_times is not None:
            if len(precharge_times) != 3:
                raise ValueError("precharge_times must contain t1, t2 and t3")
            cfg = replace(cfg, **dict(zip(
                ("t_precharge_1", "t_precharge_2", "t_precharge_3"), precharge_times)))
        if hold_time is not None:
            cfg = replace(cfg, isolated_hold_time=hold_time)
        for phase in ("precharge_1", "precharge_2", "precharge_3"):
            _precharge_duration(cfg, phase)
        _switch_hold_time(cfg)
        return ThreeStageSim(gca, cfg)

    def _benchmark_slot_eligible(slot):
        residual = slot.get("residual_rel", float("nan"))
        return (slot.get("status") == "completed" and np.isfinite(residual)
                and abs(residual) < 1e-7)

    def _benchmark_tail(slots):
        """Check a window of five consecutive closed, periodic slots."""
        tail = slots[-5:]
        energy = np.array([slot["E_bus"] for slot in tail])
        spread = (float(np.ptp(energy) / max(abs(np.mean(energy)), 1e-30))
                  if len(tail) >= 2 else float("nan"))
        stable = (len(tail) == 5
                  and all(_benchmark_slot_eligible(slot)
                          and slot["q_drift"] < 1e-6 for slot in tail)
                  and spread < 1e-6)
        return bool(stable), spread

    def _outbound_electrostatic_work(result):
        names = ("pull_in",)
        if result.pullin_mode in ("isolated_mna", "coupled_mna"):
            names += ("precharge_1", "precharge_2", "precharge_3", "isolated_pull_in")
        return sum(p.motion_diagnostics.get("W_es", 0.0)
                   for p in result.phases if p.phase in names)

    def _progress_iter(total, desc):
        """Optional tqdm progress; enabled only by P3_PROGRESS=1."""
        import os
        if os.environ.get("P3_PROGRESS", "0") != "1":
            return range(total)
        try:
            from tqdm import tqdm
        except ImportError:
            print("tqdm not installed; progress disabled")
            return range(total)
        return tqdm(range(total), desc=desc, unit="cycle",
                    dynamic_ncols=True, mininterval=1.0, leave=True)

    def _run_pseudo_benchmark(sim, T_req, n_cycles, *, stop_on_steady=False,
                              pullin_mode="isolated_mna", recovery_mode=None):
        """Start from zero once, then propagate each completed 1 kHz slot."""
        if n_cycles < 1:
            raise ValueError("n_cycles must be positive")
        startup = sim.startup()
        state = startup.state_end
        slots = []
        if startup.status != "completed":
            return startup, slots

        for _ in _progress_iter(
                n_cycles, f"pseudo {sim.config.C1*1e12:g} pF"):
            result = sim.run_cycle_flyingcap3(
                state, pullin_mode=pullin_mode, period=T_req,
                recovery_mode=recovery_mode)
            T_active = sum(p.duration for p in result.phases)
            status = result.status
            wait = result.wait_phase
            T_wait = wait.duration if wait is not None else 0.0
            if status == "cycle_complete_unassessed":
                status = "completed"

            assessment = sim.assess_flyingcap_cycle(
                result, acceptance_mode="finite_transfer", energy_rel_tol=1e-7)
            if status == "completed" and not assessment["base_valid"]:
                status = assessment["classification"]
            if status == "completed" and not assessment["layer_2_gca_phys_ok"]:
                status = "gca_ground_incomplete"
            before_wait = (result.phases[-1].state_end if wait is not None
                           else result.final_state)
            w = _wait_energy(sim, before_wait, wait)
            state = result.final_state
            slots.append(dict(
                status=status, result=result, E_bus=assessment["E_src_total"],
                rank_eligible=assessment["rank_eligible"],
                recovery_valid=assessment["recovery_valid"],
                E_consumed=assessment["E_eq"],
                dU_fly=_flying_energy(sim, state)
                - _flying_energy(sim, result.initial_state),
                dU_store=assessment["delta_U_store"],
                U_end=assessment["U_stored_end"],
                q_drift=result.cycle_diagnostics.get(
                    "periodic_charge_drift", assessment["drift_norm"]),
                residual_rel=assessment["residual_rel"],
                T_active=T_active, T_wait=T_wait, wait=w,
                W_es=_outbound_electrostatic_work(result)))
            if status != "completed":
                break
            if stop_on_steady and _benchmark_tail(slots)[0]:
                break
        return startup, slots

    def _run_hard_benchmark(sim, T_req, n_cycles):
        """Run the same period on the hard driver, carrying its capacitor state."""
        cfg = sim.config
        slots = []
        state = State()
        for _ in _progress_iter(
                n_cycles, f"hard {cfg.C1*1e12:g} pF"):
            hard = _hard_switch_nonideal(
                sim.gca, cfg.V_bus, cfg, cfg.T_pullin, T_req, state_start=state)
            status = hard["status"]
            if status == "completed" and hard["T_active"] > T_req:
                status = "period_exceeded"
            if status != "completed":
                slots.append(dict(hard, status=status))
                break
            after = hard["state_end"]
            before_q, after_q = state_to_qdict(state), state_to_qdict(after)
            caps = dict(after.C_extra)
            caps["Cg"] = sim.mech.C_load(after.x)
            drift = max(abs(after_q[name] - before_q.get(name, 0.0))
                        / max(C * abs(cfg.V_bus), 1e-30)
                        for name, C in caps.items())
            dU = sim.stored_energy(after).total - sim.stored_energy(state).total
            E_R = sum(phase[3] for phase in hard["phases"])
            residual = (hard["E_hard"] - dU - E_R - hard["E_impact"]
                        - hard["W_damp"] - hard["W_ext"])
            scale = max(abs(hard["E_hard"]), hard["E_hard_ideal"], 1e-30)
            slots.append(dict(hard, E_bus=hard["E_hard"],
                              E_consumed=hard["E_hard"] - dU, q_drift=drift,
                              residual_rel=abs(residual) / scale))
            state = after
        return slots

    def _benchmark_stroke_diagnostics(sim, startup, result):
        """Compute stroke and event time from the observed trajectory."""
        highest_x = startup.state_end.x
        elapsed = 0.0
        first_stop = None
        details = {}
        isolated_charge = {}
        if result is not None:
            details = result.cycle_diagnostics
            highest_x = result.initial_state.x
            for phase in result.phases:
                elapsed += float(phase.duration)
                highest_x = max(highest_x, phase.state_end.x)
                if phase.phase == "isolated_pull_in":
                    isolated_charge = phase.motion_diagnostics
                if phase.motion_trace is not None:
                    _, displacement, _ = phase.motion_trace
                    if len(displacement):
                        highest_x = max(highest_x, float(np.max(displacement)))
                if first_stop is None and phase.event == "pulled_in":
                    first_stop = elapsed
            first_stop = details.get("first_stop_time", first_stop)

        precharge_hit = bool(details.get("precharge_hit_stop", False))
        precharge_first = details.get("precharge_first_hit_time")
        recovery_charge = details.get("recovery_charge_to_flying", {})
        recovery_energy = details.get("recovery_flying_energy_change", {})
        nan = float("nan")
        return dict(
            **_load_reference_fields(sim.gca, sim.mech, sim.config),
            x_max_um=highest_x * 1e6, stroke_target_um=sim.gca.x_GCA * 1e6,
            t_reach_us=first_stop * 1e6 if first_stop is not None else float("nan"),
            t_elapsed_us=elapsed * 1e6,
            precharge_end_x_um=details.get("precharge_end_x", float("nan")) * 1e6,
            precharge_end_xdot=details.get("precharge_end_xdot", float("nan")),
            precharge_hit_stop=precharge_hit,
            precharge_at_stop=details.get("precharge_at_stop"),
            isolated_travel_um=details.get("isolated_travel", nan) * 1e6,
            isolated_duration_us=details.get("isolated_duration", nan) * 1e6,
            isolated_travel_fraction=details.get("isolated_travel_fraction", nan),
            isolated_q_g_start_pC=isolated_charge.get("q_g_start", nan) * 1e12,
            isolated_q_g_end_pC=isolated_charge.get("q_g_end", nan) * 1e12,
            isolated_Q_G_start_pC=isolated_charge.get("Q_G_start", nan) * 1e12,
            isolated_Q_G_end_pC=isolated_charge.get("Q_G_end", nan) * 1e12,
            isolated_Q_G_net_pC=isolated_charge.get("Q_G_delta", nan) * 1e12,
            recovery_1_charge_to_flying=recovery_charge.get("recovery_1", nan),
            recovery_2_charge_to_flying=recovery_charge.get("recovery_2", nan),
            recovery_charge_net=details.get("recovery_charge_net", nan),
            recovery_1_flying_energy_change=recovery_energy.get("recovery_1", nan),
            recovery_2_flying_energy_change=recovery_energy.get("recovery_2", nan),
            recovery_flying_energy_net=details.get("recovery_flying_energy_net", nan),
            recovery_direction_ok=details.get("recovery_direction_ok"),
            recovery_energy_ok=details.get("recovery_energy_ok"),
            recovery_phase_energy_ok=details.get("recovery_phase_energy_ok"),
            precharge_first_hit_us=(precharge_first * 1e6
                                    if precharge_hit and precharge_first is not None
                                    else float("nan")),
        )

    def _print_benchmark_failure(row):
        detail = row["diagnostic"]
        reason = ("recovery_invalid" if row["feasible"] and not row["rank_eligible"]
                  else row["status"])
        if (detail and detail != reason
                and not detail.startswith("switch MNA: charge-conserving entry")):
            reason += f" ({detail})"
        phase = f"{row['failure_phase']} " if row["failure_phase"] else ""
        reached = (f"{row['t_reach_us']:.2f} us" if np.isfinite(row["t_reach_us"])
                   else "not reached")
        print(f"    {phase}{reason}")
        print(f"    x_max={row['x_max_um']:.3f} / {row['stroke_target_um']:.3f} um, "
              f"first stop={reached}, elapsed={row['t_elapsed_us']:.2f} us "
              f"of 1000 us; hard baseline={row['hard_status']}")
        if reason == "recovery_invalid":
            print(f"    SG charge by stage="
                  f"{row['recovery_1_charge_to_flying']*1e12:+.3f}/"
                  f"{row['recovery_2_charge_to_flying']*1e12:+.3f} pC, "
                  f"flying-cap storage change={row['recovery_flying_energy_net']*1e9:+.5f} nJ")

    def _benchmark_row(sim, startup, slots, hard_slots):
        cfg = sim.config
        nan = float("nan")
        last = slots[-1] if slots else None
        result = last["result"] if last is not None else None
        valid = [slot for slot in slots if _benchmark_slot_eligible(slot)]
        hard_valid = [slot for slot in hard_slots if _benchmark_slot_eligible(slot)]
        hard = hard_slots[-1]
        feasible = bool(valid and len(valid) == len(slots)
                        and hard_valid and len(hard_valid) == len(hard_slots))
        rank_eligible = feasible and all(s["rank_eligible"] for s in valid[-5:])
        rank_eligible_100 = (feasible and min(len(valid), len(hard_valid)) >= 100
                             and all(s["rank_eligible"] for s in valid[:100]))
        pseudo_steady, spread = _benchmark_tail(valid)
        hard_steady, _ = _benchmark_tail(hard_valid)
        steady = feasible and pseudo_steady and hard_steady
        E_bus_ss = float(np.mean([s["E_bus"] for s in valid[-5:]])) if steady else nan
        E_cons_ss = (float(np.mean([s["E_consumed"] for s in valid[-5:]]))
                     if steady else nan)
        E_hard = (float(np.mean([s["E_bus"] for s in hard_valid[-5:]]))
                  if hard_steady else nan)
        E_hard_cons = (float(np.mean([s["E_consumed"] for s in hard_valid[-5:]]))
                       if hard_steady else nan)
        E100_bus = (startup.E_bus + sum(s["E_bus"] for s in valid[:100])
                    if len(valid) >= 100 else nan)
        E100_consumed = (E100_bus - valid[99]["U_end"] if len(valid) >= 100 else nan)
        E100_hard = (sum(s["E_bus"] for s in hard_valid[:100])
                     if len(hard_valid) >= 100 else nan)

        w = last["wait"] if last is not None else {}
        last_failed = (next((p for p in result.phases if p.status != "completed"), None)
                       if result is not None else None)
        if result is not None and last_failed is None and result.wait_phase is not None:
            if result.wait_phase.status != "completed":
                last_failed = result.wait_phase
        status = last["status"] if last is not None else "startup_failed"
        diagnostic = (last_failed.warnings[0] if last_failed and last_failed.warnings
                      else "")
        if last is None and startup.warnings:
            diagnostic = startup.warnings[0]
        if not diagnostic and status != "completed":
            diagnostic = status
        if not diagnostic and hard["status"] != "completed":
            diagnostic = f"hard baseline: {hard['status']}"
        if len(valid) != len(slots) and any(
                s["status"] == "completed" and not _benchmark_slot_eligible(s) for s in slots):
            diagnostic = "pseudo energy closure exceeds 1e-7 or is nonfinite"
        if len(hard_valid) != len(hard_slots) and any(
                s["status"] == "completed" and not _benchmark_slot_eligible(s) for s in hard_slots):
            diagnostic = "hard energy closure exceeds 1e-7 or is nonfinite"
        if feasible and not rank_eligible and not diagnostic:
            diagnostic = "recovery_invalid"
        W_es = last["W_es"] if last is not None else nan
        last_bus = last["E_bus"] if last is not None else nan
        freeze_x_warning = (
            result is not None
            and any(note.startswith("freeze-x:") for phase in result.phases
                    for note in phase.warnings))
        return dict(
            C_F=cfg.C1, V=cfg.V_bus, t_on_us=cfg.t_on * 1e6, n_cycles=len(slots),
            t1_us=_precharge_duration(cfg, "precharge_1") * 1e6,
            t2_us=_precharge_duration(cfg, "precharge_2") * 1e6,
            t3_us=_precharge_duration(cfg, "precharge_3") * 1e6,
            n_valid_cycles=len(valid), C_sw=_switch_capacitance(cfg),
            pullin_mode=result.pullin_mode if result is not None else "",
            recovery_mode=result.recovery_mode if result is not None else "",
            R_on_switch=cfg.R_on_switch, R_off_switch=cfg.R_off_switch,
            status=status, failure_phase=(last_failed.phase if last_failed else ""),
            diagnostic=diagnostic, feasible=feasible, steady=steady,
            rank_eligible=rank_eligible, rank_eligible_100=rank_eligible_100,
            **_benchmark_stroke_diagnostics(sim, startup, result),
            action=bool(result and result.pulled_in and result.returned),
            freeze_x_warning=freeze_x_warning,
            startup_E=float(startup.E_bus), startup_T=float(startup.duration),
            T_active_max=max((s["T_active"] for s in slots), default=nan),
            T_wait=last["T_wait"] if last is not None else nan,
            E_src=last_bus - w.get("E_bus", nan),
            E_bus_wait=w.get("E_bus", nan), E_leak_wait=w.get("E_leak", nan),
            dU_wait=w.get("dU_store", nan), E_cycle=last_bus,
            E_consumed_last=last["E_consumed"] if last is not None else nan,
            dU_fly=last["dU_fly"] if last is not None else nan,
            dU_store=last["dU_store"] if last is not None else nan,
            E_steady=E_bus_ss, steady_nJ=E_bus_ss * 1e9,
            E_cons_steady_nJ=E_cons_ss * 1e9,
            E100_cum_nJ=E100_bus * 1e9,
            E100_consumed_nJ=E100_consumed * 1e9, E100_avg_nJ=E100_bus * 1e7,
            E100_hard_nJ=E100_hard * 1e9,
            E_hard=E_hard, E_hard_consumed=E_hard_cons,
            E_hard_ideal=hard["E_hard_ideal"], hard_status=hard["status"],
            V_g_allowed=1e-3 * abs(cfg.V_bus),
            V_g_after_return=(result.cycle_diagnostics.get("V_g_after_return", nan)
                              if result else nan),
            V_g_after_wait=(result.cycle_diagnostics.get("V_g_after_wait", nan)
                            if result else nan),
            V_g_hard_after_wait=hard.get("V_g_after_wait", nan),
            T_hold=next((phase.duration for phase in result.phases
                         if phase.phase == "isolated_hold"), nan) if result else nan,
            T_hard_hold=hard.get("T_hold", nan),
            E_S0_ground=result.cycle_diagnostics.get("E_S0_ground", nan) if result else nan,
            E_S0_return=result.cycle_diagnostics.get("E_S0_return", nan) if result else nan,
            E_S0_discharge_return=(result.cycle_diagnostics.get("E_S0_discharge_return", nan)
                                    if result else nan),
            E_hard_S0_ground=hard.get("E_S0_ground", nan),
            E_hard_S0_return=hard.get("E_S0_return", nan),
            E_hard_S0_discharge_return=hard.get("E_S0_discharge_return", nan),
            hard_residual_rel=hard.get("residual_rel", nan),
            E_hard_bus_wait=hard["E_bus_wait"], E_hard_leak_wait=hard["E_leak_wait"],
            dU_hard_store_wait=hard.get("dU_store_wait", nan),
            W_es=W_es, eta_es=W_es / last_bus if last_bus > 0.0 and feasible else nan,
            W_es_hard=hard.get("W_es", nan),
            eta_es_hard=hard.get("W_es", nan) / E_hard if E_hard > 0.0 else nan,
            saving_steady=(100.0 * (1.0 - E_bus_ss / E_hard)
                           if rank_eligible and E_hard > 0.0 else nan),
            saving_100=(100.0 * (1.0 - E100_bus / E100_hard)
                        if rank_eligible_100 and E100_hard > 0.0 else nan),
            residual_rel=last["residual_rel"] if last is not None else nan,
            q_drift_max=max((slot["q_drift"] for slot in slots), default=nan),
            q_drift_last=last["q_drift"] if last is not None else nan,
            energy_spread=spread)

    def _export_json_value(value):
        """Encode actual configuration and diagnostics in strict JSON."""
        from dataclasses import asdict, is_dataclass
        from pathlib import Path

        if is_dataclass(value):
            value = asdict(value)
        if isinstance(value, dict):
            return {str(key): _export_json_value(item) for key, item in value.items()}
        if isinstance(value, np.ndarray):
            return _export_json_value(value.tolist())
        if isinstance(value, (tuple, list)):
            return [_export_json_value(item) for item in value]
        if isinstance(value, np.generic):
            return _export_json_value(value.item())
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, float) and not np.isfinite(value):
            return "NaN" if np.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        return value

    def _export_slug(value):
        import re

        return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-") or "run"

    class _PlotRun:
        """An independent plot run with its actual inputs and shared file stem."""
        def __init__(self, directory, stem, metadata):
            self.directory = directory
            self.stem = stem
            self.metadata = metadata

        def path(self, label, suffix):
            extension = str(suffix).lstrip(".")
            return self.directory / f"{self.stem}_{_export_slug(label)}.{extension}"

        def save_figure(self, figure, label):
            png = self.path(label, "png")
            figure.savefig(png, dpi=220, bbox_inches="tight")
            figure.savefig(self.path(label, "pdf"), bbox_inches="tight")
            return png

        def write_metadata(self):
            import json

            with (self.directory / "config.json").open("w", encoding="utf-8") as handle:
                json.dump(_export_json_value(self.metadata), handle,
                          indent=2, ensure_ascii=False, allow_nan=False)
                handle.write("\n")

    def _new_plot_run(label, sim, pullin_mode, recovery_mode, output_dir=None):
        """Reserve a unique directory without changing the process directory."""
        from dataclasses import asdict
        from datetime import datetime, timezone
        import hashlib
        from pathlib import Path
        import platform
        from uuid import uuid4

        created = datetime.now(timezone.utc)
        cfg = sim.config
        mode = _resolve_pullin_mode(cfg, pullin_mode)
        recovery = _resolve_recovery_mode(mode, recovery_mode)
        if pullin_mode in ("constant_charge", "constant_voltage") and mode != pullin_mode:
            print(f"  {pullin_mode} -> {mode}; recovery={recovery}, return={cfg.return_mode} "
                  "(shared node voltage and capacitor history)")
        durations = {phase: _precharge_duration(cfg, phase)
                     for phase in ("precharge_1", "precharge_2", "precharge_3")}
        timing = "_".join(f"t{i + 1}-{duration * 1e6:.8g}us"
                          for i, duration in enumerate(durations.values()))
        stem = _export_slug(
            f"{label}_{mode}_{recovery}_CF-{cfg.C1 * 1e12:.8g}pF"
            f"_V-{cfg.V_bus:.8g}V_{timing}_hold-{_switch_hold_time(cfg) * 1e6:.8g}us")
        if cfg.return_mode != "grounded":
            stem += "_" + _export_slug(f"return-{cfg.return_mode}_unload-{cfg.return_release_voltage:g}V")
        loads = _load_reference_fields(sim.gca, sim.mech, cfg)
        load_suffix = (f"_load-{loads['pullin_load_N'] * 1e6:g}uN"
                       f"_return-load-{loads['return_load_N'] * 1e6:g}uN"
                       if loads['pullin_load_N'] != 0.0 or loads['return_load_N'] != 0.0 else "")
        if loads['C_gca_par_F'] > 0.0:
            load_suffix += f"_Cpg-{loads['C_gca_par_F'] * 1e12:g}pF"
        stem += load_suffix
        identity = f"{created:%Y%m%dT%H%M%S.%fZ}_{uuid4().hex[:10]}"
        base = Path(output_dir).expanduser() if output_dir is not None else Path("plot_runs")
        folder = _export_slug(
            f"{identity}_{label}_{mode}_CF-{cfg.C1 * 1e12:.8g}pF_V-{cfg.V_bus:.8g}V")
        if cfg.return_mode != "grounded":
            folder += f"_return-{cfg.return_mode}"
        folder += load_suffix
        directory = (base / folder).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        source = Path(__file__).resolve()
        metadata = dict(
            schema_version=1,
            label=str(label),
            run_id=identity,
            created_at_utc=created.isoformat(),
            directory=str(directory),
            pullin_mode=mode,
            recovery_mode=recovery,
            return_mode=cfg.return_mode,
            requested_pullin_mode=pullin_mode,
            requested_recovery_mode=recovery_mode,
            config=asdict(cfg),
            load_reference=loads,
            effective=dict(
                precharge_durations_s=durations,
                hold_duration_s=_switch_hold_time(cfg),
                return_mode=cfg.return_mode,
                hard_return_mode="grounded",
                switch_capacitance_F=_switch_capacitance(cfg),
                gca_parasitic_capacitance_F=loads['C_gca_par_F'],
                switch_motion_method=cfg.switch_motion_method,
                switch_motion_tolerance_factor=(0.003 if cfg.switch_motion_method == "LSODA"
                                                 else 1.0)),
            source=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
            environment=dict(python=platform.python_version(), numpy=np.__version__),
            datasets=dict(
                trajectory=dict(
                    units="SI",
                    sample_policy="Solver samples when retained, otherwise actual start and end states",
                    unknown_values="Empty cells",
                    cycle_index="Zero is pseudo startup. Operational cycles begin at one",
                    absolute_time="Includes pseudo startup. Hard starts from zero independently",
                    Q_G="Signed capacitor plate charge incident on the electrode"),
                phase_energy=dict(units="SI", branch_heat="E_R_branch.*"),
                cycle_results=dict(units="SI", cumulative_bus="Includes pseudo startup once")),
            nonfinite_json_values="NaN and infinities are recorded as strings",
        )
        metadata["actuator"] = {
            name: getattr(sim.gca, name) for name in (
                "x_GCA", "m_total", "k_support", "Fkcon", "gf", "gb",
                "Nfing", "fingerL", "fingerW", "fingerWtip", "fingerWbase")
            if hasattr(sim.gca, name)}
        metadata["actuator"]["C_load_at_zero_F"] = float(sim.mech.C_load(0.0))
        metadata["actuator"]["C_load_at_stop_F"] = float(sim.mech.C_load(sim.gca.x_GCA))
        metadata["mechanics"] = dict(
            Fext=sim.mech.Fext,
            spring_energy_mode=getattr(sim.mech, "spring_energy_mode", None))
        process = getattr(sim.gca, "process", None)
        metadata["actuator"]["process"] = {
            name: getattr(process, name) for name in (
                "eps0", "t_SOI", "t_ox", "mu", "mfp", "E", "v")
            if hasattr(process, name)}
        layout = source.parent / "fawn.csv"
        if layout.is_file():
            metadata["actuator"]["reference_layout"] = dict(
                path=str(layout), sha256=hashlib.sha256(layout.read_bytes()).hexdigest())
        try:
            import scipy
            metadata["environment"]["scipy"] = scipy.__version__
        except ImportError:
            pass
        run = _PlotRun(directory, stem, metadata)
        run.write_metadata()
        return run

    def _export_flatten(values, prefix=""):
        """Keep scalar diagnostics in columns and compound values in JSON cells."""
        import json

        row = {}
        for name, value in values.items():
            key = f"{prefix}.{name}" if prefix else str(name)
            if isinstance(value, dict):
                row.update(_export_flatten(value, key))
            elif isinstance(value, (tuple, list, np.ndarray)):
                row[key] = json.dumps(_export_json_value(value), ensure_ascii=False,
                                      allow_nan=False, separators=(",", ":"))
            else:
                row[key] = value.item() if isinstance(value, np.generic) else value
        return row

    def _export_state_fields(state):
        """Export every retained capacitor's actual endpoint charge."""
        row = dict(x_m=state.x, xdot_m_s=state.xdot, q_g_C=state.q_g,
                   q_C1_C=state.q_1, q_C2_C=state.q_2, q_C3_C=state.q_3)
        row.update({f"q_extra.{name}_C": charge for name, charge in state.q_extra})
        row.update({f"C_extra.{name}_F": C for name, C in state.C_extra})
        return row

    def _export_write_csv(path, rows, base_fields):
        import csv

        fields = list(base_fields)
        seen = set(fields)
        for row in rows:
            for field_name in row:
                if field_name not in seen:
                    seen.add(field_name)
                    fields.append(field_name)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _export_endpoint_node_charge(sim, state, driver):
        """Recover an electrode total only when every incident plate is known."""
        if sim.config.topology_model != "switches":
            return None
        Cg = sim.mech.C_load(state.x)
        topology = (_hard_nonideal_topology2("hard_trace", Cg, False, sim.config)
                    if driver == "hard"
                    else build_topology_rc("startup", sim.config, Cg))
        load = next(cap for cap in topology.caps if cap.name == "Cg")
        electrode = _mna_charge_node(load, topology.ground)
        charges = state_to_qdict(state)
        incident = [cap for cap in topology.caps
                    if electrode in (cap.node_p, cap.node_n)]
        if any(cap.name not in charges for cap in incident):
            return None
        return sum(((cap.node_p == electrode) - (cap.node_n == electrode))
                   * charges[cap.name] for cap in incident)

    def _iter_export_phase_samples(sim, phase, state_in, driver, cycle_index,
                           phase_index, phase_start, cycle_start):
        """Expose available samples without inventing unrecorded node trajectories."""
        base = dict(driver=driver, cycle_index=cycle_index,
                    phase_index=phase_index, phase=phase.phase,
                    status=phase.status, event=phase.event or "")
        trace = phase.motion_trace
        charge_trace = phase.motion_charge_trace
        velocity_trace = phase.motion_velocity_trace
        Cpg = (_gca_parasitic_capacitance(sim.config)
               if sim.config.topology_model == "switches" and _switch_uses_mna(sim.config)
               else 0.0)
        if trace is not None and len(trace[0]):
            times, positions, voltages = (np.asarray(values) for values in trace)
            if not (len(times) == len(positions) == len(voltages)):
                raise ValueError(f"unaligned motion trace in {phase.phase}")
            if charge_trace is not None and any(len(values) != len(times)
                                               for values in charge_trace):
                raise ValueError(f"unaligned charge trace in {phase.phase}")
            if velocity_trace is not None and len(velocity_trace) != len(times):
                raise ValueError(f"unaligned velocity trace in {phase.phase}")
            for index, (time, x, voltage) in enumerate(zip(times, positions, voltages)):
                row = dict(base, sample_index=index, sample_kind="solver_sample",
                           phase_time_s=float(time), cycle_time_s=phase_start + float(time),
                           absolute_time_s=cycle_start + phase_start + float(time),
                           x_m=float(x), V_g_V=float(voltage),
                           q_g_C=float(sim.mech.C_load(float(x)) * voltage))
                if Cpg > 0.0:
                    # Fixed GCA-to-ground capacitance: its charge is known at
                    # every recorded electrode voltage without an extra ODE
                    # state or any mechanical-capacitance approximation.
                    row.update({"q_extra.Cpar_load_gnd_C": float(Cpg * voltage),
                                "C_extra.Cpar_load_gnd_F": Cpg})
                if velocity_trace is not None:
                    row["xdot_m_s"] = float(velocity_trace[index])
                for name, values in phase.motion_node_voltages.items():
                    if len(values) != len(times):
                        raise ValueError(f"unaligned node trace in {phase.phase}")
                    row[f"node_voltage.{name}_V"] = float(values[index])
                if charge_trace is not None:
                    row.update(q_g_C=float(charge_trace.q_g[index]),
                               Q_G_C=float(charge_trace.Q_G[index]))
                if index == len(times) - 1 and np.isclose(
                        time, phase.duration, rtol=1e-12, atol=1e-18):
                    row.update(_export_state_fields(phase.state_end))
                    if charge_trace is None:
                        node_charge = _export_endpoint_node_charge(sim, phase.state_end, driver)
                        if node_charge is not None:
                            row["Q_G_C"] = node_charge
                    row.update({f"node_voltage.{name}_V": v
                                for name, v in phase.node_voltages.items()})
                    row["sample_kind"] = "solver_endpoint"
                yield row
        else:
            states = [(0.0, state_in, "phase_start"), (phase.duration, phase.state_end, "phase_end")]
            if phase.duration == 0.0 and state_in == phase.state_end:
                states = [(0.0, phase.state_end, "phase_endpoint")]
            for index, (time, state, kind) in enumerate(states):
                if state is None:
                    continue
                row = dict(base, sample_index=index, sample_kind=kind,
                           phase_time_s=time, cycle_time_s=phase_start + time,
                           absolute_time_s=cycle_start + phase_start + time,
                           V_g_V=state.q_g / sim.mech.C_load(state.x),
                           **_export_state_fields(state))
                if Cpg > 0.0 and "q_extra.Cpar_load_gnd_C" not in row:
                    row.update({"q_extra.Cpar_load_gnd_C": Cpg * row["V_g_V"],
                                "C_extra.Cpar_load_gnd_F": Cpg})
                node_charge = _export_endpoint_node_charge(sim, state, driver)
                if node_charge is not None:
                    row["Q_G_C"] = node_charge
                if kind != "phase_start":
                    row.update({f"node_voltage.{name}_V": v
                                for name, v in phase.node_voltages.items()})
                yield row

    def _export_phase_energy_row(phase, driver, cycle_index,
                                 phase_index, phase_start, cycle_start):
        base = dict(driver=driver, cycle_index=cycle_index,
                    phase_index=phase_index, phase=phase.phase,
                    status=phase.status, event=phase.event or "")
        energy = dict(
            base, phase_start_s=phase_start, phase_end_s=phase_start + phase.duration,
            absolute_start_s=cycle_start + phase_start,
            absolute_end_s=cycle_start + phase_start + phase.duration,
            duration_s=phase.duration,
            E_bus_J=phase.E_bus, E_R_transfer_J=phase.E_R_transfer,
            E_ground_dump_J=phase.E_ground_dump,
            E_R_total_J=phase.E_R_transfer + phase.E_ground_dump,
            E_impact_J=phase.E_impact, W_damp_J=phase.W_damp, W_ext_J=phase.W_ext,
            W_es_J=phase.motion_diagnostics.get("W_es", ""),
            transfer_fraction=phase.transfer_fraction,
            transfer_complete=phase.transfer_complete,
            n_ivp_steps=phase.n_ivp_steps)
        energy.update(_export_flatten(phase.E_R_branch, "E_R_branch"))
        energy.update(_export_flatten(phase.Q_R_branch, "Q_R_branch"))
        energy.update(_export_flatten(phase.motion_diagnostics, "diagnostics"))
        energy.update(_export_flatten(dict(warnings=phase.warnings)))
        energy.update({f"state_end.{name}": value
                       for name, value in _export_state_fields(phase.state_end).items()})
        return energy

    def _export_phase_rows(sim, phase, state_in, driver, cycle_index,
                           phase_index, phase_start, cycle_start):
        """Retain the list-returning interface for individual phase consumers."""
        rows = list(_iter_export_phase_samples(
            sim, phase, state_in, driver, cycle_index,
            phase_index, phase_start, cycle_start))
        energy = _export_phase_energy_row(
            phase, driver, cycle_index, phase_index, phase_start, cycle_start)
        return rows, energy

    def _export_plot_data(run, sim, startup, pseudo, hard):
        """Stream all recorded samples to CSV with a metadata-only schema pass."""
        import csv
        from contextlib import ExitStack

        base_fields = dict(
            trajectory=(
                "driver", "cycle_index", "phase_index", "phase", "status", "event",
                "sample_index", "sample_kind", "phase_time_s", "cycle_time_s",
                "absolute_time_s", "x_m", "xdot_m_s", "V_g_V", "q_g_C", "Q_G_C"),
            phase_energy=(
                "driver", "cycle_index", "phase_index", "phase", "status", "event",
                "duration_s", "E_bus_J", "E_R_total_J", "E_impact_J", "W_damp_J",
                "W_ext_J", "W_es_J"),
            cycle_results=("driver", "cycle_index", "status", "duration_s", "E_bus_cumulative_J"),
        )
        fields = {name: dict.fromkeys(columns) for name, columns in base_fields.items()}
        writers = {}
        collecting = True
        load_fields = _load_reference_fields(sim.gca, sim.mech, sim.config)

        def emit(dataset, row):
            if dataset == "cycle_results":
                row.update(load_fields)
            if collecting:
                fields[dataset].update(dict.fromkeys(row))
            else:
                writers[dataset].writerow(row)

        def record_phase(phase, state_in, driver, cycle, phase_index, elapsed, start):
            energy = _export_phase_energy_row(
                phase, driver, cycle, phase_index, elapsed, start)
            emit("phase_energy", energy)
            if collecting:
                # Interior samples use fixed columns. Only endpoint state and
                # node names add columns, so no trace rows need to be built here.
                state_columns = _export_state_fields(phase.state_end)
                if state_in is not None:
                    state_columns.update(_export_state_fields(state_in))
                state_columns.update({f"node_voltage.{name}_V": voltage
                                      for name, voltage in phase.node_voltages.items()})
                emit("trajectory", state_columns)
            else:
                for row in _iter_export_phase_samples(
                        sim, phase, state_in, driver, cycle, phase_index, elapsed, start):
                    emit("trajectory", row)
            return phase.state_end, elapsed + phase.duration

        def walk():
            record_phase(startup, State(), "pseudo", 0, 0, 0.0, 0.0)
            cumulative = float(startup.E_bus)
            pseudo_time = float(startup.duration)
            emit("cycle_results", dict(
                driver="pseudo", cycle_index=0, phase="startup",
                status=startup.status, absolute_start_s=0.0,
                absolute_end_s=pseudo_time, duration_s=pseudo_time,
                E_bus_J=startup.E_bus, E_bus_cumulative_J=cumulative))
            for index, slot in enumerate(pseudo, 1):
                result = slot["result"]
                state = result.initial_state
                elapsed = 0.0
                phases = list(result.phases)
                if result.wait_phase is not None:
                    phases.append(result.wait_phase)
                for phase_index, phase in enumerate(phases):
                    state, elapsed = record_phase(
                        phase, state, "pseudo", index, phase_index, elapsed, pseudo_time)
                cumulative += float(slot.get("E_bus", sum(p.E_bus for p in phases)))
                row = dict(driver="pseudo", cycle_index=index, status=slot["status"],
                           pullin_mode=result.pullin_mode, recovery_mode=result.recovery_mode,
                           absolute_start_s=pseudo_time, absolute_end_s=pseudo_time + elapsed,
                           duration_s=elapsed, E_bus_cumulative_J=cumulative,
                           pull_event=result.pulled_in, return_event=result.returned)
                row.update(_export_flatten({key: value for key, value in slot.items()
                                           if key not in ("result", "wait")}))
                row.update(_export_flatten(result.cycle_diagnostics, "diagnostics"))
                row.update({f"state_end.{key}": value
                            for key, value in _export_state_fields(result.final_state).items()})
                emit("cycle_results", row)
                pseudo_time += elapsed

            hard_time = cumulative = 0.0
            hard_state = State()
            for index, slot in enumerate(hard, 1):
                elapsed = 0.0
                state = slot.get("initial_state", hard_state)
                retained = slot.get("phase_results", [])
                if retained:
                    for phase_index, phase in enumerate(retained):
                        state, elapsed = record_phase(
                            phase, state, "hard", index, phase_index, elapsed, hard_time)
                else:
                    for phase_index, (name, duration, bus, heat, mechanical) in enumerate(
                            slot.get("phases", [])):
                        emit("phase_energy", dict(
                            driver="hard", cycle_index=index, phase_index=phase_index,
                            phase=name, status=slot["status"],
                            phase_start_s=elapsed, phase_end_s=elapsed + duration,
                            absolute_start_s=hard_time + elapsed,
                            absolute_end_s=hard_time + elapsed + duration,
                            duration_s=duration, E_bus_J=bus, E_R_total_J=heat,
                            mechanical_legacy_J=mechanical))
                        elapsed += duration
                    # Legacy tuples carry no per-phase node states. The actual
                    # cycle endpoint remains available as a separate recorded row.
                    if "state_end" in slot:
                        emit("trajectory", dict(
                            driver="hard", cycle_index=index, phase_index="",
                            phase="cycle_end", sample_index=0, sample_kind="cycle_endpoint",
                            phase_time_s="", cycle_time_s=elapsed,
                            absolute_time_s=hard_time + elapsed,
                            V_g_V=slot["state_end"].q_g / sim.mech.C_load(slot["state_end"].x),
                            **_export_state_fields(slot["state_end"])))
                cumulative += float(slot.get("E_bus", slot.get("E_hard", 0.0)))
                row = dict(driver="hard", cycle_index=index, status=slot["status"],
                           absolute_start_s=hard_time, absolute_end_s=hard_time + elapsed,
                           duration_s=elapsed, E_bus_cumulative_J=cumulative)
                row.update(_export_flatten({key: value for key, value in slot.items()
                                           if key not in ("phases", "phase_results", "state_end",
                                                          "initial_state", "state_before_wait")}))
                if "state_end" in slot:
                    hard_state = slot["state_end"]
                    row.update({f"state_end.{key}": value
                                for key, value in _export_state_fields(hard_state).items()})
                emit("cycle_results", row)
                hard_time += elapsed


        walk()
        collecting = False
        paths = {name: run.path(name, "csv") for name in base_fields}
        with ExitStack() as stack:
            for name, path in paths.items():
                handle = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
                writer = csv.DictWriter(handle, fieldnames=list(fields[name]))
                writer.writeheader()
                writers[name] = writer
            walk()
        run.metadata["datasets"].update(
            measured_pseudo_cycles=len(pseudo), measured_hard_cycles=len(hard),
            files={name: path.name for name, path in paths.items()})
        run.write_metadata()
        return paths

    def _write_summary_csv(run, label, rows):
        import csv
        path = run.directory / f"{run.stem}_{label}.csv"
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def B3_1kHz_fixed_scan(n_cycles=100, write_csv=True,
                           cf_list=None, csv_tag="", *, dwell_tau=7.0,
                           pullin_mode="isolated_mna", recovery_mode=None,
                           V_bus=22.2, precharge_times=None, hold_time=None,
                           config_overrides=None, output_dir=None):
        """Compare steady slot bus energy and measured cold-start 100-slot bus energy."""
        from GCA import GCA
        import csv
        import os

        skip_hard = os.environ.get("P3_SKIP_HARD") == "1"
        gca = GCA("fawn.csv")
        cfs = (list(cf_list) if cf_list is not None
               else [100e-12, 219e-12, 478e-12, 1e-9])
        if not cfs:
            return []
        T_req = 1e-3
        print(f"\n[B3 fixed {V_bus:g} V, 1 kHz, cold start] {n_cycles} cycles/point")
        print(f"  t_on = {dwell_tau:g} * R_on_switch * C_F; pull-in={pullin_mode}")
        rows = []
        runs = []
        for cf in cfs:
            sim = _switch_benchmark_sim(
                gca, cf, dwell_tau, V_bus=V_bus, precharge_times=precharge_times,
                hold_time=hold_time, config_overrides=config_overrides)
            run = _new_plot_run("b3_scan", sim, pullin_mode, recovery_mode, output_dir)
            runs.append(run)
            startup, slots = _run_pseudo_benchmark(
                sim, T_req, n_cycles, pullin_mode=pullin_mode,
                recovery_mode=recovery_mode)
            if skip_hard:
                hard_slots = []
            else:
                hard_slots = _run_hard_benchmark(sim, T_req, max(n_cycles, 7))
            _export_plot_data(run, sim, startup, slots, hard_slots)
            if skip_hard:
                valid = [s for s in slots if s["status"] == "completed"]
                row = dict(C_F=cf, V=V_bus, pullin_mode=pullin_mode,
                           **_load_reference_fields(sim.gca, sim.mech, sim.config),
                           n_cycles=len(slots), n_valid_cycles=len(valid),
                           status=(slots[-1]["status"] if slots else "no_slots"),
                           hard_skipped=True, data_dir=str(run.directory),
                           feasible=False, steady=False, rank_eligible=False,
                           rank_eligible_100=False, steady_nJ=float("nan"),
                           E100_cum_nJ=float("nan"), E100_hard_nJ=float("nan"),
                           saving_steady=float("nan"), saving_100=float("nan"))
            else:
                row = _benchmark_row(sim, startup, slots, hard_slots)
                row["data_dir"] = str(run.directory)
            rows.append(row)
            if skip_hard:
                print(f"  CF={cf*1e12:7.2f} pF  hard skipped  "
                      f"valid={row['n_valid_cycles']}/{n_cycles}  "
                      f"status={row['status']}  data={row['data_dir']}")
                continue
            print(f"  CF={cf*1e12:7.2f} pF  t_on={row['t_on_us']:7.3f} us  "
                  f"valid={row['n_valid_cycles']}/{n_cycles}  status={row['status']}")
            print(f"    steady={row['steady']}  "
                  f"E_bus_last={row['E_cycle']*1e9:.6f} nJ  "
                  f"E_bus_steady={row['steady_nJ']:.6f} nJ  "
                  f"E_hard_steady={row['E_hard']*1e9:.6f} nJ")
            print(f"    startup={row['startup_E']*1e9:.6f} nJ  "
                  f"max T_active={row['T_active_max']*1e6:.2f} us  "
                  f"saving_steady={row['saving_steady']:+.3f}%  "
                  f"saving_100={row['saving_100']:+.3f}%")
            print(f"    E100_bus={row['E100_cum_nJ']:.6f} nJ  "
                  f"E100_hard={row['E100_hard_nJ']:.6f} nJ  "
                  f"q_drift_last={row['q_drift_last']:.2e}  "
                  f"energy_spread={row['energy_spread']:.2e}")
            if not row["feasible"] or not row["rank_eligible"]:
                _print_benchmark_failure(row)
            if row["freeze_x_warning"]:
                print("    long fixed-position electrical phase; review timing validity")
        print("\n  two rankings:")
        for key, label, eligible in (
                ("steady_nJ", "steady bus energy (nJ/cycle)", "rank_eligible"),
                ("E100_cum_nJ", "cold-start bus energy for 100 cycles (nJ)", "rank_eligible_100")):
            print(f"  -- {label} --")
            candidates = [r for r in rows if r[eligible] and np.isfinite(r[key])]
            for r in sorted(candidates, key=lambda x: x[key]):
                print(f"    CF={r['C_F']*1e12:7.2f} pF  {key}={r[key]:.3f}  "
                      f"saving_steady={r['saving_steady']:+.3f}%  "
                      f"saving_100={r['saving_100']:+.3f}%")
        if write_csv:
            path = _write_summary_csv(runs[0], "scan_results", rows)
            print(f"  wrote {path}")
        return rows


    def _plot_g_node_charge(sim, state):
        topology = build_topology_switches("pull_in", sim.config, sim.mech.C_load(state.x))
        charges = state_to_qdict(state)
        return sum(((cap.node_p == "G") - (cap.node_n == "G")) * charges.get(cap.name, 0.0)
                   for cap in topology.caps)

    def B3_plot_figures(n_cycles=100, *, dwell_tau=7.0,
                        pullin_mode="isolated_mna", recovery_mode=None,
                        V_bus=22.2, cf_list=None, precharge_times=None,
                        hold_time=None, config_overrides=None, output_dir=None):
        """Plot each selected case with its matched hard driver and measured charges."""
        from GCA import GCA

        if n_cycles < 1:
            raise ValueError("n_cycles must be positive")
        cfs = list(cf_list) if cf_list is not None else [478e-12]
        if not cfs:
            return dict(points={})
        points = {}
        gca = GCA("fawn.csv")
        for cf in cfs:
            sim = _switch_benchmark_sim(
                gca, cf, dwell_tau, V_bus=V_bus, precharge_times=precharge_times,
                hold_time=hold_time, config_overrides=config_overrides)
            run = _new_plot_run("b3", sim, pullin_mode, recovery_mode, output_dir)
            run.metadata["request"] = dict(n_cycles=n_cycles, cf_list_F=cfs)
            run.write_metadata()
            startup, slots = _run_pseudo_benchmark(
                sim, 1e-3, n_cycles, pullin_mode=pullin_mode, recovery_mode=recovery_mode)
            hard = _run_hard_benchmark(sim, 1e-3, max(1, len(slots)))
            _export_plot_data(run, sim, startup, slots, hard)
            row = _benchmark_row(sim, startup, slots, hard)
            point = dict(sim=sim, cf=cf, startup=startup, startup_E=startup.E_bus,
                         slots=slots, hard_slots=hard, cycles=[], report=row, run=run)
            points[cf] = point
            for pseudo_slot, hard_slot in zip(slots, hard):
                if not all(_benchmark_slot_eligible(slot)
                           for slot in (pseudo_slot, hard_slot)):
                    break
                point["cycles"].append(pseudo_slot)
            if not point["cycles"]:
                _print_benchmark_failure(row)
                print(f"B3: no matched completed cycle for {cf*1e12:g} pF. "
                      f"Diagnostic data saved in {run.directory}.")
                continue

            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            cycles = point["cycles"]
            result = cycles[-1]["result"]
            case_label = f"C_F={cf*1e12:g} pF, V_bus={V_bus:g} V"
            recovery_note = _plot_recovery_note(cycles)
            timings = [_precharge_duration(sim.config, name) * 1e6
                       for name in ("precharge_1", "precharge_2", "precharge_3")]
            timing_note = " / ".join(f"{time:g}" for time in timings)
            fig, (voltage_ax, motion_ax, charge_ax) = plt.subplots(
                3, 1, figsize=(10.0, 7.6), sharex=True)
            offset = 0.0
            before = result.initial_state
            for phase in result.phases:
                if phase.motion_trace is None:
                    times = np.array([0.0, phase.duration])
                    positions = np.array([before.x, phase.state_end.x])
                    voltage = np.array([
                        before.q_g / sim.mech.C_load(before.x),
                        phase.state_end.q_g / sim.mech.C_load(phase.state_end.x)])
                    voltage_ax.plot((times + offset) * 1e6, voltage, color="C0")
                    motion_ax.plot((times + offset) * 1e6, positions * 1e6, color="C3")
                else:
                    times, positions, voltage = phase.motion_trace
                    voltage_ax.plot((times + offset) * 1e6, voltage, color="C0", lw=1.7)
                    motion_ax.plot((times + offset) * 1e6, positions * 1e6, color="C3", lw=1.7)
                charge_trace = phase.motion_charge_trace
                if charge_trace is None:
                    charge_times = np.array([0.0, phase.duration])
                    q_g = np.array([before.q_g, phase.state_end.q_g])
                    Q_G = np.array([_plot_g_node_charge(sim, before),
                                    _plot_g_node_charge(sim, phase.state_end)])
                else:
                    charge_times = phase.motion_trace[0]
                    q_g, Q_G = charge_trace
                charge_ax.plot((charge_times + offset) * 1e6, q_g * 1e12,
                               color="C0", lw=1.7)
                charge_ax.plot((charge_times + offset) * 1e6, Q_G * 1e12,
                               color="C2", ls="--", lw=1.5)
                offset += phase.duration
                for ax in (voltage_ax, motion_ax, charge_ax):
                    ax.axvline(offset * 1e6, color="0.8", lw=0.5)
                before = phase.state_end
            charge_ax.plot([], [], color="C0", label="Cg branch charge q_g")
            charge_ax.plot([], [], color="C2", ls="--", label="Electrode node charge Q_G")
            charge_ax.legend(frameon=False, fontsize=9)
            voltage_ax.set_ylabel("V_GCA [V]")
            motion_ax.set_ylabel("x [µm]")
            charge_ax.set_ylabel("Charge [pC]")
            charge_ax.set_xlabel("Time in active cycle [µs]")
            title = (f"Measured cycle {len(cycles)} at {case_label}"
                     f"\nPrecharge {timing_note} us, hold {_switch_hold_time(sim.config)*1e6:g} us")
            if recovery_note:
                title += f"\n{recovery_note}"
            voltage_ax.set_title(title)
            for ax in (voltage_ax, motion_ax, charge_ax):
                ax.grid(alpha=0.25)
            fig.tight_layout()
            run.save_figure(fig, "cycle_voltage_motion_charge")
            plt.close(fig)

            ns = np.arange(1, len(cycles) + 1)
            energy = np.array([slot["E_bus"] for slot in cycles]) * 1e9
            storage = np.array([slot["dU_fly"] for slot in cycles]) * 1e9
            steady = _benchmark_tail(cycles)[0]
            point["steady"] = steady
            fig, (energy_ax, storage_ax) = plt.subplots(2, 1, figsize=(8.8, 5.4), sharex=True)
            energy_ax.plot(ns, energy, "o-", ms=3, label="Slot bus work")
            storage_ax.plot(ns, storage, "s-", ms=3, color="C3", label="Flying-cap storage change")
            energy_ax.set_ylabel("Bus work [nJ]")
            storage_ax.set_ylabel("ΔU_fly [nJ]")
            storage_ax.set_xlabel("Completed cycle")
            energy_ax.set_title(f"{case_label}\nSteady state {'verified' if steady else 'not verified'}")
            for ax in (energy_ax, storage_ax):
                ax.grid(alpha=0.25)
                ax.legend(frameon=False)
            fig.tight_layout()
            run.save_figure(fig, "cycle_convergence")
            plt.close(fig)

            count = len(cycles)
            pseudo_cum = startup.E_bus + np.concatenate(
                ([0.0], np.cumsum([slot["E_bus"] for slot in cycles])))
            hard_cum = np.concatenate(([0.0], np.cumsum(
                [slot["E_bus"] for slot in hard[:count]])))
            fig, ax = plt.subplots(figsize=(8.8, 5.2))
            ax.plot(np.arange(count + 1), pseudo_cum * 1e9, label="Pseudo including startup")
            ax.plot(np.arange(count + 1), hard_cum * 1e9, ls="--", label="Matched hard")
            ax.set_xlabel("Completed 1 kHz cycles")
            ax.set_ylabel("Measured cumulative bus draw [nJ]")
            ax.set_title(f"{case_label}\nCold-start bus work")
            ax.grid(alpha=0.25)
            ax.legend(frameon=False)
            fig.tight_layout()
            run.save_figure(fig, "cold_start_cumulative")
            plt.close(fig)
            print(f"  B3 saved {case_label} in {run.directory}.")
        answer = dict(points=points)
        if 100e-12 in points:
            answer["p100"] = points[100e-12]
        if 1e-9 in points:
            answer["p1000"] = points[1e-9]
        return answer

    def B4_cf_scan(cf_min_pf=5.0, cf_max_pf=20000.0, n_points=25,
                   n_cycles=30, mode="log", write_csv=True,
                   csv_tag="", *, dwell_tau=7.0,
                   pullin_mode="isolated_mna", recovery_mode=None,
                   V_bus=22.2, precharge_times=None, hold_time=None,
                   config_overrides=None, output_dir=None):
        """Sweep equal caps at the selected voltage and 1 kHz."""
        from GCA import GCA
        import csv

        if n_points < 1 or n_cycles < 1:
            raise ValueError("n_points and n_cycles must be positive")
        if not 0.0 < cf_min_pf <= cf_max_pf < np.inf:
            raise ValueError("require 0 < cf_min_pf <= cf_max_pf < infinity")
        if mode not in ("log", "linear"):
            raise ValueError("mode must be 'log' or 'linear'")
        grid = np.geomspace if mode == "log" else np.linspace
        cfs = grid(cf_min_pf * 1e-12, cf_max_pf * 1e-12, n_points)
        gca = GCA("fawn.csv")
        T_req = 1e-3
        reference = _switch_benchmark_sim(
            gca, cfs[0], dwell_tau, V_bus=V_bus, precharge_times=precharge_times,
            hold_time=hold_time, config_overrides=config_overrides)
        scan_run = _new_plot_run("b4_scan", reference, pullin_mode, recovery_mode, output_dir)

        print(f"\n[B4 CF scan] {V_bus:g} V, {mode}, {len(cfs)} points, "
              f"{cf_min_pf:g}..{cf_max_pf:g} pF, up to {n_cycles} cycles/point")
        print(f"  t_on = {dwell_tau:g} * R_on_switch * C_F, "
              f"R_on={reference.config.R_on_switch:g} ohm, "
              f"R_off={reference.config.R_off_switch:g} ohm, C_switch=100 fF/contact")
        print(f"  {'C_F(pF)':>9s} {'t_on(us)':>9s} {'T_act(us)':>10s} {'valid':>5s} "
              f"{'last(nJ)':>10s} {'steady(nJ)':>11s} {'saving%':>8s} status")
        rows = []
        for cf in cfs:
            sim = _switch_benchmark_sim(
                gca, cf, dwell_tau, V_bus=V_bus, precharge_times=precharge_times,
                hold_time=hold_time, config_overrides=config_overrides)
            run = _new_plot_run(
                "b4_point", sim, pullin_mode, recovery_mode, scan_run.directory / "points")
            startup, slots = _run_pseudo_benchmark(
                sim, T_req, n_cycles, stop_on_steady=True,
                pullin_mode=pullin_mode, recovery_mode=recovery_mode)
            hard_slots = _run_hard_benchmark(sim, T_req, 10)
            _export_plot_data(run, sim, startup, slots, hard_slots)
            report = _benchmark_row(sim, startup, slots, hard_slots)
            report["data_dir"] = str(run.directory)
            E_hard_cons = report["E_hard_consumed"]
            row = dict(
                report, C_F_pF=cf*1e12,
                T_active_us=report["T_active_max"]*1e6,
                E_bus_last_nJ=report["E_cycle"]*1e9,
                E_bus_nJ=report["steady_nJ"], E_cons_nJ=report["E_cons_steady_nJ"],
                E_hard_nJ=report["E_hard"]*1e9, saving_bus=report["saving_steady"],
                saving_cons=(100.0*(1.0-report["E_cons_steady_nJ"]/(E_hard_cons*1e9))
                             if report["rank_eligible"] and E_hard_cons > 0.0
                             else float("nan")),
                q_drift=report["q_drift_last"])
            rows.append(row)
            status = row["status"]
            if row["feasible"]:
                status = ("recovery_invalid" if not row["rank_eligible"]
                          else "steady" if row["steady"] else "not_converged")
            label = " (long fixed-x phase)" if row["freeze_x_warning"] else ""
            print(f"  {row['C_F_pF']:9.2f} {row['t_on_us']:9.3f} "
                  f"{row['T_active_us']:10.1f} {row['n_valid_cycles']:5d} "
                  f"{row['E_bus_last_nJ']:10.3f} {row['E_bus_nJ']:11.3f} "
                  f"{row['saving_bus']:8.2f} {status}{label}", flush=True)
            if not row["feasible"] or not row["rank_eligible"]:
                _print_benchmark_failure(row)

        feasible = [r for r in rows if r["feasible"]]
        steady = sorted((r for r in feasible if r["steady"] and r["rank_eligible"]),
                        key=lambda r: r["E_bus_nJ"])
        print(f"\n  feasible={len(feasible)}/{len(rows)}, steady={len(steady)}/{len(rows)}")
        if not feasible:
            print(f"  No feasible point at {V_bus:g} V and 1 kHz.")
        if steady:
            print("  best steady points by E_bus:")
            for r in steady[:5]:
                label = " (long fixed-x phase)" if r["freeze_x_warning"] else ""
                print(f"    {r['C_F_pF']:8.2f} pF  E_bus={r['E_bus_nJ']:.6f} nJ  "
                      f"saving={r['saving_bus']:+.2f}%  "
                      f"T_act={r['T_active_us']:.1f} us{label}")
        if write_csv:
            path = _write_summary_csv(scan_run, "scan_results", rows)
            print(f"  wrote {path}")
        return rows


    def B5_cf_bar(cf_min_pf=5.0, cf_max_pf=50000.0,
                  coarse_points=25, coarse_cycles=5,
                  n_bars=10, final_cycles=100,
                  csv_tag="", *, dwell_tau=7.0,
                  pullin_mode="isolated_mna", recovery_mode=None,
                  V_bus=22.2, precharge_times=None, hold_time=None,
                  config_overrides=None, output_dir=None):
        """Coarse CF scan, then 100-cycle ranking and a two-bar chart.

        Each selected CF gets:
          bar 1: cold-start 100-cycle saving = 1 - E100_bus / E100_hard
          bar 2: steady per-cycle saving      = 1 - E_steady / E_hard
        """
        from GCA import GCA
        from pathlib import Path
        import csv

        if n_bars < 1 or final_cycles < 1:
            raise ValueError("n_bars and final_cycles must be positive")
        scan_sim = _switch_benchmark_sim(
            GCA("fawn.csv"), cf_min_pf * 1e-12, dwell_tau, V_bus=V_bus,
            precharge_times=precharge_times, hold_time=hold_time,
            config_overrides=config_overrides)
        scan_run = _new_plot_run("b5_ranking", scan_sim, pullin_mode, recovery_mode, output_dir)
        rows = B4_cf_scan(
            cf_min_pf=cf_min_pf, cf_max_pf=cf_max_pf,
            n_points=coarse_points, n_cycles=coarse_cycles,
            mode="log", write_csv=False, csv_tag=csv_tag,
            dwell_tau=dwell_tau, pullin_mode=pullin_mode,
            recovery_mode=recovery_mode, V_bus=V_bus,
            precharge_times=precharge_times, hold_time=hold_time,
            config_overrides=config_overrides, output_dir=scan_run.directory / "coarse")
        feasible = [r for r in rows if r["rank_eligible"]
                    and np.isfinite(r["E_bus_last_nJ"])]
        if not feasible:
            print(f"B5: no ranking-eligible coarse point at {V_bus:g} V. "
                  "Final runs and bar chart skipped.")
            _write_summary_csv(scan_run, "coarse_failures", rows)
            return []
        selected = sorted(feasible, key=lambda r: r["E_bus_last_nJ"])[:int(n_bars)]
        print(f"\n[B5 bar chart] selected {len(selected)} CF points "
              f"from {len(rows)} coarse rows")
        print(f"  {'C_F(pF)':>10s} {'E100_bus(nJ)':>13s} {'E100_hard(nJ)':>14s} "
              f"{'save100%':>9s} {'save_ss%':>9s} {'Econs_ss(nJ)':>13s}")

        gca = GCA("fawn.csv")
        T_req = 1e-3
        finals = []
        for r in selected:
            cf = float(r["C_F"])
            sim = _switch_benchmark_sim(
                gca, cf, dwell_tau, V_bus=V_bus, precharge_times=precharge_times,
                hold_time=hold_time, config_overrides=config_overrides)
            run = _new_plot_run(
                "b5_final", sim, pullin_mode, recovery_mode, scan_run.directory / "final")
            startup, slots = _run_pseudo_benchmark(
                sim, T_req, final_cycles, stop_on_steady=False,
                pullin_mode=pullin_mode, recovery_mode=recovery_mode)
            hard_slots = _run_hard_benchmark(sim, T_req, min(100, max(final_cycles, 7)))
            _export_plot_data(run, sim, startup, slots, hard_slots)
            report = _benchmark_row(sim, startup, slots, hard_slots)
            finals.append(dict(
                C_F=cf, C_F_pF=cf * 1e12, V=V_bus, data_dir=str(run.directory),
                t_on_us=report["t_on_us"], t1_us=report["t1_us"],
                t2_us=report["t2_us"], t3_us=report["t3_us"],
                pullin_mode=report["pullin_mode"], recovery_mode=report["recovery_mode"],
                E100_bus_nJ=report["E100_cum_nJ"],
                E100_hard_nJ=report["E100_hard_nJ"],
                saving_100=report["saving_100"],
                saving_steady=report["saving_steady"],
                E_cons_steady_nJ=report["E_cons_steady_nJ"],
                E_bus_steady_nJ=report["steady_nJ"],
                feasible=report["feasible"], steady=report["steady"],
                rank_eligible=report["rank_eligible"],
                rank_eligible_100=report["rank_eligible_100"],
                n_valid=report["n_valid_cycles"],
                status=report["status"], hard_status=report["hard_status"],
                T_hold=report["T_hold"], T_hard_hold=report["T_hard_hold"],
                V_g_after_wait=report["V_g_after_wait"],
                V_g_allowed=report["V_g_allowed"],
                E_S0_discharge_return=report["E_S0_discharge_return"],
                E_hard_S0_discharge_return=report["E_hard_S0_discharge_return"],
                precharge_at_stop=report["precharge_at_stop"],
                isolated_travel_um=report["isolated_travel_um"],
                isolated_duration_us=report["isolated_duration_us"],
                isolated_travel_fraction=report["isolated_travel_fraction"],
                isolated_q_g_start_pC=report["isolated_q_g_start_pC"],
                isolated_q_g_end_pC=report["isolated_q_g_end_pC"],
                isolated_Q_G_start_pC=report["isolated_Q_G_start_pC"],
                isolated_Q_G_end_pC=report["isolated_Q_G_end_pC"],
                recovery_1_charge_to_flying=report["recovery_1_charge_to_flying"],
                recovery_2_charge_to_flying=report["recovery_2_charge_to_flying"],
                recovery_direction_ok=report["recovery_direction_ok"],
                recovery_energy_ok=report["recovery_energy_ok"],
                recovery_flying_energy_net=report["recovery_flying_energy_net"],
                failure_phase=report["failure_phase"], diagnostic=report["diagnostic"],
                x_max_um=report["x_max_um"], stroke_target_um=report["stroke_target_um"],
                t_reach_us=report["t_reach_us"], t_elapsed_us=report["t_elapsed_us"]))
            print(f"  {cf*1e12:10.2f} {report['E100_cum_nJ']:13.4f} "
                  f"{report['E100_hard_nJ']:14.4f} "
                  f"{report['saving_100']:9.3f} {report['saving_steady']:9.3f} "
                  f"{report['E_cons_steady_nJ']:13.5f}")
            if not report["feasible"] or not report["rank_eligible"]:
                _print_benchmark_failure(report)

        finals.sort(key=lambda row: (
            row["rank_eligible"], np.isfinite(row["saving_100"]),
            row["saving_100"] if np.isfinite(row["saving_100"]) else -np.inf),
            reverse=True)
        path = _write_summary_csv(scan_run, "ranking_results", finals)
        print(f"  wrote {path}")

        plotted = [r for r in finals if r["rank_eligible"]
                   and (np.isfinite(r["saving_100"]) or np.isfinite(r["saving_steady"]))]
        if not plotted:
            print("B5: no feasible final point with a measured saving. Bar chart skipped.")
            return finals

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [f"{row['C_F_pF']:.1f}" for row in plotted]
        x = np.arange(len(plotted))
        w = 0.38
        fig, ax = plt.subplots(figsize=(max(10.0, 0.95 * len(plotted) + 4.0), 5.4))
        b1 = ax.bar(x - w/2, [row["saving_100"] for row in plotted], w,
                    color="C0", label="cold-start 100-cycle saving")
        b2 = ax.bar(x + w/2, [row["saving_steady"] for row in plotted], w,
                    color="C3", label="steady per-cycle saving")
        ax.axhline(0.0, color="0.3", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_xlabel("C_F  [pF]")
        ax.set_ylabel("saving vs hard  [%]")
        ax.set_title(f"CF ranking at {V_bus:g} V: cold-start and steady-state saving")
        ax.legend(frameon=False, fontsize=8)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax.annotate(f"{h:.1f}",
                                (bar.get_x() + bar.get_width() / 2, h),
                                xytext=(0, 3 if h >= 0 else -10),
                                textcoords="offset points",
                                ha="center", fontsize=7)
        fig.tight_layout()
        png = scan_run.save_figure(fig, "cold_start_and_steady_saving")
        plt.close(fig)
        print(f"  wrote {png}")
        return finals

    def _plot_benchmark_prefix(sim, n_cycles, *, pullin_mode, recovery_mode,
                                export_run=None):
        """Run matched 1 kHz benchmarks and retain their common valid prefix."""
        from time import perf_counter
        T_req = 1e-3
        start = perf_counter()
        startup, pseudo = _run_pseudo_benchmark(
            sim, T_req, n_cycles, pullin_mode=pullin_mode, recovery_mode=recovery_mode)
        pseudo_done = perf_counter()
        hard = _run_hard_benchmark(sim, T_req, max(1, len(pseudo)))
        hard_done = perf_counter()
        if export_run is not None:
            _export_plot_data(export_run, sim, startup, pseudo, hard)
            export_run.metadata["performance"] = dict(
                pseudo_seconds=pseudo_done - start,
                hard_seconds=hard_done - pseudo_done,
                export_seconds=perf_counter() - hard_done,
                measured_cycles=len(pseudo),
                cycle_reuse=False,
                steady_extrapolation=False)
            export_run.write_metadata()
        n_completed = 0
        for p, h in zip(pseudo, hard):
            if not all(_benchmark_slot_eligible(slot) for slot in (p, h)):
                print("  Energy closure failed in the next matched slot.")
                break
            n_completed += 1
        if n_completed < n_cycles:
            print(f"  Completed matched slots: {n_completed}/{n_cycles}.")
            row = _benchmark_row(sim, startup, pseudo, hard)
            if not row["feasible"]:
                _print_benchmark_failure(row)
        return startup, pseudo[:n_completed], hard[:n_completed]

    def _plot_recovery_note(slots):
        if any(not slot.get("recovery_valid", True) for slot in slots):
            return "Recovery charge/energy criterion unmet"
        return ""

    def B6_50pf_20000(n_sim=200, n_total=20000,
                      pullin_mode="isolated_mna", *, dwell_tau=7.0,
                      cf=478e-12, V_bus=22.2, recovery_mode=None,
                      precharge_times=None, hold_time=None,
                      config_overrides=None, output_dir=None):
        """Plot cumulative bus work, projecting only validated periodic data."""
        from GCA import GCA

        if n_sim < 1 or n_total < 1:
            raise ValueError("n_sim and n_total must be positive")
        sim = _switch_benchmark_sim(
            GCA("fawn.csv"), cf, dwell_tau, V_bus=V_bus,
            precharge_times=precharge_times, hold_time=hold_time,
            config_overrides=config_overrides)
        run = _new_plot_run("b6", sim, pullin_mode, recovery_mode, output_dir)
        run.metadata["request"] = dict(n_sim=n_sim, n_total=n_total)
        run.write_metadata()
        n_requested = min(n_sim, n_total)
        print(f"\n[B6 cumulative bus work] C_F={cf*1e12:g} pF, "
              f"V_bus={V_bus:g} V, pull-in={pullin_mode}")
        startup, pseudo, hard = _plot_benchmark_prefix(
            sim, n_requested, pullin_mode=pullin_mode, recovery_mode=recovery_mode,
            export_run=run)
        n_done = len(pseudo)
        if not n_done:
            print(f"B6: no matched completed slot. Diagnostic data saved in {run.directory}.")
            return None

        recovery_note = _plot_recovery_note(pseudo)
        if recovery_note:
            print(f"  {recovery_note}.")
        steady = (n_done == n_requested and not recovery_note
                  and all(slot.get("rank_eligible", True) for slot in pseudo[-5:])
                  and _benchmark_tail(pseudo)[0] and _benchmark_tail(hard)[0])
        extrapolated = steady and n_done < n_total

        def cumulative(initial, slots):
            return initial + np.concatenate(([0.0], np.cumsum([s["E_bus"] for s in slots])))

        def steady_mean(slots, key):
            return float(np.mean([s[key] for s in slots[-5:]])) if steady else float("nan")

        ps_measured = cumulative(startup.E_bus, pseudo)
        hd_measured = cumulative(0.0, hard)
        e_ss, e_hard_ss = steady_mean(pseudo, "E_bus"), steady_mean(hard, "E_bus")
        n_end = n_total if extrapolated else n_done
        p_end, h_end = float(ps_measured[-1]), float(hd_measured[-1])
        if extrapolated:
            p_end += (n_end - n_done) * e_ss
            h_end += (n_end - n_done) * e_hard_ss
        saving = (100.0 * (1.0 - p_end / h_end)
                  if h_end > 0.0 and all(slot.get("rank_eligible", True) for slot in pseudo)
                  else float("nan"))
        basis = "projected" if extrapolated else "measured"
        cumulative_rows = [
            dict(cycle=index, basis="measured", pseudo_bus_J=float(p_bus),
                 hard_bus_J=float(h_bus))
            for index, (p_bus, h_bus) in enumerate(zip(ps_measured, hd_measured))]
        if extrapolated:
            cumulative_rows.append(dict(cycle=n_end, basis="steady_projection",
                                        pseudo_bus_J=p_end, hard_bus_J=h_end))
        _write_plot_table(run, "cumulative_bus_work", cumulative_rows)
        run.metadata["result"] = dict(
            measured_cycles=n_done, displayed_cycles=n_end, steady=steady,
            extrapolated=extrapolated, pseudo_bus_J=p_end, hard_bus_J=h_end,
            saving_percent=saving)
        run.write_metadata()
        if n_done < n_total and not extrapolated:
            print("  Periodic steady state was not validated for both drivers. "
                  "Showing measured cycles only.")
        print(f"  paired measured slots={n_done}, steady={steady}, recovery="
              f"{pseudo[-1]['result'].recovery_mode}")
        print(f"  {basis} cumulative bus draw at {n_end:,}: "
              f"pseudo={p_end*1e6:.6f} uJ, hard={h_end*1e6:.6f} uJ, "
              f"saving={saving:+.3f}%")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax, zoom) = plt.subplots(
            1, 2, figsize=(11.0, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
        cycles = np.arange(n_done + 1)
        for y, endpoint, color, label in (
                (ps_measured, p_end, "C0", "Pseudo-adiabatic"),
                (hd_measured, h_end, "C3", "Hard switch")):
            ax.plot(cycles, y * 1e6, color=color, lw=2.0, label=label)
            if extrapolated:
                ax.plot([n_done, n_end], [y[-1] * 1e6, endpoint * 1e6],
                        ls="--", color=color, lw=1.5)
            n_zoom = min(n_done, 500)
            zoom.plot(cycles[:n_zoom + 1], y[:n_zoom + 1] * 1e9,
                      color=color, lw=1.8, label=label)
        if extrapolated:
            ax.axvspan(n_done, n_end, color="0.8", alpha=0.12)
            ax.text(0.97, 0.06, "Dashed segments are steady-state projections",
                    transform=ax.transAxes, fontsize=8, ha="right", color="0.3")
        ax.set_title(f"{basis.capitalize()} through {n_end:,} cycles")
        ax.set_ylabel("Cumulative bus draw [µJ]")
        zoom.set_title(f"First {min(n_done, 500)} measured cycles")
        zoom.set_ylabel("Cumulative bus draw [nJ]")
        for panel in (ax, zoom):
            panel.set_xlabel("Cycle")
            panel.grid(alpha=0.25)
            panel.legend(frameon=False, fontsize=8)
        effective_mode = run.metadata["pullin_mode"]
        drive_label = ("Isolated-node actuation" if effective_mode == "isolated_mna"
                       else effective_mode)
        title = f"{drive_label} at 1 kHz, {V_bus:g} V, C_F={cf*1e12:g} pF"
        if recovery_note:
            title += f"\n{recovery_note}"
        fig.suptitle(title)
        fig.tight_layout()
        png = run.save_figure(fig, "cumulative_bus_work")
        plt.close(fig)
        print(f"  wrote {png}")
        return dict(pseudo=p_end, hard=h_end, saving=saving,
                    E_ss=e_ss, E_hard_ss=e_hard_ss,
                    E_cons_ss=steady_mean(pseudo, "E_consumed"),
                    E_hard_cons_ss=steady_mean(hard, "E_consumed"),
                    n_sim=n_done, n_end=n_end, steady=steady,
                    extrapolated=extrapolated, path=png, run=run)

    def _loss_components(sim, pseudo, hard):
        """Use the same physical sectors for B7 and the B9 resistor breakdown."""
        labels = ("Other active resistor heat", "S0 discharge and return",
                  "Wait resistor heat", "Impact", "Mechanical damping")
        losses = {name: dict.fromkeys(labels, 0.0) for name in ("pseudo", "hard")}
        by_resistor = {}
        by_phase = {}
        external = dict(pseudo=0.0, hard=0.0)
        for p_slot, h_slot in zip(pseudo, hard):
            active = p_slot["result"].phases
            p_active = 0.0
            for phase in active:
                heat = phase.E_R_transfer + phase.E_ground_dump
                exclude_s0 = phase.phase in (
                    "gca_ground", "gca_ground_topup", "return_unload",
                    "return_isolated", "return_recover", "return")
                s0 = phase.E_R_branch.get("switch:R_S0", 0.0) if exclude_s0 else 0.0
                other = heat - s0
                p_active += heat
                by_phase[phase.phase] = by_phase.get(phase.phase, 0.0) + other
                assigned = 0.0
                for name, energy in phase.E_R_branch.items():
                    if exclude_s0 and name == "switch:R_S0":
                        continue
                    by_resistor[name] = by_resistor.get(name, 0.0) + energy
                    assigned += energy
                missing = other - assigned
                tolerance = 1e-10 * max(abs(other), abs(heat), 1e-30)
                if missing < -tolerance:
                    raise ValueError("resistor branch energies exceed their phase heat")
                if missing > tolerance:
                    by_resistor["unassigned phase heat"] = (
                        by_resistor.get("unassigned phase heat", 0.0) + missing)
            p_s0 = _s0_discharge_return_heat(active)["E_S0_discharge_return"]
            p_parts = (p_active - p_s0, p_s0, p_slot["wait"]["E_leak"],
                       sum(phase.E_impact for phase in active),
                       sum(phase.W_damp for phase in active))
            external["pseudo"] += sum(phase.W_ext for phase in active)
            h_active = sum(heat for name, _, _, heat, _ in h_slot["phases"] if name != "wait")
            h_s0 = h_slot["E_S0_discharge_return"]
            h_parts = (h_active - h_s0, h_s0, h_slot["E_leak_wait"],
                       h_slot["E_impact"], h_slot["W_damp"])
            external["hard"] += h_slot["W_ext"]
            for label, p_heat, h_heat in zip(labels, p_parts, h_parts):
                losses["pseudo"][label] += p_heat
                losses["hard"][label] += h_heat

        budgets = {}
        for name, slots in (("pseudo", pseudo), ("hard", hard)):
            total = sum(losses[name].values())
            bus = sum(slot["E_bus"] for slot in slots)
            stored = bus - sum(slot["E_consumed"] for slot in slots)
            residual = bus - stored - total - external[name]
            relative = abs(residual) / max(abs(bus), abs(stored), total, abs(external[name]), 1e-30)
            budgets[name] = dict(E_bus=bus, dU_store=stored, W_ext=external[name],
                                 E_irr=total, residual=residual, residual_rel=relative)
            if (not np.isfinite(relative) or relative >= 1e-7 or total <= 0.0
                    or any(not np.isfinite(value) or value < 0.0
                           for value in losses[name].values())):
                raise ValueError(f"{name} loss partition does not close")
        denominator = losses["pseudo"]["Other active resistor heat"]
        for title, breakdown in (("by_resistor", by_resistor), ("by_phase", by_phase)):
            if abs(sum(breakdown.values()) - denominator) > 1e-9 * max(denominator, 1e-30):
                raise ValueError(f"{title} differs from the B7 other-active heat sector")
        return dict(pseudo=losses["pseudo"], hard=losses["hard"], budgets=budgets,
                    by_resistor=by_resistor, by_phase=by_phase)

    def _write_plot_table(run, label, rows):
        import csv
        if not rows:
            return None
        path = run.path(label, ".csv")
        with path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def _plot_spring_return(run, sim, result):
        """Plot recorded samples and switch timing of the first measured cycle."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(10.0, 7.0), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 2, 0.8]})
        elapsed = 0.0
        active = False
        before = result.initial_state
        sg_intervals, s0_intervals = [], []
        for phase in result.phases:
            if phase.phase == "gca_ground":
                active = True
            if not active:
                before = phase.state_end
                continue
            if phase.phase == "impact_return":
                break
            if phase.motion_trace is not None:
                times, positions, voltage = phase.motion_trace
                axes[0].plot((times + elapsed) * 1e6, voltage, color="C0", lw=1.6)
                axes[1].plot((times + elapsed) * 1e6, positions * 1e6, color="C2", lw=1.6)
                if "HF" in phase.motion_node_voltages:
                    axes[0].plot((times + elapsed) * 1e6, phase.motion_node_voltages["HF"],
                                 color="C1", lw=1.3)
            else:
                times = np.array([elapsed, elapsed + phase.duration]) * 1e6
                axes[0].scatter(times, [before.q_g / sim.mech.C_load(before.x),
                                        phase.state_end.q_g / sim.mech.C_load(phase.state_end.x)],
                                color="C0", s=12)
                axes[1].plot(times, [before.x * 1e6, phase.state_end.x * 1e6], color="C2")
            interval = (elapsed * 1e6, phase.duration * 1e6)
            if phase.phase == "return_recover" and phase.duration > 0.0:
                sg_intervals.append(interval)
            if phase.phase in ("gca_ground", "return_unload", "return"):
                s0_intervals.append(interval)
            elapsed += phase.duration
            before = phase.state_end
        axes[0].plot([], [], color="C0", label="GCA G (recorded samples/endpoints)")
        axes[0].plot([], [], color="C1", label="Parallel bank HF (recorded samples)")
        axes[0].legend(frameon=False, fontsize=8)
        axes[0].set_ylabel("Voltage [V]")
        axes[1].set_ylabel("Displacement [µm]")
        for row, intervals, color in ((0, sg_intervals, "C1"), (1, s0_intervals, "C3")):
            axes[2].broken_barh([(0.0, elapsed * 1e6)], (row, 0.65), facecolors="0.92")
            axes[2].broken_barh(intervals, (row, 0.65), facecolors=color)
        axes[2].set_yticks([0.325, 1.325], labels=["SG", "S0"])
        axes[2].set_xlabel("Time since partial unloading began [µs]; colored = ON")
        for ax in axes[:2]:
            ax.grid(alpha=0.2)
        fig.suptitle(f"Measured cycle 1: {result.pullin_mode}, spring return, {sim.V_bus:g} V, "
                     f"C_F={sim.C1*1e12:g} pF, unload={sim.config.return_release_voltage:g} V")
        fig.tight_layout()
        path = run.save_figure(fig, "spring_return_trace")
        plt.close(fig)
        run.metadata["spring_return_trace"] = path.name
        run.write_metadata()
        return path

    def B7_loss_pie(cf=478e-12, n_cycles=100,
                    pullin_mode="isolated_mna", *, dwell_tau=7.0,
                    V_bus=22.2, recovery_mode=None, precharge_times=None,
                    hold_time=None, config_overrides=None, output_dir=None):
        """Compare closed-slot losses using the shared B7/B9 partition."""
        from GCA import GCA

        if n_cycles < 1:
            raise ValueError("n_cycles must be positive")
        sim = _switch_benchmark_sim(
            GCA("fawn.csv"), cf, dwell_tau, V_bus=V_bus,
            precharge_times=precharge_times, hold_time=hold_time,
            config_overrides=config_overrides)
        run = _new_plot_run("b7", sim, pullin_mode, recovery_mode, output_dir)
        run.metadata["request"] = dict(n_cycles=n_cycles)
        run.write_metadata()
        startup, pseudo, hard = _plot_benchmark_prefix(
            sim, n_cycles, pullin_mode=pullin_mode, recovery_mode=recovery_mode, export_run=run)
        if not pseudo:
            print(f"B7: no matched completed slot. Diagnostic data saved in {run.directory}.")
            return None
        try:
            components = _loss_components(sim, pseudo, hard)
        except ValueError as exc:
            print(f"B7: {exc}. Loss plot skipped.")
            return None

        labels = list(components["pseudo"])
        colors = dict(zip(labels, ("C0", "C1", "C4", "C3", "C2")))
        rows = []
        for driver in ("pseudo", "hard"):
            budget = components["budgets"][driver]
            print(f"  {driver}: bus={budget['E_bus']*1e9:.6f} nJ, "
                  f"dU_store={budget['dU_store']*1e9:+.6f} nJ, "
                  f"losses={budget['E_irr']*1e9:.6f} nJ, "
                  f"closure={budget['residual_rel']:.2e}")
            for label, value in components[driver].items():
                rows.append(dict(driver=driver, component=label, energy_J=value,
                                 fraction=value / budget["E_irr"]))
        _write_plot_table(run, "loss_components", rows)
        _write_plot_table(run, "loss_budgets",
                          [dict(driver=driver, **budget)
                           for driver, budget in components["budgets"].items()])

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2))
        for ax, driver, title in zip(axes, ("pseudo", "hard"), ("Pseudo-adiabatic", "Matched hard")):
            positive = {label: value for label, value in components[driver].items() if value > 0.0}
            ax.pie(list(positive.values()),
                   autopct=lambda pct: f"{pct:.1f}%" if pct >= 3.0 else "",
                   startangle=90, counterclock=False,
                   colors=[colors[label] for label in positive],
                   textprops={"fontsize": 9},
                   wedgeprops={"edgecolor": "white", "linewidth": 0.8})
            ax.set_title(f"{title}\n{sum(positive.values())*1e9:.3f} nJ dissipated")
            ax.axis("equal")
        handles = [plt.Rectangle((0, 0), 1, 1, color=colors[label]) for label in labels]
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
        title = (f"{run.metadata['pullin_mode']} + {sim.config.return_mode}: "
                 f"{len(pseudo)} measured cycles at {V_bus:g} V, C_F={cf*1e12:g} pF"
                 f"\nStartup is exported separately")
        if sim.config.return_mode == "spring_recovery":
            title = title.replace("Startup is exported separately",
                                  "Spring return vs grounded hard return; startup exported separately")
        recovery_note = _plot_recovery_note(pseudo)
        if recovery_note:
            title += f"\n{recovery_note}"
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0.1, 1, 0.98))
        png = run.save_figure(fig, "loss_partition")
        plt.close(fig)
        if sim.config.return_mode == "spring_recovery":
            trace_path = _plot_spring_return(run, sim, pseudo[0]["result"])
            d = pseudo[0]["result"].cycle_diagnostics
            print(f"  return cycle 1: SG charge={d['return_recovery_charge_to_flying']*1e12:+.6f} pC, "
                  f"collection bank gain={d['return_recovery_flying_energy_change']*1e12:+.6f} pJ, "
                  f"whole-return bank change={d['return_flying_energy_change']*1e12:+.6f} pJ")
            print(f"    mechanical->field={d['return_mechanical_to_electric']*1e12:+.6f} pJ, "
                  f"return bus input={d['return_bus_input']*1e12:+.6f} pJ")
            print(f"  wrote {trace_path}")
        return dict(components, n_cycles=len(pseudo), path=png, run=run)

    def B8_parasitic_charge_bars(cf=478e-12, n_cycles=100,
                                  pullin_mode="isolated_mna", *, dwell_tau=7.0,
                                  V_bus=22.2, recovery_mode=None, precharge_times=None,
                                  hold_time=None, config_overrides=None, output_dir=None):
        """Sum positive per-capacitor stored-energy changes at phase endpoints."""
        from GCA import GCA

        if n_cycles < 1:
            raise ValueError("n_cycles must be positive")
        sim = _switch_benchmark_sim(
            GCA("fawn.csv"), cf, dwell_tau, V_bus=V_bus,
            precharge_times=precharge_times, hold_time=hold_time,
            config_overrides=config_overrides)
        run = _new_plot_run("b8", sim, pullin_mode, recovery_mode, output_dir)
        run.metadata["request"] = dict(n_cycles=n_cycles)
        run.write_metadata()
        startup, pseudo, hard = _plot_benchmark_prefix(
            sim, n_cycles, pullin_mode=pullin_mode, recovery_mode=recovery_mode, export_run=run)
        if not pseudo:
            print(f"B8: no matched completed slot. Diagnostic data saved in {run.directory}.")
            return None
        result = pseudo[-1]["result"]
        phases = list(result.phases) + ([result.wait_phase] if result.wait_phase else [])
        previous = result.initial_state
        switch_gain = gca_gain = total_heat = 0.0
        endpoint_rows = []

        def storage(state):
            capacitance = dict(state.C_extra)
            charges = state_to_qdict(state)
            energies = {name: 0.5 * charge**2 / capacitance[name]
                        for name, charge in charges.items()
                        if name.startswith("C_S") and name in capacitance}
            energies["Cg"] = 0.5 * state.q_g**2 / sim.mech.C_load(state.x)
            return energies

        for phase in phases:
            before, after = storage(previous), storage(phase.state_end)
            for name in sorted(before.keys() | after.keys()):
                change = after.get(name, 0.0) - before.get(name, 0.0)
                gain = max(change, 0.0)
                endpoint_rows.append(dict(phase=phase.phase, capacitor=name,
                                          U_start_J=before.get(name, 0.0),
                                          U_end_J=after.get(name, 0.0), delta_U_J=change,
                                          positive_endpoint_gain_J=gain))
                if name == "Cg":
                    gca_gain += gain
                else:
                    switch_gain += gain
            total_heat += phase.E_R_transfer + phase.E_ground_dump
            previous = phase.state_end
        _write_plot_table(run, "positive_endpoint_storage_gains", endpoint_rows)
        if total_heat <= 0.0:
            print("B8: zero resistor heat in the final measured slot.")
            return None
        gains = [switch_gain, gca_gain]
        ratios = [100.0 * value / total_heat for value in gains]
        recovery_note = _plot_recovery_note(pseudo)
        steady = (_benchmark_tail(pseudo)[0] and not recovery_note
                  and all(slot.get("rank_eligible", True) for slot in pseudo[-5:]))
        basis = "Steady state verified" if steady else "Steady state not verified"
        if recovery_note:
            basis += f"; {recovery_note}"
        _write_plot_table(run, "storage_gain_summary", [
            dict(component=label, positive_endpoint_gain_J=value,
                 slot_resistor_heat_J=total_heat, ratio_percent=ratio,
                 measured_cycle=len(pseudo), steady=steady)
            for label, value, ratio in zip(("Switch capacitors", "Cg"), gains, ratios)])
        print(f"  B8 final measured cycle {len(pseudo)}: {basis.lower()}.")
        print(f"  Positive endpoint storage gains: switches={switch_gain*1e9:.6f} nJ, "
              f"Cg={gca_gain*1e9:.6f} nJ. Slot resistor heat={total_heat*1e9:.6f} nJ.")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.6, 5.4))
        labels = ["Switch capacitors", "GCA capacitor Cg"]
        bars = ax.bar(labels, ratios, color=("C0", "C3"), width=0.55)
        ax.axhline(100.0, color="0.4", ls="--", lw=0.8)
        ax.set_ylabel("Positive endpoint storage gain / slot resistor heat [%]")
        ax.set_title(f"C_F={cf*1e12:g} pF at {V_bus:g} V, measured cycle {len(pseudo)}"
                     f"\n{basis}")
        ax.set_ylim(0.0, max(1.0, max(ratios)) * 1.3)
        for bar, value, ratio in zip(bars, gains, ratios):
            ax.annotate(f"{value*1e9:.4f} nJ\n{ratio:.1f}%",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
        ax.grid(axis="y", alpha=0.25)
        fig.text(0.5, 0.02, "Sum of max(ΔU, 0) per capacitor and phase endpoint.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        png = run.save_figure(fig, "positive_endpoint_storage_gains")
        plt.close(fig)
        return dict(switch_C=switch_gain, gca_C=gca_gain, E_R=total_heat,
                    ratios=ratios, steady=steady, n_cycles=len(pseudo), path=png, run=run)

    def B9_conduction_breakdown(cf=478e-12, n_cycles=100,
                                pullin_mode="isolated_mna", *, dwell_tau=7.0,
                                V_bus=22.2, recovery_mode=None, precharge_times=None,
                                hold_time=None, config_overrides=None, output_dir=None):
        """Resolve the exact Other active resistor heat sector used by B7."""
        from GCA import GCA

        if n_cycles < 1:
            raise ValueError("n_cycles must be positive")
        sim = _switch_benchmark_sim(
            GCA("fawn.csv"), cf, dwell_tau, V_bus=V_bus,
            precharge_times=precharge_times, hold_time=hold_time,
            config_overrides=config_overrides)
        run = _new_plot_run("b9", sim, pullin_mode, recovery_mode, output_dir)
        run.metadata["request"] = dict(n_cycles=n_cycles)
        run.write_metadata()
        startup, pseudo, hard = _plot_benchmark_prefix(
            sim, n_cycles, pullin_mode=pullin_mode, recovery_mode=recovery_mode, export_run=run)
        if not pseudo:
            print(f"B9: no matched completed slot. Diagnostic data saved in {run.directory}.")
            return None
        try:
            components = _loss_components(sim, pseudo, hard)
        except ValueError as exc:
            print(f"B9: {exc}. Breakdown plot skipped.")
            return None
        total = components["pseudo"]["Other active resistor heat"]
        if total <= 0.0:
            print("B9: zero Other active resistor heat.")
            return None
        sector_fraction = total / components["budgets"]["pseudo"]["E_irr"]
        rows = []
        for dimension, breakdown in (("resistor", components["by_resistor"]),
                                     ("phase", components["by_phase"])):
            for name, value in sorted(breakdown.items(), key=lambda item: -item[1]):
                rows.append(dict(dimension=dimension, component=name, energy_J=value,
                                 fraction_of_sector=value / total, sector_energy_J=total))
        _write_plot_table(run, "other_active_resistor_breakdown", rows)
        print(f"  B9 denominator={total*1e9:.6f} nJ, "
              f"{100*sector_fraction:.2f}% of total irreversible loss in B7.")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.0))
        for ax, breakdown, title in (
                (axes[0], components["by_resistor"], "By resistor"),
                (axes[1], components["by_phase"], "By active phase")):
            items = sorted(((name, value) for name, value in breakdown.items() if value > 0.0),
                           key=lambda item: -item[1])
            wedges, *_ = ax.pie(
                [value for _, value in items],
                autopct=lambda pct: f"{pct:.1f}%" if pct >= 3.0 else "",
                startangle=90, counterclock=False, textprops={"fontsize": 8},
                wedgeprops={"edgecolor": "white", "linewidth": 0.7})
            ax.set_title(f"{title}\nTotal {total*1e9:.4f} nJ")
            ax.legend(wedges, [name for name, _ in items], loc="upper center",
                      bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=7)
            ax.axis("equal")
        title = (f"Other active resistor heat: {100*sector_fraction:.2f}% of B7 irreversible loss"
                 f"\n{len(pseudo)} matched cycles, C_F={cf*1e12:g} pF at {V_bus:g} V")
        recovery_note = _plot_recovery_note(pseudo)
        if recovery_note:
            title += f"\n{recovery_note}"
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0.12, 1, 0.98))
        png = run.save_figure(fig, "other_active_resistor_breakdown")
        plt.close(fig)
        return dict(by_switch=components["by_resistor"], by_phase=components["by_phase"],
                    total=total, sector_fraction=sector_fraction, n_cycles=len(pseudo),
                    path=png, run=run)

    def P1_convergence_scan():
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca = GCA("fawn.csv")
        drv = AdiabaticDriverSim(gca=gca, V_bus=22.2, mode='constant_voltage')
        mech = MockMechFromGCA(gca, drv, b_scale=0.2, V_bus=22.2)
        
        print(f"\n[P1 convergence scan]")
        print(f"  {'atol':>8} {'rtol':>8} {'max_step':>10} {'E_src':>12} "
              f"{'E_loss':>12} {'E_impact':>12} {'residual_rel':>12}")
        
        base = None
        base_cfg = _common_cfg_opt(V_bus=22.2, C_F=1e-9)
        # atol is now dimensionless (full-scale fraction), so sweep it
        # directly; rtol/max_step rows show that those knobs are secondary.
        rows = [
            (1e-6, 1e-10, 1e-6), (1e-7, 1e-10, 1e-6),
            (1e-8, 1e-10, 1e-6), (1e-9, 1e-10, 1e-6),
            (1e-10, 1e-10, 1e-6), (1e-12, 1e-10, 1e-6),
            (1e-9, 1e-8, 1e-6), (1e-9, 1e-12, 1e-6),
            (1e-9, 1e-10, 1e-5), (1e-9, 1e-10, 1e-7),
        ]
        for atol, rtol, step in rows:
            cfg = replace(base_cfg, elec_atol=atol, elec_rtol=rtol,
                          elec_max_step=step)
            sim = ThreeStageSim(gca=gca, config=cfg, mech=mech)
            try:
                state0 = sim.startup().state_end
                res = sim.run_cycle_flyingcap3(state0, mechanics="full")
                a = sim.assess_flyingcap_cycle(res)
                print(f"  {atol:>8.0e} {rtol:>8.0e} {step:>10.0e} "
                    f"{a['E_src_total']:>12.5e} {a['E_loss_total']:>12.5e} "
                    f"{a['E_impact_total']:>12.5e} {a['residual_rel']:>12.3e}")
                if base is None and atol == 1e-12 and step == 1e-6:
                    base = (a['E_src_total'], a['E_loss_total'])
            except Exception as e:
                print(f"  {atol:>8.0e} {rtol:>8.0e} {step:>10.0e} "
                      f"EXCEPTION: {type(e).__name__}")
        
        print(f"\n  关键：E_src 对 atol 应不变（终点由电荷守恒决定）；")
        print(f"        E_loss 应在 atol ≤ 1e-9 收敛；若 1e-6→1e-9 变化 >1e-3，")
        print(f"        说明 atol 仍偏大。旧版 SI 标量 atol=1e-6 的 E_loss")
        print(f"        误差约 1.8e-2，且 residual_rel≈4e-3 会让能量账失败。")
        
    def P2_failure_diagnosis():
        from GCA import GCA
        from adiabatic_sim_DoubleTank import AdiabaticDriverSim
        gca = GCA("fawn.csv")
        drv = AdiabaticDriverSim(gca=gca, V_bus=22.2, mode='constant_voltage')

        print(f"\n[P2 failure diagnosis]")
        cases = [
            ("V_bus=15V < V_crit", _common_cfg(V_bus=15.0, t_on=1e-5)),
            ("t_on=1ns 太短",       _common_cfg(V_bus=22.2, t_on=1e-9)),
            ("t_on=10ns 临界",      _common_cfg(V_bus=22.2, t_on=1e-8)),
            ("t_on=1ms 长满充",     _common_cfg(V_bus=22.2, t_on=1e-3,
                                                elec_max_step=1e-5)),
        ]
        for name, cfg in cases:
            sim = ThreeStageSim(gca=gca, config=cfg,
                                mech=MockMechFromGCA(gca, drv, b_scale=0.2,
                                                     V_bus=cfg.V_bus))
            try:
                state0 = sim.startup().state_end
                res = sim.run_cycle_flyingcap3(state0, mechanics="full")
                a = sim.assess_flyingcap_cycle(res)
                print(f"\n  ── {name} ──")
                print(f"    result.status    = {res.status}")
                print(f"    classification   = {a['classification']}")
                print(f"    stage_complete   = {a['stage_complete']}")
                print(f"    L1 integration   = {a['layer_1_integration_ok']}")
                print(f"    L2 equilibrium   = {a['layer_2_equilibrium_ok']}")
                print(f"    L3 mechanical    = {a['layer_3_mechanical_ok']}")
                print(f"    L4 closure       = {a['layer_4_closure_ok']}")
                print(f"    L5 steady        = {a['layer_5_steady_ok']}")
                print(f"    per-phase tf     = {a['layer_2_per_phase_tf']}")
                print(f"    gca V_g_final    = {a['layer_2_gca_V_g_final']:.3e} V"
                      f"   (tol {a['layer_2_V_g_tol_phys']:.3e} V)")
                print(f"    E_src_total      = {a['E_src_total']:.4e}")
                print(f"    saving_ratio     = {a['saving_ratio']*100:+.2f}%")
            except Exception as e:
                print(f"\n  ── {name} ──")
                print(f"    EXCEPTION: {type(e).__name__}: {e}")
    # ==================================================================
    # 主驱动
    # ==================================================================
    # cases = [
    #     ("T1 startup",       T1_startup),
    #     ("T2 precharge_1",   T2_precharge_1),
    #     ("T3 precharge_2",   T3_precharge_2),
    #     ("T4 precharge_3",   T4_precharge_3),
    #     ("T5 recovery_1",    T5_recovery_1),
    #     ("T6 recovery_2",    T6_recovery_2),
    #     ("T7 gca_ground",    T7_gca_ground),
    #     ("T8 reset",         T8_reset),
    #     ("T9 duration=0",    T9_duration_zero),
    #     ("T10 finite-time",  T10_finite_time_analytic),
    #     ("T11 negative E_src", T11_negative_source_work),
    #     ("T12 floating",     T12_floating_network),
    #     ("T13 resistor keep", T13_resistor_preservation),
    #     ("T14 generic cap",  T14_generic_capacitor),
    #     ("T15 transfer endpoint", T15_transfer_fraction_endpoint),
    #     ("T16 parasitic interface", T16_parasitic_interface),
    # ]
    # print("============ 单相 rc-vs-settled ============")
    # results = []
    # for name, fn in cases:
    #     try:
    #         r = fn()
    #         results.append(r)
    #         _print_case_table(r)
    #     except AssertionError as e:
    #         print(f"{name} ASSERTION: {e}")
    #         results.append({"phase": name, "ok": False})
    #     except Exception as e:
    #         print(f"{name} EXCEPTION ({type(e).__name__}): {e}")
    #         results.append({"phase": name, "ok": False})
    # n_ok = sum(1 for r in results if r.get("ok"))
    # print(f"\n单相: {n_ok}/{len(results)} 通过")
    
    print("\n============ 集成层（cycle + assess）============")
    # --- 固化基线：拓扑 / 单相 / MockMech 路径未改，本轮跳过 ---
    # T1–T8, C1/C2, C3, C4, C5, P1 —— 全部 comment

    # --- 本轮必跑：1nF 配置对照 ---
    # C6_opt_real_gca()          # 线性阻尼基线（~10s）
    # C6_real_mech()             # 真实力学接入（~30s，含 probe）
    # C6_real_mech_multi(n=5)
    # C7_real_cf_scan()
    # C8_settled_vs_finite_rc()
    
    # --- 等你贴 C6_real_mech_multi 后加 ---
    # C6_real_mech_multi(n=5)
    # C9_atol_sensitivity()

    # ---- B1/B2: parameterized baseline and equal-cap coarse sweep ----
    #   P3_RUN_B1=1 python Pseudo-3-stage.py
    #   P3_RUN_B2=1 P3_N_CYCLES=3 python Pseudo-3-stage.py
    #   P3_SWITCH_SOLVER=qdae restores the switch-level q-DAE fallback.
    import os
    dwell_tau = float(os.environ.get("P3_SWITCH_DWELL_TAU", "7"))
    if os.environ.get("P3_RUN_B1") == "1":
        B1_baseline_check(
            n_cycles=int(os.environ.get("P3_B1_CYCLES", "2")), dwell_tau=dwell_tau)
    if os.environ.get("P3_RUN_B2") == "1":
        B2_equal_cap_sweep(
            n_cycles=int(os.environ.get("P3_N_CYCLES", "1")),
            topology_model=os.environ.get("P3_B2_TOPO", "legacy"),
            quick=os.environ.get("P3_B2_QUICK", "1") == "1")
    def _environment_case():
        timing = tuple(
            float(os.environ[name]) * 1e-6 if name in os.environ else None
            for name in ("P3_T1_US", "P3_T2_US", "P3_T3_US"))
        overrides = {}
        for env_name, field in (
                ("P3_R_ON_SWITCH", "R_on_switch"), ("P3_R_OFF_SWITCH", "R_off_switch"),
                ("P3_ELEC_RTOL", "elec_rtol"), ("P3_ELEC_ATOL", "elec_atol"),
                ("P3_ELEC_MAX_STEP", "elec_max_step"),
                ("P3_WAIT_ELEC_MAX_STEP", "wait_elec_max_step"),
                ("P3_SWITCH_C_FRAC", "switch_C_frac"),
                ("P3_RETURN_RELEASE_V", "return_release_voltage"),
                ("P3_RETURN_RECOVERY_MARGIN_V", "return_recovery_margin"),
                ("P3_RETURN_SEGMENT_MAX_TIME", "return_segment_max_time")):
            if env_name in os.environ:
                overrides[field] = float(os.environ[env_name])
        if "P3_SWITCH_MOTION_METHOD" in os.environ:
            overrides["switch_motion_method"] = os.environ["P3_SWITCH_MOTION_METHOD"]
        if "P3_RETURN_MODE" in os.environ:
            overrides["return_mode"] = os.environ["P3_RETURN_MODE"]
        if "P3_C_SWITCH_PF" in os.environ:
            value = os.environ["P3_C_SWITCH_PF"]
            overrides["C_switch"] = (None if value.lower() == "none"
                                     else float(value) * 1e-12)
        for env_name, field in (("P3_PULLIN_LOAD_UN", "Fext_pullin"),
                                ("P3_RETURN_LOAD_UN", "Fext_return")):
            if env_name in os.environ:
                overrides[field] = float(os.environ[env_name]) * 1e-6
        if "P3_C_GCA_PAR_PF" in os.environ:
            overrides["parasitics"] = replace(
                ParasiticConfig(),
                C_load_to_ground=float(os.environ["P3_C_GCA_PAR_PF"]) * 1e-12)
        return dict(
            precharge_times=timing if any(t is not None for t in timing) else None,
            hold_time=(float(os.environ["P3_HOLD_US"]) * 1e-6
                       if "P3_HOLD_US" in os.environ else None),
            config_overrides=overrides or None,
            output_dir=os.environ.get("P3_OUTPUT_DIR"))

    benchmark_modes = dict(
        pullin_mode=os.environ.get("P3_PULLIN_MODE", "isolated_mna"),
        recovery_mode=os.environ.get("P3_RECOVERY_MODE"),
        V_bus=float(os.environ.get("P3_V_BUS", "22.2")),
        **_environment_case())
    if os.environ.get("P3_RUN_B3") == "1":
        _cf = os.environ.get("P3_B3_CF_PF", os.environ.get("P3_CF_PF"))
        B3_1kHz_fixed_scan(
            n_cycles=int(os.environ.get("P3_N_CYCLES", "100")),
            cf_list=([float(_cf) * 1e-12] if _cf else None),
            csv_tag=os.environ.get("P3_B3_TAG", ""), dwell_tau=dwell_tau,
            **benchmark_modes)
    if os.environ.get("P3_PLOT_B3") == "1":
        _cf = os.environ.get("P3_B3_CF_PF", os.environ.get("P3_CF_PF"))
        B3_plot_figures(
            n_cycles=int(os.environ.get("P3_N_CYCLES", "100")), dwell_tau=dwell_tau,
            cf_list=([float(_cf) * 1e-12] if _cf else None),
            **benchmark_modes)
    if os.environ.get("P3_RUN_B4") == "1":
        B4_cf_scan(
            cf_min_pf=float(os.environ.get("P3_B4_CF_MIN_PF", "5")),
            cf_max_pf=float(os.environ.get("P3_B4_CF_MAX_PF", "20000")),
            n_points=int(os.environ.get("P3_B4_POINTS", "25")),
            n_cycles=int(os.environ.get("P3_B4_CYCLES", "30")),
            mode=os.environ.get("P3_B4_MODE", "log"),
            csv_tag=os.environ.get("P3_B4_TAG", ""), dwell_tau=dwell_tau,
            **benchmark_modes)
    if os.environ.get("P3_RUN_B5") == "1":
        B5_cf_bar(
            cf_min_pf=float(os.environ.get("P3_B5_CF_MIN_PF", "5")),
            cf_max_pf=float(os.environ.get("P3_B5_CF_MAX_PF", "50000")),
            coarse_points=int(os.environ.get("P3_B5_POINTS", "25")),
            coarse_cycles=int(os.environ.get("P3_B5_CYCLES", "5")),
            n_bars=int(os.environ.get("P3_B5_BARS", "10")),
            final_cycles=int(os.environ.get("P3_B5_FINAL_CYCLES", "100")),
            csv_tag=os.environ.get("P3_B5_TAG", ""), dwell_tau=dwell_tau,
            **benchmark_modes)
    for number, entry in ((6, "P3_PLOT_B6"), (7, "P3_PLOT_B7"),
                          (8, "P3_PLOT_B8"), (9, "P3_PLOT_B9")):
        if os.environ.get(entry) != "1":
            continue
        options = dict(benchmark_modes)
        options["pullin_mode"] = os.environ.get(
            f"P3_B{number}_PULLIN", options["pullin_mode"])
        options["cf"] = float(os.environ.get(
            f"P3_B{number}_CF_PF", os.environ.get("P3_CF_PF", "478"))) * 1e-12
        if number == 6:
            B6_50pf_20000(
                n_sim=int(os.environ.get("P3_B6_SIM_CYCLES", "200")),
                n_total=int(os.environ.get("P3_B6_TOTAL_CYCLES", "20000")),
                dwell_tau=dwell_tau, **options)
        else:
            function = {7: B7_loss_pie, 8: B8_parasitic_charge_bars,
                        9: B9_conduction_breakdown}[number]
            function(n_cycles=int(os.environ.get(f"P3_B{number}_CYCLES", "100")),
                     dwell_tau=dwell_tau, **options)
