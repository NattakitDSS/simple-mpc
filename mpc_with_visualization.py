"""
MPC (Model Predictive Control) — with Live Matplotlib Visualization
====================================================================
Run this script to open an interactive browser-like dashboard showing:

  Panel 1 (top-left)   : 2-D bird's-eye view — reference path, vehicle
                          trajectory, and the current prediction horizon
  Panel 2 (top-right)  : Steering angle δ over time
  Panel 3 (bottom-left): Lateral error e_lat over time
  Panel 4 (bottom-right): Cost J over time

Controls (keyboard):
  SPACE  — pause / resume
  R      — reset simulation
  Q / Esc— quit

Usage:
  pip install numpy scipy matplotlib
  python mpc_with_visualization.py
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import List, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class VehicleState:
    x:   float = 0.0
    y:   float = 0.0
    psi: float = 0.0   # heading [rad]
    v:   float = 5.0   # speed   [m/s]


@dataclass
class TrajectoryPoint:
    x:   float
    y:   float
    psi: float
    v:   float


@dataclass
class MPCParams:
    N:             int   = 10           # prediction horizon steps
    dt:            float = 0.1          # timestep [s]
    L:             float = 2.7          # wheelbase [m]
    Q_lat:         float = 10.0         # lateral error weight
    Q_yaw:         float = 5.0          # heading error weight
    R_steer:       float = 0.01         # steering magnitude weight
    R_rate:        float = 0.1          # steering rate weight
    delta_max:     float = np.deg2rad(30)
    delta_rate_max:float = np.deg2rad(10)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  VEHICLE MODEL
# ─────────────────────────────────────────────────────────────────────────────

def bicycle_model(state: VehicleState, delta: float,
                  L: float, dt: float) -> VehicleState:
    """Euler-discretised kinematic bicycle model."""
    return VehicleState(
        x   = state.x   + state.v * np.cos(state.psi) * dt,
        y   = state.y   + state.v * np.sin(state.psi) * dt,
        psi = state.psi + state.v * np.tan(delta) / L * dt,
        v   = state.v,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 3.  TRAJECTORY UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def find_closest_index(state: VehicleState,
                       traj: List[TrajectoryPoint]) -> int:
    dists = [(state.x - tp.x)**2 + (state.y - tp.y)**2 for tp in traj]
    return int(np.argmin(dists))


def compute_errors(state: VehicleState,
                   ref: TrajectoryPoint) -> Tuple[float, float]:
    dx, dy = state.x - ref.x, state.y - ref.y
    e_lat  = -np.sin(ref.psi) * dx + np.cos(ref.psi) * dy
    e_yaw  = np.arctan2(np.sin(state.psi - ref.psi),
                        np.cos(state.psi - ref.psi))
    return e_lat, e_yaw


# ─────────────────────────────────────────────────────────────────────────────
# 4.  COST FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def mpc_cost(U_flat: np.ndarray,
             state: VehicleState,
             traj: List[TrajectoryPoint],
             ref_start: int,
             prev_delta: float,
             p: MPCParams) -> float:
    J, cur, prev_d = 0.0, state, prev_delta
    for i in range(p.N):
        delta   = U_flat[i]
        ref_idx = min(ref_start + i, len(traj) - 1)
        e_lat, e_yaw = compute_errors(cur, traj[ref_idx])
        J += p.Q_lat   * e_lat**2
        J += p.Q_yaw   * e_yaw**2
        J += p.R_steer * delta**2
        J += p.R_rate  * (delta - prev_d)**2
        cur    = bicycle_model(cur, delta, p.L, p.dt)
        prev_d = delta
    return J


# ─────────────────────────────────────────────────────────────────────────────
# 5.  CONSTRAINTS & BOUNDS
# ─────────────────────────────────────────────────────────────────────────────

def build_constraints(prev_delta: float, p: MPCParams) -> list:
    cons = []
    for i in range(p.N):
        ref = prev_delta if i == 0 else None
        if i == 0:
            cons += [
                {'type':'ineq','fun': lambda U,i=i: p.delta_rate_max-(U[i]-prev_delta)},
                {'type':'ineq','fun': lambda U,i=i: p.delta_rate_max+(U[i]-prev_delta)},
            ]
        else:
            cons += [
                {'type':'ineq','fun': lambda U,i=i: p.delta_rate_max-(U[i]-U[i-1])},
                {'type':'ineq','fun': lambda U,i=i: p.delta_rate_max+(U[i]-U[i-1])},
            ]
    return cons


def build_bounds(p: MPCParams) -> list:
    return [(-p.delta_max, p.delta_max)] * p.N


# ─────────────────────────────────────────────────────────────────────────────
# 6.  MPC SOLVE  (one cycle)
# ─────────────────────────────────────────────────────────────────────────────

def mpc_solve(state: VehicleState,
              traj: List[TrajectoryPoint],
              prev_delta: float,
              p: MPCParams) -> Tuple[float, np.ndarray, float]:
    ref_start = find_closest_index(state, traj)
    U_init    = np.full(p.N, prev_delta)
    result    = minimize(
        fun         = mpc_cost,
        x0          = U_init,
        args        = (state, traj, ref_start, prev_delta, p),
        method      = 'SLSQP',
        bounds      = build_bounds(p),
        constraints = build_constraints(prev_delta, p),
        options     = {'maxiter': 200, 'ftol': 1e-6},
    )
    U_opt         = result.x
    delta_applied = float(np.clip(U_opt[0], -p.delta_max, p.delta_max))
    return delta_applied, U_opt, result.fun


def get_predicted_path(state: VehicleState,
                       U_opt: np.ndarray,
                       p: MPCParams) -> Tuple[List[float], List[float]]:
    """Rollout prediction horizon for plotting."""
    xs, ys, cur = [state.x], [state.y], state
    for delta in U_opt:
        cur = bicycle_model(cur, delta, p.L, p.dt)
        xs.append(cur.x)
        ys.append(cur.y)
    return xs, ys


# ─────────────────────────────────────────────────────────────────────────────
# 7.  REFERENCE TRAJECTORY BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def _resample_waypoints(wx: np.ndarray, wy: np.ndarray,
                         n_pts: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resample a polyline defined by waypoints (wx, wy) into n_pts
    uniformly-spaced points along arc length.
    This preserves sharp corners — no smoothing applied.
    """
    # cumulative arc-length along the original waypoints
    dists  = np.sqrt(np.diff(wx)**2 + np.diff(wy)**2)
    s      = np.concatenate([[0.0], np.cumsum(dists)])
    s_new  = np.linspace(0, s[-1], n_pts)
    xs_out = np.interp(s_new, s, wx)
    ys_out = np.interp(s_new, s, wy)
    return xs_out, ys_out


def make_trajectory(shape: str = 'sine', scale: float = 1.0) -> List[TrajectoryPoint]:
    """
    Build a reference trajectory.

    Parameters
    ----------
    shape : str
      'sine'         — smooth sinusoidal wave
      'figure8'      — figure-8 loop
      'lane_change'  — smooth double lane change (sigmoid)
      'zigzag'       — sharp alternating zig-zag corners
      'square'       — 90° right-angle turns (city block)
      'slalom'       — tight slalom gates with sharp entry/exit
      'sharp_mix'    — mix of straights, sharp turns and a hairpin
    scale : float
      Uniform scale factor applied to ALL x/y coordinates.
      scale=1.0  → default size  (e.g. zigzag spans ~64 m)
      scale=2.0  → double size   (zigzag spans ~128 m)
      scale=0.5  → half size     (zigzag spans ~32 m)
      Corner sharpness is preserved — only distances change.
    """
    if shape == 'sine':
        xs   = np.linspace(0, 60, 400) * scale
        ys   = 2.5 * scale * np.sin(xs / (9.0 * scale))
        psis = np.arctan2(np.gradient(ys, xs), np.ones_like(xs))
        return [TrajectoryPoint(x=xs[i], y=ys[i], psi=psis[i], v=5.0)
                for i in range(len(xs))]

    elif shape == 'figure8':
        t    = np.linspace(0, 2 * np.pi, 400)
        xs   = 12 * scale * np.sin(t)
        ys   =  6 * scale * np.sin(2 * t)
        psis = np.arctan2(np.gradient(ys), np.gradient(xs))
        return [TrajectoryPoint(x=xs[i], y=ys[i], psi=psis[i], v=5.0)
                for i in range(len(xs))]

    elif shape == 'lane_change':
        xs_base = np.linspace(0, 60, 400)
        ys_base = 1.8 / (1 + np.exp(-0.5 * (xs_base - 20))) + \
                  1.8 / (1 + np.exp(-0.5 * (xs_base - 45))) - 1.8
        xs   = xs_base * scale
        ys   = ys_base * scale
        psis = np.arctan2(np.gradient(ys, xs), np.ones_like(xs))
        return [TrajectoryPoint(x=xs[i], y=ys[i], psi=psis[i], v=5.0)
                for i in range(len(xs))]

    # ── Sharp-corner trajectories ──────────────────────────────────────

    elif shape == 'zigzag':
        wx = np.array([ 0,  8, 16, 24, 32, 40, 48, 56, 64], dtype=float) * scale
        wy = np.array([ 0,  4,  0,  4,  0,  4,  0,  4,  0], dtype=float) * scale
        xs, ys = _resample_waypoints(wx, wy, 500)

    elif shape == 'square':
        wx = np.array([ 0, 20, 20,  0,  0], dtype=float) * scale
        wy = np.array([ 0,  0,  8,  8, 16], dtype=float) * scale
        xs, ys = _resample_waypoints(wx, wy, 500)

    elif shape == 'slalom':
        wx = np.array([ 0,  5, 10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=float) * scale
        wy = np.array([ 0,  0,  5,  5,  0,  0, -5, -5,  0,  0,  5], dtype=float) * scale
        xs, ys = _resample_waypoints(wx, wy, 500)

    elif shape == 'sharp_mix':
        wx = np.array([ 0, 15, 20, 20, 35, 40, 40, 30, 25, 25, 40], dtype=float) * scale
        wy = np.array([ 0,  0,  3,  9,  9,  6,  0, -2,  0,  6,  6], dtype=float) * scale
        xs, ys = _resample_waypoints(wx, wy, 600)

    else:
        raise ValueError(
            f"Unknown shape '{shape}'. "
            "Choose: sine | figure8 | lane_change | "
            "zigzag | square | slalom | sharp_mix"
        )

    dx   = np.gradient(xs)
    dy   = np.gradient(ys)
    psis = np.arctan2(dy, dx)
    return [TrajectoryPoint(x=xs[i], y=ys[i], psi=psis[i], v=5.0)
            for i in range(len(xs))]


# ─────────────────────────────────────────────────────────────────────────────
# 8.  VISUALIZER
# ─────────────────────────────────────────────────────────────────────────────

class MPCVisualizer:
    """
    4-panel live dashboard:
      [0] Bird's-eye: path, vehicle, prediction horizon
      [1] Steering angle δ(t)
      [2] Lateral error e_lat(t)
      [3] Cost J(t)
    """

    # ── Dark theme colours ────────────────────────────────────────────────
    C_BG      = '#0d0f14'
    C_PANEL   = '#13161e'
    C_BORDER  = '#252a38'
    C_REF     = '#378ADD'    # reference path — blue
    C_HIST    = '#4cffb0'    # vehicle history — green
    C_PRED    = '#ffb347'    # prediction horizon — amber
    C_CAR     = '#b388ff'    # vehicle box — purple
    C_ERR     = '#ff5c6a'    # error indicators — red
    C_STEER   = '#00e5ff'    # steering plot — cyan
    C_COST    = '#ff5c6a'    # cost plot — red
    C_TEXT    = '#e2e6f0'
    C_MUTED   = '#5c6480'
    C_GRID    = '#1e2230'

    def __init__(self,
                 traj_shape: str   = 'sine',
                 n_steps:    int   = 120,
                 scale:      float = 1.0,
                 p:          MPCParams = None):

        self.p       = p or MPCParams()
        self.traj    = make_trajectory(traj_shape, scale=scale)
        self.n_steps = n_steps
        self._init_sim()
        self._build_figure()
        self._paused = False
        self._step   = 0

    # ── Simulation state ──────────────────────────────────────────────────

    def _init_sim(self):
        """Reset all simulation state."""
        self.state      = VehicleState(x=0.0, y=0.8, psi=0.05, v=5.0)
        self.prev_delta = 0.0
        self.hist_x     = []
        self.hist_y     = []
        self.t_arr      = []
        self.delta_arr  = []
        self.elat_arr   = []
        self.cost_arr   = []
        self.pred_xs    = []
        self.pred_ys    = []
        self._done      = False

    # ── Figure setup ─────────────────────────────────────────────────────

    def _build_figure(self):
        matplotlib.rcParams.update({
            'figure.facecolor':   self.C_BG,
            'axes.facecolor':     self.C_PANEL,
            'axes.edgecolor':     self.C_BORDER,
            'axes.labelcolor':    self.C_TEXT,
            'axes.titlecolor':    self.C_TEXT,
            'xtick.color':        self.C_MUTED,
            'ytick.color':        self.C_MUTED,
            'grid.color':         self.C_GRID,
            'grid.linewidth':     0.6,
            'text.color':         self.C_TEXT,
            'font.family':        'monospace',
            'font.size':          9,
            'axes.titlesize':     10,
            'axes.titleweight':   'bold',
        })

        self.fig = plt.figure(figsize=(14, 8))
        self.fig.patch.set_facecolor(self.C_BG)
        self.fig.canvas.manager.set_window_title('MPC Controller Visualizer')

        gs = gridspec.GridSpec(
            2, 2,
            figure      = self.fig,
            hspace      = 0.42,
            wspace      = 0.30,
            left        = 0.07,
            right       = 0.97,
            top         = 0.88,
            bottom      = 0.08,
        )

        self.ax_map   = self.fig.add_subplot(gs[0, 0])   # bird's-eye
        self.ax_steer = self.fig.add_subplot(gs[0, 1])   # steering
        self.ax_elat  = self.fig.add_subplot(gs[1, 0])   # lateral error
        self.ax_cost  = self.fig.add_subplot(gs[1, 1])   # cost

        self._style_axes()
        self._add_legend()
        self._add_title()
        self._add_param_text()
        self._connect_keys()

    def _style_axes(self):
        titles = [
            ('Bird\'s-eye view',   self.ax_map),
            ('Steering angle δ',   self.ax_steer),
            ('Lateral error e_lat',self.ax_elat),
            ('Cost J',             self.ax_cost),
        ]
        for title, ax in titles:
            ax.set_title(title, pad=8, loc='left')
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.tick_params(labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor(self.C_BORDER)

        self.ax_map.set_aspect('equal', adjustable='datalim')
        self.ax_map.set_xlabel('x [m]')
        self.ax_map.set_ylabel('y [m]')

        self.ax_steer.set_xlabel('step')
        self.ax_steer.set_ylabel('δ [deg]')
        self.ax_steer.axhline( np.rad2deg(self.p.delta_max),
                               color=self.C_ERR, lw=0.8, ls=':', alpha=0.6)
        self.ax_steer.axhline(-np.rad2deg(self.p.delta_max),
                               color=self.C_ERR, lw=0.8, ls=':', alpha=0.6)

        self.ax_elat.set_xlabel('step')
        self.ax_elat.set_ylabel('e_lat [m]')
        self.ax_elat.axhline(0, color=self.C_MUTED, lw=0.8, ls='--', alpha=0.5)

        self.ax_cost.set_xlabel('step')
        self.ax_cost.set_ylabel('J')

    def _add_legend(self):
        handles = [
            mpatches.Patch(color=self.C_REF,   label='Reference path'),
            mpatches.Patch(color=self.C_HIST,  label='Vehicle history'),
            mpatches.Patch(color=self.C_PRED,  label='Prediction horizon'),
            mpatches.Patch(color=self.C_CAR,   label='Vehicle'),
        ]
        self.ax_map.legend(
            handles        = handles,
            loc            = 'upper right',
            fontsize       = 8,
            facecolor      = self.C_PANEL,
            edgecolor      = self.C_BORDER,
            labelcolor     = self.C_TEXT,
            framealpha     = 0.9,
        )

    def _add_title(self):
        self.fig.text(
            0.5, 0.96,
            'MPC Controller — Live Simulation Dashboard',
            ha='center', va='top',
            fontsize=13, fontweight='bold',
            color=self.C_TEXT,
        )
        self.fig.text(
            0.5, 0.925,
            'SPACE = pause/resume   |   R = reset   |   Q / Esc = quit',
            ha='center', va='top',
            fontsize=8, color=self.C_MUTED,
        )

    def _add_param_text(self):
        p = self.p
        txt = (
            f'N={p.N}  dt={p.dt}s  L={p.L}m  '
            f'Q_lat={p.Q_lat}  Q_yaw={p.Q_yaw}  '
            f'R_steer={p.R_steer}  R_rate={p.R_rate}  '
            f'δ_max={np.rad2deg(p.delta_max):.0f}°'
        )
        self.param_txt = self.fig.text(
            0.5, 0.895,
            txt,
            ha='center', va='top',
            fontsize=8, color=self.C_MUTED,
            fontfamily='monospace',
        )

    # ── Keyboard callbacks ────────────────────────────────────────────────

    def _connect_keys(self):
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

    def _on_key(self, event):
        if event.key == ' ':
            self._paused = not self._paused
        elif event.key in ('r', 'R'):
            self._step = 0
            self._init_sim()
        elif event.key in ('q', 'Q', 'escape'):
            plt.close('all')

    # ── Draw one vehicle box ──────────────────────────────────────────────

    def _draw_vehicle(self, ax, state: VehicleState):
        car_l, car_w = 3.0, 1.6
        corners = np.array([
            [-car_l/2, -car_w/2],
            [ car_l/2, -car_w/2],
            [ car_l/2,  car_w/2],
            [-car_l/2,  car_w/2],
        ])
        c, s = np.cos(state.psi), np.sin(state.psi)
        R    = np.array([[c, -s], [s, c]])
        rot  = (R @ corners.T).T
        cx, cy = state.x, state.y
        box = plt.Polygon(
            rot + [cx, cy],
            closed     = True,
            facecolor  = self.C_CAR,
            edgecolor  = '#ffffff',
            linewidth  = 1.2,
            alpha      = 0.9,
            zorder     = 10,
        )
        ax.add_patch(box)

        # Arrow showing heading direction
        dx = 2.5 * np.cos(state.psi)
        dy = 2.5 * np.sin(state.psi)
        ax.annotate(
            '', xy=(cx + dx, cy + dy), xytext=(cx, cy),
            arrowprops=dict(arrowstyle='->', color='#ffffff',
                            lw=1.5, mutation_scale=12),
            zorder=11,
        )

    # ── Single animation frame ────────────────────────────────────────────

    def _update(self, frame):
        if self._paused or self._done:
            return

        # ── MPC solve ──────────────────────────────────────────────────
        delta, U_opt, cost_val = mpc_solve(
            self.state, self.traj, self.prev_delta, self.p)

        # ── Log ────────────────────────────────────────────────────────
        ref_idx       = find_closest_index(self.state, self.traj)
        e_lat, e_yaw  = compute_errors(self.state, self.traj[ref_idx])
        self.hist_x.append(self.state.x)
        self.hist_y.append(self.state.y)
        self.t_arr.append(self._step)
        self.delta_arr.append(np.rad2deg(delta))
        self.elat_arr.append(e_lat)
        self.cost_arr.append(cost_val)
        self.pred_xs, self.pred_ys = get_predicted_path(self.state, U_opt, self.p)

        # ── Propagate ──────────────────────────────────────────────────
        self.state      = bicycle_model(self.state, delta, self.p.L, self.p.dt)
        self.prev_delta = delta
        self._step     += 1

        # Check end of trajectory
        if ref_idx >= len(self.traj) - self.p.N - 2 or self._step >= self.n_steps:
            self._done = True

        # ── Redraw all axes ────────────────────────────────────────────
        self._redraw(e_lat, delta, cost_val)

    def _redraw(self, e_lat, delta, cost_val):

        # ── Panel 0: Bird's-eye view ───────────────────────────────────
        ax = self.ax_map
        ax.cla()
        self._style_single(ax, "Bird's-eye view", 'x [m]', 'y [m]')
        ax.set_aspect('equal', adjustable='datalim')

        # Reference path
        rx = [tp.x for tp in self.traj]
        ry = [tp.y for tp in self.traj]
        ax.plot(rx, ry, '--', color=self.C_REF, lw=1.4,
                alpha=0.7, label='Reference path', zorder=2)

        # Vehicle history
        if len(self.hist_x) > 1:
            ax.plot(self.hist_x, self.hist_y, '-',
                    color=self.C_HIST, lw=2.0, label='Vehicle history', zorder=3)

        # Prediction horizon
        if self.pred_xs:
            ax.plot(self.pred_xs, self.pred_ys, '-o',
                    color=self.C_PRED, lw=1.5, ms=4,
                    alpha=0.85, label='Prediction', zorder=4)

        # Lateral error line  (current position → closest ref point)
        ref_idx = find_closest_index(self.state, self.traj)
        ref     = self.traj[ref_idx]
        ax.plot([self.state.x, ref.x], [self.state.y, ref.y],
                color=self.C_ERR, lw=1.2, ls=':', alpha=0.8, zorder=5)

        # Vehicle box + heading arrow
        self._draw_vehicle(ax, self.state)

        # Keep view centred on vehicle
        wx, wy = 30, 14
        ax.set_xlim(self.state.x - wx/2, self.state.x + wx/2)
        ax.set_ylim(self.state.y - wy/2, self.state.y + wy/2)

        # HUD text overlay
        hud = (
            f" step={self._step:3d}   "
            f"x={self.state.x:6.1f}m   "
            f"y={self.state.y:+5.2f}m\n"
            f" δ={np.rad2deg(delta):+5.1f}°   "
            f"e_lat={e_lat:+.3f}m   "
            f"J={cost_val:.2f}"
        )
        ax.text(
            0.01, 0.02, hud,
            transform=ax.transAxes,
            fontsize=8, va='bottom',
            color='#c0ffd0',
            fontfamily='monospace',
            bbox=dict(facecolor=self.C_PANEL, alpha=0.7,
                      edgecolor=self.C_BORDER, boxstyle='round,pad=0.3'),
            zorder=20,
        )

        self._add_legend()

        # ── Panel 1: Steering ──────────────────────────────────────────
        ax = self.ax_steer
        ax.cla()
        self._style_single(ax, 'Steering angle δ', 'step', 'δ [deg]')
        ax.axhline( np.rad2deg(self.p.delta_max), color=self.C_ERR,
                    lw=0.8, ls=':', alpha=0.5, label='±δ_max')
        ax.axhline(-np.rad2deg(self.p.delta_max), color=self.C_ERR,
                    lw=0.8, ls=':', alpha=0.5)
        ax.fill_between(
            self.t_arr, self.delta_arr, 0,
            color=self.C_STEER, alpha=0.15)
        ax.plot(self.t_arr, self.delta_arr,
                color=self.C_STEER, lw=1.8, zorder=3)
        if self.t_arr:
            ax.scatter(self.t_arr[-1], self.delta_arr[-1],
                       color=self.C_STEER, s=40, zorder=5, edgecolors='white', lw=0.8)
        ax.set_ylim(-np.rad2deg(self.p.delta_max)*1.3,
                     np.rad2deg(self.p.delta_max)*1.3)

        # ── Panel 2: Lateral error ─────────────────────────────────────
        ax = self.ax_elat
        ax.cla()
        self._style_single(ax, 'Lateral error  e_lat', 'step', 'e_lat [m]')
        ax.axhline(0, color=self.C_MUTED, lw=0.8, ls='--', alpha=0.5)
        # Colour fill: red when positive, blue when negative
        arr = np.array(self.elat_arr)
        t   = np.array(self.t_arr)
        if len(t) > 1:
            ax.fill_between(t, arr, 0,
                            where=(arr >= 0), color=self.C_ERR,  alpha=0.25)
            ax.fill_between(t, arr, 0,
                            where=(arr <  0), color=self.C_REF,  alpha=0.25)
        ax.plot(t, arr, color=self.C_HIST, lw=1.8, zorder=3)
        if len(t):
            ax.scatter(t[-1], arr[-1],
                       color=self.C_HIST, s=40, zorder=5,
                       edgecolors='white', lw=0.8)

        # ── Panel 3: Cost ──────────────────────────────────────────────
        ax = self.ax_cost
        ax.cla()
        self._style_single(ax, 'Cost  J', 'step', 'J')
        ax.fill_between(self.t_arr, self.cost_arr,
                        color=self.C_COST, alpha=0.2)
        ax.plot(self.t_arr, self.cost_arr,
                color=self.C_COST, lw=1.8, zorder=3)
        if self.t_arr:
            ax.scatter(self.t_arr[-1], self.cost_arr[-1],
                       color=self.C_COST, s=40, zorder=5,
                       edgecolors='white', lw=0.8)
            # Running minimum line
            run_min = np.minimum.accumulate(self.cost_arr)
            ax.plot(self.t_arr, run_min,
                    color=self.C_MUTED, lw=0.9, ls='--', alpha=0.6,
                    label='running min')
            ax.legend(fontsize=7, facecolor=self.C_PANEL,
                      edgecolor=self.C_BORDER, labelcolor=self.C_TEXT)

        # Pause / done overlay
        if self._paused:
            self.fig.text(0.5, 0.5, 'PAUSED',
                          ha='center', va='center',
                          fontsize=36, fontweight='bold',
                          color='white', alpha=0.15,
                          transform=self.fig.transFigure)
        if self._done:
            self.fig.text(0.5, 0.5, 'COMPLETE',
                          ha='center', va='center',
                          fontsize=36, fontweight='bold',
                          color=self.C_GREEN if hasattr(self,'C_GREEN') else '#4cffb0',
                          alpha=0.15,
                          transform=self.fig.transFigure)

    def _style_single(self, ax, title, xlabel, ylabel):
        ax.set_facecolor(self.C_PANEL)
        ax.set_title(title, pad=6, loc='left',
                     fontsize=9, fontweight='bold', color=self.C_TEXT)
        ax.set_xlabel(xlabel, fontsize=8, color=self.C_MUTED)
        ax.set_ylabel(ylabel, fontsize=8, color=self.C_MUTED)
        ax.tick_params(colors=self.C_MUTED, labelsize=7)
        ax.grid(True, color=self.C_GRID, lw=0.6, linestyle='--', alpha=0.6)
        for spine in ax.spines.values():
            spine.set_edgecolor(self.C_BORDER)

    # ── Run ───────────────────────────────────────────────────────────────

    def run(self, interval_ms: int = 150):
        """Start the live animation. interval_ms controls simulation speed."""
        self.anim = FuncAnimation(
            self.fig,
            self._update,
            frames   = self.n_steps,
            interval = interval_ms,
            repeat   = False,
            cache_frame_data = False,
        )
        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 9.  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='MPC Visualizer')
    parser.add_argument('--shape', default='zigzag',
                        choices=['sine','figure8','lane_change',
                                 'zigzag','square','slalom','sharp_mix'],
                        help='Reference trajectory shape')
    parser.add_argument('--N',    type=int,   default=10,  help='Prediction horizon')
    parser.add_argument('--dt',   type=float, default=0.1, help='Timestep [s]')
    parser.add_argument('--Q_lat',type=float, default=10.0,help='Lateral error weight')
    parser.add_argument('--Q_yaw',type=float, default=5.0, help='Heading error weight')
    parser.add_argument('--R_steer',type=float,default=0.01,help='Steering weight')
    parser.add_argument('--R_rate', type=float,default=0.1, help='Steering rate weight')
    parser.add_argument('--scale', type=float, default=1.0,
                        help='Uniform scale factor for trajectory size '
                             '(e.g. 2.0 = double size, 0.5 = half size)')
    parser.add_argument('--steps', type=int,  default=120, help='Max simulation steps')
    parser.add_argument('--speed', type=int,  default=150, help='Frame interval [ms]')
    args = parser.parse_args()

    p = MPCParams(
        N             = args.N,
        dt            = args.dt,
        Q_lat         = args.Q_lat,
        Q_yaw         = args.Q_yaw,
        R_steer       = args.R_steer,
        R_rate        = args.R_rate,
        delta_max     = np.deg2rad(30),
        delta_rate_max= np.deg2rad(10),
    )

    print("=" * 60)
    print("  MPC Controller — Live Visualization")
    print("=" * 60)
    print(f"  Trajectory : {args.shape}  (scale={args.scale}x)")
    print(f"  Horizon N  : {p.N}   dt={p.dt}s")
    print(f"  Weights    : Q_lat={p.Q_lat}  Q_yaw={p.Q_yaw}")
    print(f"               R_steer={p.R_steer}  R_rate={p.R_rate}")
    print(f"  Steps      : {args.steps}")
    print("  Controls   : SPACE=pause  R=reset  Q/Esc=quit")
    print("=" * 60)

    viz = MPCVisualizer(traj_shape=args.shape, n_steps=args.steps,
                        scale=args.scale, p=p)
    viz.run(interval_ms=args.speed)

# Command
# python mpc_with_visualization.py --shape slalom --scale 2.5 --N 10