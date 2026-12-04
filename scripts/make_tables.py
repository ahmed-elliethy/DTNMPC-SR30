"""Tables 3-11 of the paper, Fig. 10, and ``numbers.json``.

Post-processing only: every value is read from the logs written by the
experiment scripts in ``results/`` (no simulation is run).  Tables go to
``results/tables`` (CSV + LaTeX), the figure to ``results/figures``, and a
summary of every number quoted in the paper, with the log it comes from, to
``results/numbers.json``.

    python scripts/make_tables.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from _common import MODELS_ROOT, RESULTS_ROOT

from dtnmpc.config import Health, Settings
from dtnmpc.plots import C, INK, INK2, plt, save
from dtnmpc.tables import write_table

#: fixed conditions on the degradation segment h0 -> h_max (h_1, h_2, h_3, h_max)
LEVELS = {"hd": (0.65, 0.79), "moderate": (0.63, 0.77), "severe": (0.62, 0.76), "hmax": (0.61, 0.75)}
#: mild and single-component conditions (h_m, h_C, h_T), only in Table "extended"
EXTRA_LEVELS = {"mild": (0.67, 0.80), "comp_only": (0.65, 0.81), "turb_only": (0.68, 0.79)}
ALL_LEVELS = {**LEVELS, **EXTRA_LEVELS}
LEVEL_NAME = {"hd": "$h_1=(0.65,0.79)$", "moderate": "$h_2=(0.63,0.77)$", "severe": "$h_3=(0.62,0.76)$",
              "hmax": "$h_{\\max}=(0.61,0.75)$", "mild": "$h_m=(0.67,0.80)$",
              "comp_only": "$h_C=(0.65,0.81)$", "turb_only": "$h_T=(0.68,0.79)$"}
METHODS = ["PB-MPC-D", "PB-MPC-O", "NN-MPC-D", "NN-MPC-O", "DD-MPC-D", "DD-MPC-O"]
SEEDS = [4, 11, 12, 13, 14]
DU_MAX = 1e-4
U_MAX = 0.0037
N_LIM = (40000.0, 80000.0)
T3_LIM = 1100.0
NUM: dict = {}


def note(key, value, source):
    NUM[key] = {"value": value, "source": str(source)}
    return value


def load_ext(res, lv, m, seed):
    d = np.load(res / "extended" / lv / f"{m}_seed{seed}.npz")
    X, U, T3, ref, at = d["X"], d["U"], d["T3"], d["ref"], d["action_time"]
    return {"N": X[1:, 0], "U": U, "u": U[1:], "T3": T3, "ref": ref, "at": at,
            "fo": int(d["flameout_step"])}


def idle_floor(s, lv):
    return s.u_min_at(Health(*ALL_LEVELS[lv]))


# --------------------------------------------------------------------------- main / ablation
def main_tables(res, out, s):
    rows = []
    for m in METHODS:
        E = [np.mean(np.abs(r["N"] - r["ref"])) for r in (load_ext(res, "hd", m, sd) for sd in SEEDS)]
        T = [np.mean(load_ext(res, "hd", m, sd)["at"]) for sd in SEEDS]
        r4 = load_ext(res, "hd", m, 4)
        rows.append({"method": m, "err4": float(np.mean(np.abs(r4["N"] - r4["ref"]))),
                     "err": float(np.mean(E)), "err_sd": float(np.std(E, ddof=1)),
                     "t_ms": 1e3 * float(np.mean(T)), "T3": float(np.max(r4["T3"])),
                     "err_pm": f"{np.mean(E):.0f} $\\pm$ {np.std(E, ddof=1):.0f}"})
    src = res / "extended" / "hd"
    for r in rows:
        note(f"hd_{r['method']}_err_mean", r["err"], src)
        note(f"hd_{r['method']}_err_seed4", r["err4"], src)
        note(f"hd_{r['method']}_t_ms", r["t_ms"], src)
    cols = [("method", "Method", "s"), ("t_ms", "Mean action time [ms]", ".3g"),
            ("err_pm", "Mean RPM error (5 seeds)", "s"), ("err4", "Seed 4 RPM error", ".0f"),
            ("T3", "Peak $T_{03}$, seed 4 [K]", ".0f")]
    main = [r for r in rows if r["method"] in ("PB-MPC-D", "PB-MPC-O", "NN-MPC-D")]
    abl = [r for r in rows if r["method"] in ("NN-MPC-D", "NN-MPC-O", "DD-MPC-D", "DD-MPC-O")]
    write_table(main, cols, out / "main_results", label="tab:main_results",
                caption="Main comparison on the degraded engine $h_1$ (5 reference seeds).")
    write_table(abl, cols, out / "ablation_results", label="tab:ablation_results",
                caption="Ablation on the degraded engine $h_1$ (5 reference seeds).")
    by = {r["method"]: r for r in rows}
    for a, b in (("PB-MPC-D", "NN-MPC-D"), ("PB-MPC-O", "NN-MPC-D"), ("DD-MPC-D", "NN-MPC-D")):
        note(f"speedup_{a}_over_{b}", by[a]["t_ms"] / by[b]["t_ms"], src)
    for a in ("PB-MPC-D", "DD-MPC-D"):
        note(f"err_gap_NN-MPC-D_vs_{a}_pct", 100 * (by["NN-MPC-D"]["err"] / by[a]["err"] - 1), src)
    for a, b in (("NN-MPC-D", "NN-MPC-O"), ("DD-MPC-D", "DD-MPC-O"), ("PB-MPC-D", "PB-MPC-O")):
        note(f"adapt_gain_{a}_pct", 100 * (1 - by[a]["err"] / by[b]["err"]), src)
    return rows


# --------------------------------------------------------------------------- constraints / safety
def constraint_tables(res, out, s):
    rows, worst = [], {}
    for m in ["PB-MPC-D", "NN-MPC-O", "DD-MPC-D", "NN-MPC-D"]:
        r = load_ext(res, "hd", m, 4)
        lo = idle_floor(s, "hd")
        du = np.abs(np.diff(r["U"]))
        v_u = int(np.sum((r["u"] < lo - 1e-9) | (r["u"] > U_MAX + 1e-9)))
        v_du = int(np.sum(du > DU_MAX + 1e-9))
        v_N = int(np.sum((r["N"] < N_LIM[0]) | (r["N"] > N_LIM[1])))
        v_T = int(np.sum(r["T3"] > T3_LIM))
        rows.append({"q": m, "u": f"{r['u'].min():.5f} / {r['u'].max():.5f}", "du": f"{du.max():.2e}",
                     "N": f"{r['N'].min():.0f} / {r['N'].max():.0f}", "T3": f"{r['T3'].max():.0f}",
                     "viol": f"{v_u} / {v_du} / {v_N} / {v_T}", "Nmax": float(r["N"].max()),
                     "T3max": float(r["T3"].max())})
    # transpose: quantities as rows, methods as columns
    q = [("u", "Min / max $W_f$ [kg/s] ($u_{\\min}(h)$ / 0.0037)"),
         ("du", "Max $|\\Delta W_f|$ [kg/s] ($10^{-4}$)"),
         ("N", "Min / max $N$ [rpm] (40{,}000 / 80{,}000)"),
         ("T3", "Peak $T_{03}$ [K] (1100, monitored)"),
         ("viol", "Violating samples ($W_f$ / $\\Delta W_f$ / $N$ / $T_{03}$)")]
    trows = [{"q": lab, **{r["q"]: r[k] for r in rows}} for k, lab in q]
    write_table(trows, [("q", "Quantity (limit)", "s")] + [(r["q"], r["q"], "s") for r in rows],
                out / "constraints", label="tab:constraints",
                caption="Constraint satisfaction in closed loop on $h_1$ (seed 4).")
    # worst case over every level, seed and method
    for lv in LEVELS:
        lo = idle_floor(s, lv)
        for m in METHODS:
            for sd in SEEDS:
                r = load_ext(res, lv, m, sd)
                du = np.abs(np.diff(r["U"]))
                w = worst.setdefault(m, {"du": 0, "Nmax": 0, "Nmin": 1e9, "T3": 0, "v_u": 0, "v_du": 0,
                                         "v_N": 0, "v_T3": 0, "n": 0, "fo": 0})
                w["du"] = max(w["du"], float(du.max())); w["Nmax"] = max(w["Nmax"], float(r["N"].max()))
                w["Nmin"] = min(w["Nmin"], float(r["N"].min())); w["T3"] = max(w["T3"], float(r["T3"].max()))
                w["v_u"] += int(np.sum((r["u"] < lo - 1e-9) | (r["u"] > U_MAX + 1e-9)))
                w["v_du"] += int(np.sum(du > DU_MAX + 1e-9))
                w["v_N"] += int(np.sum((r["N"] < N_LIM[0]) | (r["N"] > N_LIM[1])))
                w["v_T3"] += int(np.sum(r["T3"] > T3_LIM)); w["n"] += len(r["T3"]); w["fo"] += r["fo"] >= 0
    wrows = [{"m": m, **w} for m, w in worst.items()]
    write_table(wrows, [("m", "Method", "s"), ("du", "Max $|\\Delta W_f|$", ".2e"),
                        ("Nmin", "Min $N$", ".0f"), ("Nmax", "Max $N$", ".0f"), ("T3", "Peak $T_{03}$", ".0f"),
                        ("v_u", "$W_f$ viol.", "d"), ("v_du", "$\\Delta W_f$ viol.", "d"),
                        ("v_N", "$N$ viol.", "d"), ("v_T3", "$T_{03}>1100$ K", "d"), ("n", "Samples", "d")],
                out / "constraints_all", label="tab:constraints_all",
                caption="Worst case over the 4 health levels on the degradation segment and 5 reference seeds.")
    for m, w in worst.items():
        note(f"all_{m}_T3_over_1100_samples", w["v_T3"], res / "extended")
        note(f"all_{m}_peak_T3", w["T3"], res / "extended")
        note(f"all_{m}_max_du", w["du"], res / "extended")
        note(f"all_{m}_N_viol", w["v_N"], res / "extended")
    srows = [{"m": r["q"], "N": r["Nmax"], "T3": r["T3max"], "sm": "n/a"} for r in rows
             if r["q"] in ("PB-MPC-D", "DD-MPC-D", "NN-MPC-D", "NN-MPC-O")]
    srows.append({"m": "Limit", "N": 80000.0, "T3": T3_LIM, "sm": "not modelled"})
    write_table(srows, [("m", "Method", "s"), ("N", "Peak $N$ [rpm]", ".0f"), ("T3", "Peak $T_{03}$ [K]", ".0f"),
                        ("sm", "Min. surge margin", "s")], out / "safety", label="tab:safety",
                caption="Operating-limit check on $h_1$ (seed 4). The SR-30 model has no surge line.")
    return worst


# --------------------------------------------------------------------------- extended
def extended_tables(res, out):
    rows, grows = [], []
    for lv in ALL_LEVELS:
        row = {"lv": LEVEL_NAME[lv]}
        E = {}
        for m in METHODS:
            E[m] = np.array([np.mean(np.abs(r["N"] - r["ref"])) for r in (load_ext(res, lv, m, sd) for sd in SEEDS)])
            row[m] = f"{E[m].mean():.0f} $\\pm$ {E[m].std(ddof=1):.0f}"
            note(f"ext_{lv}_{m}", float(E[m].mean()), res / "extended" / lv)
        rows.append(row)
        # gains from the mean errors in tab:extended (so they can be recomputed from it);
        # the per-seed (paired) gain gives the worst seed and the count without gain
        g_seed = 100 * (1 - E["NN-MPC-D"] / E["NN-MPC-O"])
        g = 100 * (1 - E["NN-MPC-D"].mean() / E["NN-MPC-O"].mean())
        gd = 100 * (1 - E["DD-MPC-D"].mean() / E["DD-MPC-O"].mean())
        gap = 100 * (E["NN-MPC-D"].mean() / E["PB-MPC-D"].mean() - 1)
        gap_dd = 100 * (E["NN-MPC-D"].mean() / E["DD-MPC-D"].mean() - 1)
        grows.append({"lv": LEVEL_NAME[lv], "g": float(g), "gmin": float(g_seed.min()),
                      "neg": int(np.sum(g_seed <= 0)), "gd": float(gd), "gap": float(gap),
                      "gapdd": float(gap_dd)})
        note(f"gain_{lv}", float(g), res / "extended" / lv)
        note(f"gain_{lv}_worst_seed", float(g_seed.min()), res / "extended" / lv)
        note(f"gain_DD_{lv}", float(gd), res / "extended" / lv)
        note(f"gap_NN_D_vs_PB_D_{lv}_pct", float(gap), res / "extended" / lv)
        note(f"gap_NN_D_vs_DD_D_{lv}_pct", float(gap_dd), res / "extended" / lv)
    write_table(rows, [("lv", "Condition", "s")] + [(m, m, "s") for m in
                ["NN-MPC-D", "NN-MPC-O", "DD-MPC-D", "DD-MPC-O", "PB-MPC-D", "PB-MPC-O"]],
                out / "extended", label="tab:extended",
                caption="Mean RPM error (mean $\\pm$ std over 5 reference seeds) per health condition.")
    write_table(grows, [("lv", "Condition", "s"), ("g", "Gain NN-D vs NN-O [\\%]", ".1f"),
                        ("gmin", "Worst seed [\\%]", ".1f"), ("neg", "Seeds without gain", "d"),
                        ("gd", "Gain DD-D vs DD-O [\\%]", ".1f"), ("gap", "NN-D vs PB-D [\\%]", "+.1f"),
                        ("gapdd", "NN-D vs DD-D [\\%]", "+.1f")],
                out / "extended_gain", label="tab:extended_gain",
                caption="Benefit of adaptation (from the mean errors of Table~\\ref{tab:extended}; worst seed from the paired per-seed gains) and gap to PB-MPC-D and DD-MPC-D.")
    # reachable speed range per level (PB-MPC-D, all seeds)
    reach = {}
    for lv in ALL_LEVELS:
        N = np.concatenate([load_ext(res, lv, "PB-MPC-D", sd)["N"] for sd in SEEDS])
        reach[lv] = (float(N[20:].min()), float(N.max()))
        note(f"reach_{lv}", reach[lv], res / "extended" / lv)
    return reach


# --------------------------------------------------------------------------- online runs
def online(res, tag):
    d = res / "online" / tag
    st = np.load(d / "steps.npz")
    return st, json.loads((d / "events.json").read_text()), json.loads((d / "summary.json").read_text())


def timing_table(res, out):
    rows = []
    for tag, lab in (("ramp_static", "Side thread idle (no adaptation)"),
                     ("ramp_revised", "Side thread active (proposed rules)"),
                     ("ramp_paper", "Side thread active (buffer-triggered)"),
                     ("paper_stress", "Stress (back-to-back cycles)")):
        st, ev, sm = online(res, tag)
        at = 1e3 * st["action_time"]
        per = sm["period"]
        late = np.where(st["loop_time"] > per)[0]
        rows.append({"c": lab, "mean": at.mean(), "p99": np.percentile(at, 99), "max": at.max(),
                     "loopmax": 1e3 * st["loop_time"].max(), "miss": int(len(late)), "n": int(len(at))})
        note(f"timing_{tag}", {"mean_ms": float(at.mean()), "p99_ms": float(np.percentile(at, 99)),
                               "max_ms": float(at.max()), "misses": int(len(late)),
                               "miss_steps": late.tolist(),
                               "miss_loop_ms": (1e3 * st["loop_time"][late]).round(1).tolist(),
                               "period_ms": 1e3 * per, "steps": int(len(at)),
                               "time_scale": sm["time_scale"]}, res / "online" / tag)
    write_table(rows, [("c", "Condition", "s"), ("mean", "Mean [ms]", ".3f"), ("p99", "99th pct. [ms]", ".3f"),
                       ("max", "Max [ms]", ".3f"), ("loopmax", "Max loop [ms]", ".1f"),
                       ("miss", "Steps $>$ period", "d"), ("n", "Steps", "d")],
                out / "concurrent", label="tab:concurrent",
                caption="Main-thread action time with and without the side thread (period $T_s/10=43.6$~ms).")


def cycle_table(res, out):
    rows = []
    _, ev, _ = online(res, "ramp_paper")
    ce = [e for e in ev if e["kind"] == "cycle_end"]
    for k, lab in (("t_engine", "Engine-model fine-tuning"), ("t_targets", "MPC target generation (CEM, 1000 conditions)"),
                   ("t_ctrl", "Controller fine-tuning"), ("t_total", "Total cycle")):
        v = np.array([e[k] for e in ce])
        rows.append({"s": lab, "pol": "Buffer-triggered", "mean": v.mean(), "min": v.min(), "max": v.max(), "n": len(v)})
    _, ev, _ = online(res, "ramp_revised")
    for kind, k, lab in (("refine", "t", "Engine-model fine-tuning"),
                         ("eps", "t_label", "MPC labels (CEM, 400 logged + 400 perturbed)"),
                         ("replace", "t", "Controller fine-tuning (replay)"),
                         ("check_done", "t_total", "Total check")):
        v = np.array([e[k] for e in ev if e["kind"] == kind])
        rows.append({"s": lab, "pol": "Proposed", "mean": v.mean(), "min": v.min(), "max": v.max(), "n": len(v)})
    for r in rows:
        note(f"cycle_{r['pol']}_{r['s']}", {"mean": float(r["mean"]), "min": float(r["min"]),
                                            "max": float(r["max"]), "n": int(r["n"])}, res / "online")
    write_table(rows, [("pol", "Policy", "s"), ("s", "Stage", "s"), ("mean", "Mean [s]", ".2f"),
                       ("min", "Min [s]", ".2f"), ("max", "Max [s]", ".2f"), ("n", "Count", "d")],
                out / "cycle_time", label="tab:cycle_time",
                caption="Side-thread stage times (AMD Ryzen 7 5800H, GTX 1650, Python 3.14, PyTorch 2.15).")


def ramp_tables(res, out):
    rows = []
    for tag, lab in (("ramp_revised", "Proposed rules (calibrated)"), ("ramp_paper", "Buffer-triggered"),
                     ("ramp_revised_noaug", "Proposed, controller retrained from scratch"),
                     ("ramp_static", "Fixed controller (NN-MPC-O)")):
        st, ev, sm = online(res, tag)
        e = np.abs(st["N_next"] - st["ref"])
        q = [float(x.mean()) for x in np.array_split(e, 4)]
        if tag == "ramp_paper":
            ref_steps = [x["step"] for x in ev if x["kind"] == "cycle_end"]
        else:
            ref_steps = [x["step"] for x in ev if x["kind"] == "refine"]
        rep_steps = np.where(st["swap"] == 1)[0].tolist()
        rows.append({"r": lab, "err": float(e.mean()), "q1": q[0], "q2": q[1], "q3": q[2], "q4": q[3],
                     "ref": sm["engine_refinements"], "rep": sm["controller_replacements"],
                     "T3": sm["max_T3_K"]})
        alpha_at = [round(x["alpha"], 3) for x in ev if x["kind"] == "refine"]
        note(f"ramp_{tag}", {"err": float(e.mean()), "quarters": q, "refinements": sm["engine_refinements"],
                             "replacements": sm["controller_replacements"], "refine_steps": ref_steps,
                             "swap_steps": rep_steps, "alpha_at_refine": alpha_at,
                             "max_T3": sm["max_T3_K"], "max_du": sm["max_du"]}, res / "online" / tag)
    write_table(rows, [("r", "Run", "s"), ("err", "Mean RPM error", ".0f"), ("q1", "Q1", ".0f"),
                       ("q2", "Q2", ".0f"), ("q3", "Q3", ".0f"), ("q4", "Q4", ".0f"),
                       ("ref", "Refinements", "d"), ("rep", "Replacements", "d"), ("T3", "Peak $T_{03}$ [K]", ".0f")],
                out / "ramp", label="tab:ramp",
                caption="Ramp $h_0\\to h_{\\max}$ over 12000 steps (Q1--Q4: mean error per quarter).")


def switching(res, out, figs):
    st, ev, sm = online(res, "ramp_revised")
    u = st["u"]
    du = np.abs(u - st["u_prev"])
    e = np.abs(st["N_next"] - st["ref"])
    sw = np.where(st["swap"] == 1)[0]
    trig = [x["step"] for x in ev if x["kind"] == "replace"]
    W = 50
    du_sw = [float(du[k]) for k in sw]
    before = [float(e[max(0, k - W):k].mean()) for k in sw]
    after = [float(e[k:k + W].mean()) for k in sw]
    rows = [{"q": "Max $|\\Delta W_f|$ at a switching sample [kg/s]", "v": f"{max(du_sw):.2e}", "l": "$10^{-4}$"},
            {"q": "Max $|\\Delta W_f|$ over the whole run [kg/s]", "v": f"{du.max():.2e}", "l": "$10^{-4}$"},
            {"q": f"Mean RPM error, {W} samples before switch", "v": f"{np.mean(before):.0f}", "l": "--"},
            {"q": f"Mean RPM error, {W} samples after switch", "v": f"{np.mean(after):.0f}", "l": "--"},
            {"q": "Trigger-to-activation delay [samples]",
             "v": f"{int(np.min(sw - np.array(trig[:len(sw)])))}--{int(np.max(sw - np.array(trig[:len(sw)])))}",
             "l": "--"}]
    write_table(rows, [("q", "Quantity", "s"), ("v", "Value", "s"), ("l", "Limit", "s")], out / "switching",
                label="tab:switching", caption=f"Transition at controller replacement ({len(sw)} switches, ramp run).")
    note("switching", {"n": int(len(sw)), "swap_steps": sw.tolist(), "trigger_steps": trig,
                       "du_at_switch": du_sw, "du_max_run": float(du.max()),
                       "err_before": before, "err_after": after,
                       "rate_limited_samples": int(np.sum(du >= DU_MAX * (1 - 1e-9)))},
         res / "online" / "ramp_revised")
    # figure: zoom around the replacement with the largest |du| change in window
    k0 = int(sw[len(sw) // 2]); tk = int(trig[len(sw) // 2])
    lo, hi = max(0, tk - 150), min(len(u), k0 + 250)
    t = np.arange(lo, hi)
    fig, ax = plt.subplots(3, 1, figsize=(7.6, 6.6), sharex=True)
    ax[0].plot(t, st["ref"][lo:hi], color=INK2, lw=1.2, ls="--", label="Reference")
    ax[0].plot(t, st["N_next"][lo:hi], color=C[0], lw=2, label="Shaft speed $N$")
    ax[0].set_ylabel("N [rpm]"); ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(t, u[lo:hi], color=C[1], lw=2, label="$W_f$")
    ax[1].plot(t, st["u_min"][lo:hi], color=INK2, lw=1, ls=":", label="Idle line $u_{\\min}(h)$")
    ax[1].set_ylabel("$W_f$ [kg/s]"); ax[1].legend(loc="upper right", fontsize=8)
    ax[2].plot(t, 1e4 * (u - st["u_prev"])[lo:hi], color=C[2], lw=1.5)
    for y in (1, -1):
        ax[2].axhline(y, color=INK2, lw=0.8, ls="--")
    ax[2].set_ylabel("$\\Delta W_f$ [$10^{-4}$ kg/s]"); ax[2].set_xlabel("Sample")
    for x in ax:
        x.axvline(tk, color=INK2, lw=1, ls="--")
        x.axvline(k0, color=INK, lw=1, ls=":")
    ax[0].set_title("Dashed: $\\epsilon_k>\\epsilon$ (retraining starts); dotted: new controller active",
                    loc="left", fontsize=9, color=INK2)
    for x, lab in zip(ax, "abc"):
        x.text(-0.1, 1.02, f"({lab})", transform=x.transAxes, color=INK, fontweight="bold")
    fig.align_ylabels(ax)
    save(fig, figs / "fig_switching")
    note("switching_fig_window", [lo, hi, tk, k0], res / "online" / "ramp_revised")


def settling(res, out):
    """2 % settling time per reference step (NN-MPC-D, h_d, all seeds), reachable steps only."""
    Ts = 0.436
    vals, unsettled = [], 0
    for sd in SEEDS:
        r = load_ext(res, "hd", "NN-MPC-D", sd)
        ref, N = r["ref"], r["N"]
        ch = np.where(np.diff(ref) != 0)[0] + 1
        bounds = list(ch) + [len(ref)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            band = 0.02 * ref[a]
            inside = np.abs(N[a:b] - ref[a]) <= band
            if not inside[-1]:
                unsettled += 1
                continue
            last_out = np.where(~inside)[0]
            vals.append((last_out[-1] + 1 if len(last_out) else 0) * Ts)
    note("settling_s", {"n_settled": len(vals), "n_unsettled": unsettled,
                        "median": float(np.median(vals)) if vals else None,
                        "max": float(np.max(vals)) if vals else None,
                        "dwell_s": 400 * Ts}, res / "extended" / "hd")


def alpha_and_calibration(res, models):
    th = json.loads((models / "thresholds.json").read_text())
    note("thresholds", {k: th[k] for k in ("alpha_keep", "alpha_refine_now", "alpha_suspend", "eps_pct",
                                           "alpha_mean", "alpha_std", "eps_mean", "eps_std", "n_windows")},
         models / "thresholds.json")
    a = json.loads((res / "alpha" / "alpha.json").read_text())
    note("alpha", [(r["level"], round(r["alpha_meas"], 3), round(r["alpha"], 2)) for r in a],
         res / "alpha" / "alpha.json")
    cr = res / "alpha" / "crossings.json"
    if cr.exists():
        note("alpha_crossings", json.loads(cr.read_text()), cr)
    _, ev, sm = online(res, "calibration")
    note("calibration_run", {"refinements": sm["engine_refinements"], "replacements": sm["controller_replacements"],
                             "steps": sm["steps"]}, res / "online" / "calibration")
    for tag in [f"const_{lv}" for lv in ALL_LEVELS]:
        _, _, sm = online(res, tag)
        note(tag, {"refinements": sm["engine_refinements"], "replacements": sm["controller_replacements"],
                   "err": sm["mean_rpm_error"], "flameout": sm["flameout_step"],
                   "misses": sm["deadline_misses"]}, res / "online" / tag)


def infeasible_all(res):
    """Infeasible MPC steps and T03 exceedances over all levels / seeds (constrained runs)."""
    tot = {}
    for lv in LEVELS:
        for m in METHODS:
            for sd in SEEDS:
                d = np.load(res / "extended" / lv / f"{m}_seed{sd}.npz")
                t = tot.setdefault(m, {"inf": 0, "n1000": 0, "n1100": 0, "n": 0, "peak": 0.0})
                t["inf"] += int(d["infeasible_steps"]) if "infeasible_steps" in d.files else 0
                t["n1000"] += int(np.sum(d["T3"] > 1000)); t["n1100"] += int(np.sum(d["T3"] > 1100))
                t["n"] += len(d["T3"]); t["peak"] = max(t["peak"], float(d["T3"].max()))
    note("t3_all_levels", tot, res / "extended")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(RESULTS_ROOT))
    p.add_argument("--models", default=str(MODELS_ROOT))
    a = p.parse_args(argv)
    res, models = Path(a.results), Path(a.models)
    out, figs = res / "tables", res / "figures"
    idle = json.loads((models / "idle_table.json").read_text())
    s = Settings(idle_table=tuple(map(tuple, idle["table"])))
    main_tables(res, out, s)
    constraint_tables(res, out, s)
    extended_tables(res, out)
    timing_table(res, out)
    cycle_table(res, out)
    ramp_tables(res, out)
    switching(res, out, figs)
    settling(res, out)
    alpha_and_calibration(res, models)
    infeasible_all(res)
    out.mkdir(parents=True, exist_ok=True)
    (res / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    for k, v in NUM.items():
        print(f"{k:45s} {json.dumps(v['value'], default=float)[:150]}   <- {Path(v['source']).name}")


if __name__ == "__main__":
    main()
