"""Vacuum zinc distillation column: interactive design dashboard.

Install once:  pip install -U streamlit plotly numpy pandas   (Streamlit 1.52 or newer)
Run:           streamlit run Zinc_Distillation_Column_Simulation.py

calc() holds the engineering maths of the report version, unchanged.
The 3D view is drawn by a small built-in WebGL component, so it needs no extra packages.
"""
import html
import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit import config

# ══════════════════════════════════════ inputs ══════════════════════════════════════
# key: (label, report default, min, max, step)
GROUPS = {
    "Process": {
        "F": ("Feed, kg/h", 1000, 500, 2000, 50), "z": ("Zn in feed, %", 95.0, 80.0, 99.0, .5),
        "rec": ("Zn recovery, %", 95.0, 70.0, 99.0, .5), "T": ("Temperature, °C", 620, 550, 750, 5),
        "P": ("Pressure, kPa", 1.0, .3, 5.0, .1), "Tf": ("Feed temperature, °C", 450, 420, 540, 5),
        "Fc": ("Feed per column, kg/h", 500, 250, 1000, 50)},
    "Geometry": {
        "D": ("Inside diameter, m", 1.6, 1.0, 3.0, .05), "n": ("Trays", 7, 3, 14, 1),
        "s": ("Tray spacing, m", .35, .25, .6, .01), "win": ("Vapour window, %", 35, 20, 70, 1),
        "u": ("Velocity limit, m/s", 8.0, 3.0, 25.0, .5), "hs": ("Sump height, m", .75, .3, 1.5, .05),
        "hd": ("Disengagement, m", .8, .4, 1.6, .05), "ho": ("Outlet height, m", .5, .3, 1.2, .05),
        "t": ("Shell thickness, mm", 16, 6, 30, 1), "lin": ("Lining, m", .15, .05, .3, .01)},
    "Heat and vacuum": {
        "cp": ("Zn liquid Cp, kJ/kg·K", .48, .3, .7, .01), "hv": ("Latent heat, kJ/kg", 1810, 1600, 2000, 5),
        "eff": ("Heater efficiency", .85, .5, 1.0, .01), "U": ("Condenser U, W/m²·K", 100, 30, 300, 5),
        "ci": ("Coolant in, °C", 440, 300, 520, 5), "co": ("Coolant out, °C", 480, 320, 540, 5),
        "E": ("Young's modulus, GPa", 185, 150, 210, 1), "leak": ("Air leak per train, kg/h", 5.0, 1.0, 20.0, .5),
        "sf": ("Pump safety factor", 1.5, 1.0, 3.0, .1)},
}
SPEC = {k: v for g in GROUPS.values() for k, v in g.items()}
DEFAULTS = {k: v[1] for k, v in SPEC.items()}

FLUX_LIMIT = 30.0        # kW/m² (report version)
MARGIN_MIN = 0.5         # kPa of Zn driving force (report version)
COLLAPSE_MIN = 3.0       # × atmospheric pressure: screening rule added in this version
ATM_KPA = 101.325
SEARCH_WINDOW_MAX = 50   # % the design search will not open the vapour window beyond

# part: (material, job)
PARTS = {
    "Shell": ("Carbon steel", "Holds the vacuum against atmospheric pressure"),
    "Lining": ("Insulating refractory, k = 0.15 W/m·K (grade to be selected)", "Keeps heat in and the shell near 200 °C"),
    "Insulation": ("Mineral wool, k = 0.08 W/m·K", "Lowers the outer surface to about 60 °C"),
    "Trays": ("Graphite or SiC", "Spread a 10 mm zinc layer for evaporation"),
    "Heaters": ("SiC elements or sheathed resistance heaters", "Supply heat under each tray"),
    "Residue sump": ("Graphite or SiC lined", "Collects the Pb, Fe and Cu rich residue"),
    "Vapour line": ("Graphite-lined steel, kept above the condensing temperature", "Carries zinc vapour without it condensing early"),
    "Condenser": ("Graphite or SiC on the zinc side; molten nitrate salt coolant", "Turns zinc vapour into liquid product"),
    "Vacuum pump": ("Dry pump behind a cold trap and dust filter", "Removes leaked air to hold the pressure"),
    "Supports": ("Structural steel, one fixed and one sliding", "Carry the weight and allow expansion")}

# Review notes that no input can clear: (level, issue, fix, part)
STANDING = [
    ("Serious", "Nitrate salt is an oxidiser: a condenser leak could react violently with zinc (engineering judgement)",
     "Assess compatibility; consider an inert or double-walled cooling design", "Condenser"),
    ("Serious", "Zn may condense inside porous lining (engineering judgement)", "Dense liner or hotter shell", "Lining"),
    ("Check", "Condenser duty applies liquid Cp above condensation point", "Split desuperheat, condense, subcool", "Condenser"),
    ("Check", "E is 185 GPa for collapse but 200 GPa for thermal stress", "Use one value", "Shell"),
    ("Check", "Mechanical and pump sizing are screening only", "Code design and pump curve", "Vacuum pump"),
]


# ══════════════════════════════════ engineering model ═══════════════════════════════
def calc(v):
    c = dict(v); K = v["T"]+273.15; P = v["P"]*1000
    c["co"] = max(v["co"], v["ci"]+1)
    c["prod"] = v["F"]*v["z"]*v["rec"]/1e4; c["res"] = v["F"]-c["prod"]
    c["N"] = math.ceil(v["F"]/v["Fc"]); c["m"] = c["prod"]/c["N"]/3600
    c["V"] = c["m"]/.06538*8.314*K/P; c["Dc"] = math.sqrt(4*c["V"]/(math.pi*v["u"]))
    c["A"] = math.pi*v["D"]**2/4; c["uw"] = c["V"]/(c["A"]*v["win"]/100)
    c["H"] = v["hs"]+v["n"]*v["s"]+v["hd"]+v["ho"]
    t = v["t"]/1000; c["ID"] = v["D"]+2*v["lin"]; c["OD"] = c["ID"]+2*t
    c["W"] = math.pi*c["ID"]*c["H"]*t*7850*1.15
    r = t/c["OD"]; c["Pc"] = 2.42*v["E"]*1e9*r**2.5/(.91**.75*(c["H"]/c["OD"]-.45*r**.5))/1e6
    c["dL"] = 12e-6*c["H"]*1000*175
    c["ps"] = 10**(5.378-6286/K)*101.325
    imp = 100-v["z"]; other = imp*(.6/207.2+.2/55.845+.2/63.546)
    zr = (v["F"]*v["z"]/100-c["prod"])/65.38
    c["xr"] = zr/(zr+v["F"]/100*other); c["xf"] = (v["z"]/65.38)/(v["z"]/65.38+other)
    c["pr"] = c["xr"]*c["ps"]; d1 = c["xf"]*c["ps"]-v["P"]; d2 = c["pr"]-v["P"]
    if d2 > 0:
        lm = d1 if abs(d1-d2) < 1e-6 else (d1-d2)/math.log(d1/d2)
        c["Ar"] = c["m"]/(.1*lm*1000*math.sqrt(.06538/(2*math.pi*8.314*K)))
    else: c["Ar"] = math.inf
    c["Ai"] = v["n"]*(1-v["win"]/100)*c["A"]
    c["Tc"] = 6286/(5.378-math.log10(v["P"]/101.325))-273.15
    Qp = (v["F"]*v["cp"]*(v["T"]-v["Tf"])+c["prod"]*v["hv"])/3600
    c["ql"] = 2*math.pi*.15*c["H"]*(v["T"]-200)/math.log(c["ID"]/v["D"])/1000
    c["Qe"] = (Qp+c["N"]*c["ql"])/v["eff"]; c["flux"] = Qp/c["N"]/c["Ai"]
    c["Qc"] = c["prod"]*(v["hv"]+v["cp"]*(v["T"]-550))/3600
    a, b = c["Tc"]-c["co"], c["Tc"]-v["ci"]
    c["Ac"] = 1.25*c["Qc"]*1000/c["N"]/(v["U"]*(b-a)/math.log(b/a)) if a > 0 else math.inf
    c["S"] = v["leak"]/3600*8.314*300/.029/P*3600*v["sf"]*c["N"]
    return c


def solve(v):
    """calc() plus the few derived figures the dashboard needs."""
    c = calc(v)
    c["margin"] = c["pr"] - c["P"]                    # Zn driving force at the residue end, kPa
    c["area_use"] = 100 * c["Ar"] / c["Ai"]           # tray area needed as % of installed
    c["buckle"] = c["Pc"] * 1000 / ATM_KPA            # collapse pressure in atmospheres
    c["Dmin"] = math.sqrt(4 * c["V"] / (math.pi * c["win"] / 100 * c["u"]))   # vapour passes the window only
    return c


def fmt(x, digits=1):
    return f"{x:,.{digits}f}" if math.isfinite(x) else "—"


# ─────────────────────────── one-click fixes and search ────────────────────────────
def round_up(x, key):
    """Round x up to the next position of that input's slider."""
    _, _, lo, _, step = SPEC[key]
    return round(lo + math.ceil((x - lo) / step - 1e-9) * step, 4)


def min_thickness(v):
    for t in range(int(v["t"]), SPEC["t"][3] + 1):
        if solve({**v, "t": t})["buckle"] >= COLLAPSE_MIN:
            return t
    return None


def fix_velocity(v, c):
    D, D_max = max(SPEC["D"][2], round_up(c["Dmin"], "D")), SPEC["D"][3]
    if D <= D_max:
        return f"Set diameter to {D:.2f} m", {"D": D}
    win = math.ceil(100 * c["V"] / (math.pi * D_max**2 / 4 * v["u"]))
    return (f"Set {D_max:.0f} m diameter, {win} % window", {"D": D_max, "win": win}) if win <= SPEC["win"][3] else None


def fix_tray_area(v, c, need):
    """Add trays, or widen at the maximum tray count, to install `need` m² of tray."""
    if not math.isfinite(need):
        return None
    open_frac, n_max = 1 - v["win"] / 100, SPEC["n"][3]
    n = math.ceil(need / (open_frac * c["A"]) - 1e-9)
    if n <= n_max:
        return f"Use {n} trays", {"n": n}
    D = round_up(math.sqrt(4 * need / (math.pi * n_max * open_frac)), "D")
    return (f"Use {n_max} trays at {D:.2f} m", {"n": n_max, "D": D}) if D <= SPEC["D"][3] else None


def fix_temperature(v):
    for T in range(int(v["T"]) + 5, SPEC["T"][3] + 1, 5):
        if solve({**v, "T": T})["margin"] >= MARGIN_MIN:
            return f"Raise temperature to {T} °C", {"T": T}
    return None


def fix_condenser(v, c):
    co = int(math.floor((c["Tc"] - 20) / 5) * 5)
    ci = min(int(v["ci"]), co - 40)
    if co >= SPEC["co"][2] and ci >= SPEC["ci"][2]:
        return f"Set coolant to {ci} → {co} °C", {"ci": ci, "co": co}
    return None


def live_checks(v, c):
    """The checks that move with the inputs."""
    out = []

    def check(key, part, ok, level, passed, failed, fix="", action=None):
        out.append({"key": key, "part": part, "ok": ok, "level": "Pass" if ok else level,
                    "text": passed if ok else failed, "fix": "" if ok else fix, "action": None if ok else action})

    over = c["uw"] > c["u"]
    check("velocity", "Trays", not over, "Serious",
          f"Window velocity {c['uw']:.1f} m/s is within {c['u']:g} m/s",
          f"Window velocity {c['uw']:.1f} m/s exceeds the {c['u']:g} m/s limit",
          f"Widen window or diameter; check entrainment. Through a {c['win']} % window the bore needs "
          f"at least {c['Dmin']:.2f} m.", fix_velocity(v, c) if over else None)

    if c["margin"] <= 0:
        check("pressure", "Trays", False, "Serious", "", "No evaporation at residue end",
              "Raise T, lower P or recovery.", fix_temperature(v))
    else:
        check("pressure", "Trays", c["margin"] >= MARGIN_MIN, "Check",
              f"Zn pressure margin is {c['margin']:.2f} kPa",
              f"Small Zn pressure driving force ({c['margin']:.2f} kPa)", "Verify Zn activity data.")

    short = c["Ar"] > c["Ai"]
    check("area", "Trays", not short, "Serious",
          f"Tray area {c['Ai']:.2f} m² covers the {fmt(c['Ar'], 2)} m² needed",
          f"Not enough tray area: need {fmt(c['Ar'], 2)} m², have {c['Ai']:.2f} m²",
          "Add trays or diameter.", fix_tray_area(v, c, c["Ar"]) if short else None)

    hot = c["flux"] > FLUX_LIMIT
    check("flux", "Heaters", not hot, "Serious",
          f"Heat flux {c['flux']:.1f} kW/m² is within {FLUX_LIMIT:g}",
          f"Heat flux {c['flux']:.1f} kW/m² is above {FLUX_LIMIT:g} kW/m²",
          "Add heating area.", fix_tray_area(v, c, c["flux"] * c["Ai"] / FLUX_LIMIT) if hot else None)

    cold = c["Tc"] <= c["co"]
    check("condenser", "Condenser", not cold, "Serious",
          f"Zinc condenses at {c['Tc']:.0f} °C, above the {c['co']:g} °C coolant outlet",
          f"Condenser cannot work: zinc condenses at {c['Tc']:.0f} °C, coolant leaves at {c['co']:g} °C",
          "Raise P or lower coolant temperature.", fix_condenser(v, c) if cold else None)

    if v["co"] <= v["ci"]:
        hi = v["ci"] + 40
        action = ({"co": hi} if hi <= SPEC["co"][3] else {"ci": v["co"] - 40}) if v["co"] - 40 >= SPEC["ci"][2] or hi <= SPEC["co"][3] else None
        check("coolant", "Condenser", False, "Check", "",
              f"Coolant outlet ({v['co']:g} °C) is not above the inlet ({v['ci']:g} °C); the maths uses {c['co']:g} °C",
              "Set the outlet above the inlet.", ("Make the outlet 40 °C above the inlet", action) if action else None)

    weak = c["buckle"] < COLLAPSE_MIN
    t = min_thickness(v) if weak else None
    check("collapse", "Shell", not weak, "Serious",
          f"Shell resists {c['buckle']:.1f}× atmospheric pressure before collapse",
          f"Shell collapse margin is only {c['buckle']:.1f}× atmospheric",
          f"Thicken the shell or add stiffening rings (screening rule: at least {COLLAPSE_MIN:g}×).",
          (f"Use a {t} mm shell", {"t": t}) if t else None)
    return out


@st.cache_data(show_spinner=False, max_entries=256)
def lightest_design(items):
    """Lightest shell over diameter, window and tray count that passes the geometry checks."""
    v = dict(items)
    base = solve(v)
    if base["margin"] <= 0:
        return None
    need_area = max(base["flux"] * base["Ai"] / FLUX_LIMIT, base["Ar"])
    best = None
    for n in range(SPEC["n"][2], SPEC["n"][3] + 1):
        for win in range(SPEC["win"][2], SEARCH_WINDOW_MAX + 1):
            w = win / 100
            low = max(math.sqrt(4 * base["V"] / (math.pi * w * v["u"])),
                      math.sqrt(4 * need_area / (math.pi * n * (1 - w))), SPEC["D"][2])
            D = round_up(low, "D")
            while D <= SPEC["D"][3] + 1e-9:
                trial = {**v, "D": D, "win": win, "n": n}
                c = solve(trial)
                if c["uw"] <= c["u"] and c["flux"] <= FLUX_LIMIT and c["Ar"] <= c["Ai"]:
                    break
                D = round(D + SPEC["D"][4], 4)
            else:
                continue
            t = min_thickness(trial)
            if t is None:
                continue
            weight = solve({**trial, "t": t})["W"]
            if best is None or weight < best["W"] - 1e-6:
                best = {"D": D, "win": win, "n": n, "t": t, "W": weight}
    return best


def size_of(name, c):
    return {"Shell": f"ID {c['ID']:.2f} m, {c['t']} mm thick, {c['H']:.2f} m high, about {c['W']:,.0f} kg",
            "Lining": f"{c['lin']*1000:.0f} mm thick, bore {c['D']:.2f} m, loses {c['ql']:.2f} kW",
            "Insulation": "30 mm thick",
            "Trays": f"{c['n']} trays, {c['s']:g} m apart, {c['Ai']:.2f} m² total",
            "Heaters": f"{c['n']} heaters, tray heat flux {c['flux']:.1f} kW/m²",
            "Residue sump": f"{c['hs']:g} m high section, {c['res']:.1f} kg/h residue in total",
            "Vapour line": f"{c['V']:.2f} m³/s of vapour; diameter not sized yet",
            "Condenser": f"{fmt(c['Ac'])} m² per train",
            "Vacuum pump": f"{c['S']:,.0f} m³/h total",
            "Supports": f"{c['dL']:.2f} mm expansion to absorb"}[name]


def calc_rows(c):
    Qp = c["flux"] * c["Ai"] * c["N"]
    K = c["T"] + 273.15
    return [
        ("Zinc product", f"{c['F']} × {c['z']}% × {c['rec']}%", f"{c['prod']:.1f} kg/h"),
        ("Residue", f"{c['F']} − {c['prod']:.1f}", f"{c['res']:.1f} kg/h"),
        ("Zn vapour pressure", f"10^(5.378 − 6286/{K:.2f}) atm", f"{c['ps']:.2f} kPa"),
        ("Vapour flow per column", f"({c['m']:.4f}/0.06538) × 8.314 × {K:.2f} / {c['P']*1000:.0f}", f"{c['V']:.2f} m³/s"),
        ("Diameter if the whole cross-section carried vapour", f"√(4×{c['V']:.2f} / (π×{c['u']}))", f"{c['Dc']:.3f} m"),
        ("Minimum diameter through the window", f"√(4×{c['V']:.2f} / (π×{c['win']}%×{c['u']}))", f"{c['Dmin']:.3f} m"),
        ("Window velocity", f"{c['V']:.2f} / ({c['win']}% × {c['A']:.2f})", f"{c['uw']:.1f} m/s"),
        ("Tray area needed / installed", f"{c['n']} × (1 − {c['win']}%) × {c['A']:.2f} installed",
         f"{fmt(c['Ar'], 2)} / {c['Ai']:.2f} m²"),
        ("Height", f"{c['hs']} + {c['n']}×{c['s']} + {c['hd']} + {c['ho']}", f"{c['H']:.2f} m"),
        ("Shell mass", f"π×{c['ID']:.2f}×{c['H']:.2f}×{c['t']/1000}×7850×1.15", f"{c['W']:.0f} kg"),
        ("Collapse margin", f"{c['Pc']:.3f} MPa / 0.101325 MPa", f"{c['buckle']:.1f}×"),
        ("Lining loss per column", f"2π×0.15×{c['H']:.2f}×({c['T']}−200)/ln({c['ID']:.2f}/{c['D']})", f"{c['ql']:.2f} kW"),
        ("Furnace duty", f"({Qp:.1f} + {c['N']}×{c['ql']:.2f}) / {c['eff']}", f"{c['Qe']:.0f} kW"),
        ("Condenser area each", f"1.25×{c['Qc']/c['N']:.1f} kW / ({c['U']}×LMTD)", f"{fmt(c['Ac'])} m²"),
        ("Vacuum pump total", f"{c['leak']} kg/h air at 300 K × {c['sf']} × {c['N']}", f"{c['S']:.0f} m³/h")]


COMPARE = {"prod": "Zn product, kg/h", "V": "Vapour flow per column, m³/s", "uw": "Window velocity, m/s",
           "flux": "Heat flux, kW/m²", "H": "Height, m", "OD": "Shell OD, m", "W": "Shell mass, kg",
           "Pc": "Collapse pressure, MPa", "dL": "Expansion, mm", "Qe": "Furnace duty, kW",
           "Ac": "Condenser area each, m²", "S": "Pump, m³/h"}

# outputs that can be charted: key -> (label, limit or None)
METRICS = {"uw": ("Window velocity, m/s", "u"), "flux": ("Heat flux, kW/m²", FLUX_LIMIT),
           "margin": ("Zn pressure margin, kPa", MARGIN_MIN), "area_use": ("Tray area used, %", 100.0),
           "buckle": ("Collapse margin, × atm", COLLAPSE_MIN), "Qe": ("Furnace duty, kW", None),
           "Ac": ("Condenser area each, m²", None), "S": ("Pump capacity, m³/h", None),
           "W": ("Shell mass, kg", None), "prod": ("Zinc product, kg/h", None)}


def build_report(v, c, live):
    def table(head, rows):
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        return lines + ["| " + " | ".join(str(x).replace("|", "/") for x in r) + " |" for r in rows] + [""]

    out = ["# Vacuum zinc distillation column: design report", "", "## Inputs", ""]
    out += table(["Input", "This design", "Report design"], [(SPEC[k][0], v[k], DEFAULTS[k]) for k in SPEC])
    out += ["## Automatic checks", ""]
    out += table(["Result", "Finding", "Fix"], [(x["level"], x["text"], x["fix"]) for x in live])
    out += ["## Standing review notes", ""]
    out += table(["Level", "Issue", "Fix"], [s[:3] for s in STANDING])
    out += ["## Worked calculations", ""] + table(["Quantity", "Substitution", "Result"], calc_rows(c))
    out += ["## Materials", ""]
    out += table(["Part", "Material", "Job", "Size"], [(k, m, j, size_of(k, c)) for k, (m, j) in PARTS.items()])
    return "\n".join(out)


# ═════════════════════════════════════ 3D viewer ════════════════════════════════════
VIEWER_CSS = """
.stage{position:relative;height:660px;border:1px solid #2b3d51;border-radius:12px;overflow:hidden;
  background:radial-gradient(ellipse 70% 42% at 50% 106%,rgba(255,110,40,.30),transparent 70%),linear-gradient(180deg,#0c1521,#17232f);
  font:13px/1.45 "Source Sans Pro","Source Sans 3",system-ui,sans-serif;color:#e9eef5;user-select:none;-webkit-user-select:none}
canvas{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;touch-action:pan-y;outline:none}
canvas:active{cursor:grabbing}
canvas:focus-visible{box-shadow:inset 0 0 0 2px #ff8a3d}
[hidden]{display:none!important}
.overlay{position:absolute;inset:0;pointer-events:none;overflow:hidden}
.label{position:absolute;left:0;top:0;white-space:nowrap;padding:0 7px;border-radius:4px;background:rgba(8,15,24,.80);
  font:12.5px/19px "Bahnschrift","DIN Alternate","Barlow","Source Sans Pro",system-ui,sans-serif}
.label.dim{color:#ffd76a}
.label.tag{color:#e9eef5;border:1px solid #33485f}
.bar{position:absolute;top:10px;left:10px;right:10px;display:flex;gap:6px;flex-wrap:wrap;pointer-events:none}
.bar>*{pointer-events:auto}
.bar .gap{width:8px}
button{font:inherit;color:#e9eef5;background:rgba(24,37,52,.92);border:1px solid #37506a;border-radius:6px;padding:3px 10px;cursor:pointer}
button:hover{border-color:#ff8a3d}
button[aria-pressed="true"]{background:#ff8a3d;border-color:#ff8a3d;color:#1c1005;font-weight:600}
button:focus-visible{outline:2px solid #fff;outline-offset:1px}
.foot{position:absolute;left:10px;right:10px;bottom:10px;display:flex;flex-direction:column;gap:6px;pointer-events:none}
.key{color:#a9bbd0;font-size:12px;text-shadow:0 1px 2px #000}
.key i{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
.chips{display:flex;gap:5px;flex-wrap:wrap;pointer-events:auto}
.card{position:absolute;top:50px;right:10px;width:min(290px,62%);max-height:calc(100% - 190px);overflow:auto;
  background:rgba(11,19,30,.94);border:1px solid #37506a;border-left:3px solid #ff8a3d;border-radius:8px;padding:10px 12px}
.card header{display:flex;justify-content:space-between;align-items:center;gap:8px}
.card h3{margin:0;font:600 17px "Bahnschrift","DIN Alternate","Barlow","Source Sans Pro",system-ui,sans-serif}
.card dt{color:#9fb2c8;font-size:12px;margin-top:8px}
.card dd{margin:0}
.note{margin:9px 0 0;padding-left:8px;border-left:3px solid #fbb315;font-size:12.5px}
.note.serious{border-color:#e5484d}
.tip{position:absolute;left:0;top:0;pointer-events:none;background:#e9eef5;color:#101923;border-radius:4px;padding:1px 8px;font-weight:600;white-space:nowrap}
.nogl{padding:80px 30px;text-align:center}
@media (max-width:700px){.stage{height:540px}.key{display:none}.chips{flex-wrap:nowrap;overflow-x:auto}.chips button{flex:none}.bar{gap:4px;left:6px;right:6px}.bar button{padding:2px 7px;font-size:12px}.bar .gap{display:none}}
"""

VIEWER_JS = r"""
const TAU = Math.PI * 2, FOV = 0.6, CUT = 0.96;          // CUT: half-angle of the cutaway, radians
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => mul(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));
const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

/* ── matrices (column-major) ── */
function perspective(aspect) {
  const f = 1 / Math.tan(FOV / 2), near = 0.2, far = 300, k = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * k, -1, 0, 0, 2 * far * near * k, 0];
}
function lookAt(eye, to) {
  const f = norm(sub(to, eye)), r = norm(cross(f, [0, 0, 1])), u = cross(r, f);
  return [r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dot(r, eye), -dot(u, eye), dot(f, eye), 1];
}
function matMul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  return o;
}

/* ── shapes ── */
const shape = () => ({ p: [], n: [], i: [] });
function vert(g, p, n) { g.p.push(p[0], p[1], p[2]); g.n.push(n[0], n[1], n[2]); return g.p.length / 3 - 1; }
function face(g, a, b, c, d, n) { const s = vert(g, a, n); vert(g, b, n); vert(g, c, n); vert(g, d, n); g.i.push(s, s + 1, s + 2, s, s + 2, s + 3); }
function wall(g, x, r, z0, z1, inward, seg = 80) {
  const s = g.p.length / 3;
  for (let k = 0; k <= seg; k++) {
    const a = (k / seg) * TAU, c = Math.cos(a), q = Math.sin(a), n = inward ? [-c, -q, 0] : [c, q, 0];
    vert(g, [x + r * c, r * q, z0], n); vert(g, [x + r * c, r * q, z1], n);
  }
  for (let k = 0; k < seg; k++) { const a = s + 2 * k; g.i.push(a, a + 2, a + 3, a, a + 3, a + 1); }
}
function ring(g, x, r0, r1, z, seg = 80) {
  const s = g.p.length / 3;
  for (let k = 0; k <= seg; k++) {
    const a = (k / seg) * TAU, c = Math.cos(a), q = Math.sin(a);
    vert(g, [x + r0 * c, r0 * q, z], [0, 0, 1]); vert(g, [x + r1 * c, r1 * q, z], [0, 0, 1]);
  }
  for (let k = 0; k < seg; k++) { const a = s + 2 * k; g.i.push(a, a + 1, a + 3, a, a + 3, a + 2); }
}
function tank(x, r0, r1, z0, z1) {          // thick-walled cylinder; r0 = 0 gives a solid disc
  const g = shape();
  wall(g, x, r1, z0, z1, false); if (r0 > 0) wall(g, x, r0, z0, z1, true);
  ring(g, x, r0, r1, z1); ring(g, x, r0, r1, z0);
  return g;
}
function prism(pts, z0, z1) {               // convex outline extruded upwards
  const g = shape();
  for (const z of [z0, z1]) {
    const ids = pts.map((q) => vert(g, [q[0], q[1], z], [0, 0, z === z1 ? 1 : -1]));
    for (let k = 1; k < ids.length - 1; k++) g.i.push(ids[0], ids[k], ids[k + 1]);
  }
  pts.forEach((a, k) => {
    const b = pts[(k + 1) % pts.length];
    face(g, [a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1], norm([b[1] - a[1], a[0] - b[0], 0]));
  });
  return g;
}
function round(points, r) {                 // polyline with rounded corners
  const out = [points[0]];
  for (let k = 1; k < points.length - 1; k++) {
    const b = points[k], u = sub(points[k - 1], b), w = sub(points[k + 1], b);
    const d = Math.min(r, Math.hypot(...u) / 2, Math.hypot(...w) / 2);
    const p = add(b, mul(norm(u), d)), q = add(b, mul(norm(w), d));
    for (let j = 0; j <= 6; j++) { const t = j / 6; out.push(add(add(mul(p, (1 - t) * (1 - t)), mul(b, 2 * t * (1 - t))), mul(q, t * t))); }
  }
  out.push(points[points.length - 1]);
  return out;
}
function pipe(pts, radius, sides = 12) {
  const g = shape(); let prev = null; const rows = [];
  pts.forEach((pt, k) => {
    const t = norm(sub(pts[Math.min(k + 1, pts.length - 1)], pts[Math.max(k - 1, 0)]));
    let n = prev ? sub(prev, mul(t, dot(prev, t))) : cross(t, Math.abs(t[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]);
    n = norm(n); prev = n; const b = cross(t, n);
    rows.push(g.p.length / 3);
    for (let j = 0; j <= sides; j++) {
      const a = (j / sides) * TAU, d = add(mul(n, Math.cos(a)), mul(b, Math.sin(a)));
      vert(g, add(pt, mul(d, radius)), d);
    }
  });
  for (let k = 0; k < pts.length - 1; k++) for (let j = 0; j < sides; j++) {
    const a = rows[k] + j, c = rows[k + 1] + j; g.i.push(a, c, c + 1, a, c + 1, a + 1);
  }
  return g;
}
function box(c, s) {
  const g = shape(), [x, y, z] = c, [a, b, h] = s.map((v) => v / 2);
  const P = (i, j, k) => [x + i * a, y + j * b, z + k * h];
  face(g, P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1), [0, 0, 1]);
  face(g, P(-1, -1, -1), P(1, -1, -1), P(1, 1, -1), P(-1, 1, -1), [0, 0, -1]);
  face(g, P(-1, -1, -1), P(1, -1, -1), P(1, -1, 1), P(-1, -1, 1), [0, -1, 0]);
  face(g, P(-1, 1, -1), P(1, 1, -1), P(1, 1, 1), P(-1, 1, 1), [0, 1, 0]);
  face(g, P(-1, -1, -1), P(-1, 1, -1), P(-1, 1, 1), P(-1, -1, 1), [-1, 0, 0]);
  face(g, P(1, -1, -1), P(1, 1, -1), P(1, 1, 1), P(1, -1, 1), [1, 0, 0]);
  return g;
}
function halfAngle(win) {                   // half the central angle of a segment holding win % of a circle
  let lo = 0, hi = TAU;
  for (let k = 0; k < 40; k++) { const m = (lo + hi) / 2; if ((m - Math.sin(m)) / TAU < win / 100) lo = m; else hi = m; }
  return lo / 2;
}

const SHADERS = {
  mesh: [`attribute vec3 aPos, aNrm; uniform mat4 uVP; varying vec3 vPos, vNrm;
    void main(){ vPos = aPos; vNrm = aNrm; gl_Position = uVP * vec4(aPos, 1.0); }`,
  `#ifdef GL_FRAGMENT_PRECISION_HIGH
    precision highp float;
    #else
    precision mediump float;
    #endif
    varying vec3 vPos, vNrm; uniform vec3 uColor, uEye; uniform vec2 uAxis, uCutDir;
    uniform float uAlpha, uEmit, uShine, uCutCos, uHatch, uHi;
    void main(){
      vec2 d = vPos.xy - uAxis;
      if (uCutCos < 1.5 && dot(d, uCutDir) > uCutCos * length(d)) discard;
      vec3 V = normalize(uEye - vPos), N = normalize(vNrm);
      if (dot(N, V) < 0.0) N = -N;
      vec3 L = normalize(V + vec3(0.2, -0.3, 0.8));
      vec3 col = uColor * (0.30 + 0.16 * (0.5 + 0.5 * N.z) + 0.60 * max(dot(N, L), 0.0));
      col += uShine * pow(max(dot(N, normalize(L + V)), 0.0), 36.0);
      col += pow(1.0 - max(dot(N, V), 0.0), 3.0) * vec3(0.07, 0.10, 0.15);
      col = mix(col, uColor * 1.15, uEmit);
      if (uHatch > 0.0 && fract((vPos.z + length(d)) * 11.0) < 0.17) col *= 0.62;
      gl_FragColor = vec4(col + uHi * 0.17, uAlpha);
    }`],
  line: [`attribute vec3 aPos; uniform mat4 uVP; void main(){ gl_Position = uVP * vec4(aPos, 1.0); }`,
    `precision mediump float; uniform vec4 uColor; void main(){ gl_FragColor = uColor; }`],
  dot: [`attribute vec3 aPos; uniform mat4 uVP; uniform float uSize;
    void main(){ gl_Position = uVP * vec4(aPos, 1.0); gl_PointSize = uSize / gl_Position.w; }`,
    `precision mediump float; uniform vec3 uColor;
    void main(){ vec2 d = gl_PointCoord * 2.0 - 1.0; float r = dot(d, d); if (r > 1.0) discard; gl_FragColor = vec4(uColor, (1.0 - r * r) * 0.95); }`],
};

function makeViewer(stage) {
  const el = (tag, cls, parent, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    parent.appendChild(e); return e;
  };
  stage.replaceChildren();
  const canvas = el("canvas", "", stage);
  canvas.tabIndex = 0; canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "Rotatable cutaway model of the distillation column. Arrow keys rotate, plus and minus zoom.");
  const gl = canvas.getContext("webgl", { antialias: true });
  if (!gl) {
    stage.replaceChildren();
    el("p", "nogl", stage, "This browser has WebGL turned off, so the 3D view cannot draw. All calculations on the page still work.");
    return { update() {}, dispose() {} };
  }
  const overlay = el("div", "overlay", stage), bar = el("div", "bar", stage), card = el("aside", "card", stage);
  const foot = el("div", "foot", stage), key = el("div", "key", foot), chips = el("div", "chips", foot);
  const tip = el("div", "tip", stage);
  card.hidden = true; tip.hidden = true;

  const opts = { cut: true, dims: true, tags: true,
                 play: !window.matchMedia("(prefers-reduced-motion: reduce)").matches };
  let data = null, meshes = [], cuts = [], labels = [], dims = [], floorBuf = null, dimBuf = null;
  let path = [], pathLen = 1, drips = null, sel = null, hovered = null, hoverAt = null;
  let az = -1.25, elev = 0.14, dist = 12, target = [0.8, 0, 2.2];
  let azT = az, elevT = elev, distT = dist, targetT = target.slice();
  let phase = 0, last = 0, raf = 0, dirty = true, visible = true, userMoved = false, builtAz = null, sized = false;

  /* ── GL programs ── */
  function program([vs, fs], attribs, uniforms) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    attribs.forEach((a, k) => gl.bindAttribLocation(p, k, a));
    gl.linkProgram(p);
    const u = {}; uniforms.forEach((n) => (u[n] = gl.getUniformLocation(p, n)));
    return { p, u };
  }
  let P;
  function initGL() {
    P = {
      mesh: program(SHADERS.mesh, ["aPos", "aNrm"], ["uVP", "uColor", "uEye", "uAxis", "uCutDir", "uAlpha", "uEmit", "uShine", "uCutCos", "uHatch", "uHi"]),
      line: program(SHADERS.line, ["aPos"], ["uVP", "uColor"]),
      dot: program(SHADERS.dot, ["aPos"], ["uVP", "uSize", "uColor"]),
    };
  }
  initGL();
  const buffer = (arr, kind = gl.ARRAY_BUFFER, use = gl.STATIC_DRAW) => {
    const b = gl.createBuffer(); gl.bindBuffer(kind, b); gl.bufferData(kind, arr, use); return b;
  };

  function mesh(part, g, color, o = {}) {
    const m = { part, color: rgb(color), alpha: o.alpha ?? 1, emit: o.emit ?? 0, shine: o.shine ?? 0.16, hatch: o.hatch ?? 0,
      axis: o.cut ?? [0, 0], cut: o.cut !== undefined, glow: !!o.glow, hideTop: !!o.hideTop, pick: o.pick ?? true, section: !!o.section,
      pos: new Float32Array(g.p), nrm: new Float32Array(g.n), idx: new Uint16Array(g.i) };
    m.vbo = buffer(m.pos, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
    m.nbo = buffer(m.nrm, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
    m.ibo = buffer(m.idx, gl.ELEMENT_ARRAY_BUFFER);
    let x = 0, y = 0, z = 0; const n = m.pos.length / 3;
    for (let k = 0; k < m.pos.length; k += 3) { x += m.pos[k]; y += m.pos[k + 1]; z += m.pos[k + 2]; }
    m.center = [x / n, y / n, z / n];
    meshes.push(m); return m;
  }
  function freeScene() {
    meshes.forEach((m) => [m.vbo, m.nbo, m.ibo].forEach((b) => gl.deleteBuffer(b)));
    [floorBuf, dimBuf].forEach((b) => b && gl.deleteBuffer(b.b));
    meshes = []; cuts = []; dims = []; labels = []; floorBuf = dimBuf = null; overlay.replaceChildren();
  }

  /* ── dimensions of the plant derived from the data ── */
  function layout() {
    const r = data.D / 2, ri = data.ID / 2, ro = data.OD / 2, H = data.H;
    const ch = data.Ac === null ? 1 : clamp(Math.sqrt(data.Ac) / 4, 0.5, 3);
    const rc = ch * 0.3, cx = ro + 1.6, pipeZ = H + 0.8, condTop = H + 0.48, condBot = condTop - ch;
    return { r, ri, ro, H, ch, rc, cx, pipeZ, condTop, condBot };
  }

  function label(kind, text, pos, extra = {}) {
    labels.push({ kind, pos, ...extra, node: el("div", "label " + kind, overlay, text) });
  }

  /* ── build the whole scene from the numbers Python sent ── */
  function build() {
    freeScene();
    const d = data, L = layout(), { r, ri, ro, H, ch, rc, cx, pipeZ, condTop, condBot } = L;
    const layer = (part, x, r0, r1, z0, z1, color, sectionColor) => {
      mesh(part, tank(x, r0, r1, z0, z1), color, { cut: [x, 0] });
      cuts.push({ part, x, r0, r1, z0, z1, color: sectionColor });
    };
    layer("Lining", 0, r, ri, 0, H, "#b47a55", "#e0a877");
    layer("Shell", 0, ri, ro, 0, H, "#71849a", "#b9cade");
    layer("Insulation", 0, ro, ro + 0.035, 0, H, "#a8924e", "#dcc577");
    layer("Shell", 0, 0, ro, -0.06, 0, "#71849a", "#b9cade");
    mesh("Shell", tank(0, 0, ro, H, H + 0.05), "#71849a", { cut: [0, 0], hideTop: true });
    for (const z of [0, H]) mesh("Shell", tank(0, ro + 0.036, ro + 0.11, z - 0.045, z + 0.045), "#93a6bc", { cut: [0, 0], shine: 0.4, hideTop: z > 0 });

    /* trays, molten zinc, weirs, heaters */
    const h = halfAngle(d.win), rt = r * 0.995;
    const outline = (rad, a0, side) => Array.from({ length: 49 }, (_, k) => {
      const a = a0 + ((TAU - 2 * a0) * k) / 48; return [side * rad * Math.cos(a), rad * Math.sin(a)];
    });
    for (let i = 0; i < d.n; i++) {
      const z = d.hs + i * d.s, side = i % 2 ? -1 : 1;
      mesh("Trays", prism(outline(rt, h, side), z - 0.02, z + 0.02), "#515b69");
      const r2 = r * 0.95, h2 = Math.acos(clamp((rt * Math.cos(h) - 0.045) / r2, -1, 1));
      mesh("Trays", prism(outline(r2, h2, side), z + 0.021, z + 0.032), "#b7c9dc", { shine: 0.9 });
      const xc = side * (rt * Math.cos(h) - 0.02), yc = rt * Math.sin(h);
      mesh("Trays", box([xc, 0, z + 0.045], [0.035, 2 * yc * 0.985, 0.05]), "#6b7685");
      const x0 = -0.72 * r, x1 = Math.max(x0 + 0.2 * r, Math.min(0.6 * r, r * Math.cos(h) - 0.1));
      const hz = z - 0.095, ys = 0.4 * r;
      const run = round([[x0, -ys], [x1, -ys], [x1, 0], [x0, 0], [x0, ys], [x1, ys]].map((q) => [side * q[0], q[1], hz]), 0.13 * r);
      mesh("Heaters", pipe(run, 0.028, 8), "#ff8a2c", { emit: 0.9 });
      mesh("Heaters", pipe(run, 0.065, 8), "#ff5b14", { emit: 1, alpha: 0.2, glow: true, pick: false });
    }

    /* sump */
    mesh("Residue sump", tank(0, r * 0.955, r * 0.996, 0.002, d.hs * 0.7), "#4a525d", { cut: [0, 0] });
    cuts.push({ part: "Residue sump", x: 0, r0: r * 0.955, r1: r * 0.996, z0: 0, z1: d.hs * 0.7, color: "#8d99a8" });
    mesh("Residue sump", tank(0, 0, r * 0.955, 0.005, d.hs * 0.36), "#8b765c", { shine: 0.55 });

    /* vapour line */
    const vapourRoute = round([[0, 0, H + 0.04], [0, 0, pipeZ], [cx, 0, pipeZ], [cx, 0, condTop]], 0.28);
    mesh("Vapour line", pipe(vapourRoute, 0.095, 16), "#8c9db0", { shine: 0.45, cut: [cx, 0], hideTop: true });

    /* condenser */
    layer("Condenser", cx, rc * 0.9, rc, condBot, condTop, d.Ac === null ? "#8d4a4a" : "#3d7c9d", "#8fc9e6");
    layer("Condenser", cx, 0, rc, condBot - 0.04, condBot, "#3d7c9d", "#8fc9e6");
    mesh("Condenser", tank(cx, 0.1, rc, condTop, condTop + 0.04), "#3d7c9d", { cut: [cx, 0], hideTop: true });
    for (let k = 0; k < 6; k++) {
      const a = (k / 6) * TAU + 0.3, tx = cx + rc * 0.52 * Math.cos(a), ty = rc * 0.52 * Math.sin(a);
      mesh("Condenser", pipe([[tx, ty, condBot + ch * 0.18], [tx, ty, condTop - ch * 0.08]], rc * 0.075, 8), "#2fc2c9", { shine: 0.5 });
    }
    mesh("Condenser", tank(cx, 0, rc * 0.89, condBot + 0.005, condBot + ch * 0.11), "#c3d3e4", { shine: 0.9 });

    /* pump */
    const px = cx + rc + 0.58, pz = condBot + 0.2;
    mesh("Vacuum pump", pipe([[cx + rc * 0.95, 0, pz], [px, 0, pz]], 0.04, 8), "#8c9db0");
    mesh("Vacuum pump", box([px, 0, pz], [0.34, 0.3, 0.3]), "#2f9e6e", { shine: 0.35 });
    mesh("Vacuum pump", pipe([[px + 0.17, 0, pz], [px + 0.4, 0, pz]], 0.11, 14), "#268260", { shine: 0.35 });

    /* process streams */
    const zf = d.hs * 0.62;
    mesh(null, pipe([[-(ro + 0.55), 0, zf], [-r * 0.98, 0, zf]], 0.06), "#c2703c", { pick: false, cut: [0, 0] });
    mesh(null, pipe(round([[0, 0, -0.06], [0, 0, -0.42], [-(ro + 0.55), 0, -0.42]], 0.18), 0.055), "#8b765c", { pick: false });
    mesh(null, pipe(round([[cx, 0, condBot - 0.04], [cx, 0, condBot - 0.36], [cx + 0.55, 0, condBot - 0.36]], 0.14), 0.05), "#c3d3e4", { pick: false, shine: 0.8 });

    /* supports: left pair fixed, right pair on rollers */
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const x = sx * ro * 0.72, y = sy * ro * 0.45;
      mesh("Supports", box([x, y, -0.48], [0.11, 0.11, 0.84]), "#66778a");
      mesh("Supports", box([x, y, -0.91], [0.3, 0.26, 0.05]), "#8496aa");
      if (sx > 0) for (const o of [-0.08, 0.08]) mesh("Supports", pipe([[x + o, y - 0.13, -0.96], [x + o, y + 0.13, -0.96]], 0.028, 8), "#aab9ca");
    }
    mesh(null, box([cx, rc + 0.08, (condBot - 0.99) / 2], [0.09, 0.09, Math.max(0.05, condBot + 0.99)]), "#4c5a6b", { pick: false });

    /* section faces: flat quads that follow the camera */
    cuts.forEach((c) => {
      const g = shape();
      for (let k = 0; k < 2; k++) face(g, [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0]);
      c.mesh = mesh(c.part, g, c.color, { hatch: 1, section: true });
    });

    /* floor grid */
    const grid = [], x0 = Math.floor(-(ro + 1.2) * 2) / 2, x1 = Math.ceil((cx + rc + 1.3) * 2) / 2, yg = Math.ceil((ro + 0.6) * 2) / 2;
    for (let x = x0; x <= x1 + 1e-6; x += 0.5) grid.push(x, -yg, -1.0, x, yg, -1.0);
    for (let y = -yg; y <= yg + 1e-6; y += 0.5) grid.push(x0, y, -1.0, x1, y, -1.0);
    floorBuf = { b: buffer(new Float32Array(grid)), n: grid.length / 3 };
    dimBuf = { b: buffer(new Float32Array(3), gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW), n: 0 };

    /* dimension lines, in camera-relative coordinates: [right, height] */
    const vdim = (x, z0, z1, text) => dims.push({ a: [x, z0], b: [x, z1], text, vertical: true });
    const hdim = (half, z, text, top) => dims.push({ a: [-half, z], b: [half, z], text, top });
    vdim(ro + 0.38, 0, H, `H ${H.toFixed(2)} m`);
    let z = 0;
    [[d.hs, "Sump"], [d.n * d.s, `${d.n} trays`], [d.hd, "Disengage"], [d.ho, "Outlet"]].forEach(([hgt, name]) => {
      vdim(-(ro + 0.38), z, z + hgt, `${name} ${hgt.toFixed(2)} m`); z += hgt;
    });
    hdim(r, d.hs + d.n * d.s + d.hd * 0.45, `Bore ${d.D.toFixed(2)} m`, true);
    hdim(ri, H - d.ho * 0.4, `Shell ID ${d.ID.toFixed(2)} m`);
    hdim(ro, -0.2, `Shell OD ${d.OD.toFixed(3)} m`);
    dims.forEach((m) => label("dim", m.text, [0, 0, 0], { dim: m, top: m.top, side: m.vertical }));

    /* stream and equipment tags */
    const f0 = (v) => v.toLocaleString("en-US", { maximumFractionDigits: v < 100 ? 1 : 0 });
    label("tag", `Feed ${f0(d.feed)} kg/h at ${d.Tf} °C`, [-(ro + 0.57), 0, zf], { side: -1, dy: -22 });
    label("tag", `Residue ${f0(d.res)} kg/h`, [-(ro + 0.57), 0, -0.42], { side: -1 });
    label("tag", `Zinc ${f0(d.prod)} kg/h`, [cx + 0.58, 0, condBot - 0.36], { side: 1 });
    label("tag", d.Ac === null ? "Condenser cannot work" : `Condenser ${d.Ac.toFixed(1)} m²`, [cx + rc + 0.05, 0, condTop - 0.05], { side: 1 });
    label("tag", `Salt ${d.ci} → ${d.co} °C`, [cx + rc + 0.05, 0, condTop - 0.05], { side: 1, dy: 22 });
    label("tag", `Pump ${f0(d.S)} m³/h`, [px + 0.2, 0, pz + 0.3], { side: 0 });

    /* vapour route for the particles, with the spread allowed at each point */
    const wx = (r * (Math.cos(h) + 1)) / 2, jx = (r * (1 - Math.cos(h))) * 0.34, jy = r * Math.sin(h) * 0.6;
    path = [{ p: [0, 0, d.hs * 0.42], j: [r * 0.6, r * 0.6] }];
    for (let i = 0; i < d.n; i++) {
      const x = (i % 2 ? -1 : 1) * wx, zt = d.hs + i * d.s;
      path.push({ p: [x, 0, zt - 0.09], j: [jx, jy] }, { p: [x, 0, zt + 0.12], j: [jx, jy] });
    }
    path.push({ p: [0, 0, H - d.ho * 0.6], j: [r * 0.3, r * 0.3] });
    vapourRoute.forEach((p) => path.push({ p, j: [0.05, 0.05] }));
    path.push({ p: [cx, 0, condTop - ch * 0.22], j: [rc * 0.55, rc * 0.55] });
    let s = 0;
    path.forEach((q, k) => { if (k) s += Math.hypot(...sub(q.p, path[k - 1].p)); q.s = s; });
    pathLen = s;
    drips = { x: cx, rc, top: condTop - ch * 0.22, bottom: condBot + ch * 0.11 };
    builtAz = null;
  }

  /* ── particles ── */
  const N_VAP = 340, N_DRIP = 50;
  const seeds = Array.from({ length: N_VAP }, (_, k) => [Math.sin(k * 12.9898) * 43758.5453 % 1, Math.sin(k * 78.233) * 24634.6345 % 1]);
  const vap = new Float32Array(N_VAP * 3), drip = new Float32Array(N_DRIP * 3);
  const vapB = buffer(vap, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW), dripB = buffer(drip, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
  function particles() {
    const speed = 0.35 + Math.min(data.uw, 40) * 0.035;       // stylised, but follows the window velocity
    for (let k = 0; k < N_VAP; k++) {
      const s = ((k / N_VAP + (phase * speed) / pathLen) % 1) * pathLen;
      let lo = 0, hi = path.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (path[m].s <= s) lo = m; else hi = m; }
      const a = path[lo], b = path[hi], t = (s - a.s) / (b.s - a.s || 1), [u, v] = seeds[k];
      const wob = 0.82 + 0.18 * Math.sin(phase * 2.3 + k);
      vap[3 * k] = a.p[0] + (b.p[0] - a.p[0]) * t + u * (a.j[0] + (b.j[0] - a.j[0]) * t) * wob;
      vap[3 * k + 1] = a.p[1] + (b.p[1] - a.p[1]) * t + v * (a.j[1] + (b.j[1] - a.j[1]) * t) * wob;
      vap[3 * k + 2] = a.p[2] + (b.p[2] - a.p[2]) * t;
    }
    for (let k = 0; k < N_DRIP; k++) {
      const [u, v] = seeds[k + 90], fall = (k / N_DRIP + phase * 0.55) % 1;
      drip[3 * k] = drips.x + u * drips.rc * 0.6;
      drip[3 * k + 1] = v * drips.rc * 0.6;
      drip[3 * k + 2] = drips.top - (drips.top - drips.bottom) * fall * fall;
    }
  }

  /* ── camera ── */
  function basis(a = az, e = elev, d = dist, to = target) {
    const back = [Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e)];
    const eye = add(to, mul(back, d)), f = mul(back, -1), r = norm(cross(f, [0, 0, 1]));
    return { eye, f, r, u: cross(r, f) };
  }
  function fit() {
    if (!data || !stage.clientWidth) return;
    const L = layout(), side = stage.clientWidth > 480 ? 1.25 : 0.4;
    const min = [-(L.ro + side), -L.ro, -1.0], max = [L.cx + L.rc + side + 0.2, L.ro, Math.max(L.pipeZ + 0.15, L.condTop + 0.15)];
    const mid = min.map((v, k) => (v + max[k]) / 2), c = basis(azT, elevT, 1, mid);
    const h = stage.clientHeight, tv = Math.tan(FOV / 2), tu = tv * Math.max(0.5, (h - 130) / h), th = tv * (stage.clientWidth / h);
    let need = 0;
    for (let k = 0; k < 8; k++) {
      const q = sub([k & 1 ? max[0] : min[0], k & 2 ? max[1] : min[1], k & 4 ? max[2] : min[2]], mid);
      need = Math.max(need, Math.max(Math.abs(dot(q, c.r)) / th, Math.abs(dot(q, c.u)) / tu) - dot(q, c.f));
    }
    distT = need; targetT = sub(mid, mul(c.u, need * tv * 0.035));
  }
  function setView(a, e) {
    azT = az + Math.atan2(Math.sin(a - az), Math.cos(a - az)); elevT = e; userMoved = false; fit(); dirty = true;
  }
  const zoom = (f) => { distT = clamp(distT * f, 2, 90); userMoved = true; };

  /* ── per-camera geometry ── */
  function followCamera() {
    if (builtAz !== null && Math.abs(builtAz - az) < 1e-4) return;
    builtAz = az;
    for (const c of cuts) {
      const m = c.mesh;
      [az - CUT, az + CUT].forEach((a, k) => {
        const cx = Math.cos(a), sy = Math.sin(a);
        const q = [[c.r0, c.z0], [c.r1, c.z0], [c.r1, c.z1], [c.r0, c.z1]];
        q.forEach(([rad, z], j) => {
          m.pos.set([c.x + rad * cx, rad * sy, z], k * 12 + j * 3); m.nrm.set([-sy, cx, 0], k * 12 + j * 3);
        });
      });
      gl.bindBuffer(gl.ARRAY_BUFFER, m.vbo); gl.bufferSubData(gl.ARRAY_BUFFER, 0, m.pos);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.nbo); gl.bufferSubData(gl.ARRAY_BUFFER, 0, m.nrm);
    }
    const right = [-Math.sin(az), Math.cos(az), 0], at = ([x, z]) => [right[0] * x, right[1] * x, z];
    const seg = [];
    for (const m of dims) {
      const a = at(m.a), b = at(m.b), tick = m.vertical ? mul(right, 0.07) : [0, 0, 0.07];
      seg.push(...a, ...b, ...sub(a, tick), ...add(a, tick), ...sub(b, tick), ...add(b, tick));
      m.mid = mul(add(a, b), 0.5);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, dimBuf.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(seg), gl.DYNAMIC_DRAW);
    dimBuf.n = seg.length / 3;
  }

  /* ── drawing ── */
  const bind = (loc, b) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0); };
  const normalBlend = () => gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const glowBlend = () => gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const alphaOf = (m) => (sel && m.part !== sel ? Math.min(m.alpha, m.glow ? 0.02 : 0.08) : m.alpha);
  function drawMesh(m, alpha) {
    const u = P.mesh.u;
    gl.uniform3fv(u.uColor, m.color); gl.uniform1f(u.uAlpha, alpha); gl.uniform1f(u.uEmit, m.emit);
    gl.uniform1f(u.uShine, m.shine); gl.uniform1f(u.uHatch, m.hatch); gl.uniform2f(u.uAxis, m.axis[0], m.axis[1]);
    gl.uniform1f(u.uCutCos, m.cut && opts.cut ? Math.cos(CUT) : 2);
    gl.uniform1f(u.uHi, hovered && m.part === hovered ? 1 : 0);
    bind(0, m.vbo); bind(1, m.nbo);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ibo);
    gl.drawElements(gl.TRIANGLES, m.idx.length, gl.UNSIGNED_SHORT, 0);
  }
  const shown = (m, top) => !(m.hideTop && top) && !(m.section && !opts.cut);
  function lines(vp, buf, color) {
    gl.useProgram(P.line.p); gl.disableVertexAttribArray(1);
    gl.uniformMatrix4fv(P.line.u.uVP, false, vp); gl.uniform4fv(P.line.u.uColor, color);
    bind(0, buf.b); gl.drawArrays(gl.LINES, 0, buf.n);
  }
  function dotsDraw(vp, b, arr, n, color, size) {
    gl.useProgram(P.dot.p); gl.disableVertexAttribArray(1);
    gl.uniformMatrix4fv(P.dot.u.uVP, false, vp); gl.uniform3fv(P.dot.u.uColor, color);
    gl.uniform1f(P.dot.u.uSize, (size * canvas.height) / (2 * Math.tan(FOV / 2)));
    gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferSubData(gl.ARRAY_BUFFER, 0, arr);
    bind(0, b); gl.drawArrays(gl.POINTS, 0, n);
  }
  function draw() {
    followCamera(); particles();
    const cam = basis(), top = elev > 1.15;
    const vp = matMul(perspective(canvas.width / canvas.height), lookAt(cam.eye, target));
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.depthMask(true); normalBlend();
    lines(vp, floorBuf, [0.38, 0.5, 0.64, 0.28]);
    const useMesh = () => {
      gl.useProgram(P.mesh.p); gl.uniformMatrix4fv(P.mesh.u.uVP, false, vp); gl.uniform3fv(P.mesh.u.uEye, cam.eye);
      gl.uniform2f(P.mesh.u.uCutDir, Math.cos(az), Math.sin(az));
    };
    useMesh();
    const later = [];
    for (const m of meshes) {
      if (!shown(m, top)) continue;
      const a = alphaOf(m);
      if (a < 1) later.push([m, a, Math.hypot(...sub(m.center, cam.eye))]); else drawMesh(m, a);
    }
    gl.depthMask(false);
    later.sort((p, q) => q[2] - p[2]).forEach(([m, a]) => { if (m.glow) glowBlend(); else normalBlend(); drawMesh(m, a); });
    glowBlend();
    const hotVapour = data.uw > data.u;
    dotsDraw(vp, vapB, vap, N_VAP, hotVapour ? [1.0, 0.40, 0.34] : [0.40, 0.76, 1.0], 0.06);
    normalBlend();
    dotsDraw(vp, dripB, drip, N_DRIP, [0.86, 0.91, 0.97], 0.045);
    if (opts.dims) { gl.disable(gl.DEPTH_TEST); lines(vp, dimBuf, [1.0, 0.82, 0.36, 0.85]); }
    gl.depthMask(true);
    place(vp, cam, top);
  }
  function place(vp, cam, top) {
    const W = stage.clientWidth, H = stage.clientHeight;
    const screen = (p) => {
      const w = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
      return w <= 0 ? null : [((vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12]) / w * 0.5 + 0.5) * W,
        (0.5 - (vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13]) / w * 0.5) * H];
    };
    const centre = screen([0, 0, data.H / 2]) || [W / 2, H / 2];
    const placed = [];
    for (const l of labels) {
      const wanted = l.kind === "dim" ? opts.dims && (!top || l.top) : opts.tags;
      const at = wanted && screen(l.dim ? l.dim.mid : l.pos);
      l.node.hidden = !at;
      if (!at) continue;
      l.w = l.w || l.node.offsetWidth;
      const x = at[0] - l.w * (l.side ? (at[0] < centre[0] ? 1 : 0) : 0.5);
      let y = at[1] + (l.dy || 0);
      for (let tries = 0; tries < 8; tries++) {             // nudge until it clears the labels already placed
        const hit = placed.find((q) => x < q.x1 + 3 && x + l.w > q.x0 - 3 && Math.abs(y - q.y) < 22);
        if (!hit) break;
        y = hit.y + (y >= hit.y ? 22 : -22);
      }
      placed.push({ x0: x, x1: x + l.w, y });
      l.node.style.transform = `translate(${x}px,${y - 10}px)`;
    }
  }

  /* ── picking: ray against every triangle ── */
  function pick(x, y) {
    const c = basis(), w = stage.clientWidth, h = stage.clientHeight, tv = Math.tan(FOV / 2), top = elev > 1.15;
    const d = norm(add(c.f, add(mul(c.r, ((x / w) * 2 - 1) * tv * (w / h)), mul(c.u, (1 - (y / h) * 2) * tv))));
    const o = c.eye, ca = Math.cos(az), sa = Math.sin(az), cc = Math.cos(CUT);
    let best = Infinity, part = null;
    for (const m of meshes) {
      if (!m.pick || !shown(m, top) || (m.part === "Insulation" && !opts.cut && sel && sel !== "Insulation")) continue;
      const p = m.pos, ix = m.idx;
      for (let k = 0; k < ix.length; k += 3) {
        const a = ix[k] * 3, b = ix[k + 1] * 3, e = ix[k + 2] * 3;
        const e1x = p[b] - p[a], e1y = p[b + 1] - p[a + 1], e1z = p[b + 2] - p[a + 2];
        const e2x = p[e] - p[a], e2y = p[e + 1] - p[a + 1], e2z = p[e + 2] - p[a + 2];
        const hx = d[1] * e2z - d[2] * e2y, hy = d[2] * e2x - d[0] * e2z, hz = d[0] * e2y - d[1] * e2x;
        const det = e1x * hx + e1y * hy + e1z * hz;
        if (det > -1e-9 && det < 1e-9) continue;
        const inv = 1 / det, sx = o[0] - p[a], sy = o[1] - p[a + 1], sz = o[2] - p[a + 2];
        const u = (sx * hx + sy * hy + sz * hz) * inv;
        if (u < 0 || u > 1) continue;
        const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
        if (v < 0 || u + v > 1) continue;
        const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
        if (t <= 0 || t >= best) continue;
        if (m.cut && opts.cut) {
          const dx = o[0] + d[0] * t - m.axis[0], dy = o[1] + d[1] * t - m.axis[1];
          if (dx * ca + dy * sa > cc * Math.hypot(dx, dy)) continue;
        }
        best = t; part = m.part;
      }
    }
    return part;
  }

  /* ── controls ── */
  const button = (parent, text, onClick, title) => {
    const b = el("button", "", parent, text); b.type = "button"; b.addEventListener("click", onClick);
    if (title) { b.title = title; b.setAttribute("aria-label", title); }
    return b;
  };
  button(bar, "¾ view", () => setView(-1.25, 0.14));
  button(bar, "Front", () => setView(-Math.PI / 2, 0.02));
  button(bar, "Top", () => setView(-Math.PI / 2, 1.45), "Look down on the trays");
  el("span", "gap", bar);
  const toggles = {};
  [["cut", "Cutaway"], ["dims", "Dimensions"], ["tags", "Flow labels"]].forEach(([k, name]) => {
    toggles[k] = button(bar, name, () => { opts[k] = !opts[k]; sync(); });
  });
  const playBtn = button(bar, "", () => { opts.play = !opts.play; sync(); });
  el("span", "gap", bar);
  button(bar, "+", () => zoom(0.82), "Zoom in");
  button(bar, "−", () => zoom(1.22), "Zoom out");
  function sync() {
    for (const k in toggles) toggles[k].setAttribute("aria-pressed", String(opts[k]));
    playBtn.textContent = opts.play ? "Pause flow" : "Play flow";
    dirty = true;
  }
  const chipMap = new Map();
  function select(part) {
    sel = part && part !== sel ? part : null;
    renderCard(); dirty = true;
  }
  function renderChips() {
    if (chipMap.size) return;
    for (const name of [null, ...data.parts.map((p) => p.name)]) {
      chipMap.set(name, button(chips, name || "Whole column", () => { sel = null; select(name); }));
    }
  }
  function renderCard() {
    chipMap.forEach((b, name) => b.setAttribute("aria-pressed", String(name === sel)));
    card.replaceChildren();
    const p = data.parts.find((q) => q.name === sel);
    card.hidden = !p;
    if (!p) return;
    const head = el("header", "", card); el("h3", "", head, p.name);
    button(head, "×", () => select(null), "Close part details");
    const dl = el("dl", "", card);
    for (const [term, value] of [["Material", p.material], ["Job", p.job], ["Size now", p.size]]) {
      el("dt", "", dl, term); el("dd", "", dl, value);
    }
    for (const [level, text] of p.notes) el("p", "note " + level.toLowerCase(), card, `${level}: ${text}`);
  }

  const pointers = new Map();
  let travel = 0, hintUntil = 0;
  const rotate = (dx, dy) => { az -= dx; elev = clamp(elev + dy, -0.15, 1.5); azT = az; elevT = elev; userMoved = true; dirty = true; };
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]);
    travel = pointers.size > 1 ? 99 : 0; tip.hidden = true; azT = az; elevT = elev;
  });
  canvas.addEventListener("pointermove", (e) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) { if (e.pointerType === "mouse") hoverAt = [e.offsetX, e.offsetY]; return; }
    const dx = e.clientX - prev[0], dy = e.clientY - prev[1];
    travel += Math.abs(dx) + Math.abs(dy);
    if (pointers.size === 2) {
      const other = [...pointers].find(([id]) => id !== e.pointerId)[1];
      const before = Math.hypot(prev[0] - other[0], prev[1] - other[1]), now = Math.hypot(e.clientX - other[0], e.clientY - other[1]);
      if (before && now) { zoom(before / now); dist = distT; }
    } else if (e.shiftKey || e.buttons & 6) {
      const c = basis(), k = (2 * dist * Math.tan(FOV / 2)) / stage.clientHeight;
      target = add(target, add(mul(c.r, -dx * k), mul(c.u, dy * k))); targetT = target.slice(); userMoved = true; dirty = true;
    } else rotate(dx * 0.008, dy * 0.006);
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
  });
  const release = (e, click) => {
    if (!pointers.delete(e.pointerId)) return;
    if (click && travel < 6 && e.button === 0) select(pick(e.offsetX, e.offsetY));
  };
  canvas.addEventListener("pointerup", (e) => release(e, true));
  canvas.addEventListener("pointercancel", (e) => release(e, false));
  canvas.addEventListener("pointerleave", () => { hoverAt = null; hovered = null; tip.hidden = true; dirty = true; });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("dblclick", () => setView(-1.25, 0.14));
  canvas.addEventListener("wheel", (e) => {
    if (!(e.ctrlKey || e.metaKey)) { hintUntil = performance.now() + 1600; hint(); return; }   // let the page scroll
    e.preventDefault(); zoom(Math.exp(clamp(e.deltaY, -60, 60) * 0.004));
  }, { passive: false });
  canvas.addEventListener("keydown", (e) => {
    const moves = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] };
    if (moves[e.key]) rotate(...moves[e.key]);
    else if (e.key === "+" || e.key === "=") zoom(0.85);
    else if (e.key === "-") zoom(1.18);
    else if (e.key === "0") setView(-1.25, 0.14);
    else if (e.key === "Escape") select(null);
    else return;
    e.preventDefault();
  });

  function hint() {
    key.replaceChildren();
    if (!data) return;
    const over = data.uw > data.u;
    el("i", "", key).style.background = over ? "#ff6657" : "#66c2ff";
    key.append(performance.now() < hintUntil ? "Hold Ctrl (⌘ on Mac) while scrolling to zoom."
      : `Zinc vapour, ${over ? "red: window velocity is over" : "blue: window velocity is within"} the limit. `
        + "Drag to rotate, click a part to inspect it, Ctrl + scroll to zoom.");
    if (performance.now() < hintUntil) setTimeout(() => { hintUntil = 0; hint(); }, 1650);
  }

  /* ── loop and lifecycle ── */
  function tick(now) {
    raf = requestAnimationFrame(tick);
    const dt = Math.min((now - last) / 1000, 0.05) || 0.016; last = now;
    if (!data || !visible || !canvas.width || gl.isContextLost()) return;
    const k = 1 - Math.exp(-dt * 10);
    let moving = false;
    const ease = (cur, goal) => { if (Math.abs(goal - cur) < 5e-4) { if (goal !== cur) moving = true; return goal; } moving = true; return cur + (goal - cur) * k; };
    az = ease(az, azT); elev = ease(elev, elevT); dist = ease(dist, distT); target = target.map((v, j) => ease(v, targetT[j]));
    if (hoverAt) {
      const part = pick(...hoverAt);
      tip.hidden = !part; canvas.style.cursor = part ? "pointer" : "";
      if (part) { tip.textContent = part; tip.style.transform = `translate(${hoverAt[0] + 14}px,${hoverAt[1] + 14}px)`; }
      if (part !== hovered) { hovered = part; dirty = true; }
      hoverAt = null;
    }
    if (opts.play) phase += dt;
    if (moving || dirty || opts.play) { dirty = false; draw(); }
  }
  const resizer = new ResizeObserver(() => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(stage.clientWidth * dpr); canvas.height = Math.round(stage.clientHeight * dpr);
    if (!sized && stage.clientWidth) {
      sized = true;
      if (stage.clientWidth < 480) { opts.dims = false; opts.tags = false; sync(); }
      fit(); dist = distT; target = targetT.slice();
    } else if (!userMoved) fit();
    dirty = true;
  });
  resizer.observe(stage);
  const watcher = new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; dirty = true; });
  watcher.observe(stage);
  canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
  canvas.addEventListener("webglcontextrestored", () => location.reload());
  sync();
  raf = requestAnimationFrame(tick);

  return {
    update(next) {
      data = next; build(); renderChips(); renderCard(); hint();
      if (!userMoved && sized) fit();
      dirty = true;
    },
    dispose() {
      cancelAnimationFrame(raf); resizer.disconnect(); watcher.disconnect(); freeScene(); stage.replaceChildren();
    },
  };
}

export default function ({ data, parentElement }) {
  if (!data) return;
  // Streamlit calls this again whenever the data changes: keep the viewer (and the camera) alive.
  let viewer = parentElement.zincViewer;
  if (!viewer) viewer = parentElement.zincViewer = makeViewer(parentElement.querySelector(".stage"));
  viewer.update(data);
  return () => { viewer.dispose(); parentElement.zincViewer = null; };
}
"""

column_view = st.components.v2.component(
    "zinc_column_view", html='<div class="stage"></div>', css=VIEWER_CSS, js=VIEWER_JS)


def scene_data(c, live):
    notes = {name: [] for name in PARTS}
    for x in live:
        if not x["ok"]:
            notes[x["part"]].append([x["level"], x["text"]])
    for level, text, fix, part in STANDING:
        notes[part].append([level, f"{text}. {fix}."])
    finite = lambda x: x if math.isfinite(x) else None
    data = {k: finite(c[k]) for k in ("D", "ID", "OD", "H", "hs", "n", "s", "win", "hd", "ho", "Ac", "S",
                                      "uw", "u", "Tf", "ci", "co")}
    data.update(feed=c["F"] / c["N"], prod=c["prod"] / c["N"], res=c["res"] / c["N"])
    data["parts"] = [{"name": p, "material": m, "job": j, "size": size_of(p, c), "notes": notes[p]}
                     for p, (m, j) in PARTS.items()]
    return data


# ══════════════════════════════════════ charts ══════════════════════════════════════
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#338ced", "#e76624", "#00a888", "#e9eef5", "#9fb2c8", "#26384c"


def styled(fig, height, x_title, y_title):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=34, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(12,21,33,.55)", font=dict(color=MUTED, size=13),
                      hoverlabel=dict(bgcolor="#0b1420", bordercolor="#37506a", font=dict(color=INK)),
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(color=INK)))
    axis = dict(gridcolor=GRID, zeroline=False, linecolor="#47586b", automargin=True)
    fig.update_xaxes(title=dict(text=x_title or "", standoff=8), **axis)
    fig.update_yaxes(title=dict(text=y_title or "", standoff=8), **axis)
    return fig


def show(fig, **kwargs):
    return st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False}, **kwargs)


def window_chart(v, c):
    """Operating window: which diameter and vapour-window pairs pass."""
    wins = np.arange(SPEC["win"][2], SPEC["win"][3] + 1)
    w = wins / 100
    bounds = {"Velocity limit": (np.sqrt(4 * c["V"] / (np.pi * w * c["u"])), BLUE),
              f"Heat flux {FLUX_LIMIT:g} kW/m²": (np.sqrt(4 * c["flux"] * c["Ai"] / FLUX_LIMIT / (np.pi * c["n"] * (1 - w))), ORANGE)}
    if math.isfinite(c["Ar"]):
        bounds["Tray area"] = (np.sqrt(4 * c["Ar"] / (np.pi * c["n"] * (1 - w))), AQUA)
    d_lo, d_hi = SPEC["D"][2], SPEC["D"][3]
    diameters = np.round(np.arange(d_lo, d_hi + .001, .05), 2)
    strong = [D for D in diameters if solve({**v, "D": float(D)})["buckle"] >= COLLAPSE_MIN]
    d_top = float(max(strong)) if strong else None

    fig = go.Figure()
    if d_top and c["margin"] > 0:
        low = np.maximum(np.maximum.reduce([b[0] for b in bounds.values()]), d_lo)
        ok = low <= d_top
        if ok.any():
            fig.add_scatter(x=np.r_[low[ok], np.full(ok.sum(), d_top)], y=np.r_[wins[ok], wins[ok][::-1]], fill="toself",
                            fillcolor="rgba(10,172,35,.20)", line=dict(width=0), name="Passes geometry checks", hoverinfo="skip")
    for name, (xs, colour) in bounds.items():
        keep = (xs >= d_lo) & (xs <= d_hi)
        fig.add_scatter(x=xs[keep], y=wins[keep], mode="lines", line=dict(color=colour, width=2), name=name, hoverinfo="skip")
    if d_top is not None and d_top < d_hi:
        fig.add_scatter(x=[d_top, d_top], y=[wins[0], wins[-1]], mode="lines", name="Collapse limit",
                        line=dict(color=MUTED, width=1.5, dash="dash"), hoverinfo="skip")

    gd, gw = np.meshgrid(diameters, wins[::2])
    area = np.pi * gd**2 / 4
    values = np.stack([c["V"] / (area * gw / 100), c["flux"] * c["Ai"] / (c["n"] * (1 - gw / 100) * area)], axis=-1)
    fig.add_scatter(x=gd.ravel(), y=gw.ravel(), mode="markers", marker=dict(size=12, color="rgba(0,0,0,0)"),
                    customdata=values.reshape(-1, 2), showlegend=False,
                    hovertemplate="%{x:.2f} m, %{y} % window<br>velocity %{customdata[0]:.1f} m/s<br>"
                                  "heat flux %{customdata[1]:.1f} kW/m²<br>click to try it<extra></extra>")
    fig.add_scatter(x=[DEFAULTS["D"]], y=[DEFAULTS["win"]], mode="markers", name="Report design", hoverinfo="name",
                    marker=dict(size=12, symbol="circle-open", color=MUTED, line=dict(width=2)))
    fig.add_scatter(x=[c["D"]], y=[c["win"]], mode="markers", name="Current design", hoverinfo="name",
                    marker=dict(size=14, symbol="diamond", color="#ffffff", line=dict(width=2, color="#101923")))
    fig.update_traces(unselected=dict(marker=dict(opacity=1)), selector=dict(mode="markers"))
    fig.update_xaxes(range=[d_lo, d_hi])
    fig.update_yaxes(range=[wins[0], wins[-1]])
    return styled(fig, 470, "Inside diameter, m", "Vapour window, %")


def use_clicked_point():
    points = st.session_state["window_chart"]["selection"]["points"]
    if points:
        D, win = round(float(points[0]["x"]), 2), int(round(float(points[0]["y"])))
        st.session_state.update(D=D, win=win)
        st.toast(f"Trying {D:.2f} m diameter with a {win} % window")


@st.fragment
def sweep_panel(v):
    st.markdown("**What happens if one input changes**")
    a, b = st.columns(2)
    xk = a.selectbox("Vary", list(SPEC), format_func=lambda k: SPEC[k][0], key="sweep_x")
    yk = b.selectbox("Watch", list(METRICS), format_func=lambda k: METRICS[k][0], key="sweep_y")
    label, default, lo, hi, step = SPEC[xk]
    xs = [type(default)(round(x, 4)) for x in np.arange(lo, hi + step / 2, step)]
    ys = [solve({**v, xk: x})[yk] for x in xs]
    now = solve(v)[yk]
    fig = go.Figure()
    fig.add_scatter(x=xs, y=[y if math.isfinite(y) else None for y in ys], mode="lines",
                    line=dict(color=BLUE, width=2), name=METRICS[yk][0], showlegend=False,
                    hovertemplate="%{x}<br>%{y:.2f}<extra></extra>")
    limit = METRICS[yk][1]
    if limit is not None:
        limit = v[limit] if isinstance(limit, str) else limit
        fig.add_hline(y=limit, line=dict(color=MUTED, width=1.5, dash="dash"), annotation_text=f"limit {limit:g}",
                      annotation_font_color=MUTED)
    if math.isfinite(now):
        fig.add_scatter(x=[v[xk]], y=[now], mode="markers+text", text=[f"{now:,.1f}"], textposition="top center",
                        textfont=dict(color=INK), marker=dict(size=12, symbol="diamond", color="#ffffff"),
                        showlegend=False, hovertemplate="current<extra></extra>")
    show(styled(fig, 340, label, METRICS[yk][0]))


@st.fragment
def tornado_panel(v):
    st.markdown("**Which inputs matter most**")
    yk = st.selectbox("For this output", list(METRICS), format_func=lambda k: METRICS[k][0], key="tornado_y")
    base = solve(v)[yk]
    rows = []
    for k, (label, default, lo, hi, step) in SPEC.items():
        span = max(abs(v[k]) * .10, step)
        span = round(span / step) * step
        down, up = (type(default)(round(min(max(v[k] + s * span, lo), hi), 4)) for s in (-1, 1))
        a, b = solve({**v, k: down})[yk] - base, solve({**v, k: up})[yk] - base
        if math.isfinite(a) and math.isfinite(b) and max(abs(a), abs(b)) > 1e-9:
            rows.append((label.split(",")[0], a, b, f"{down:g}", f"{up:g}"))
    if not rows or not math.isfinite(base):
        st.info("No input moves this output from the current design.")
        return
    rows = sorted(rows, key=lambda r: max(abs(r[1]), abs(r[2])))[-8:]
    fig = go.Figure()
    for index, name, colour, at in ((1, "Input about 10 % lower", BLUE, 3), (2, "Input about 10 % higher", ORANGE, 4)):
        fig.add_bar(y=[r[0] for r in rows], x=[r[index] for r in rows], orientation="h", name=name,
                    marker=dict(color=colour, cornerradius=4), customdata=[r[at] for r in rows],
                    hovertemplate="%{y} = %{customdata}<br>change %{x:+.3g}<extra></extra>")
    fig.update_layout(barmode="group", bargap=.3, bargroupgap=.1)
    styled(fig, 340, f"Change in {METRICS[yk][0].lower()}", None)
    fig.update_xaxes(zeroline=True, zerolinecolor=MUTED)
    show(fig)


def energy_chart(c):
    parts = {"Heater inefficiency": c["Qe"] * (1 - c["eff"]),
             "Lost through the lining": c["N"] * c["ql"],
             "Heating feed to temperature": c["F"] * c["cp"] * (c["T"] - c["Tf"]) / 3600,
             "Evaporating the zinc": c["prod"] * c["hv"] / 3600}
    fig = go.Figure(go.Bar(y=list(parts), x=list(parts.values()), orientation="h",
                           marker=dict(color=BLUE, cornerradius=4), text=[f"{q:,.0f} kW" for q in parts.values()],
                           textposition="outside", textfont=dict(color=INK), cliponaxis=False,
                           customdata=[100 * q / c["Qe"] for q in parts.values()],
                           hovertemplate="%{y}<br>%{x:.1f} kW, %{customdata:.0f} % of duty<extra></extra>"))
    fig.update_xaxes(range=[0, max(parts.values()) * 1.18])
    styled(fig, 260, "kW", None)
    fig.update_layout(bargap=.45, showlegend=False)
    return fig


# ═══════════════════════════════════════ page ═══════════════════════════════════════
st.set_page_config(page_title="Zinc column designer", layout="wide", initial_sidebar_state="auto")

# Apply the dark theme even when the app is started without --theme flags.
THEME = {"theme.base": "dark", "theme.primaryColor": "#ff8a3d", "theme.backgroundColor": "#101923",
         "theme.secondaryBackgroundColor": "#1a2a3b", "theme.textColor": "#e9eef5"}
if not st.session_state.get("_themed") and any(config.get_option(k) != x for k, x in THEME.items()):
    for k, x in THEME.items():
        config.set_option(k, x)
    st.session_state["_themed"] = True
    st.rerun()

# zinc crystallises in a hexagonal lattice, hence the faint hexagons
HEX = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='56' height='97'%3E%3Cpath d='M28 0v16L0 32v33l28 16v16M28 16l28 16v33L28 81' "
       "fill='none' stroke='%237fd4ff' stroke-opacity='.055' stroke-width='1.5'/%3E%3C/svg%3E")
CSS = f"""<style>
.stApp {{background:url("{HEX}"), radial-gradient(ellipse at 50% 118%, rgba(214,90,24,.38) 0%, transparent 55%), #101923; background-attachment:fixed}}
[data-testid="stHeader"] {{background:transparent}}
[data-testid="stSidebar"] {{background:#132030; border-right:1px solid #26384c}}
[data-testid="stMainBlockContainer"] {{padding-top:3.2rem; max-width:1700px}}
.zc-head {{display:flex; justify-content:space-between; align-items:flex-end; gap:14px; flex-wrap:wrap; border-bottom:2px solid #ff8a3d; padding-bottom:10px}}
.zc-head>div:first-child {{flex:1 1 420px}}
.zc-title {{font:600 2rem/1.15 "Bahnschrift","DIN Alternate","Barlow","Source Sans Pro",sans-serif; color:#f2f6fb}}
.zc-sub {{color:#9fb2c8; margin-top:2px}}
.zc-verdict {{border:1px solid var(--c); border-left-width:6px; border-radius:6px; padding:6px 14px; background:#152231}}
.zc-verdict b {{display:block; color:#f2f6fb}} .zc-verdict span {{color:#9fb2c8; font-size:.85rem}}
.ok {{--c:#2fbf55}} .warn {{--c:#fbb315}} .bad {{--c:#e5484d}} .info {{--c:#6b8099}}
.zc-strip {{container-type:inline-size}}
.zc-kpis {{display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:1px; background:#2b3d51; border:1px solid #2b3d51; border-radius:12px; overflow:hidden}}
@container (max-width:780px) {{.zc-kpis {{grid-template-columns:repeat(3,minmax(0,1fr))}}}}
@container (max-width:460px) {{.zc-kpis {{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
.zc-kpi {{background:#162433; padding:9px 14px 11px}}
.zc-kpi .l {{font-size:.85rem; color:#9fb2c8}}
.zc-kpi .v {{font:600 1.75rem/1.3 "Bahnschrift","DIN Alternate","Barlow","Source Sans Pro",sans-serif; color:#f2f6fb}}
.zc-kpi .v small {{font-size:.85rem; margin-left:5px; color:#9fb2c8; font-weight:400}}
.zc-meter {{position:relative; height:6px; background:#2a3d52; border-radius:3px; margin:3px 0 7px}}
.zc-meter i {{position:absolute; left:0; top:0; bottom:0; border-radius:3px; background:var(--c)}}
.zc-meter b {{position:absolute; top:-3px; bottom:-3px; width:2px; margin-left:-1px; background:#f2f6fb}}
.zc-kpi .n {{font-size:.8rem; color:#c3d1e0; line-height:1.3}}
.zc-check {{border-left:4px solid var(--c); background:#172534; border-radius:0 8px 8px 0; padding:8px 12px}}
.zc-check .lv {{font-size:.8rem; font-weight:700; color:var(--c)}}
.zc-check .tx {{color:#eef4fb; line-height:1.35}}
.zc-check .fx {{color:#9fb2c8; font-size:.86rem; line-height:1.35; margin-top:3px}}
.zc-pass {{color:#c3d1e0; font-size:.88rem; line-height:1.4; padding:3px 0 3px 22px; position:relative}}
.zc-pass::before {{content:"✓"; position:absolute; left:4px; color:#2fbf55; font-weight:700}}
</style>"""
st.html(CSS)

for k, x in DEFAULTS.items():
    st.session_state.setdefault(k, x)
for k in ("sweep_x", "sweep_y", "tornado_y"):     # keep chart choices while their tab is hidden
    st.session_state[k] = st.session_state.get(k, {"sweep_x": "D", "sweep_y": "uw", "tornado_y": "uw"}[k])


def current():
    return {k: st.session_state[k] for k in DEFAULTS}


def load(changes):
    st.session_state.update({**DEFAULTS, **changes})


def apply_fix(changes, message):
    st.session_state.update(changes)
    st.toast(message, icon=":material/build:")


def optimise():
    best = lightest_design(tuple(current().items()))
    if best is None:
        st.toast("No passing geometry found. Check temperature, pressure and recovery first.", icon=":material/warning:")
        return
    st.session_state.update({k: best[k] for k in ("D", "win", "n", "t")})
    text = f"{best['D']:.2f} m bore, {best['win']} % window, {best['n']} trays, {best['t']} mm shell ({best['W']:,.0f} kg)"
    left = [x["text"] for x in live_checks(current(), solve(current())) if x["level"] == "Serious"]
    if left:
        text += ". Still failing: " + "; ".join(left)
    st.toast(text, icon=":material/check_circle:")


def import_design():
    file = st.session_state["upload"]
    if file is None:
        return
    try:
        raw = json.load(file)
        new = {}
        for k, (_, default, lo, hi, step) in SPEC.items():
            x = raw.get(k)
            if isinstance(x, (int, float)) and math.isfinite(x):
                x = lo + round((min(max(x, lo), hi) - lo) / step) * step
                new[k] = type(default)(round(x, 4))
        if not new:
            raise ValueError
    except (ValueError, AttributeError, UnicodeDecodeError):
        st.toast("That file is not a saved design from this app.", icon=":material/error:")
        return
    load(new)
    st.toast(f"Loaded {len(new)} inputs", icon=":material/check_circle:")


v = current()
c = solve(v)
live = live_checks(v, c)
report = solve(DEFAULTS)

# ─────────────────────────────────────── sidebar ────────────────────────────────────
with st.sidebar:
    st.markdown("### Design inputs")
    a, b = st.columns(2)
    a.button("Report design", on_click=load, args=({},), width="stretch", help="Reset every input to the report values")
    b.button("Velocity fix", on_click=load, args=({"D": 2.2, "win": 50},), width="stretch", help="2.2 m bore, 50 % window")
    st.button("Find lightest passing design", on_click=optimise, type="primary", width="stretch",
              help=f"Searches diameter, window (up to {SEARCH_WINDOW_MAX} %) and tray count against the automatic "
                   "checks, thickening the shell only if it needs it.")
    changed = [f"{SPEC[k][0].split(',')[0]} {v[k]:g}" for k in SPEC if abs(v[k] - DEFAULTS[k]) > 1e-9]
    st.caption("Changed from the report: " + ", ".join(changed) if changed else "Showing the report design.")
    for group, items in GROUPS.items():
        with st.expander(group, expanded=group == "Geometry"):
            for k, (label, default, lo, hi, step) in items.items():
                st.slider(label, lo, hi, step=step, key=k, help=f"Report value: {default}")
    with st.expander("Save and load"):
        st.download_button("Save this design", json.dumps(v, indent=2), "zinc_design.json", "application/json",
                           width="stretch", on_click="ignore")
        st.download_button("Download design report", build_report(v, c, live), "zinc_design_report.md",
                           "text/markdown", width="stretch", on_click="ignore")
        st.file_uploader("Load a saved design", type="json", key="upload", on_change=import_design)

# ─────────────────────────────────────── header ─────────────────────────────────────
serious = sum(x["level"] == "Serious" for x in live)
verify = sum(x["level"] == "Check" for x in live)
standing = sum(s[0] == "Serious" for s in STANDING)
if serious:
    tone, verdict = "bad", f"Fails {serious} automatic check{'s' * (serious > 1)}"
elif verify:
    tone, verdict = "warn", f"Passes, with {verify} item{'s' * (verify > 1)} to verify"
else:
    tone, verdict = "ok", "Passes every automatic check"
st.html(f"""<div class="zc-head"><div>
<div class="zc-title">Vacuum zinc distillation column</div>
<div class="zc-sub">Molten feed at the bottom, zinc vapour up through the trays, out to the condenser.
{c['N']} identical column{'s' * (c['N'] > 1)}, {c['prod']:,.0f} kg/h of zinc product.</div></div>
<div class="zc-verdict {tone}"><b>{verdict}</b><span>{standing} serious review notes stay open</span></div></div>""")


def kpi(label, value, unit, tone, note, fill, tick=None):
    mark = f'<b style="left:{100 * min(max(tick, 0), 1):.1f}%"></b>' if tick is not None else ""
    fill = fill if math.isfinite(fill) else 1
    return (f'<div class="zc-kpi {tone}"><div class="l">{label}</div><div class="v">{value}<small>{unit}</small></div>'
            f'<div class="zc-meter"><i style="width:{100 * min(max(fill, 0), 1):.1f}%"></i>{mark}</div>'
            f'<div class="n">{note}</div></div>')


def meter(value, limit):
    """Bar fill and limit-tick position on a shared 0..max scale."""
    top = max(value if math.isfinite(value) else limit, limit) * 1.25
    return value / top, limit / top


over = c["uw"] > c["u"]
duty_top = max(c["Qe"], report["Qe"]) * 1.25
cards = [
    kpi("Window velocity", f"{c['uw']:.1f}", "m/s", "bad" if over else "ok",
        f"Over: {c['uw'] / c['u']:.1f}× the {c['u']:g} m/s limit" if over else f"Within the {c['u']:g} m/s limit",
        *meter(c["uw"], c["u"])),
    kpi("Tray area used", fmt(c["area_use"], 0), "%", "bad" if c["Ar"] > c["Ai"] else "ok",
        f"Needs {fmt(c['Ar'], 2)} of {c['Ai']:.2f} m²", *meter(c["area_use"], 100)),
    kpi("Heat flux", f"{c['flux']:.1f}", "kW/m²", "bad" if c["flux"] > FLUX_LIMIT else "ok",
        f"{'Over' if c['flux'] > FLUX_LIMIT else 'Within'} the {FLUX_LIMIT:g} kW/m² limit", *meter(c["flux"], FLUX_LIMIT)),
    kpi("Zn pressure margin", f"{c['margin']:.2f}", "kPa",
        "bad" if c["margin"] <= 0 else "warn" if c["margin"] < MARGIN_MIN else "ok",
        "No evaporation" if c["margin"] <= 0 else f"{'Below' if c['margin'] < MARGIN_MIN else 'Above'} the {MARGIN_MIN:g} kPa target",
        *meter(c["margin"], MARGIN_MIN)),
    kpi("Collapse margin", f"{c['buckle']:.1f}", "× atm", "bad" if c["buckle"] < COLLAPSE_MIN else "ok",
        f"{'Below' if c['buckle'] < COLLAPSE_MIN else 'Above'} the {COLLAPSE_MIN:g}× screening minimum",
        *meter(c["buckle"], COLLAPSE_MIN)),
    kpi("Furnace duty", f"{c['Qe']:,.0f}", "kW", "info",
        "Same as the report design" if abs(c["Qe"] - report["Qe"]) < .5 else f"{c['Qe'] - report['Qe']:+,.0f} kW against the report",
        c["Qe"] / duty_top, report["Qe"] / duty_top),
]
st.html('<div class="zc-strip"><div class="zc-kpis">' + "".join(cards) + "</div></div>")

# ─────────────────────────────── 3D view and design checks ──────────────────────────
view_col, check_col = st.columns([2.3, 1], gap="medium")
with view_col:
    column_view(data=scene_data(c, live), key="column_view")


def check_card(level, text, fix):
    tone = "bad" if level == "Serious" else "warn"
    return (f'<div class="zc-check {tone}"><div class="lv">{level}</div><div class="tx">{html.escape(text)}</div>'
            f'<div class="fx">{html.escape(fix)}</div></div>')


with check_col:
    with st.container(height=662, border=True):
        st.markdown("**Design checks**")
        failing = sorted((x for x in live if not x["ok"]), key=lambda x: x["level"] != "Serious")
        for x in failing:
            st.html(check_card(x["level"], x["text"], x["fix"]))
            if x["action"]:
                text, changes = x["action"]
                st.button(text, key=f"fix_{x['key']}", on_click=apply_fix, args=(changes, text), width="stretch")
        passing = [x for x in live if x["ok"]]
        with st.expander(f"{len(passing)} automatic check{'s' * (len(passing) != 1)} passing"):
            st.html("".join(f'<div class="zc-pass">{html.escape(x["text"])}</div>' for x in passing) or "<div></div>")
        st.markdown("**Standing review notes**")
        st.caption("Changing inputs does not clear these.")
        for level, text, fix, _ in STANDING:
            if level == "Serious":
                st.html(check_card(level, text, fix))
        with st.expander("Other review notes"):
            for level, text, fix, _ in STANDING:
                if level != "Serious":
                    st.html(check_card(level, text, fix))

# ──────────────────────────────────────── tabs ──────────────────────────────────────
TAB_NAMES = ["Operating window", "Sensitivity", "Balances", "Compare", "Calculations", "Materials"]
try:                                                          # newer Streamlit: only the open tab is computed
    tabs = st.tabs(TAB_NAMES, key="tab", on_change="rerun")
except TypeError:                                             # older Streamlit: draw them all
    tabs = st.tabs(TAB_NAMES)


def is_open(i):
    return getattr(tabs[i], "open", None) is not False


if is_open(0):
    with tabs[0]:
        chart_col, side_col = st.columns([2.3, 1], gap="medium")
        with chart_col:
            show(window_chart(v, c), key="window_chart", on_select=use_clicked_point, selection_mode="points")
        with side_col:
            st.markdown(f"**Smallest diameter for a {c['win']} % window: {c['Dmin']:.2f} m**")
            st.write("Click anywhere on the chart to try that diameter and window.")
            need = lambda w: math.sqrt(4 * c["V"] / (math.pi * w / 100 * c["u"]))
            st.table(pd.DataFrame(
                [(f"{w} %", f"{need(w):.2f}", f"{c['n'] * (1 - w / 100) * math.pi * need(w)**2 / 4:.1f}") for w in (35, 50, 65)],
                columns=["Window", "Min. diameter, m", "Tray area there, m²"]).set_index("Window"))
            st.caption(f"Tray area needed for evaporation: {fmt(c['Ar'], 2)} m²")

if is_open(1):
    with tabs[1]:
        a, b = st.columns(2, gap="medium")
        with a:
            sweep_panel(v)
        with b:
            tornado_panel(v)

if is_open(2):
    with tabs[2]:
        a, b = st.columns([1, 1.4], gap="medium")
        with a:
            st.markdown("**Mass balance, kg/h**")
            st.table(pd.DataFrame(
                [(name, f"{total:,.1f}", f"{total / c['N']:,.1f}") for name, total in
                 (("Feed", c["F"]), ("Zinc product", c["prod"]), ("Residue", c["res"]))],
                columns=["Stream", "Whole plant", "Per column"]).set_index("Stream"))
            m1, m2 = st.columns(2)
            m1.metric("Condenser duty", f"{c['Qc']:,.0f} kW")
            m2.metric("Lining loss, all columns", f"{c['N'] * c['ql']:.1f} kW")
        with b:
            st.markdown(f"**Where the {c['Qe']:,.0f} kW furnace duty goes**")
            show(energy_chart(c), key="energy_chart")

if is_open(3):
    with tabs[3]:
        a, b, _ = st.columns([1, 1, 3])
        a.button("Pin current design", on_click=lambda: st.session_state.update(pinned=current()), width="stretch")
        pinned = st.session_state.get("pinned")
        if pinned:
            b.button("Unpin", on_click=lambda: st.session_state.pop("pinned", None), width="stretch")
        pc = solve(pinned) if pinned else None
        rows = []
        for k, name in COMPARE.items():
            row = {"Quantity": name, "Report design": fmt(report[k], 2)}
            if pc:
                row["Pinned design"] = fmt(pc[k], 2)
            row["Current"] = fmt(c[k], 2)
            diff = 100 * (c[k] - report[k]) / report[k] if report[k] and math.isfinite(c[k]) else math.nan
            row["Change from report"] = f"{diff:+.1f} %" if math.isfinite(diff) and abs(diff) >= .05 else "—"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")

if is_open(4):
    with tabs[4]:
        table = pd.DataFrame(calc_rows(c), columns=["Quantity", "Substitution", "Result"])
        st.table(table.set_index("Quantity"))
        st.download_button("Download worked calculations (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                           "zinc_column_calculations.csv", "text/csv", on_click="ignore")

if is_open(5):
    with tabs[5]:
        mats = pd.DataFrame([(k, m, j, size_of(k, c)) for k, (m, j) in PARTS.items()],
                            columns=["Part", "Material", "Job", "Size now"])
        st.table(mats.set_index("Part"))
        st.download_button("Download materials list (CSV)", mats.to_csv(index=False).encode("utf-8-sig"),
                           "zinc_column_materials.csv", "text/csv", on_click="ignore")
