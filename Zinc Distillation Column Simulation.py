"""Vacuum zinc distillation column: run with  streamlit run zinc_column_app.py --theme.base dark --theme.primaryColor "#ff8a3d" """
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# key: (label, report default, min, max, step)
GROUPS = {
 "Process": {"F":("Feed, kg/h",1000,500,2000,50),"z":("Zn in feed, %",95.0,80.0,99.0,.5),"rec":("Zn recovery, %",95.0,70.0,99.0,.5),
   "T":("Temperature, °C",620,550,750,5),"P":("Pressure, kPa",1.0,.3,5.0,.1),"Tf":("Feed temperature, °C",450,420,540,5),"Fc":("Feed per column, kg/h",500,250,1000,50)},
 "Geometry": {"D":("Inside diameter, m",1.6,1.0,3.0,.05),"n":("Trays",7,3,14,1),"s":("Tray spacing, m",.35,.25,.6,.01),"win":("Vapour window, %",35,20,70,1),
   "u":("Velocity limit, m/s",8.0,3.0,25.0,.5),"hs":("Sump height, m",.75,.3,1.5,.05),"hd":("Disengagement, m",.8,.4,1.6,.05),"ho":("Outlet height, m",.5,.3,1.2,.05),
   "t":("Shell thickness, mm",16,6,30,1),"lin":("Lining, m",.15,.05,.3,.01)},
 "Heat and vacuum": {"cp":("Zn liquid Cp, kJ/kg·K",.48,.3,.7,.01),"hv":("Latent heat, kJ/kg",1810,1600,2000,5),"eff":("Heater efficiency",.85,.5,1.0,.01),
   "U":("Condenser U, W/m²·K",100,30,300,5),"ci":("Coolant in, °C",440,300,520,5),"co":("Coolant out, °C",480,320,540,5),"E":("Young's modulus, GPa",185,150,210,1),
   "leak":("Air leak per train, kg/h",5.0,1.0,20.0,.5),"sf":("Pump safety factor",1.5,1.0,3.0,.1)}}
DEFAULTS = {k: v[1] for g in GROUPS.values() for k, v in g.items()}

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

def tube(r, z0, z1, color, opacity, name, cut=True):
    a = np.linspace(.35*math.pi, 1.65*math.pi, 50) if cut else np.linspace(0, 2*math.pi, 50)
    A, Z = np.meshgrid(a+math.pi/2, [z0, z1])
    return go.Surface(x=r*np.cos(A), y=r*np.sin(A), z=Z, opacity=opacity, showscale=False,
                      colorscale=[[0,color],[1,color]], name=name, hoverinfo="name")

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

def size_of(name, c):
    return {"Shell": f"ID {c['ID']:.2f} m, {c['t']} mm thick, {c['H']:.2f} m high, about {c['W']:.0f} kg",
     "Lining": f"{c['lin']*1000:.0f} mm thick, bore {c['D']:.2f} m, loses {c['ql']:.2f} kW",
     "Insulation": "30 mm thick", "Trays": f"{c['n']} trays, {c['s']} m apart, {c['Ai']:.2f} m² total",
     "Heaters": f"{c['n']} heaters, tray heat flux {c['flux']:.1f} kW/m²", "Residue sump": f"{c['hs']} m high section, {c['res']:.1f} kg/h residue in total",
     "Vapour line": f"{c['V']:.2f} m³/s of vapour; diameter not sized yet", "Condenser": f"{c['Ac']:.1f} m² per train",
     "Vacuum pump": f"{c['S']:.0f} m³/h total", "Supports": f"{c['dL']:.2f} mm expansion to absorb"}[name]

def figure(c, labels, shell, sel):
    r, ri, ro = c["D"]/2, c["ID"]/2, c["OD"]/2; H = c["H"]
    data = []
    if shell:
        data += [tube(ri,0,H,"#c58b5a",.35,f"Lining {c['lin']*1000:.0f} mm"), tube(ro,0,H,"#6d7f91",.55,f"Shell {c['t']} mm"),
                 tube(ro+.03,0,H,"#d9c77a",.15,"Mineral wool 30 mm")]
    lo, hi = 0.0, 2*math.pi
    for _ in range(40):
        mid = (lo+hi)/2
        lo, hi = (mid, hi) if (mid-math.sin(mid))/(2*math.pi) < c["win"]/100 else (lo, mid)
    half = lo/2; ang = np.linspace(half, 2*math.pi-half, 40)
    for i in range(c["n"]):
        z = c["hs"]+i*c["s"]; side = -1 if i % 2 else 1
        data.append(go.Mesh3d(x=side*r*np.cos(ang), y=r*np.sin(ang), z=[z]*40, i=[0]*38, j=list(range(1,39)), k=list(range(2,40)),
                    color=f"hsl({18+i*190//max(1,c['n']-1)},85%,58%)", name=f"Tray {i+1}", hoverinfo="name"))
    cx, top = ro+1.6, H+.5
    hx = np.linspace(-.6*r, .6*r, 2)
    for i in range(c["n"]):
        z = c["hs"]+i*c["s"]-.07
        data.append(go.Scatter3d(x=np.r_[hx,hx[::-1]], y=[-.3*r,-.3*r,.3*r,.3*r], z=[z]*4, mode="lines", line=dict(width=6,color="#ff5722"), name="Heaters", hoverinfo="name"))
    data.append(tube(r*.97,0,.2,"#b0bec5",1,"Residue sump",False))
    for side in (-ro, ro):
        data.append(go.Scatter3d(x=[side,side], y=[0,0], z=[-.8,0], mode="lines", line=dict(width=12,color="#90a4ae"), name="Supports", hoverinfo="name"))
    ch = min(3, math.sqrt(c["Ac"])/4) if math.isfinite(c["Ac"]) else 1
    data += [go.Scatter3d(x=[0,0,cx],y=[0,0,0],z=[H,top,top],mode="lines",line=dict(width=14,color="#7b8794"),name="Vapour line",hoverinfo="name"),
             tube(ch*.3,0,ch,"#3f8fb8",1,"Condenser",False)]
    data[-1].x = data[-1].x+cx; data[-1].z = data[-1].z+top-ch
    data.append(go.Scatter3d(x=[cx],y=[0],z=[top-ch-.4],mode="markers+text",marker=dict(size=9,color="#2f9e6e",symbol="square"),
                text=[f"Pump {c['S']:.0f} m³/h"],textposition="bottom center",name="Vacuum pump",hoverinfo="name"))
    if labels:
        def dim(p, q, text):
            m = [(a+b)/2 for a, b in zip(p, q)]
            data.append(go.Scatter3d(x=[p[0],m[0],q[0]],y=[p[1],m[1],q[1]],z=[p[2],m[2],q[2]],mode="lines+markers+text",
                        line=dict(color="#ffd43b",width=4),marker=dict(size=2),text=["",text,""],hoverinfo="skip"))
        X = -(ro+.45); z = 0
        dim((0,ro+.5,0),(0,ro+.5,H),f"H {H:.2f} m")
        for h, nm in [(c["hs"],"Sump"),(c["n"]*c["s"],f"{c['n']} trays"),(c["hd"],"Disengage"),(c["ho"],"Outlet")]:
            dim((X,0,z),(X,0,z+h),f"{nm} {h:.2f} m"); z += h
        dim((-r,0,H*.93),(r,0,H*.93),f"Bore {c['D']:.2f} m")
        dim((0,-ri,.3),(0,ri,.3),f"Shell ID {c['ID']:.2f} m")
        dim((0,-ro,-.2),(0,ro,-.2),f"Shell OD {c['OD']:.3f} m")
        data.append(go.Scatter3d(x=[cx],y=[0],z=[top+.25],mode="text",text=[f"Condenser {c['Ac']:.1f} m²"],hoverinfo="skip"))
    wx = r*(math.cos(half)+1)/2
    pts = [(0,.35)]
    for i in range(c["n"]):
        x = -wx if i % 2 else wx; z = c["hs"]+i*c["s"]; pts += [(x,z-.07),(x,z+.12)]
    pts += [(0,H-.3),(0,top),(cx,top)]
    px, pz = zip(*pts); base = np.linspace(0,1,150,endpoint=False); jit = .3*np.cos(np.arange(150)*5.7)*r
    def dots(shift):
        q = ((base+shift) % 1)*(len(pts)-1); idx = np.arange(len(pts))
        return go.Scatter3d(x=np.interp(q,idx,px), y=jit*(q < len(pts)-2), z=np.interp(q,idx,pz), mode="markers",
                 marker=dict(size=2.5,color="#e03131" if c["uw"] > c["u"] else "#1c9ed8"), name="Zn vapour", hoverinfo="name")
    for tr in data:
        nm = str(tr.name or "")
        key = next((k for k, start in [(k, k) for k in PARTS]+[("Insulation","Mineral"),("Trays","Tray ")] if nm.startswith(start)), None)
        if sel in PARTS and key:
            tr.opacity = 1 if key == sel else .08
    data.append(dots(0))
    fig = go.Figure(data, frames=[go.Frame(data=[dots(k/900)], traces=[len(data)-1]) for k in range(1,61)])
    fig.update_layout(height=720, showlegend=False, margin=dict(l=0,r=0,t=0,b=0), uirevision="keep", paper_bgcolor="rgba(8,18,34,.65)", font=dict(color="#eef4ff"),
        scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, camera=dict(eye=dict(x=1.7,y=.3,z=.35))),
        updatemenus=[dict(type="buttons",x=0,y=1,xanchor="left",buttons=[dict(label="▶ Run vapour flow",method="animate",
            args=[None,dict(frame=dict(duration=60,redraw=True),fromcurrent=False,transition=dict(duration=0))])])])
    return fig

st.set_page_config(page_title="Vacuum zinc column", layout="wide")
HEX = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='56' height='97'%3E%3Cpath d='M28 0v16L0 32v33l28 16v16M28 16l28 16v33L28 81' "
       "fill='none' stroke='%237fd4ff' stroke-opacity='.09' stroke-width='1.5'/%3E%3C/svg%3E")
st.markdown(f"""<style>
.stApp {{background:url("{HEX}"), radial-gradient(ellipse at 50% 115%, #a63d0f 0%, transparent 55%), linear-gradient(160deg,#0b1e36,#1b1638 60%,#2a1420); background-attachment:fixed}}
[data-testid="stHeader"] {{background:transparent}}
[data-testid="stSidebar"] {{background:linear-gradient(#10304a,#1c1833)}}
.hero {{background:linear-gradient(100deg,#c2410c,#9d2a6b 50%,#1d5fa8);border-radius:14px;padding:18px 24px;margin-bottom:14px;color:#fff}}
.hero h1 {{color:#fff;margin:0;padding:0;font-size:2rem}} .hero p {{margin:4px 0 0}}
[data-testid="stMetric"] {{border-radius:12px;padding:12px 16px;background:#123f5c;border-top:4px solid #38d5ff}}
[data-testid="stColumn"]:nth-of-type(2) [data-testid="stMetric"] {{background:#3b2763;border-color:#b794ff}}
[data-testid="stColumn"]:nth-of-type(3) [data-testid="stMetric"] {{background:#63233f;border-color:#ff6b9a}}
[data-testid="stColumn"]:nth-of-type(4) [data-testid="stMetric"] {{background:#6b3410;border-color:#ffa94d}}
</style>""", unsafe_allow_html=True)
for k, v in DEFAULTS.items(): st.session_state.setdefault(k, v)
def load(changes): st.session_state.update({**DEFAULTS, **changes})

with st.sidebar:
    st.button("Report design", on_click=load, args=({},), width="stretch")
    st.button("Try a velocity fix", on_click=load, args=({"D":2.2,"win":50},), width="stretch")
    labels = st.toggle("Dimensions", True); shell = st.toggle("Shell and lining", True)
    for g, items in GROUPS.items():
        with st.expander(g, expanded=g == "Geometry"):
            for k, (lab, d, mn, mx, step) in items.items():
                st.slider(lab, mn, mx, step=step, key=k, help=f"Report value: {d}")

c = calc({k: st.session_state[k] for k in DEFAULTS})
st.markdown('<div class="hero"><h1>Vacuum zinc distillation column</h1><p>Molten feed at the bottom, zinc vapour up through the trays, out to the condenser</p></div>', unsafe_allow_html=True)
m = st.columns(4)
m[0].metric("Window velocity", f"{c['uw']:.1f} m/s", "over limit" if c["uw"] > c["u"] else "OK", delta_color="inverse" if c["uw"] > c["u"] else "normal")
m[1].metric("Zn pressure margin", f"{c['pr']-c['P']:.2f} kPa"); m[2].metric("Heat flux", f"{c['flux']:.1f} kW/m²"); m[3].metric("Furnace duty", f"{c['Qe']:.0f} kW")
sel = st.radio("Select a part to highlight", ["Whole column", *PARTS], horizontal=True, key="part")
if sel in PARTS:
    mat, job = PARTS[sel]
    st.info(f"**{sel}**  \n**Material:** {mat}  \n**Job:** {job}  \n**Size now:** {size_of(sel, c)}")
st.plotly_chart(figure(c, labels, shell or sel in ("Shell","Lining","Insulation"), sel), width="stretch")

t1, t2, t3, t4, t5 = st.tabs(["Flaws and fixes", "Worked calculations", "Compare with report", "Design explorer", "Materials"])
with t1:
    F = []
    if c["uw"] > c["u"]: F.append(("Serious", f"Window velocity {c['uw']:.1f} m/s exceeds limit", "Widen window or diameter; check entrainment"))
    if c["pr"] <= c["P"]: F.append(("Serious", "No evaporation at residue end", "Raise T, lower P or recovery"))
    elif c["pr"]-c["P"] < .5: F.append(("Check", "Small Zn pressure driving force", "Verify Zn activity data"))
    if c["Ar"] > c["Ai"]: F.append(("Serious", "Not enough tray area", "Add trays or diameter"))
    if c["flux"] > 30: F.append(("Serious", "Heat flux above 30 kW/m²", "Add heating area"))
    if c["Tc"] <= c["co"]: F.append(("Serious", "Condenser cannot work with this coolant", "Raise P or lower coolant temperature"))
    F += [("Serious", "Zn may condense inside porous lining (engineering judgement)", "Dense liner or hotter shell"),
          ("Serious", "Nitrate salt is an oxidiser: a condenser leak could react violently with zinc (engineering judgement)", "Assess compatibility; consider an inert or double-walled cooling design"),
          ("Check", "Condenser duty applies liquid Cp above condensation point", "Split desuperheat, condense, subcool"),
          
          ("Check", "E is 185 GPa for collapse but 200 GPa for thermal stress", "Use one value"),
          ("Check", "Mechanical and pump sizing are screening only", "Code design and pump curve")]
    st.table(pd.DataFrame(F, columns=["Level","Issue","Fix"]))
with t2:
    rows = [("Zinc product", f"{c['F']} × {c['z']}% × {c['rec']}%", f"{c['prod']:.1f} kg/h"),
     ("Residue", f"{c['F']} − {c['prod']:.1f}", f"{c['res']:.1f} kg/h"),
     ("Zn vapour pressure", f"10^(5.378 − 6286/{c['T']+273.15:.2f}) atm", f"{c['ps']:.2f} kPa"),
     ("Vapour flow per column", f"({c['m']:.4f}/0.06538) × 8.314 × {c['T']+273.15:.2f} / {c['P']*1000:.0f}", f"{c['V']:.2f} m³/s"),
     ("Required diameter", f"√(4×{c['V']:.2f} / (π×{c['u']}))", f"{c['Dc']:.3f} m"),
     ("Window velocity", f"{c['V']:.2f} / ({c['win']}% × {c['A']:.2f})", f"{c['uw']:.1f} m/s"),
     ("Height", f"{c['hs']} + {c['n']}×{c['s']} + {c['hd']} + {c['ho']}", f"{c['H']:.2f} m"),
     ("Shell mass", f"π×{c['ID']:.2f}×{c['H']:.2f}×{c['t']/1000}×7850×1.15", f"{c['W']:.0f} kg"),
     ("Lining loss per column", f"2π×0.15×{c['H']:.2f}×({c['T']}−200)/ln({c['ID']:.2f}/{c['D']})", f"{c['ql']:.2f} kW"),
     ("Condenser area each", f"1.25×{c['Qc']/c['N']:.1f} kW / ({c['U']}×LMTD)", f"{c['Ac']:.1f} m²"),
     ("Vacuum pump total", f"{c['leak']} kg/h air at 300 K × {c['sf']} × {c['N']}", f"{c['S']:.0f} m³/h")]
    st.table(pd.DataFrame(rows, columns=["Quantity","Substitution","Result"]))
with t3:
    b = calc(DEFAULTS)
    names = {"prod":"Zn product, kg/h","V":"Vapour flow, m³/s","uw":"Window velocity, m/s","H":"Height, m","OD":"Shell OD, m","W":"Shell mass, kg","Pc":"Collapse pressure, MPa","dL":"Expansion, mm","Qe":"Furnace duty, kW","Ac":"Condenser area each, m²","S":"Pump, m³/h"}
    st.table(pd.DataFrame([(n, f"{b[k]:.2f}", f"{c[k]:.2f}") for k, n in names.items()], columns=["Quantity","Report design","Current"]))
with t4:
    need = lambda w: math.sqrt(4*c["V"]/(math.pi*w/100*c["u"]))
    st.subheader(f"Smallest diameter that passes at {c['win']}% window: {need(c['win']):.2f} m")
    xs = np.linspace(1, 3, 81); g = go.Figure()
    for w in sorted({35, 50, 65, c["win"]}):
        g.add_scatter(x=xs, y=c["V"]/(math.pi*xs**2/4*w/100), name=f"{w}% window")
    g.add_hline(y=c["u"], line_dash="dash", annotation_text="Velocity limit")
    g.add_scatter(x=[c["D"]], y=[c["uw"]], mode="markers", marker=dict(size=13, symbol="x"), name="Your design")
    g.update_layout(xaxis_title="Inside diameter, m", yaxis_title="Window velocity, m/s", yaxis_type="log", height=420, template="plotly_dark", paper_bgcolor="rgba(8,18,34,.65)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(g, width="stretch")
    st.table(pd.DataFrame([(f"{w}%", f"{need(w):.2f}", f"{c['n']*(1-w/100)*math.pi*need(w)**2/4:.1f}", f"{c['Ar']:.2f}") for w in (35, 50, 65)],
                          columns=["Window", "Minimum diameter, m", "Tray area there, m²", "Area needed, m²"]))
    st.download_button("Download worked calculations (CSV)", pd.DataFrame(rows, columns=["Quantity","Substitution","Result"]).to_csv(index=False).encode("utf-8-sig"),
                       "zinc_column_calculations.csv", "text/csv")
with t5:
    mats = pd.DataFrame([(k, v[0], v[1], size_of(k, c)) for k, v in PARTS.items()], columns=["Part","Material","Job","Size now"])
    st.table(mats)
    st.download_button("Download materials list (CSV)", mats.to_csv(index=False).encode("utf-8-sig"), "zinc_column_materials.csv", "text/csv")
