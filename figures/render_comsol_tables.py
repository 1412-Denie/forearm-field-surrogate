"""Renders the settings of the final (normalised, tensor) COMSOL model as table images for the appendix.
Reads the global parameters straight from a saved state of a production model (a .mph file is a zip archive with the model as XML).
usage: python render_comsol_tables.py [path_to_block_model.mph]
output: appendix_params.pdf/png and appendix_tensors.pdf/png (next to this script)"""
import io, re, sys, zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).parent
MPH = sys.argv[1] if len(sys.argv) > 1 else "E:/Session log 05.10/Block_04.mph"
AMBER, INK, GREY, TEAL = "#D9731A", "#14262F", "#7C8C94", "#1B8FA0"

if str(MPH).lower().endswith(".xml"):      # an already extracted dmodel.xml works as well
    xml = open(MPH, encoding="utf-8", errors="replace").read()
else:
    z = zipfile.ZipFile(MPH)
    sp = sorted([n for n in z.namelist() if re.match(r"savepoint\d+/model\.zip", n)], key=lambda n: int(re.findall(r"savepoint(\d+)/", n)[0]))
    xml = zipfile.ZipFile(io.BytesIO(z.read(sp[-1]))).read("dmodel.xml").decode("utf-8", "replace")
P = {n: (e, d) for n, e, d in re.findall(r'<expressions T="\d+" name="([^"]+)" expr="([^"]*)" descr="([^"]*)"', xml)}
need = ["Ts_norm", "Tf_norm", "Tm_norm", "tr_s", "tr_sigyy", "ft_s", "sk_s", "sk_sigyz"]
assert all(k in P for k in need), [k for k in need if k not in P]


def nice(e):
    return e.replace("[mm]", " mm").replace("[mA]", " mA").replace("[Hz]", " Hz").replace("[deg]", " deg")


def table(ax, blocks, widths=(0.17, 0.50, 0.33), fs_mono=5.3, fs_txt=5.5, row_h=1.0, new=()):
    y = 0.0
    xs = [0, widths[0], widths[0] + widths[1]]
    for title, rows in blocks:
        ax.add_patch(Rectangle((0, y), 1, row_h, fc="#E7EEF0", ec="none")); ax.text(0.005, y + row_h / 2, title, fontsize=6.0, fontweight="bold", va="center", color=INK, family="serif"); y += row_h
        for i, (n, e, d) in enumerate(rows):
            if i % 2: ax.add_patch(Rectangle((0, y), 1, row_h, fc="#F6F8F9", ec="none"))
            isnew = n in new
            ax.text(xs[0] + 0.005, y + row_h / 2, n, fontsize=fs_mono, va="center", family="monospace", color=AMBER if isnew else INK, fontweight="bold" if isnew else "normal")
            ax.text(xs[1] + 0.005, y + row_h / 2, e, fontsize=fs_mono, va="center", family="monospace", color=INK)
            ax.text(xs[2] + 0.005, y + row_h / 2, d, fontsize=fs_txt, va="center", family="serif", color=INK)
            y += row_h
        y += 0.35
    ax.set_xlim(0, 1); ax.set_ylim(y, -0.2); ax.axis("off")
    return y


def row(n, show=None, desc=None):
    e, d = P[n]
    return (n, nice(show if show is not None else e), desc if desc is not None else d)


# ---------------------------------------------------------------- A1: global parameters
per_group = lambda n, d: (n, "value of the group", d)
blocks = [
    ("Set for every group (batch inputs)", [per_group("Ts", "real skin thickness"), per_group("Tf", "real fat thickness"), per_group("Tm", "real muscle thickness"),
                                            per_group("sigma_skin", "base skin conductivity"), per_group("sigma_fat", "base fat conductivity"),
                                            per_group("sigma_muscle_par", "base muscle conductivity, parallel to the fibres"), per_group("sigma_muscle_perp", "base muscle conductivity, perpendicular"),
                                            per_group("eps_skin", "base skin relative permittivity"), per_group("eps_fat", "base fat relative permittivity"), row("eps_muscle", desc="base muscle relative permittivity (same for all groups)")]),
    ("Fixed normalised geometry (added for the normalisation)", [row("Ts_norm"), row("Tf_norm"), row("Tm_norm")]),
    ("Unchanged geometry and excitation", [row("Tb_i", desc="bone marrow thickness (diameter 13 mm)"), row("Tb_o"), row("La"), row("Le"), row("Te"), row("I_d"), row("freq")]),
    ("Variables of the muscle transformation (Definitions, Variables; added for the normalisation)", [row("tr_rho"), row("tr_rb"), row("tr_s"), row("tr_r"), row("tr_t")]),
]
new = {"Ts_norm", "Tf_norm", "Tm_norm", "tr_rho", "tr_rb", "tr_s", "tr_r", "tr_t"}
fig, ax = plt.subplots(figsize=(7.16, 4.7))
h = table(ax, blocks, new=new)
fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.01)
ax.text(1.0, h + 0.1, "orange: added for the normalisation; source: COMSOL model of block 4, last saved state", fontsize=5.0, ha="right", va="top", color=GREY, family="serif")
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"appendix_params.{ext}", dpi=220, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- A2: transformed tensors and electrode contact
def layer(prefix, name, full=True):
    if full:
        return (f"{name}: variables '{name} transformation' ({prefix}_)", [row(f"{prefix}_s"), row(f"{prefix}_r"), row(f"{prefix}_t"), row(f"{prefix}_sigxx"), row(f"{prefix}_sigyy"), row(f"{prefix}_sigzz"), row(f"{prefix}_sigyz")])
    mat = {"ft": "sigma_fat", "sk": "sigma_skin"}[prefix]
    return (f"{name}: variables '{name} transformation' ({prefix}_)", [row(f"{prefix}_s"), row(f"{prefix}_r"), row(f"{prefix}_t"),
                                  (f"{prefix}_sig.. and {prefix}_eps..", f"same form as tr_sig.. with {prefix}_s, {prefix}_t and {mat}", f"transformed {name.lower()} tensor components")])


blocks2 = [layer("tr", "Muscle"), layer("ft", "Fat", False), layer("sk", "Skin", False),
           ("Electrode contact", [("Scale feature", "factors (1, 32.75/23.37, 1) = (1, 1.4014, 1)", "applied to the electrode cylinder, tangential direction"),
                                  ("Terminal 4", "current terminal, I0 = I_d = 1 mA", "on the boundary selection Electrode_Contact"),
                                  ("Ground 1", "V = 0 on ten boundaries", "the two end faces of the 600 mm cylinder"),
                                  ("Other boundaries", "electric insulation", "default feature")])]
fig, ax = plt.subplots(figsize=(7.16, 4.0))
h = table(ax, blocks2, widths=(0.15, 0.55, 0.30), new=set())
fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.01)
ax.text(1.0, h + 0.1, "the relative permittivity tensors use the same form with eps instead of sigma; source: COMSOL model of block 4, last saved state", fontsize=5.0, ha="right", va="top", color=GREY, family="serif")
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"appendix_tensors.{ext}", dpi=220, bbox_inches="tight")
print("saved appendix_params and appendix_tensors")
