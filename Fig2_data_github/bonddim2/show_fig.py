import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Helvetica",
    'font.size': 12
})

eN = 3
seed = 1509

data1, data3 = np.load(f"data/CF64_bond2_log10N{eN}_seed{seed}_mlst.npy")
data2 = np.load(f"data/CF64_bond2_log10N{eN}_seed{seed}_eespec.npy")

mmlst = data3

def entropy_vn(x):
    return np.sum(-2 * x**2 * np.log(x))

def flatness(x):
    return np.log(np.sum(x**6)) - np.log(np.sum(x**4)**2)


mlst = data1
Slst = [entropy_vn(x) for x in data2]
Flst = [flatness(x) for x in data2]
plst = [x[0] for x in data2]

fig, ax = plt.subplots(3, 3, figsize=(9, 8))
ax[0, 0].hist(mlst, bins=40, color='skyblue', edgecolor='black', density=True)
ax[0, 0].plot([np.log(3/2)]*2, [0, 5], ls="--", color="grey", zorder=0)
ax[0, 0].set_xlim(0, np.log(2))
# ax[0, 0].set_ylim(0, 5)
ax[0, 0].set_xlabel(r"$m_2$")
ax[0, 0].set_ylabel(r"$p(m_2)$")
ax[0, 0].set_title(r"$\chi=2$")


ax[0, 1].scatter(Slst, mlst, marker=".", facecolors="none", edgecolors="deepskyblue")
ax[0, 1].set_xlim(0, np.log(2))
ax[0, 1].set_ylim(0, np.log(2))
ax[0, 1].set_xlabel(r"$S$")
ax[0, 1].set_ylabel(r"$m_2$")

ax[0, 2].scatter(Flst, mlst, marker=".", facecolors="none", edgecolors="deepskyblue")
ax[0, 2].set_xlim(0, np.max(Flst)*1.05)
ax[0, 2].set_ylim(0, np.log(2))
ax[0, 2].set_xlabel(r"$\mathcal{F}$")
ax[0, 2].set_ylabel(r"$m_2$")


###################################################################################################

ax[1, 0].hist(mmlst, bins=30, color='orangered', edgecolor='black', density=True)
ax[1, 0].set_xlim(0, np.log(2))
ax[1, 0].set_xlabel(r"$\tilde{m}_2$")
ax[1, 0].set_ylabel(r"$p(\tilde{m}_2)$")
ax[1, 0].set_title(r"$\chi=2$")

ax[1, 1].scatter(Slst, mmlst, marker=".", facecolors="none", edgecolors="deepskyblue")
ax[1, 1].set_xlim(0, np.log(2))
ax[1, 1].set_ylim(0, np.log(2))
ax[1, 1].set_xlabel(r"$S$")
ax[1, 1].set_ylabel(r"$\tilde{m}_2$")


slope, intercept, r_value, p_value, std_err = stats.linregress(Flst, mmlst)
xlst = np.linspace(0, np.max(Flst)*1.05, 101)
ax[1, 2].scatter(Flst, mmlst, marker=".", facecolors="none", edgecolors="deepskyblue")
ax[1, 2].plot(xlst, slope*xlst+intercept, color="orangered")
ax[1, 2].set_xlim(0, np.max(Flst)*1.05)
ax[1, 2].set_ylim(0, np.log(2))
ax[1, 2].set_xlabel(r"$\mathcal{F}$")
ax[1, 2].set_ylabel(r"$\tilde{m}_2$")
ax[1, 2].set_title(f"$r = {r_value:.2f}$")

###################################################################################################


ax[2, 0].hist(Flst, bins=40, color='orangered', edgecolor='black', density=True)
ax[2, 0].set_xlabel(r"$\mathcal{F}$")
ax[2, 0].set_ylabel(r"$p(\mathcal{F})$")
ax[2, 0].set_title(r"$\chi=2$")
ax[2, 0].set_xlim(0, np.max(Flst))




plt.tight_layout()
plt.show()