import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Helvetica",
    'font.size': 12
})

chi = 5
eN =3
seed = 1919810

data1 = np.load(f"data/CF64_bond{chi}_log10N{eN}_seed{seed}_mlst.npy")
data2 = np.load(f"data/CF64_bond{chi}_log10N{eN}_seed{seed}_eespec.npy")


def entropy_vn(x):
    return np.sum(-2 * x**2 * np.log(x))

def flatness(x):
    return np.sum(x**6) - np.sum(x**4)**2

mlst = data1
Slst = [entropy_vn(x) for x in data2]
Flst = [flatness(x) for x in data2]


fig, ax = plt.subplots(3, 2, figsize=(6, 8))
ax[0, 0].hist(data1, bins=40, color='deepskyblue', edgecolor='black', density=True)
ax[0, 0].plot([np.log(3/2)]*2, [0, 5], ls="--", color="grey", zorder=0)
ax[0, 0].set_xlim(0, np.log(2))
ax[0, 0].set_ylim(0, 6)
ax[0, 0].set_xlabel(r"$m_2$")
ax[0, 0].set_ylabel(r"$p(m_2)$")
ax[0, 0].set_title(r"$\chi="+f"{chi}$")


# ax[0, 1].scatter(plst, mlst, marker=".", facecolors="none", edgecolors="deepskyblue")
# ax[0, 1].set_xlim(0, np.log(2))
ax[0, 1].set_ylim(0, np.log(2))
ax[0, 1].set_xlabel(r"$p$")
ax[0, 1].set_ylabel(r"$m_2$")


# xlst = np.linspace(0, 1, 1001)
# ax[1].scatter(9*F(xlst), S(xlst), color="orangered")

ax[1, 0].hist(Slst, bins=40, color='orangered', edgecolor='black', density=True)
ax[1, 0].set_xlim(0, np.log(chi))
# ax[1, 0].set_ylim(0, 7)
ax[1, 0].set_xlabel(r"$S$")
ax[1, 0].set_ylabel(r"$p(S)$")
ax[1, 0].set_title(r"$\chi="+f"{chi}$")

xlst = np.linspace(0, np.log(chi), 1001)
ax[1, 1].scatter(Slst, mlst, marker=".", facecolors="none", edgecolors="deepskyblue")
slope, intercept, r_value, p_value, std_err = stats.linregress(Slst, mlst)
ax[1, 1].plot(xlst, slope*xlst+intercept, color="orangered")
ax[1, 1].set_title(f"$r={r_value:.2f}$")
ax[1, 1].set_xlim(0, np.log(chi))
ax[1, 1].set_ylim(0, np.log(2))
ax[1, 1].set_xlabel(r"$S$")
ax[1, 1].set_ylabel(r"$m_2$")


ax[2, 0].hist(Flst, bins=40, color='orangered', edgecolor='black', density=True)
ax[2, 0].set_xlim(0, 0.0873)
ax[2, 0].set_xlabel(r"$\mathcal{F}$")
ax[2, 0].set_ylabel(r"$p(\mathcal{F})$")
ax[2, 0].set_title(r"$\chi="+f"{chi}$")



xlst = np.linspace(0, 0.0873, 1001)
ax[2, 1].scatter(Flst, mlst, marker=".", facecolors="none", edgecolors="deepskyblue")
slope, intercept, r_value, p_value, std_err = stats.linregress(Flst, mlst)
ax[2, 1].plot(xlst, slope*xlst+intercept, color="orangered")
ax[2, 1].set_title(f"$r={r_value:.2f}$")

ax[2, 1].set_xlabel(r"$\mathcal{F}$")
ax[2, 1].set_ylabel(r"$m_2$")


plt.tight_layout()
plt.show()