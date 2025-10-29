import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Helvetica",
    'font.size': 12
})


def load_data(seedlst):
    mlst, mmlst, eelst = np.array([]), np.array([]), np.array([[0, 0, 0], ])
    for i in seedlst:
        path1 = f"data/CF64_bond3_log10N2.3_seed{i}_eespec.npy"
        path2 = f"data/CF64_bond3_log10N2.3_seed{i}_mlst.npy"
        mlst = np.hstack((mlst, np.load(path2)[0]))
        mmlst = np.hstack((mmlst, np.load(path2)[1]))
        eelst = np.vstack((eelst, np.load(path1)))
    return mlst, mmlst, eelst[1:]
        


def entropy_vn(x):
    return np.sum(-2 * x**2 * np.log(x))

def flatness(x):
    return np.log(np.sum(x*3)) - np.log(np.sum(x**2)**2)

mlst, mmlst, eelst = load_data([11, 22, 33, 44, 55, 66, 77, 88])

# mlst0, mmlst0 = np.load("data/CF64_bond3_log10N2_seed1804_mlst_mmlst.npy")
# eelst0 = np.load("data/CF64_bond3_log10N2_seed1804_eespec.npy")

# mlst = np.hstack((mlst, mlst0))
# mmlst = np.hstack((mmlst, mmlst0))
# eelst = np.vstack((eelst, eelst0))

# def entropy_vn(x):
#     return np.sum(-2 * x**2 * np.log(x))

def entropy_vn(x): # 2-Renyi entropy
    return -np.log(np.sum(x**4))

def flatness(x):
    return np.log(np.sum(x**6)) - np.log(np.sum(x**4)**2)

# def flatness(x):
#     return np.sum(x**6) - np.sum(x**4)**2


Slst = [entropy_vn(x) for x in eelst]
Flst = [flatness(x) for x in eelst]
plst = [x[0] for x in eelst]

fig, ax = plt.subplots(3, 3, figsize=(9, 8))
ax[0, 0].hist(mlst, bins=20, color='skyblue', edgecolor='black', density=True)
ax[0, 0].set_xlim(0, np.log(2))
ax[0, 0].set_xlabel(r"$m_2$")
ax[0, 0].set_ylabel(r"$p(m_2)$")
ax[0, 0].set_title(r"$\chi=3$")


ax[0, 1].scatter(Slst, mlst, marker=".", facecolors="none", edgecolors="deepskyblue")
ax[0, 1].set_xlim(0, np.log(3))
ax[0, 1].set_ylim(0, np.log(2))
ax[0, 1].set_xlabel(r"$S$")
ax[0, 1].set_ylabel(r"$m_2$")

ax[0, 2].scatter(Flst, mlst, marker=".", facecolors="none", edgecolors="deepskyblue")
ax[0, 2].set_xlim(0, np.max(Flst)*1.05)
ax[0, 2].set_ylim(0, np.log(2))
ax[0, 2].set_xlabel(r"$\mathcal{F}$")
ax[0, 2].set_ylabel(r"$m_2$")


###################################################################################################

ax[1, 0].hist(mmlst, bins=20, color='orangered', edgecolor='black', density=True)
ax[1, 0].set_xlim(0, np.log(2))
ax[1, 0].set_xlabel(r"$\tilde{m}_2$")
ax[1, 0].set_ylabel(r"$p(\tilde{m}_2)$")
ax[1, 0].set_title(r"$\chi=3$")

ax[1, 1].scatter(Slst, mmlst, marker=".", facecolors="none", edgecolors="deepskyblue")
ax[1, 1].set_xlim(0, np.log(3))
ax[1, 1].set_ylim(0, np.log(2))
# xx = np.linspace(0, np.log(3), 101)
# ax[1, 1].plot(xx, 2*(np.sqrt(xx+1)-1), color="grey")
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


ax[2, 0].hist(Flst, bins=20, color='orangered', edgecolor='black', density=True)
ax[2, 0].set_xlabel(r"$\mathcal{F}$")
ax[2, 0].set_ylabel(r"$p(\mathcal{F})$")
ax[2, 0].set_title(r"$\chi=3$")
ax[2, 0].set_xlim(0, np.max(Flst)*1.05)


ax[2, 1].scatter(mlst, mmlst, marker=".", facecolors="none", edgecolors="deepskyblue")
ax[2, 1].plot([0, np.log(2)], [0, np.log(2)], color="grey")
ax[2, 1].set_xlim(0, np.log(2))
ax[2, 1].set_ylim(0, np.log(2))
ax[2, 1].set_xlabel(r"$m_2$")
ax[2, 1].set_ylabel(r"$\tilde{m}_2$")



num_bins = 50
xlst, ylst = Flst, mmlst
bins = np.linspace(np.min(xlst), np.max(xlst), num_bins + 1)
bin_indices = np.digitize(xlst, bins)


x_bin_centers = []
y_means = []
y_stds = []


for i in range(1, len(bins)):
    mask = bin_indices == i
    if np.any(mask):
        x_bin_centers.append((bins[i-1] + bins[i]) / 2)
        y_means.append(np.mean(ylst[mask]))
        y_stds.append(np.std(ylst[mask]))

x_bin_centers = np.array(x_bin_centers)
y_means = np.array(y_means)
y_stds = np.array(y_stds)

ax[2, 2].errorbar(x_bin_centers, y_means, yerr=y_stds, fmt='.-', capsize=2, color="deepskyblue")
ax[2, 2].set_xlim(0, np.max(Flst)*1.05)
ax[2, 2].set_ylim(0, np.log(2))

slope, intercept, r_value, p_value, std_err = stats.linregress(Flst, mmlst)
xlst = np.linspace(0, np.max(Flst)*1.05, 101)
ax[2, 2].plot(xlst, slope*xlst+intercept, color="orangered")






plt.tight_layout()
plt.show()