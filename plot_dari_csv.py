"""
Simulasi perbandingan modulasi analog dan digital (AM, FM, OOK, BPSK, QPSK,
BFSK, DBPSK, 8-PSK, 16-QAM) pada kanal AWGN dan Rayleigh, serta Hamming(7,4).

Menjalankan:  python plot_dari_csv.py [folder_gambar] [folder_csv_matlab]
Membuat gambar (PNG) dan hasil.json dari CSV keluaran simulasi MATLAB (simulasi_modulasi.m).
Skrip ini hanya membaca CSV dan menggambar; tidak menjalankan simulasi.
Kebutuhan: numpy, scipy, matplotlib.  Semua seed ditetapkan, jadi hasil dapat
diulang persis pada versi NumPy yang sama.
"""
import sys, os, json, itertools
import numpy as np
from math import erfc, sqrt
from scipy.optimize import brentq
from scipy.special import jv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
SEED = 2026
N = 2_000_000                      # bit per titik BER
NH = 8_000_000                     # bit informasi per titik Hamming
MIN_ERR = 20                       # titik dengan galat < 20 tidak digambar
W = 3.45                           # lebar gambar = lebar satu kolom (inci)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
    "mathtext.fontset": "stix", "figure.dpi": 100, "savefig.dpi": 300,
    "lines.linewidth": 1.0, "lines.markersize": 3.2,
})
C = ["#1f5fa8", "#d9822b", "#2e8b57", "#c0392b", "#6a4c93", "#555555"]

def Q(x):
    return 0.5 * erfc(x / sqrt(2))

def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)

HASIL = {}

# ======================================================================
# 1. Teori BER (AWGN, Rayleigh)
# ======================================================================
TEORI = {
    "BPSK/QPSK": lambda g: Q(sqrt(2 * g)),
    "OOK/BFSK koheren": lambda g: Q(sqrt(g)),
    "16-QAM": lambda g: 0.75 * Q(sqrt(0.8 * g)),
    "DBPSK": lambda g: 0.5 * np.exp(-g),
    "BFSK non-koheren": lambda g: 0.5 * np.exp(-g / 2),
    "8-PSK": lambda g: (2 / 3) * Q(sqrt(6 * g) * np.sin(np.pi / 8)),
}
ray_bpsk = lambda g: 0.5 * (1 - sqrt(g / (1 + g)))
ray_bfsk = lambda g: 0.5 * (1 - sqrt(g / (2 + g)))

def butuh(f, target):
    return brentq(lambda d: f(10 ** (d / 10)) - target, -5, 45)

HASIL["eb_n0_butuh"] = {k: [round(butuh(f, 1e-3), 2), round(butuh(f, 1e-5), 2)] for k, f in TEORI.items()}
HASIL["rayleigh_bpsk_1e-3"] = round(butuh(ray_bpsk, 1e-3), 2)

# ======================================================================
# 2. Simulasi digital (Eb = 1, derau kompleks bervarians N0 = 1/g)
# ======================================================================
def cn(rng, n, N0):
    s = np.sqrt(N0 / 2)
    return s * (rng.standard_normal(n) + 1j * rng.standard_normal(n))

def sim_bpsk(g, rng):
    b = rng.integers(0, 2, N)
    r = 2 * b - 1 + rng.standard_normal(N) * np.sqrt(1 / (2 * g))
    return np.sum((r > 0) != b)

def sim_qpsk(g, rng):                       # pemetaan Gray: tiap sumbu = BPSK
    b = rng.integers(0, 2, (N // 2, 2))
    s = ((2 * b[:, 0] - 1) + 1j * (2 * b[:, 1] - 1)) / np.sqrt(2) * np.sqrt(2)   # Es = 2 Eb
    r = s + cn(rng, N // 2, 1 / g)
    return np.sum(((r.real > 0) != b[:, 0])) + np.sum(((r.imag > 0) != b[:, 1]))

def sim_ook(g, rng):
    b = rng.integers(0, 2, N)
    r = b * np.sqrt(2) + rng.standard_normal(N) * np.sqrt(1 / (2 * g))
    return np.sum((r > np.sqrt(2) / 2) != b)

def sim_bfsk_koheren(g, rng):
    b = rng.integers(0, 2, N)
    n0 = rng.standard_normal(N) * np.sqrt(1 / (2 * g))
    n1 = rng.standard_normal(N) * np.sqrt(1 / (2 * g))
    r0 = (b == 0) * 1.0 + n0
    r1 = (b == 1) * 1.0 + n1
    return np.sum((r1 > r0) != b)

def sim_bfsk_nonkoheren(g, rng):
    a = 1 + cn(rng, N, 1 / g)
    b = cn(rng, N, 1 / g)
    return np.sum(np.abs(b) > np.abs(a))

def sim_dbpsk(g, rng):
    b = rng.integers(0, 2, N)
    s = np.concatenate([[1], np.cumprod(1 - 2 * b)])
    r = s + cn(rng, N + 1, 1 / g)
    d = (r[1:] * r[:-1].conj()).real
    return np.sum((d < 0) != b)

GRAY8 = [0, 1, 3, 2, 6, 7, 5, 4]            # indeks fasa -> bit (kode Gray 3 bit)
def sim_8psk(g, rng):
    n = N // 3
    k = rng.integers(0, 8, n)               # indeks fasa
    bits = np.array([GRAY8[i] for i in range(8)])[k]
    s = np.sqrt(3) * np.exp(1j * np.pi / 4 * k)           # Es = 3 Eb
    r = s + cn(rng, n, 1 / g)
    kh = np.mod(np.round(np.angle(r) / (np.pi / 4)).astype(int), 8)
    bh = np.array(GRAY8)[kh]
    x = bits ^ bh
    return np.sum((x & 1) + ((x >> 1) & 1) + ((x >> 2) & 1))

GRAY4 = {0: 0b00, 1: 0b01, 2: 0b11, 3: 0b10}   # indeks level (-3,-1,1,3) -> bit Gray
def sim_16qam(g, rng):
    n = N // 4
    ki = rng.integers(0, 4, n); kq = rng.integers(0, 4, n)
    a = np.sqrt(0.4)                                      # Es = 4 Eb
    lev = np.array([-3, -1, 1, 3]) * a
    r = lev[ki] + 1j * lev[kq] + cn(rng, n, 1 / g)
    def dec(x):
        return np.digitize(x, [-2 * a, 0, 2 * a])
    gm = np.array([GRAY4[i] for i in range(4)])
    xi = gm[ki] ^ gm[dec(r.real)]
    xq = gm[kq] ^ gm[dec(r.imag)]
    return np.sum((xi & 1) + ((xi >> 1) & 1) + (xq & 1) + ((xq >> 1) & 1))

SKEMA = {  # nama: (fungsi simulasi, jumlah bit per titik efektif, kunci teori)
    "BPSK": (sim_bpsk, N, "BPSK/QPSK"),
    "QPSK": (sim_qpsk, N, "BPSK/QPSK"),
    "OOK": (sim_ook, N, "OOK/BFSK koheren"),
    "BFSK koheren": (sim_bfsk_koheren, N, "OOK/BFSK koheren"),
    "DBPSK": (sim_dbpsk, N, "DBPSK"),
    "BFSK non-koheren": (sim_bfsk_nonkoheren, N, "BFSK non-koheren"),
    "8-PSK": (sim_8psk, (N // 3) * 3, "8-PSK"),
    "16-QAM": (sim_16qam, N, "16-QAM"),
}
import csv
CSVD = sys.argv[2] if len(sys.argv) > 2 else "matlab/out"
def baca(nm):
    return list(csv.DictReader(open(os.path.join(CSVD, nm))))
awgn = {k: [] for k in SKEMA}
for r in baca("awgn.csv"):
    awgn[r["skema"]].append((int(float(r["eb_n0_dB"])), float(r["ber"]), int(float(r["galat"]))))
HASIL["awgn_8dB"] = {k: {"sim": v[8][1], "galat": v[8][2], "teori": float(TEORI[SKEMA[k][2]](10 ** 0.8))} for k, v in awgn.items()}

# ---- Rayleigh (fasa diketahui penerima, independen antarbit)
RG = list(range(0, 31, 3))
ray = {"BPSK": [], "BFSK koheren": []}
for r in baca("rayleigh.csv"):
    ray[r["skema"]].append((int(float(r["eb_n0_dB"])), float(r["ber"]), int(float(r["galat"]))))
i24 = RG.index(24)
HASIL["rayleigh_24dB"] = {"BPSK": ray["BPSK"][i24][1], "BFSK koheren": ray["BFSK koheren"][i24][1],
                          "teori_BPSK": ray_bpsk(10 ** 2.4), "teori_BFSK": ray_bfsk(10 ** 2.4)}

# ======================================================================
# 3. Hamming(7,4), keputusan keras
# ======================================================================
P = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
Hm = np.concatenate([P.T, np.eye(3, dtype=int)], axis=1)
pos = np.zeros(8, int) - 1
for j in range(7):
    pos[Hm[0, j] * 4 + Hm[1, j] * 2 + Hm[2, j]] = j
cols = {tuple(Hm[:, j]): j for j in range(7)}
def _ie(e):
    e = np.array(e); s = tuple((Hm @ e) % 2); d = e.copy()
    if any(s):
        d[cols[s]] ^= 1
    return d[:4].sum()
POLA = list(itertools.product([0, 1], repeat=7))
IE = [_ie(e) for e in POLA]; BOBOT = [sum(e) for e in POLA]
def hamming_teori(g):
    p = Q(sqrt(2 * g * 4 / 7))
    return sum(i * p ** w * (1 - p) ** (7 - w) for i, w in zip(IE, BOBOT)) / 4
def hamming_sim(gdb, seed):
    rg = np.random.default_rng(seed); g = 10 ** (gdb / 10)
    d = rg.integers(0, 2, (NH // 4, 4))
    c = np.concatenate([d, (d @ P) % 2], axis=1)
    r = 2 * c - 1 + rg.standard_normal(c.shape) * np.sqrt(1 / (2 * g * 4 / 7))
    h = (r > 0).astype(int); s = (h @ Hm.T) % 2
    k = s[:, 0] * 4 + s[:, 1] * 2 + s[:, 2]
    nz = np.nonzero(k)[0]; h[nz, pos[k[nz]]] ^= 1
    e = int(np.sum(h[:, :4] != d)); return e / NH, e
ham = {int(float(r["eb_n0_dB"])): (float(r["ber_sim"]), int(float(r["galat"]))) for r in baca("hamming.csv")}
HASIL["hamming"] = {str(g): {"sim": v[0], "galat": v[1], "teori": hamming_teori(10 ** (g / 10)),
                              "tanpa_kode": Q(sqrt(2 * 10 ** (g / 10)))} for g, v in ham.items()}
HASIL["hamming_perpotongan_dB"] = round(brentq(lambda d: hamming_teori(10 ** (d / 10)) - Q(sqrt(2 * 10 ** (d / 10))), 4, 9), 2)
HASIL["hamming_gain_dB"] = {t: round(brentq(lambda d: Q(sqrt(2 * 10 ** (d / 10))) - t, 3, 15) -
                                     brentq(lambda d: hamming_teori(10 ** (d / 10)) - t, 3, 15), 2) for t in (1e-4, 1e-5)}

# ======================================================================
# 4. Simulasi analog (f_m = 1): rata-rata 8 realisasi, seed 2026..2033
# ======================================================================
fs, L = 256, 256 * 2000
t = np.arange(L) / fs
m_ = np.cos(2 * np.pi * t); q_ = np.sin(2 * np.pi * t)
f_ = np.fft.fftfreq(L, 1 / fs)
rng_a = np.random.default_rng(SEED)

def snr_keluaran(y):
    Y = np.fft.fft(y); Y[(np.abs(f_) > 1.0005) | (f_ == 0)] = 0
    y = np.fft.ifft(Y).real
    z = 2 * np.mean(y * m_) * m_ + 2 * np.mean(y * q_) * q_
    return 10 * np.log10(np.mean(z ** 2) / np.mean((y - z) ** 2))

def demodulasi(s, B, G, fm):                  # G = gamma_b (dB)
    P_ = np.mean(np.abs(s) ** 2)
    r = s + cn(rng_a, L, P_ / 10 ** (G / 10) * fs)
    R = np.fft.fft(r); R[np.abs(f_) > B / 2] = 0
    r = np.fft.ifft(R)
    d = np.angle(r * np.roll(r, 1).conj()) if fm else np.abs(r)
    return snr_keluaran(d)

AM_S = 1 + 0.7 * m_ + 0j
def titik_analog(b, G, K=8):
    global rng_a
    v = []
    for k in range(K):
        rng_a = np.random.default_rng(SEED + k)
        if b == 0:
            v.append(demodulasi(AM_S, 2.02, G, False))
        else:
            v.append(demodulasi(np.exp(1j * b * q_), 2 * (b + 1) + 0.02, G, True))
    return float(np.mean(v))

AGRID = []; analog = {0: [], 1: [], 2: [], 5: []}
for r in baca("analog.csv"):
    AGRID.append(float(r["gamma_b_dB"]))
    for b, kk in ((0, "AM_mu0.7"), (1, "FM_beta1"), (2, "FM_beta2"), (5, "FM_beta5")):
        analog[b].append(float(r[kk]))
OFF = {0: 10 * np.log10(0.49 / 2.49), 1: 10 * np.log10(1.5), 2: 10 * np.log10(6), 5: 10 * np.log10(37.5)}
HASIL["analog"] = {"grid": AGRID, "snr_o": analog, "offset_teori": OFF}
ambang = {}
for b in (1, 2, 5):
    ok = [abs(analog[b][i] - (AGRID[i] + OFF[b])) <= 1 for i in range(len(AGRID))]
    ambang[b] = next(AGRID[i] for i in range(len(AGRID)) if all(ok[i:]))
HASIL["ambang_dB"] = ambang

# ======================================================================
# 5. Gambar
# ======================================================================
# --- G1: bentuk gelombang analog (2x2)
tt = np.linspace(0, 1, 2000)
fc = 20
fig, ax = plt.subplots(2, 2, figsize=(W, 2.9))
ax[0, 0].plot(tt, np.cos(2 * np.pi * tt), color=C[0], label="informasi")
ax[0, 0].plot(tt, 0.6 * np.cos(2 * np.pi * fc * tt), color=C[1], lw=0.5, label="pembawa")
ax[0, 0].set_title("(a) Informasi dan pembawa"); ax[0, 0].legend(loc="lower left", ncol=2, frameon=False)
ax[0, 1].plot(tt, (1 + 0.7 * np.cos(2 * np.pi * tt)) * np.cos(2 * np.pi * fc * tt), color=C[0], lw=0.6)
ax[0, 1].plot(tt, 1 + 0.7 * np.cos(2 * np.pi * tt), color=C[3], lw=0.8, ls="--")
ax[0, 1].set_title(r"(b) AM, $\mu=0{,}7$")
ax[1, 0].plot(tt, np.cos(2 * np.pi * fc * tt + 5 * np.sin(2 * np.pi * tt)), color=C[2], lw=0.5)
ax[1, 0].set_title(r"(c) FM, $\beta=5$")
rg = np.random.default_rng(SEED)
am_c = (1 + 0.7 * np.cos(2 * np.pi * tt)) * np.cos(2 * np.pi * fc * tt)
ax[1, 1].plot(tt, am_c + 0.25 * rg.standard_normal(tt.size), color=C[5], lw=0.4, label="bernoise")
ax[1, 1].plot(tt, am_c, color=C[0], lw=0.6, label="ideal")
ax[1, 1].set_title("(d) AM dengan derau Gaussian"); ax[1, 1].legend(loc="lower left", ncol=2, frameon=False)
for a in ax.flat:
    a.set_xlabel("waktu (satuan $1/f_m$)"); a.set_ylabel("amplitudo")
save(fig, "g_gelombang_analog.png")

# --- G2: spektrum Bessel
fig, ax = plt.subplots(3, 1, figsize=(W, 3.5), sharex=True)
for a, (b, nn) in zip(ax, [(1, 2), (2, 3), (5, 6)]):
    n = np.arange(-10, 11)
    a.stem(n, np.abs(jv(n, b)), basefmt=" ", linefmt=C[0], markerfmt="o")
    a.axvspan(-nn - 0.5, nn + 0.5, color=C[1], alpha=0.18, lw=0)
    a.set_ylabel("amplitudo"); a.set_title(rf"$\beta={b}$", loc="left", pad=1)
ax[-1].set_xlabel(r"$n$ (komponen pada $f_c + n f_m$)")
save(fig, "g_bessel.png")

# --- G3: gelombang digital
bits = [1, 0, 1, 1, 0, 0, 1, 0]
tb = np.linspace(0, len(bits), 1600, endpoint=False); idx = tb.astype(int); fb = 4
fig, ax = plt.subplots(3, 1, figsize=(W, 2.6), sharex=True)
ax[0].plot(tb, np.array(bits)[idx] * np.cos(2 * np.pi * fb * tb), color=C[0], lw=0.6); ax[0].set_title("ASK (OOK)", loc="left", pad=1)
f1 = np.where(np.array(bits)[idx] == 1, 5, 3)
ax[1].plot(tb, np.cos(2 * np.pi * np.cumsum(f1) * (tb[1] - tb[0])), color=C[2], lw=0.6); ax[1].set_title("BFSK", loc="left", pad=1)
ax[2].plot(tb, np.where(np.array(bits)[idx] == 1, 1, -1) * np.cos(2 * np.pi * fb * tb), color=C[3], lw=0.6); ax[2].set_title("BPSK", loc="left", pad=1)
for a in ax:
    a.set_yticks([-1, 0, 1]); a.set_ylabel("amplitudo")
    for i, bb in enumerate(bits):
        a.axvline(i, color="0.85", lw=0.4)
for i, bb in enumerate(bits):
    ax[0].text(i + 0.5, 1.25, str(bb), ha="center", fontsize=6)
ax[0].set_ylim(-1.1, 1.5); ax[-1].set_xlabel("waktu (periode bit)")
save(fig, "g_gelombang_digital.png")

# --- G4: konstelasi pada Eb/N0 = 12 dB
g12 = 10 ** 1.2; rg = np.random.default_rng(SEED); M = 1500
fig, ax = plt.subplots(2, 2, figsize=(W, 3.3))
def cons(a, pts, name, sc):
    k = rg.integers(0, len(pts), M)
    r = pts[k] + cn(rg, M, 1 / g12) * sc
    a.plot(r.real, r.imag, ".", ms=1, color=C[0], alpha=0.5)
    a.plot(pts.real, pts.imag, "+", color=C[3], ms=5); a.set_title(name)
    a.set_xlabel("I"); a.set_ylabel("Q"); a.set_aspect("equal"); a.grid(alpha=0.3)
cons(ax[0, 0], np.array([0, np.sqrt(2)]) + 0j, "OOK", 1)
cons(ax[0, 1], np.array([-1, 1]) + 0j, "BPSK", 1)
cons(ax[1, 0], np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]), "QPSK", 1)
a_ = np.sqrt(0.4); lv = np.array([-3, -1, 1, 3]) * a_
cons(ax[1, 1], np.array([x + 1j * y for x in lv for y in lv]), "16-QAM", 1)
save(fig, "g_konstelasi.png")

# --- G5: diagram alir
fig, ax = plt.subplots(figsize=(W, 2.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
def kotak(x, y, teks, w=2.9, h=1.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.2", fc="#eaf1fb", ec="#2a5db0", lw=0.8))
    ax.text(x + w / 2, y + h / 2, teks, ha="center", va="center", fontsize=6.3)
def panah(p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=kw.get("c", "#333"), lw=0.8,
                                 connectionstyle=kw.get("cs", "arc3")))
kotak(0.1, 3.9, "Studi literatur"); kotak(3.55, 3.9, "Asumsi dan nilai\nteoretis"); kotak(7.0, 3.9, "Program\nsimulasi")
kotak(7.0, 0.8, "Validasi\nterhadap teori"); kotak(3.55, 0.8, "Analisis hasil dan\nkesimpulan")
panah((3.03, 4.75), (3.52, 4.75)); panah((6.48, 4.75), (6.97, 4.75)); panah((8.45, 3.88), (8.45, 2.52))
panah((6.97, 1.65), (6.48, 1.65))
panah((9.6, 2.52), (9.6, 3.88), c="#b03a2a", cs="arc3,rad=0")
ax.text(9.75, 3.2, "menyimpang:\nperiksa ulang", color="#b03a2a", fontsize=5.6, va="center", ha="right", rotation=0)
save(fig, "g_alur.png")

# --- G6: SNR keluaran analog
fig, ax = plt.subplots(figsize=(W, 2.6))
lab = {0: r"AM $\mu$=0,7", 1: r"FM $\beta$=1", 2: r"FM $\beta$=2", 5: r"FM $\beta$=5"}
for k, b in enumerate((0, 1, 2, 5)):
    ax.plot(AGRID, analog[b], "o-", color=C[[0, 1, 2, 3][k]], label=lab[b] + " (simulasi)")
    ax.plot(AGRID, np.array(AGRID) + OFF[b], "--", color=C[[0, 1, 2, 3][k]], lw=0.6)
ax.plot([], [], "k--", lw=0.6, label="teori di atas ambang")
ax.set_xlabel(r"$\gamma_b = P/(N_0 f_m)$ (dB)"); ax.set_ylabel("SNR keluaran (dB)")
ax.set_xlim(4, 41); ax.set_ylim(-10, 58); ax.grid(alpha=0.3); ax.legend(loc="upper left", frameon=False)
save(fig, "g_snr_analog.png")

# --- G7: BER AWGN (BPSK/QPSK, OOK/BFSK, 16-QAM)
xs = np.linspace(0, 14, 300)
def plot_ber(ax, nama_list, warna, tanda):
    for nm, c, mk in zip(nama_list, warna, tanda):
        f, nb, kt = SKEMA[nm]
        d = [(g_, b_) for g_, b_, e_ in awgn[nm] if e_ >= MIN_ERR]
        ax.semilogy([a for a, _ in d], [b for _, b in d], mk, color=c, ms=3, label=nm + " (sim.)", ls="none")
fig, ax = plt.subplots(figsize=(W, 2.7))
for kt, c in zip(["BPSK/QPSK", "OOK/BFSK koheren", "16-QAM"], C[:3]):
    ax.semilogy(xs, [TEORI[kt](10 ** (v / 10)) for v in xs], color=c, lw=0.8, label=kt + " (teori)")
plot_ber(ax, ["BPSK", "QPSK", "OOK", "BFSK koheren", "16-QAM"], [C[0], C[0], C[1], C[1], C[2]], ["o", "x", "s", "^", "D"])
ax.set_ylim(1e-6, 1); ax.set_xlim(0, 14); ax.set_xlabel(r"$E_b/N_0$ (dB)"); ax.set_ylabel("BER")
ax.grid(alpha=0.3, which="both", lw=0.3); ax.legend(frameon=False, ncol=2, loc="lower left", fontsize=5.3)
save(fig, "g_ber_awgn.png")

# --- G8: DBPSK, BFSK non-koheren, 8-PSK
fig, ax = plt.subplots(figsize=(W, 2.5))
for kt, c in zip(["DBPSK", "BFSK non-koheren", "8-PSK", "BPSK/QPSK"], [C[3], C[4], C[2], C[5]]):
    ax.semilogy(xs, [TEORI[kt](10 ** (v / 10)) for v in xs], color=c, lw=0.8, ls="--" if kt.startswith("BPSK") else "-",
                label=kt + (" (acuan)" if kt.startswith("BPSK") else " (teori)"))
plot_ber(ax, ["DBPSK", "BFSK non-koheren", "8-PSK"], [C[3], C[4], C[2]], ["o", "s", "D"])
ax.set_ylim(1e-6, 1); ax.set_xlim(0, 14); ax.set_xlabel(r"$E_b/N_0$ (dB)"); ax.set_ylabel("BER")
ax.grid(alpha=0.3, which="both", lw=0.3); ax.legend(frameon=False, loc="lower left", fontsize=5.5)
save(fig, "g_ber_tambahan.png")

# --- G9: efisiensi spektral vs Shannon
SE = {"OOK": (1 / 1.35, HASIL["eb_n0_butuh"]["OOK/BFSK koheren"][1]), "BFSK": (1 / 1.85, HASIL["eb_n0_butuh"]["OOK/BFSK koheren"][1]),
      "BPSK": (1 / 1.35, HASIL["eb_n0_butuh"]["BPSK/QPSK"][1]), "QPSK": (2 / 1.35, HASIL["eb_n0_butuh"]["BPSK/QPSK"][1]),
      "8-PSK": (3 / 1.35, HASIL["eb_n0_butuh"]["8-PSK"][1]), "16-QAM": (4 / 1.35, HASIL["eb_n0_butuh"]["16-QAM"][1])}
HASIL["se"] = SE
eta = np.linspace(0.05, 4, 300)
fig, ax = plt.subplots(figsize=(W, 2.5))
ax.plot(10 * np.log10((2 ** eta - 1) / eta), eta, "k", lw=0.9, label="batas Shannon")
for (nm, (e_, d_)), c in zip(SE.items(), C + ["#888"]):
    ax.plot(d_, e_, "o", color=c, label=nm)
ax.set_xlabel(r"$E_b/N_0$ pada BER $10^{-5}$ (dB)"); ax.set_ylabel("efisiensi spektral (bit/s/Hz)")
ax.set_xlim(-2, 15); ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=5.5, loc="upper left", ncol=2)
save(fig, "g_efisiensi.png")

# --- G10: Rayleigh vs AWGN
xr = np.linspace(0, 30, 300)
fig, ax = plt.subplots(figsize=(W, 2.6))
ax.semilogy(xr, [Q(sqrt(2 * 10 ** (v / 10))) for v in xr], color=C[0], label="BPSK, AWGN (teori)")
ax.semilogy(xr, [ray_bpsk(10 ** (v / 10)) for v in xr], color=C[3], label="BPSK, Rayleigh (teori)")
ax.semilogy(xr, [ray_bfsk(10 ** (v / 10)) for v in xr], color=C[1], lw=0.8, label="BFSK koheren, Rayleigh (teori)")
for nm, c, mk in (("BPSK", C[3], "o"), ("BFSK koheren", C[1], "s")):
    d = [(a, b) for a, b, e in ray[nm] if e >= MIN_ERR]
    ax.semilogy([a for a, _ in d], [b for _, b in d], mk, color=c, ms=3, ls="none", label=nm + ", Rayleigh (sim.)")
ax.set_ylim(1e-6, 1); ax.set_xlim(0, 30); ax.set_xlabel(r"$E_b/N_0$ rata-rata (dB)"); ax.set_ylabel("BER")
ax.grid(alpha=0.3, which="both", lw=0.3); ax.legend(frameon=False, fontsize=5.5, loc="lower left")
save(fig, "g_rayleigh.png")

# --- G11: Hamming
xh = np.linspace(0, 10, 200)
fig, ax = plt.subplots(figsize=(W, 2.5))
ax.semilogy(xh, [Q(sqrt(2 * 10 ** (v / 10))) for v in xh], color=C[0], label="tanpa kode (teori)")
ax.semilogy(xh, [hamming_teori(10 ** (v / 10)) for v in xh], "--", color=C[5], lw=0.8, label="Hamming(7,4) (teori)")
d = [(g_, v[0]) for g_, v in ham.items() if v[1] >= MIN_ERR]
ax.semilogy([a for a, _ in d], [b for _, b in d], "o", color=C[1], label="Hamming(7,4) (simulasi)")
ax.set_xlabel(r"$E_b/N_0$ (dB)"); ax.set_ylabel("BER"); ax.set_ylim(1e-6, 0.3)
ax.grid(alpha=0.3, which="both", lw=0.3); ax.legend(frameon=False, loc="lower left")
save(fig, "g_hamming.png")

json.dump(HASIL, open(os.path.join(OUT, "hasil.json"), "w"), indent=1, default=float)
print("selesai")
