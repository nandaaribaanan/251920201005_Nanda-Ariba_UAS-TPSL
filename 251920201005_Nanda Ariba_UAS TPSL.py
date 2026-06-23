# Install & import library yang dibutuhkan
!pip install librosa soundfile -q

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import librosa
import librosa.display
import soundfile as sf
from google.colab import files
from IPython.display import Audio, display

# =========================================
# TAHAP 1:  UPLOAD AUDIO
# =========================================

# Upload file .wav
print("Silakan upload file audio (.wav)")
uploaded = files.upload()
filename = list(uploaded.keys())[0]
print(f"File yang diupload: {filename}")

# Load audio
# sr=None artinya pakai sample rate asli file, jangan di-resample
x, fs = librosa.load(filename, sr=None, mono=True)

print(f"Sample rate (fs): {fs} Hz")
print(f"Jumlah sample: {len(x)}")
print(f"Durasi: {len(x)/fs:.2f} detik")

# Dengarkan audio asli
display(Audio(x, rate=fs))

# Plot sinyal asli di domain waktu
t = np.arange(len(x)) / fs
plt.figure(figsize=(12, 3))
plt.plot(t, x)
plt.title("Sinyal Audio Asli (Domain Waktu)")
plt.xlabel("Waktu (s)")
plt.ylabel("Amplitudo")
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================================
# TAHAP 2: ANALISIS SPEKTRUM (Identifikasi Noise)
# =========================================

# Hitung FFT dari sinyal asli (full signal) untuk melihat sebaran energi frekuensi
N = len(x)
X_fft = np.fft.rfft(x)
freqs = np.fft.rfftfreq(N, d=1/fs)
magnitude = np.abs(X_fft)
magnitude_db = 20 * np.log10(magnitude + 1e-12)  # +1e-12 hindari log(0)

plt.figure(figsize=(12, 4))
plt.plot(freqs, magnitude_db)
plt.title("Spektrum Frekuensi Sinyal Asli (FFT)")
plt.xlabel("Frekuensi (Hz)")
plt.ylabel("Magnitudo (dB)")
plt.grid(True)
plt.xlim(0, fs/2)  # sampai Nyquist
plt.tight_layout()
plt.show()

# Spectrogram - lebih informatif karena lihat noise sepanjang waktu
plt.figure(figsize=(12, 5))
D = librosa.stft(x, n_fft=2048, hop_length=512)
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
librosa.display.specshow(S_db, sr=fs, hop_length=512, x_axis='time', y_axis='hz')
plt.colorbar(format='%+2.0f dB')
plt.title("Spectrogram Sinyal Asli")
plt.tight_layout()
plt.show()

# ----------------------------------------------------
# Segmen "diam" berdasarkan plot Tahap 1, yaitu sekitar detik 21-23
# ----------------------------------------------------
noise_only_start = 21.0
noise_only_end   = 23.0

idx_start = int(noise_only_start * fs)
idx_end   = int(noise_only_end * fs)
noise_segment = x[idx_start:idx_end]

print(f"Segmen noise-only: {noise_only_start}s - {noise_only_end}s ({len(noise_segment)} sample)")
display(Audio(noise_segment, rate=fs))

# Spektrum khusus segmen noise-only ini
N_noise = len(noise_segment)
Xn_fft = np.fft.rfft(noise_segment)
freqs_n = np.fft.rfftfreq(N_noise, d=1/fs)
mag_n_db = 20 * np.log10(np.abs(Xn_fft) + 1e-12)

plt.figure(figsize=(12, 4))
plt.plot(freqs_n, mag_n_db, color='red')
plt.title("Spektrum Frekuensi Segmen Noise-Only")
plt.xlabel("Frekuensi (Hz)")
plt.ylabel("Magnitudo (dB)")
plt.grid(True)
plt.xlim(0, fs/2)
plt.tight_layout()
plt.show()

# =========================================
# TAHAP 3: SPESIFIKASI & DESAIN FILTER
# (Butterworth vs Chebyshev Type I)
# =========================================

# --- Spesifikasi filter (hasil analisis Tahap 2) ---
Wp = 4500   # frekuensi passband (Hz) - batas suara dipertahankan
Ws = 8000   # frekuensi stopband (Hz) - batas noise mulai ditekan kuat
Rp = 1      # ripple passband maksimum (dB)
As = 40     # atenuasi stopband minimum (dB)

# Normalisasi frekuensi terhadap frekuensi Nyquist (fs/2)
# scipy butuh frekuensi dalam skala 0-1, dimana 1 = Nyquist
nyq = fs / 2
wp_norm = Wp / nyq
ws_norm = Ws / nyq

print(f"Nyquist frequency: {nyq} Hz")
print(f"Wp (normalized): {wp_norm:.4f}")
print(f"Ws (normalized): {ws_norm:.4f}")

# ---------------------------------------------------
# 1. BUTTERWORTH
# ---------------------------------------------------
# buttord() menghitung orde minimum yang memenuhi spesifikasi
order_butter, wn_butter = signal.buttord(wp_norm, ws_norm, Rp, As)
print(f"\n[Butterworth] Orde minimum yang dibutuhkan: {order_butter}")
print(f"[Butterworth] Cutoff frequency hasil hitung: {wn_butter:.4f} (normalized)")

# Desain filter Butterworth pakai orde & cutoff hasil hitung
b_butter, a_butter = signal.butter(order_butter, wn_butter, btype='low')

# ---------------------------------------------------
# 2. CHEBYSHEV TYPE I
# ---------------------------------------------------
# cheb1ord() menghitung orde minimum untuk Chebyshev Type I
order_cheby, wn_cheby = signal.cheb1ord(wp_norm, ws_norm, Rp, As)
print(f"\n[Chebyshev I] Orde minimum yang dibutuhkan: {order_cheby}")
print(f"[Chebyshev I] Cutoff frequency hasil hitung: {wn_cheby:.4f} (normalized)")

# Desain filter Chebyshev Type I pakai orde, ripple, & cutoff hasil hitung
b_cheby, a_cheby = signal.cheby1(order_cheby, Rp, wn_cheby, btype='low')

# ---------------------------------------------------
# Ringkasan perbandingan orde
# ---------------------------------------------------
print("\n=== RINGKASAN PERBANDINGAN ORDE FILTER ===")
print(f"Butterworth : orde {order_butter}")
print(f"Chebyshev I : orde {order_cheby}")
print("Catatan: Chebyshev biasanya butuh orde lebih rendah dari Butterworth")
print("untuk spesifikasi yang sama, karena Chebyshev mengizinkan ripple di passband.")

# =========================================
# TAHAP 4: VISUALISASI FREQUENCY RESPONSE & POLE-ZERO PLOT
# =========================================

# ---------------------------------------------------
# 1. FREQUENCY RESPONSE (Magnitude & Phase)
# ---------------------------------------------------
w_butter, h_butter = signal.freqz(b_butter, a_butter, worN=8000, fs=fs)
w_cheby, h_cheby = signal.freqz(b_cheby, a_cheby, worN=8000, fs=fs)

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# --- Magnitude response (dalam dB) ---
ax1 = axes[0]
ax1.plot(w_butter, 20 * np.log10(np.abs(h_butter) + 1e-12), label='Butterworth (orde 9)', linewidth=2)
ax1.plot(w_cheby, 20 * np.log10(np.abs(h_cheby) + 1e-12), label='Chebyshev I (orde 5)', linewidth=2, linestyle='--')
ax1.axvline(Wp, color='green', linestyle=':', label=f'Wp = {Wp} Hz (passband)')
ax1.axvline(Ws, color='red', linestyle=':', label=f'Ws = {Ws} Hz (stopband)')
ax1.axhline(-Rp, color='gray', linestyle=':', alpha=0.7)
ax1.axhline(-As, color='gray', linestyle=':', alpha=0.7)
ax1.set_title('Magnitude Response: Butterworth vs Chebyshev I')
ax1.set_xlabel('Frekuensi (Hz)')
ax1.set_ylabel('Magnitudo (dB)')
ax1.set_xlim(0, 15000)
ax1.set_ylim(-80, 5)
ax1.legend()
ax1.grid(True)

# --- Zoom ke passband untuk lihat ripple Chebyshev ---
ax2 = axes[1]
ax2.plot(w_butter, 20 * np.log10(np.abs(h_butter) + 1e-12), label='Butterworth (orde 9)', linewidth=2)
ax2.plot(w_cheby, 20 * np.log10(np.abs(h_cheby) + 1e-12), label='Chebyshev I (orde 5)', linewidth=2, linestyle='--')
ax2.axhline(0, color='gray', linestyle=':', alpha=0.5)
ax2.axhline(-Rp, color='gray', linestyle=':', alpha=0.7, label=f'-Rp = -{Rp} dB')
ax2.set_title('Zoom Passband (0 - 5000 Hz) - Perhatikan Ripple Chebyshev')
ax2.set_xlabel('Frekuensi (Hz)')
ax2.set_ylabel('Magnitudo (dB)')
ax2.set_xlim(0, 5000)
ax2.set_ylim(-3, 1)
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

# ---------------------------------------------------
# 2. POLE-ZERO PLOT
# ---------------------------------------------------
def plot_pole_zero(b, a, title, ax):
    z, p, k = signal.tf2zpk(b, a)
    # Unit circle
    theta = np.linspace(0, 2*np.pi, 512)
    ax.plot(np.cos(theta), np.sin(theta), 'gray', linestyle='--', linewidth=1)
    # Plot zeros (lingkaran kosong) dan poles (silang)
    ax.scatter(np.real(z), np.imag(z), s=80, facecolors='none', edgecolors='blue', label='Zero', linewidth=2)
    ax.scatter(np.real(p), np.imag(p), s=80, marker='x', color='red', label='Pole', linewidth=2)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_title(title)
    ax.set_xlabel('Real')
    ax.set_ylabel('Imaginary')
    ax.legend()
    ax.grid(True)
    ax.set_aspect('equal')

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
plot_pole_zero(b_butter, a_butter, 'Pole-Zero Plot: Butterworth (orde 9)', axes[0])
plot_pole_zero(b_cheby, a_cheby, 'Pole-Zero Plot: Chebyshev I (orde 5)', axes[1])
plt.tight_layout()
plt.show()

# =========================================
# TAHAP 5: TERAPKAN FILTER KE SINYAL DAN VISUALISASI SEBELUM/SESUDAH
# =========================================

# Gunakan filtfilt() agar tidak ada phase distortion / delay
# (filtfilt = forward-backward filtering, hasil sefase dengan sinyal asli)
y_butter = signal.filtfilt(b_butter, a_butter, x)
y_cheby  = signal.filtfilt(b_cheby, a_cheby, x)

# ---------------------------------------------------
# 1. PLOT DOMAIN WAKTU: sebelum vs sesudah filter
# ---------------------------------------------------
# Kita zoom ke sebagian kecil durasi saja (misal 1 detik) biar jelas terlihat
t_zoom_start = 5.0   # detik
t_zoom_end   = 5.05   # detik (cuma 50ms biar detail kelihatan)

idx_a = int(t_zoom_start * fs)
idx_b = int(t_zoom_end * fs)
t_zoom = t[idx_a:idx_b]

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

axes[0].plot(t_zoom, x[idx_a:idx_b], color='gray')
axes[0].set_title('Sinyal Asli (sebelum filter)')
axes[0].set_ylabel('Amplitudo')
axes[0].grid(True)

axes[1].plot(t_zoom, y_butter[idx_a:idx_b], color='tab:blue')
axes[1].set_title('Setelah Filter Butterworth (orde 9)')
axes[1].set_ylabel('Amplitudo')
axes[1].grid(True)

axes[2].plot(t_zoom, y_cheby[idx_a:idx_b], color='tab:orange')
axes[2].set_title('Setelah Filter Chebyshev I (orde 5)')
axes[2].set_xlabel('Waktu (s)')
axes[2].set_ylabel('Amplitudo')
axes[2].grid(True)

plt.tight_layout()
plt.show()

# ---------------------------------------------------
# 2. PLOT SPEKTRUM: sebelum vs sesudah filter
# ---------------------------------------------------
def get_spectrum(sig, fs):
    N = len(sig)
    X = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(N, d=1/fs)
    mag_db = 20 * np.log10(np.abs(X) + 1e-12)
    return freqs, mag_db

freqs_x, mag_x = get_spectrum(x, fs)
freqs_yb, mag_yb = get_spectrum(y_butter, fs)
freqs_yc, mag_yc = get_spectrum(y_cheby, fs)

plt.figure(figsize=(12, 5))
plt.plot(freqs_x, mag_x, color='gray', alpha=0.6, label='Sinyal Asli')
plt.plot(freqs_yb, mag_yb, color='tab:blue', label='Setelah Butterworth')
plt.plot(freqs_yc, mag_yc, color='tab:orange', label='Setelah Chebyshev I', linestyle='--')
plt.title('Perbandingan Spektrum: Sebelum vs Sesudah Filter')
plt.xlabel('Frekuensi (Hz)')
plt.ylabel('Magnitudo (dB)')
plt.xlim(0, 15000)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------------------------------
# 3. DENGARKAN HASIL FILTER
# ---------------------------------------------------
print("Sinyal Asli:")
display(Audio(x, rate=fs))

print("Setelah Filter Butterworth:")
display(Audio(y_butter, rate=fs))

print("Setelah Filter Chebyshev I:")
display(Audio(y_cheby, rate=fs))

# =========================================
# TAHAP 6: ANALISIS KINERJA
# (SNR Improvement & MSE - 2 Metode)
# =========================================

# ---------------------------------------------------
# METODE 1: SEGMENT-BASED SNR ESTIMATION
# Pakai segmen noise-only (diam) vs segmen ada-suara
# ---------------------------------------------------

def estimate_snr_segment(full_signal, noise_idx_start, noise_idx_end, signal_idx_start, signal_idx_end):
    """
    Estimasi SNR pakai power segmen noise-only vs segmen signal+noise.
    SNR (dB) = 10 * log10(P_signal_segment / P_noise_segment)
    """
    noise_seg = full_signal[noise_idx_start:noise_idx_end]
    signal_seg = full_signal[signal_idx_start:signal_idx_end]

    power_noise = np.mean(noise_seg ** 2)
    power_signal = np.mean(signal_seg ** 2)

    snr_db = 10 * np.log10(power_signal / power_noise)
    return snr_db

# Segmen noise-only: detik 21-23 (dari Tahap 2)
noise_idx_start = int(21.0 * fs)
noise_idx_end   = int(23.0 * fs)

# Segmen ada-suara: pilih salah satu bagian yang jelas ada ucapan, misal detik 5-7
signal_idx_start = int(24.0 * fs)
signal_idx_end   = int(30.0 * fs)

print("=== METODE 1: Segment-based SNR ===\n")

snr_before = estimate_snr_segment(x, noise_idx_start, noise_idx_end, signal_idx_start, signal_idx_end)
snr_after_butter = estimate_snr_segment(y_butter, noise_idx_start, noise_idx_end, signal_idx_start, signal_idx_end)
snr_after_cheby = estimate_snr_segment(y_cheby, noise_idx_start, noise_idx_end, signal_idx_start, signal_idx_end)

print(f"SNR sebelum filter           : {snr_before:.2f} dB")
print(f"SNR setelah Butterworth      : {snr_after_butter:.2f} dB  (improvement: {snr_after_butter - snr_before:+.2f} dB)")
print(f"SNR setelah Chebyshev I      : {snr_after_cheby:.2f} dB  (improvement: {snr_after_cheby - snr_before:+.2f} dB)")

# ---------------------------------------------------
# METODE 2: PSEUDO GROUND TRUTH
# Tambah noise sintetis ekstra ke sinyal asli (yang sudah ada noise alami),
# lalu filter, baru bisa hitung SNR improvement & MSE yang sebenarnya
# karena kita TAHU PASTI seperti apa noise yang ditambahkan.
# ---------------------------------------------------

print("\n=== METODE 2: Pseudo Ground Truth (+ noise sintetis) ===\n")

np.random.seed(42)  # biar hasil reproducible

# Tambahkan white noise sintetis dengan level tertentu (misal target SNR = 5 dB)
target_snr_db = 5
power_x = np.mean(x ** 2)
noise_power_needed = power_x / (10 ** (target_snr_db / 10))
synthetic_noise = np.sqrt(noise_power_needed) * np.random.randn(len(x))

x_noisy = x + synthetic_noise  # "ground truth bersih" = x (anggap x sbg referensi)

# Filter sinyal yang sudah ditambah noise sintetis ini
y_noisy_butter = signal.filtfilt(b_butter, a_butter, x_noisy)
y_noisy_cheby  = signal.filtfilt(b_cheby, a_cheby, x_noisy)

def compute_snr(reference, test):
    """SNR (dB) = 10*log10(P_reference / P_error)"""
    error = reference - test
    power_ref = np.mean(reference ** 2)
    power_err = np.mean(error ** 2)
    return 10 * np.log10(power_ref / power_err)

def compute_mse(reference, test):
    return np.mean((reference - test) ** 2)

# SNR & MSE sebelum filter (x sebagai referensi "bersih", x_noisy sebagai yang kotor)
snr_pseudo_before = compute_snr(x, x_noisy)
mse_pseudo_before = compute_mse(x, x_noisy)

# SNR & MSE setelah filter
snr_pseudo_butter = compute_snr(x, y_noisy_butter)
mse_pseudo_butter = compute_mse(x, y_noisy_butter)

snr_pseudo_cheby = compute_snr(x, y_noisy_cheby)
mse_pseudo_cheby = compute_mse(x, y_noisy_cheby)

print(f"SNR sebelum filter (x vs x_noisy)      : {snr_pseudo_before:.2f} dB")
print(f"MSE sebelum filter                      : {mse_pseudo_before:.6f}\n")

print(f"SNR setelah Butterworth                 : {snr_pseudo_butter:.2f} dB  (improvement: {snr_pseudo_butter - snr_pseudo_before:+.2f} dB)")
print(f"MSE setelah Butterworth                 : {mse_pseudo_butter:.6f}\n")

print(f"SNR setelah Chebyshev I                  : {snr_pseudo_cheby:.2f} dB  (improvement: {snr_pseudo_cheby - snr_pseudo_before:+.2f} dB)")
print(f"MSE setelah Chebyshev I                  : {mse_pseudo_cheby:.6f}")

# ---------------------------------------------------
# RINGKASAN TABEL
# ---------------------------------------------------
print("\n=== RINGKASAN PERBANDINGAN KINERJA ===")
print(f"{'Metrik':<35}{'Butterworth':<15}{'Chebyshev I':<15}")
print(f"{'SNR improvement (segmen, dB)':<35}{snr_after_butter - snr_before:<15.2f}{snr_after_cheby - snr_before:<15.2f}")
print(f"{'SNR improvement (pseudo-GT, dB)':<35}{snr_pseudo_butter - snr_pseudo_before:<15.2f}{snr_pseudo_cheby - snr_pseudo_before:<15.2f}")
print(f"{'MSE (pseudo-GT)':<35}{mse_pseudo_butter:<15.6f}{mse_pseudo_cheby:<15.6f}")