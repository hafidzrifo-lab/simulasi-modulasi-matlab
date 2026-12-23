# Simulasi Perbandingan Modulasi Analog dan Digital (MATLAB)

Kode pendukung jurnal "Analisis Perbandingan Kinerja Modulasi Analog dan Digital terhadap Noise dan Kebutuhan Bandwidth dengan Metode MATLAB".
Hasil di naskah dijalankan di MATLAB R2021b. Program: AM, FM, OOK, BPSK, QPSK, BFSK, DBPSK, 8-PSK, 16-QAM pada kanal AWGN dan Rayleigh, serta Hamming(7,4).

## Menjalankan (MATLAB atau GNU Octave)
```matlab
cd matlab
simulasi_modulasi('keluaran', true)    % true = juga membuat gambar PNG; false = hanya CSV
```
Menghasilkan `awgn.csv`, `rayleigh.csv`, `hamming.csv`, `analog.csv`, `eb_n0_butuh.csv`, `ringkasan.txt`. Waktu jalan sekitar 1 menit.
Seed tetap 2026. Pembangkit acak MATLAB dan Octave berbeda, sehingga angka terakhir dapat sedikit berbeda (dalam galat Monte Carlo).

## Berkas
- `matlab/simulasi_modulasi.m` : program utama.
- `hasil_csv_matlab/` : keluaran MATLAB yang dipakai di naskah. `hasil_csv_octave/` : hasil run GNU Octave 8.4.0 sebagai pembanding.
- `python/plot_dari_csv.py` : membuat gambar naskah dari CSV (`python plot_dari_csv.py gambar hasil_csv_matlab`; butuh numpy, scipy, matplotlib).
- `python/simulasi_pembanding_python.py` : implementasi Python independen sebagai pembanding silang.
- `gambar/` : gambar naskah.

