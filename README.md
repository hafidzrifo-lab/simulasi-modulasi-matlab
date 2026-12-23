# Simulasi Perbandingan Modulasi Analog dan Digital (MATLAB)

Kode pendukung jurnal "Analisis Perbandingan Kinerja Modulasi Analog dan Digital terhadap Noise dan Kebutuhan Bandwidth dengan Metode MATLAB".
Hasil di naskah dijalankan di MATLAB R2021b. Program mencakup AM, FM, OOK, BPSK, QPSK, BFSK, DBPSK, 8-PSK, 16-QAM pada kanal AWGN dan Rayleigh, serta Hamming(7,4).

## Menjalankan (MATLAB atau GNU Octave)
matlab
simulasi_modulasi('keluaran', false)   % false = hanya CSV; true = juga membuat gambar PNG

Program menghasilkan awgn.csv, rayleigh.csv, hamming.csv, analog.csv, eb_n0_butuh.csv, dan ringkasan.txt. Waktu jalan sekitar 1 menit.
Seed tetap 2026. Pembangkit acak MATLAB dan Octave berbeda, sehingga angka terakhir dapat sedikit berbeda (dalam galat Monte Carlo).

## Berkas
- simulasi_modulasi.m : program utama.
- awgn.csv, rayleigh.csv, hamming.csv, analog.csv, eb_n0_butuh.csv, ringkasan.txt : keluaran MATLAB R2021b yang dipakai di naskah.
- plot_dari_csv.py : membuat gambar naskah dari CSV. Jalankan python plot_dari_csv.py gambar . (butuh numpy, scipy, matplotlib).

## Lisensi
MIT

