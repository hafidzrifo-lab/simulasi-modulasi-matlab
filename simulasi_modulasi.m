function simulasi_modulasi(folder_keluaran, buat_gambar)
% SIMULASI_MODULASI  Perbandingan modulasi analog dan digital pada kanal AWGN
%   dan Rayleigh, serta Hamming(7,4).
%
%   Skema : AM, FM (analog); OOK, BPSK, QPSK, BFSK koheren, BFSK non-koheren,
%           DBPSK, 8-PSK, 16-QAM (digital).
%
%   Pemakaian (MATLAB atau GNU Octave):
%       simulasi_modulasi            % hasil ditulis ke folder saat ini
%       simulasi_modulasi('keluaran')   % hasil ditulis ke folder 'keluaran'
%       simulasi_modulasi('keluaran', false)   % tanpa membuat gambar
%
%   Keluaran : berkas CSV (awgn.csv, rayleigh.csv, hamming.csv, analog.csv,
%              eb_n0_butuh.csv), ringkasan.txt, dan gambar PNG (opsional).
%   Seed     : 2026 (analog: 2026 sampai 2033). Deret acak MATLAB berbeda dari
%              GNU Octave, jadi angka dapat berbeda pada digit terakhir; selisihnya
%              berada dalam galat statistik Monte Carlo.
%   Lama     : beberapa menit (bagian analog paling lama).

if nargin < 1, folder_keluaran = '.'; end
if nargin < 2, buat_gambar = true; end
if ~exist(folder_keluaran, 'dir'), mkdir(folder_keluaran); end

SEED = 2026;
N    = 2e6;            % bit per titik BER
NH   = 8e6;            % bit informasi per titik Hamming
NBLK = 8;              % Hamming dihitung dalam beberapa potongan (hemat memori)
MINERR = 20;           % titik dengan galat < 20 tidak digambar
Q = @(x) 0.5*erfc(x/sqrt(2));

%% ---------------- 1. Teori BER ----------------
TEORI.bpsk   = @(g) Q(sqrt(2*g));
TEORI.ook    = @(g) Q(sqrt(g));
TEORI.qam16  = @(g) 0.75*Q(sqrt(0.8*g));
TEORI.dbpsk  = @(g) 0.5*exp(-g);
TEORI.bfsknc = @(g) 0.5*exp(-g/2);
TEORI.psk8   = @(g) (2/3)*Q(sqrt(6*g)*sin(pi/8));
ray_bpsk = @(g) 0.5*(1 - sqrt(g./(1+g)));
ray_bfsk = @(g) 0.5*(1 - sqrt(g./(2+g)));

nama_teori = {'BPSK/QPSK','OOK/BFSK koheren','16-QAM','DBPSK','BFSK non-koheren','8-PSK'};
fh_teori   = {TEORI.bpsk, TEORI.ook, TEORI.qam16, TEORI.dbpsk, TEORI.bfsknc, TEORI.psk8};
butuh = zeros(numel(fh_teori), 2);
for i = 1:numel(fh_teori)
    for j = 1:2
        t = 10^(-(2*j+1));      % 1e-3 dan 1e-5
        butuh(i,j) = fzero(@(d) fh_teori{i}(10^(d/10)) - t, [-5 45]);
    end
end
ray_butuh = fzero(@(d) ray_bpsk(10^(d/10)) - 1e-3, [-5 45]);
fid = fopen(fullfile(folder_keluaran, 'eb_n0_butuh.csv'), 'w');
fprintf(fid, 'skema,ber_1e-3_dB,ber_1e-5_dB\n');
for i = 1:numel(nama_teori)
    fprintf(fid, '%s,%.4f,%.4f\n', nama_teori{i}, butuh(i,1), butuh(i,2));
end
fprintf(fid, 'Rayleigh BPSK,%.4f,\n', ray_butuh);
fclose(fid);

%% ---------------- 2. Simulasi digital (AWGN) ----------------
skema = {'BPSK','QPSK','OOK','BFSK koheren','DBPSK','BFSK non-koheren','8-PSK','16-QAM'};
kunci_teori = {'BPSK/QPSK','BPSK/QPSK','OOK/BFSK koheren','OOK/BFSK koheren', ...
               'DBPSK','BFSK non-koheren','8-PSK','16-QAM'};
fsim = {@sim_bpsk, @sim_qpsk, @sim_ook, @sim_bfsk_koheren, @sim_dbpsk, ...
        @sim_bfsk_nonkoheren, @sim_8psk, @sim_16qam};
GRID = 0:14;
awgn = zeros(numel(skema)*numel(GRID), 4);      % [skema gdb ber galat]
fid = fopen(fullfile(folder_keluaran, 'awgn.csv'), 'w');
fprintf(fid, 'skema,eb_n0_dB,ber,galat,bit\n');
baris = 0;
for si = 1:numel(skema)
    for pi_ = 1:numel(GRID)
        setseed(SEED + 1000*(si-1) + (pi_-1));
        [e, nbit] = fsim{si}(10^(GRID(pi_)/10), N);
        fprintf(fid, '%s,%d,%.6e,%d,%d\n', skema{si}, GRID(pi_), e/nbit, e, nbit);
        baris = baris + 1; awgn(baris,:) = [si GRID(pi_) e/nbit e];
    end
    fprintf('AWGN %s selesai\n', skema{si});
end
fclose(fid);

%% ---------------- 3. Rayleigh (BPSK, BFSK koheren) ----------------
RG = 0:3:30;
fid = fopen(fullfile(folder_keluaran, 'rayleigh.csv'), 'w');
fprintf(fid, 'skema,eb_n0_dB,ber,galat\n');
ray = zeros(2*numel(RG), 4);
for pi_ = 1:numel(RG)
    g = 10^(RG(pi_)/10);
    setseed(SEED + 50000 + (pi_-1));
    h = abs(cn(N, 1));
    y = h + randn(N,1)*sqrt(1/(2*g));
    e = sum(y < 0);
    fprintf(fid, 'BPSK,%d,%.6e,%d\n', RG(pi_), e/N, e);
    ray(2*pi_-1,:) = [1 RG(pi_) e/N e];
    setseed(SEED + 60000 + (pi_-1));
    h = abs(cn(N, 1));
    y = h + randn(N,1)*sqrt(1/g);
    e = sum(y < 0);
    fprintf(fid, 'BFSK koheren,%d,%.6e,%d\n', RG(pi_), e/N, e);
    ray(2*pi_,:) = [2 RG(pi_) e/N e];
end
fclose(fid);
disp('Rayleigh selesai');

%% ---------------- 4. Hamming(7,4), keputusan keras ----------------
P  = [1 1 0; 1 0 1; 0 1 1; 1 1 1];
Hm = [P', eye(3)];
pos = zeros(7,1);
for j = 1:7, pos(Hm(1,j)*4 + Hm(2,j)*2 + Hm(3,j)) = j; end
fid = fopen(fullfile(folder_keluaran, 'hamming.csv'), 'w');
fprintf(fid, 'eb_n0_dB,ber_sim,galat,ber_teori_hamming,ber_tanpa_kode\n');
HAM = zeros(11, 5);
for gdb = 0:10
    g = 10^(gdb/10);
    setseed(SEED + 70000 + gdb);
    nblok = NH/4/NBLK; e = 0;
    for c = 1:NBLK
        d = double(rand(nblok,4) > 0.5);
        cw = [d, mod(d*P, 2)];
        r = 2*cw - 1 + randn(nblok,7)*sqrt(1/(2*g*4/7));
        hh = double(r > 0);
        s = mod(hh*Hm', 2);
        k = s(:,1)*4 + s(:,2)*2 + s(:,3);
        nz = find(k > 0);
        lin = sub2ind(size(hh), nz, pos(k(nz)));
        hh(lin) = 1 - hh(lin);
        e = e + sum(sum(hh(:,1:4) ~= d));
    end
    HAM(gdb+1,:) = [gdb e/NH e hamming_teori(g, Hm, pos, Q) Q(sqrt(2*g))];
    fprintf(fid, '%d,%.6e,%d,%.6e,%.6e\n', HAM(gdb+1,:));
end
fclose(fid);
disp('Hamming selesai');
% titik potong dan keuntungan pengodean (teori)
fpot = @(d) hamming_teori(10^(d/10), Hm, pos, Q) - Q(sqrt(2*10^(d/10)));
d_pot = fzero(fpot, [4 9]);
gain = zeros(1,2);
for j = 1:2
    t = 10^(-(j+3));      % 1e-4 dan 1e-5
    gain(j) = fzero(@(d) Q(sqrt(2*10^(d/10))) - t, [3 15]) - ...
              fzero(@(d) hamming_teori(10^(d/10), Hm, pos, Q) - t, [3 15]);
end

%% ---------------- 5. Simulasi analog (f_m = 1) ----------------
fs = 256; L = 256*2000;
tt = (0:L-1)'/fs;
mm = cos(2*pi*tt); qq = sin(2*pi*tt);
kk = [0:L/2-1, -L/2:-1]';
ff = kk*fs/L;
AGRID = 5:2.5:40;
BIDX  = [0 1 2 5];
OFF   = [10*log10(0.49/2.49), 10*log10(1.5), 10*log10(6), 10*log10(37.5)];
analog = zeros(numel(BIDX), numel(AGRID));
KREAL = 8;
for bi = 1:numel(BIDX)
    b = BIDX(bi);
    for gi = 1:numel(AGRID)
        v = zeros(KREAL,1);
        for k = 0:KREAL-1
            setseed(SEED + k);
            if b == 0
                v(k+1) = demodulasi(1 + 0.7*mm + 0i, 2.02, AGRID(gi), false, L, fs, ff, mm, qq);
            else
                v(k+1) = demodulasi(exp(1i*b*qq), 2*(b+1)+0.02, AGRID(gi), true, L, fs, ff, mm, qq);
            end
        end
        analog(bi,gi) = mean(v);
    end
    fprintf('Analog b=%d selesai\n', b);
end
fid = fopen(fullfile(folder_keluaran, 'analog.csv'), 'w');
fprintf(fid, 'gamma_b_dB,AM_mu0.7,FM_beta1,FM_beta2,FM_beta5\n');
for gi = 1:numel(AGRID)
    fprintf(fid, '%.1f,%.3f,%.3f,%.3f,%.3f\n', AGRID(gi), analog(:,gi));
end
fclose(fid);
% ambang praktis: titik terendah (kisi) dengan selisih <= 1 dB dan tetap demikian
ambang = zeros(1,3);
for bi = 2:4
    ok = abs(analog(bi,:) - (AGRID + OFF(bi))) <= 1;
    i0 = find(arrayfun(@(i) all(ok(i:end)), 1:numel(ok)), 1);
    ambang(bi-1) = AGRID(i0);
end

%% ---------------- 6. Ringkasan teks ----------------
fid = fopen(fullfile(folder_keluaran, 'ringkasan.txt'), 'w');
fprintf(fid, 'Eb/N0 yang dibutuhkan (dB): BER 1e-3 | 1e-5\n');
for i = 1:numel(nama_teori)
    fprintf(fid, '  %-18s %6.2f | %6.2f\n', nama_teori{i}, butuh(i,1), butuh(i,2));
end
fprintf(fid, '  Rayleigh BPSK 1e-3: %.2f dB\n\n', ray_butuh);
fprintf(fid, 'Validasi pada Eb/N0 = 8 dB (teori | simulasi | galat)\n');
for si = 1:numel(skema)
    idx = awgn(:,1)==si & awgn(:,2)==8;
    f = fh_teori{strcmp(nama_teori, kunci_teori{si})};
    fprintf(fid, '  %-18s %.3e | %.3e | %d\n', skema{si}, f(10^0.8), awgn(idx,3), awgn(idx,4));
end
i24 = find(RG==24);
fprintf(fid, '\nRayleigh 24 dB: BPSK sim %.3e teori %.3e | BFSK sim %.3e teori %.3e\n', ...
    ray(2*i24-1,3), ray_bpsk(10^2.4), ray(2*i24,3), ray_bfsk(10^2.4));
fprintf(fid, '\nHamming: titik potong teori %.2f dB; keuntungan %.2f dB (1e-4), %.2f dB (1e-5)\n', d_pot, gain(1), gain(2));
fprintf(fid, '\nAmbang FM (kisi 2.5 dB): beta=1: %.1f, beta=2: %.1f, beta=5: %.1f dB\n', ambang);
fclose(fid);
type(fullfile(folder_keluaran, 'ringkasan.txt'));

%% ---------------- 7. Gambar (opsional) ----------------
if buat_gambar
    try
        gambar_matlab(folder_keluaran, awgn, skema, ray, RG, HAM, analog, AGRID, BIDX, OFF, ...
            TEORI, ray_bpsk, ray_bfsk, Hm, pos, Q, MINERR, butuh);
    catch err
        warning('Gambar gagal dibuat: %s (data CSV tetap tersimpan).', err.message);
    end
end
end

% ======================================================================
% Fungsi bantu
% ======================================================================
function setseed(s)
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    rand('twister', s); randn('twister', s);
else
    rng(s, 'twister');
end
end

function z = cn(n, N0)           % derau Gaussian kompleks bervarians N0
z = sqrt(N0/2)*(randn(n,1) + 1i*randn(n,1));
end

% --- digital: Eb = 1, derau kompleks bervarians N0 = 1/g ---------------
function [e, nbit] = sim_bpsk(g, N)
b = rand(N,1) > 0.5;
r = 2*b - 1 + randn(N,1)*sqrt(1/(2*g));
e = sum((r > 0) ~= b); nbit = N;
end

function [e, nbit] = sim_qpsk(g, N)
n = N/2;
b = rand(n,2) > 0.5;
s = (2*b(:,1)-1) + 1i*(2*b(:,2)-1);               % Es = 2 Eb
r = s + cn(n, 1/g);
e = sum((real(r) > 0) ~= b(:,1)) + sum((imag(r) > 0) ~= b(:,2)); nbit = N;
end

function [e, nbit] = sim_ook(g, N)
b = rand(N,1) > 0.5;
r = b*sqrt(2) + randn(N,1)*sqrt(1/(2*g));          % energi rata-rata per bit = 1
e = sum((r > sqrt(2)/2) ~= b); nbit = N;
end

function [e, nbit] = sim_bfsk_koheren(g, N)
b = rand(N,1) > 0.5;
n0 = randn(N,1)*sqrt(1/(2*g)); n1 = randn(N,1)*sqrt(1/(2*g));
r0 = double(b == 0) + n0; r1 = double(b == 1) + n1;
e = sum((r1 > r0) ~= b); nbit = N;
end

function [e, nbit] = sim_bfsk_nonkoheren(g, N)
a = 1 + cn(N, 1/g); bb = cn(N, 1/g);
e = sum(abs(bb) > abs(a)); nbit = N;
end

function [e, nbit] = sim_dbpsk(g, N)
b = double(rand(N,1) > 0.5);
s = [1; cumprod(1 - 2*b)];
r = s + cn(N+1, 1/g);
d = real(r(2:end).*conj(r(1:end-1)));
e = sum((d < 0) ~= (b > 0.5)); nbit = N;
end

function [e, nbit] = sim_8psk(g, N)
n = floor(N/3);
k = floor(8*rand(n,1));                              % indeks fasa 0..7
gray = [0;1;3;2;6;7;5;4];
bits = gray(k+1);
s = sqrt(3)*exp(1i*pi/4*k);                          % Es = 3 Eb
r = s + cn(n, 1/g);
kh = mod(round(angle(r)/(pi/4)), 8);
bh = gray(kh+1);
x = bitxor(bits, bh);
e = sum(bitget(x,1) + bitget(x,2) + bitget(x,3)); nbit = 3*n;
end

function [e, nbit] = sim_16qam(g, N)
n = floor(N/4);
ki = floor(4*rand(n,1)); kq = floor(4*rand(n,1));
a = sqrt(0.4);                                       % Es = 4 Eb
lev = [-3;-1;1;3]*a;
r = lev(ki+1) + 1i*lev(kq+1) + cn(n, 1/g);
gm = [0;1;3;2];                                      % kode Gray per sumbu
dec = @(x) (x > -2*a) + (x > 0) + (x > 2*a);
xi = bitxor(gm(ki+1), gm(dec(real(r))+1));
xq = bitxor(gm(kq+1), gm(dec(imag(r))+1));
e = sum(bitget(xi,1) + bitget(xi,2) + bitget(xq,1) + bitget(xq,2)); nbit = 4*n;
end

% --- Hamming(7,4): BER informasi teori, dekode sindrom keputusan keras ----
function p = hamming_teori(g, Hm, pos, Q)
pc = Q(sqrt(2*g*4/7));
tot = 0;
for idx = 0:127
    e = double(bitget(idx, 1:7))';
    s = mod(Hm*e, 2); k = s(1)*4 + s(2)*2 + s(3);
    d = e;
    if k > 0, d(pos(k)) = 1 - d(pos(k)); end
    w = sum(e);
    tot = tot + sum(d(1:4))*pc^w*(1-pc)^(7-w);
end
p = tot/4;
end

% --- analog --------------------------------------------------------------
function snr = snr_keluaran(y, ff, mm, qq)
Y = fft(y);
Y(abs(ff) > 1.0005 | ff == 0) = 0;
y = real(ifft(Y));
z = 2*mean(y.*mm).*mm + 2*mean(y.*qq).*qq;
snr = 10*log10(mean(z.^2)/mean((y - z).^2));
end

function snr = demodulasi(s, B, G, fm, L, fs, ff, mm, qq)
Pd = mean(abs(s).^2);
r = s + cn(L, Pd/10^(G/10)*fs);
R = fft(r); R(abs(ff) > B/2) = 0; r = ifft(R);
if fm
    d = angle(r.*conj(circshift(r, 1)));             % diskriminator selisih fasa
else
    d = abs(r);                                      % detektor selubung
end
snr = snr_keluaran(d, ff, mm, qq);
end

% ======================================================================
% Gambar (kode MATLAB; ukuran satu kolom, 3,45 inci)
% ======================================================================
function gambar_matlab(folder, awgn, skema, ray, RG, HAM, analog, AGRID, BIDX, OFF, ...
        TEORI, ray_bpsk, ray_bfsk, Hm, pos, Q, MINERR, butuh)
W = 3.45;
warna = [0.12 0.37 0.66; 0.85 0.51 0.17; 0.18 0.55 0.34; 0.75 0.22 0.17; 0.42 0.30 0.58; 0.33 0.33 0.33];
xs = linspace(0, 14, 300);

% --- BER AWGN: BPSK/QPSK, OOK/BFSK, 16-QAM
f = buka_gambar(W, 2.7);
th = {TEORI.bpsk, TEORI.ook, TEORI.qam16}; nt = {'BPSK/QPSK (teori)','OOK/BFSK koheren (teori)','16-QAM (teori)'};
for i = 1:3
    semilogy(xs, arrayfun(@(v) th{i}(10^(v/10)), xs), '-', 'Color', warna(i,:)); hold on;
end
mk = {'o','x','s','^','d'}; sk = {'BPSK','QPSK','OOK','BFSK koheren','16-QAM'}; wr = [1 1 2 2 3];
for i = 1:5
    plot_titik(awgn, find(strcmp(skema, sk{i})), mk{i}, warna(wr(i),:), MINERR);
end
ylim([1e-6 1]); xlim([0 14]); xlabel('E_b/N_0 (dB)'); ylabel('BER'); grid on;
legend([nt, strcat(sk, ' (sim.)')], 'Location', 'southwest');
simpan_gambar(f, folder, 'g_ber_awgn.png');

% --- DBPSK, BFSK non-koheren, 8-PSK
f = buka_gambar(W, 2.5);
th = {TEORI.dbpsk, TEORI.bfsknc, TEORI.psk8, TEORI.bpsk}; nt = {'DBPSK (teori)','BFSK non-koheren (teori)','8-PSK (teori)','BPSK (acuan)'};
for i = 1:4
    semilogy(xs, arrayfun(@(v) th{i}(10^(v/10)), xs), '-', 'Color', warna(i+2-(i>3)*0,:)); hold on;
end
sk = {'DBPSK','BFSK non-koheren','8-PSK'}; mk = {'o','s','d'};
for i = 1:3
    plot_titik(awgn, find(strcmp(skema, sk{i})), mk{i}, warna(i+2,:), MINERR);
end
ylim([1e-6 1]); xlim([0 14]); xlabel('E_b/N_0 (dB)'); ylabel('BER'); grid on;
legend(nt, 'Location', 'southwest');
simpan_gambar(f, folder, 'g_ber_tambahan.png');

% --- SNR keluaran analog
f = buka_gambar(W, 2.6);
nm = {'AM \mu=0,7','FM \beta=1','FM \beta=2','FM \beta=5'};
for i = 1:4
    plot(AGRID, analog(i,:), 'o-', 'Color', warna(i,:)); hold on;
end
for i = 1:4
    plot(AGRID, AGRID + OFF(i), '--', 'Color', warna(i,:));
end
xlim([4 41]); ylim([-10 58]); grid on;
xlabel('\gamma_b = P/(N_0 f_m) (dB)'); ylabel('SNR keluaran (dB)');
legend(nm, 'Location', 'northwest');
simpan_gambar(f, folder, 'g_snr_analog.png');

% --- Rayleigh
xr = linspace(0, 30, 300);
f = buka_gambar(W, 2.6);
semilogy(xr, arrayfun(@(v) TEORI.bpsk(10^(v/10)), xr), '-', 'Color', warna(1,:)); hold on;
semilogy(xr, arrayfun(@(v) ray_bpsk(10^(v/10)), xr), '-', 'Color', warna(4,:));
semilogy(xr, arrayfun(@(v) ray_bfsk(10^(v/10)), xr), '-', 'Color', warna(2,:));
plot_titik_ray(ray(ray(:,1)==1,:), 'o', warna(4,:), MINERR);
plot_titik_ray(ray(ray(:,1)==2,:), 's', warna(2,:), MINERR);
ylim([1e-6 1]); xlim([0 30]); xlabel('E_b/N_0 rata-rata (dB)'); ylabel('BER'); grid on;
legend('BPSK AWGN (teori)','BPSK Rayleigh (teori)','BFSK koheren Rayleigh (teori)', ...
       'BPSK Rayleigh (sim.)','BFSK koheren Rayleigh (sim.)', 'Location', 'southwest');
simpan_gambar(f, folder, 'g_rayleigh.png');

% --- Hamming
xh = linspace(0, 10, 100);
f = buka_gambar(W, 2.5);
semilogy(xh, arrayfun(@(v) Q(sqrt(2*10^(v/10))), xh), '-', 'Color', warna(1,:)); hold on;
semilogy(xh, arrayfun(@(v) hamming_teori(10^(v/10), Hm, pos, Q), xh), '--', 'Color', warna(6,:));
ok = HAM(:,3) >= MINERR;
semilogy(HAM(ok,1), HAM(ok,2), 'o', 'Color', warna(2,:));
ylim([1e-6 0.3]); xlabel('E_b/N_0 (dB)'); ylabel('BER'); grid on;
legend('tanpa kode (teori)','Hamming(7,4) (teori)','Hamming(7,4) (simulasi)', 'Location', 'southwest');
simpan_gambar(f, folder, 'g_hamming.png');

% --- Efisiensi spektral terhadap batas Shannon
f = buka_gambar(W, 2.5);
eta = linspace(0.05, 4, 300);
plot(10*log10((2.^eta - 1)./eta), eta, 'k-'); hold on;
se  = [1/1.35 1/1.85 1/1.35 2/1.35 3/1.35 4/1.35];
ebn = [butuh(2,2) butuh(2,2) butuh(1,2) butuh(1,2) butuh(6,2) butuh(3,2)];
nmn = {'OOK','BFSK','BPSK','QPSK','8-PSK','16-QAM'};
for i = 1:6
    plot(ebn(i), se(i), 'o', 'Color', warna(i,:), 'MarkerFaceColor', warna(i,:));
end
xlim([-2 15]); grid on; xlabel('E_b/N_0 pada BER 10^{-5} (dB)'); ylabel('efisiensi spektral (bit/s/Hz)');
legend(['batas Shannon', nmn], 'Location', 'northwest');
simpan_gambar(f, folder, 'g_efisiensi.png');
end

function f = buka_gambar(W, H)
f = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 W H], ...
           'PaperUnits', 'inches', 'PaperPosition', [0 0 W H], 'PaperSize', [W H]);
set(gca, 'FontSize', 7);
end

function simpan_gambar(f, folder, nama)
print(f, fullfile(folder, nama), '-dpng', '-r300');
close(f);
end

function plot_titik(awgn, si, mk, warna, MINERR)
d = awgn(awgn(:,1) == si & awgn(:,4) >= MINERR, :);
semilogy(d(:,2), d(:,3), mk, 'Color', warna); hold on;
end

function plot_titik_ray(d, mk, warna, MINERR)
d = d(d(:,4) >= MINERR, :);
semilogy(d(:,2), d(:,3), mk, 'Color', warna); hold on;
end
