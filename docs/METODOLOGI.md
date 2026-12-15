# Dokumentasi Metodologi Penelitian

## Judul
Analisis Performa Butterworth, Discrete Wavelet Transform, dan Moving Average sebagai Filter Sinyal Elektrokardiogram (EKG) Portabel.

## Tahap 1 — Evaluasi komparatif pada Host PC (Python)

### Skenario 1A: uji kuantitatif derau terkontrol
- Data sekunder MIT-BIH Arrhythmia Database sebagai sinyal referensi.
- Penambahan noise sintetis: baseline wander, Power Line Interference (PLI) 50 Hz, dan White Gaussian Noise (WGN).
- Variasi SNR input yang tercantum dalam proposal: 5 dB, 10 dB, dan 15 dB.
- Ketiga filter diuji secara terpisah.
- Metrik: Mean Square Error (MSE), Percent Root Square Difference (PRD), Signal-to-Noise Ratio (SNR), dan waktu eksekusi.

### Skenario 1B: validasi morfologi sinyal riil
Proposal menjelaskan penggunaan sinyal mentah dari instrumen medis Holter EKG untuk menguji kesesuaian kontur gelombang P, kompleks QRS, dan gelombang T. Evaluasi meliputi koefisien korelasi (COR) dan inspeksi visual morfologi.

**Catatan penyelarasan:** diagram alir terbaru yang dikirim menyebut 2–3 segmen Wearable EKG dengan noise nyata, sedangkan proposal menyebut data primer Holter EKG. Sumber data dan istilah final perlu dikonfirmasi dengan dosen pembimbing sebelum dianggap final.

## Tahap 2 — Implementasi pada ESP32
Filter dengan keseimbangan performa terbaik dari Tahap 1 dipilih untuk firmware ESP32 pada prototipe EKG portabel. Proposal menyebut AD8232, ADC ADS1115, komunikasi Serial/USB ke dashboard, pengukuran waktu eksekusi on-board, dan verifikasi kesesuaian hasil dengan Python.

## Algoritma yang dibandingkan
1. Butterworth Band-pass orde 4.
2. Discrete Wavelet Transform (DWT) Daubechies 4 (db4) dengan soft-thresholding.
3. Moving Average (MAV) untuk estimasi/pengurangan baseline.

## Catatan implementasi
Filter offline Python tidak otomatis identik dengan filter real-time ESP32. Perlu memperhatikan pemrosesan kausal/non-kausal, kondisi awal, buffering, presisi numerik, dan waktu eksekusi.

## Reproducibility
Setiap eksperimen sebaiknya mencatat ID rekaman dan kanal, rentang segmen, sampling rate, jenis noise, target SNR, parameter filter, metrik, versi kode, dan tanggal eksperimen.

## Privasi dan distribusi data
Jangan commit data Holter/Wearable yang dapat mengidentifikasi subjek, NIM, dokumen persetujuan, kredensial, token, atau dataset pihak ketiga tanpa izin redistribusi. Ikuti ketentuan penggunaan dataset MIT-BIH.
