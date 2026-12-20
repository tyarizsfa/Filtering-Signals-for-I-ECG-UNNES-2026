"""Aplikasi perbandingan filter EKG dengan panel penilaian parameter yang dapat di-scroll.

Tiga metode dijalankan INDEPENDEN pada masukan yang sama dan dapat diaktifkan/
dinonaktifkan melalui kotak centang:
1) Butterworth band-pass
2) DWT db4 dengan soft-thresholding universal
3) Moving Average untuk estimasi dan pengurangan baseline

Metrik referensi penuh (MSE, PRD, SNR, COR) dihitung bila tersedia sinyal referensi
bersih (MIT-BIH + noise sintetis). Untuk Data Holter tanpa referensi bersih, aplikasi
tetap menghitung COR (korelasi hasil filter terhadap sinyal masukan Holter) dan
waktu pemrosesan.
"""
from __future__ import annotations
import os
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
import scipy.signal as sig
import pywt
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

BG = '#F4F7F6'
HEADER = '#2C3E50'
FILTER_ORDER = ['Butterworth', 'DWT db4', 'Moving Average']
FILTER_LABELS = {
    'Butterworth': 'Butterworth Band-pass',
    'DWT db4': 'DWT db4 (Soft-Threshold)',
    'Moving Average': 'Moving Average (Baseline)',
}
FILTER_COLORS = {
    'Butterworth': '#8E44AD',
    'DWT db4': '#16A085',
    'Moving Average': '#D35400',
}


def _enable_hidpi():
    # Gunakan System DPI Aware (1) yang stabil untuk Tcl/Tk 8.6 di Windows.
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


# --------------------------- FILTERS ---------------------------------
def butterworth_filter(x, fs, lowcut=0.5, highcut=40.0, order=4):
    x = np.asarray(x, dtype=float)
    if not 0 < lowcut < highcut < fs / 2:
        raise ValueError(f'Cutoff harus memenuhi 0 < lowcut < highcut < Nyquist ({fs/2:.2f} Hz).')
    sos = sig.butter(order, [lowcut, highcut], btype='bandpass', fs=fs, output='sos')
    # Offline zero-phase filtering; bukan implementasi kausal real-time.
    return sig.sosfiltfilt(sos, x)


def dwt_db4_filter(x, level=4):
    x = np.asarray(x, dtype=float)
    wavelet = pywt.Wavelet('db4')
    max_level = pywt.dwt_max_level(len(x), wavelet.dec_len)
    if max_level < 1:
        raise ValueError('Data terlalu pendek untuk pemfilteran DWT.')
    used_level = min(int(level), max_level)
    coeffs = pywt.wavedec(x, wavelet, mode='symmetric', level=used_level)
    # Estimasi sigma robust dari koefisien detail level tertinggi frekuensi.
    detail_finest = coeffs[-1]
    sigma = np.median(np.abs(detail_finest - np.median(detail_finest))) / 0.67448975
    threshold = sigma * np.sqrt(2.0 * np.log(max(len(x), 2)))
    denoised = [coeffs[0]] + [pywt.threshold(c, threshold, mode='soft') for c in coeffs[1:]]
    y = pywt.waverec(denoised, wavelet, mode='symmetric')
    return y[:len(x)]


def moving_average_baseline_filter(x, fs, window_sec=0.5):
    x = np.asarray(x, dtype=float)
    n = max(3, int(round(float(window_sec) * fs)))
    if n % 2 == 0:
        n += 1
    if n >= len(x):
        raise ValueError('Panjang data harus lebih besar daripada jendela Moving Average.')
    kernel = np.ones(n, dtype=float) / n
    pad = n // 2
    xp = np.pad(x, (pad, pad), mode='reflect')
    baseline = np.convolve(xp, kernel, mode='valid')[:len(x)]
    return x - baseline


def add_synthetic_noise(clean, fs, noise_type, target_snr_db=10.0, seed=42):
    """Tambahkan noise satu per satu dengan daya noise ditentukan oleh target SNR."""
    x = np.asarray(clean, dtype=float)
    rng = np.random.default_rng(seed)
    t = np.arange(len(x)) / fs
    if noise_type == 'Baseline wander':
        raw = np.sin(2 * np.pi * 0.3 * t)
    elif noise_type == 'PLI 50 Hz':
        if 50 >= fs / 2:
            raise ValueError('PLI 50 Hz tidak dapat direpresentasikan: frekuensi sampling harus > 100 Hz.')
        raw = np.sin(2 * np.pi * 50 * t)
    elif noise_type == 'White Gaussian noise':
        raw = rng.normal(0, 1, len(x))
    else:
        raise ValueError('Jenis noise tidak dikenal.')
    px = np.mean((x - np.mean(x)) ** 2)
    pn = np.mean(raw ** 2)
    if px <= 0 or pn <= 0:
        raise ValueError('Sinyal memiliki daya nol; noise tidak dapat ditambahkan.')
    desired_noise_power = px / (10 ** (float(target_snr_db) / 10))
    noise = raw * np.sqrt(desired_noise_power / pn)
    return x + noise


def calculate_correlation(signal_a, signal_b):
    """Hitung koefisien korelasi Pearson (COR) antara dua sinyal."""
    a = np.asarray(signal_a, dtype=float)
    b = np.asarray(signal_b, dtype=float)
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    if n < 2 or np.std(a) <= 0 or np.std(b) <= 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def calculate_metrics(reference, estimate, remove_dc=True):
    """Hitung MSE, PRD, SNR, dan COR (korelasi).

    remove_dc=True: rata-rata (offset DC) dikurangkan dari referensi DAN estimasi
    sebelum metrik dihitung agar perbandingan antar-filter adil (setara PRDN).
    """
    r = np.asarray(reference, dtype=float)
    y = np.asarray(estimate, dtype=float)
    n = min(len(r), len(y))
    r = r[:n]
    y = y[:n]
    if remove_dc:
        r = r - np.mean(r)
        y = y - np.mean(y)
    err = r - y
    sum_err2 = float(np.sum(err ** 2))
    sum_ref2 = float(np.sum(r ** 2))
    mse = float(np.mean(err ** 2))
    prd = float(np.sqrt(sum_err2 / sum_ref2) * 100) if sum_ref2 > 0 else np.nan
    snr = float(10 * np.log10(sum_ref2 / sum_err2)) if sum_err2 > 0 and sum_ref2 > 0 else np.inf
    corr = calculate_correlation(r, y)
    return {'MSE': mse, 'PRD (%)': prd, 'SNR (dB)': snr, 'Korelasi': corr}


# --------------------------- GUI --------------------------------------
class ECGFilterApp:
    def __init__(self, root):
        self.root = root
        root.title('I-ECG | Pengujian Perbandingan Filter EKG - UNNES')

        self._dpi = max(100, int(round(self.root.winfo_fpixels('1i'))))
        self._ui_scale = self._dpi / 96.0
        matplotlib.rcParams['figure.dpi'] = self._dpi
        matplotlib.rcParams['font.family'] = 'sans-serif'
        matplotlib.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
        matplotlib.rcParams['axes.unicode_minus'] = False

        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w = min(int(1340 * self._ui_scale), max(800, sw - 60))
        h = min(int(850 * self._ui_scale), max(560, sh - 80))
        root.geometry(f'{w}x{h}')
        root.minsize(min(int(920 * self._ui_scale), max(640, sw - 60)),
                     min(int(580 * self._ui_scale), max(480, sh - 80)))
        root.configure(bg=BG)

        self.reference = None
        self.input_signal = None
        self.results = {}
        self.metrics = {}
        self.source_name = '-'
        self._last_noisy = None
        self._last_reference = None
        self._last_mode = ''
        self._last_fs = 360.0
        self._last_ma = 1.0
        self._last_sb_width = None
        self._last_sb_bbox = None

        self._build_ui()

    def _build_ui(self):
        s = self._ui_scale
        header = tk.Frame(self.root, bg=HEADER, height=int(44 * s))
        header.pack(fill='x')
        header.pack_propagate(False)
        tk.Label(
            header, text='I-ECG: ANALISIS PERFORMA FILTER SINYAL EKG',
            bg=HEADER, fg='white', font=('Segoe UI', 12, 'bold')
        ).pack(side='left', padx=16, pady=8)
        tk.Label(
            header, text='UNNES 2026', bg=HEADER, fg='#D5D8DC',
            font=('Segoe UI', 9, 'bold')
        ).pack(side='right', padx=16)

        controls = ttk.LabelFrame(self.root, text='Pengaturan Pengujian', padding=8)
        controls.pack(fill='x', padx=10, pady=(8, 4))
        self.fs_var = tk.StringVar(value='360')
        self.noise_var = tk.StringVar(value='Baseline wander')
        self.snr_var = tk.StringVar(value='10')
        self.ma_var = tk.StringVar(value='1.0')
        self.mode_var = tk.StringVar(value='MIT-BIH + noise sintetis')
        self.remove_dc_var = tk.BooleanVar(value=True)
        self.view_start_var = tk.StringVar(value='0')
        self.view_duration_var = tk.StringVar(value='5')

        ttk.Label(controls, text='Mode data').grid(row=0, column=0, sticky='w', padx=4, pady=3)
        ttk.Combobox(
            controls, textvariable=self.mode_var, state='readonly', width=26,
            values=['MIT-BIH asli (tanpa noise)', 'MIT-BIH + noise sintetis', 'Data Holter']
        ).grid(row=0, column=1, padx=4)
        ttk.Label(controls, text='Sampling rate (Hz)').grid(row=0, column=2, sticky='w', padx=4)
        ttk.Entry(controls, textvariable=self.fs_var, width=8).grid(row=0, column=3, padx=4)
        ttk.Label(controls, text='Jenis noise').grid(row=0, column=4, sticky='w', padx=4)
        ttk.Combobox(
            controls, textvariable=self.noise_var, state='readonly', width=21,
            values=['Baseline wander', 'PLI 50 Hz', 'White Gaussian noise']
        ).grid(row=0, column=5, padx=4)

        ttk.Label(controls, text='Target SNR noise (dB)').grid(row=1, column=0, sticky='w', padx=4, pady=3)
        ttk.Entry(controls, textvariable=self.snr_var, width=8).grid(row=1, column=1, sticky='w', padx=4)
        ttk.Label(controls, text='Jendela MA (detik)').grid(row=1, column=2, sticky='w', padx=4)
        ttk.Entry(controls, textvariable=self.ma_var, width=8).grid(row=1, column=3, sticky='w', padx=4)
        ttk.Button(controls, text='Muat data MIT-BIH', command=self.load_reference).grid(row=1, column=4, padx=4)
        ttk.Button(controls, text='Muat data Holter', command=self.load_prototype).grid(row=1, column=5, padx=4)
        ttk.Button(controls, text='Jalankan perbandingan', command=self.run_comparison).grid(
            row=0, column=6, rowspan=2, padx=10, ipadx=8, ipady=8
        )

        ttk.Checkbutton(
            controls, text='Hilangkan offset DC sebelum menghitung metrik (disarankan)',
            variable=self.remove_dc_var, command=self.on_dc_toggle
        ).grid(row=2, column=0, columnspan=6, sticky='w', padx=4, pady=(4, 0))

        view_controls = ttk.LabelFrame(self.root, text='Pengaturan Tampilan Grafik (tidak mengubah hasil filter)', padding=6)
        view_controls.pack(fill='x', padx=10, pady=(0, 4))
        ttk.Label(view_controls, text='Mulai detik ke-').pack(side='left', padx=(4, 2))
        ttk.Entry(view_controls, textvariable=self.view_start_var, width=8).pack(side='left', padx=3)
        ttk.Label(view_controls, text='Durasi (detik)').pack(side='left', padx=(12, 2))
        ttk.Entry(view_controls, textvariable=self.view_duration_var, width=8).pack(side='left', padx=3)
        ttk.Button(view_controls, text='Terapkan zoom', command=self.redraw_current).pack(side='left', padx=8)
        ttk.Button(view_controls, text='Tampilkan seluruh data', command=self.show_all_data).pack(side='left', padx=3)
        ttk.Label(view_controls, text='Contoh: mulai 5, durasi 5 = tampilkan detik 5–10').pack(side='left', padx=12)

        self.info = tk.StringVar(value='Belum ada data. Muat data MIT-BIH atau data Holter terlebih dahulu.')
        tk.Label(self.root, textvariable=self.info, bg=BG, fg='#34495E', anchor='w', font=('Segoe UI', 9)).pack(fill='x', padx=14)

        # ------------------- AREA UTAMA: GRAFIK (KIRI) + BAR SAMPING SCROLLABLE (KANAN) -------------------
        main_area = ttk.Frame(self.root)
        main_area.pack(fill='both', expand=True, padx=10, pady=(4, 8))

        sidebar_w = int(370 * s)
        sidebar_outer = ttk.Frame(main_area, width=sidebar_w)
        sidebar_outer.pack(side='right', fill='y', padx=(8, 0))
        sidebar_outer.pack_propagate(False)

        self.sb_canvas = tk.Canvas(sidebar_outer, bg=BG, highlightthickness=0)
        sb_scroll = ttk.Scrollbar(sidebar_outer, orient='vertical', command=self.sb_canvas.yview)
        self.sb_canvas.configure(yscrollcommand=sb_scroll.set)
        sb_scroll.pack(side='right', fill='y')
        self.sb_canvas.pack(side='left', fill='both', expand=True)

        self.sidebar = ttk.Frame(self.sb_canvas)
        self._sb_win = self.sb_canvas.create_window((0, 0), window=self.sidebar, anchor='nw')

        self.sidebar.bind('<Configure>', self._on_sidebar_configure)
        self.sb_canvas.bind('<Configure>', self._on_sb_canvas_configure)

        def _on_sb_wheel(event):
            if self.sb_canvas.yview() == (0.0, 1.0):
                return
            step = -1 if event.delta > 0 else 1
            self.sb_canvas.yview_scroll(step, 'units')

        sidebar_outer.bind('<Enter>', lambda e: self.sb_canvas.bind_all('<MouseWheel>', _on_sb_wheel))
        sidebar_outer.bind('<Leave>', lambda e: self.sb_canvas.unbind_all('<MouseWheel>'))

        # 1. Kotak centang pemilihan 3 filter
        filter_box = ttk.LabelFrame(self.sidebar, text='Pilihan Filter (Kotak Centang)', padding=8)
        filter_box.pack(fill='x', pady=(0, 6), padx=(0, 4))
        self.filter_vars = {}
        for name in FILTER_ORDER:
            var = tk.BooleanVar(value=True)
            self.filter_vars[name] = var
            ttk.Checkbutton(
                filter_box,
                text=FILTER_LABELS[name],
                variable=var,
                command=self.on_filter_toggle
            ).pack(anchor='w', pady=2)

        # 2. Panel penilaian parameter + ringkasan filter terbaik
        param_box = ttk.LabelFrame(self.sidebar, text='Penilaian Parameter Filter', padding=8)
        param_box.pack(fill='x', pady=(0, 6), padx=(0, 4))

        self.metrics_container = ttk.Frame(param_box)
        self.metrics_container.pack(fill='x')

        self.summary_var = tk.StringVar(value='Jalankan perbandingan untuk melihat penilaian parameter.')
        tk.Label(
            param_box, textvariable=self.summary_var, justify='left',
            wraplength=int(315 * s), fg='#7F6000', bg='#FEF9E7',
            relief='groove', padx=8, pady=6, font=('Segoe UI', 8)
        ).pack(fill='x', pady=(8, 0))

        # 3. Panel ekspor
        export_box = ttk.LabelFrame(self.sidebar, text='Ekspor Hasil', padding=8)
        export_box.pack(fill='x', pady=(0, 4), padx=(0, 4))
        ttk.Button(export_box, text='Ekspor hasil Excel / CSV', command=self.export_results).pack(fill='x', pady=2)
        ttk.Label(export_box, text='Filter untuk modul ekspor:').pack(anchor='w', pady=(4, 2))
        self.best_var = tk.StringVar(value='Butterworth')
        ttk.Combobox(
            export_box, textvariable=self.best_var, state='readonly', values=FILTER_ORDER
        ).pack(fill='x', pady=(0, 4))
        ttk.Button(export_box, text='Ekspor modul filter terpilih', command=self.export_filter_module).pack(fill='x', pady=2)

        # Area grafik sinyal EKG (kiri)
        plot_frame = ttk.Frame(main_area)
        plot_frame.pack(side='left', fill='both', expand=True)
        self.fig = Figure(figsize=(7.5, 5.0), dpi=self._dpi, facecolor='white')
        self.axes = self.fig.subplots(4, 1, sharex=True)
        self.fig.subplots_adjust(hspace=0.68, left=0.09, right=0.98, top=0.85, bottom=0.12)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        self._update_metrics_panel()

    def _on_sb_canvas_configure(self, event):
        if event.width != self._last_sb_width:
            self._last_sb_width = event.width
            self.sb_canvas.itemconfig(self._sb_win, width=event.width)

    def _on_sidebar_configure(self, _event=None):
        self._refresh_sidebar_scroll()

    def _refresh_sidebar_scroll(self):
        bbox = self.sb_canvas.bbox('all')
        if bbox and bbox != self._last_sb_bbox:
            self._last_sb_bbox = bbox
            self.sb_canvas.configure(scrollregion=bbox)

    def _get_active_filters(self):
        return [name for name in FILTER_ORDER if self.filter_vars[name].get()]

    def _compute_single_filter(self, name, noisy, fs, ma, reference):
        if name == 'Butterworth':
            fn = lambda: butterworth_filter(noisy, fs)
        elif name == 'DWT db4':
            fn = lambda: dwt_db4_filter(noisy, level=4)
        elif name == 'Moving Average':
            fn = lambda: moving_average_baseline_filter(noisy, fs, ma)
        else:
            raise ValueError(f'Filter tidak dikenal: {name}')

        t0 = time.perf_counter()
        y = fn()
        elapsed = (time.perf_counter() - t0) * 1000
        self.results[name] = y
        if reference is not None:
            self.metrics[name] = calculate_metrics(reference, y, self.remove_dc_var.get())
        else:
            # Tanpa referensi bersih (Data Holter / MIT-BIH asli): hitung COR terhadap sinyal masukan.
            self.metrics[name] = {'Korelasi': calculate_correlation(noisy, y)}
        self.metrics[name]['Waktu (ms)'] = elapsed

    def on_filter_toggle(self):
        """Perbarui grafik dan panel parameter saat kotak centang filter diubah."""
        if self._last_noisy is None:
            self._update_metrics_panel()
            return
        try:
            for name in self._get_active_filters():
                if name not in self.results:
                    self._compute_single_filter(
                        name, self._last_noisy, self._last_fs, self._last_ma, self._last_reference
                    )
            self._draw(self._last_noisy, self._last_fs)
            self._update_metrics_panel()
        except Exception as e:
            messagebox.showerror('Gagal memperbarui filter', str(e))

    def on_dc_toggle(self):
        """Hitung ulang metrik dari hasil filter yang sudah ada (tanpa memfilter ulang)."""
        if self._last_reference is not None:
            for name, y in self.results.items():
                waktu = self.metrics.get(name, {}).get('Waktu (ms)')
                m = calculate_metrics(self._last_reference, y, self.remove_dc_var.get())
                if waktu is not None:
                    m['Waktu (ms)'] = waktu
                self.metrics[name] = m
        self._update_metrics_panel()

    def _update_metrics_panel(self):
        for w in self.metrics_container.winfo_children():
            w.destroy()

        active = self._get_active_filters()
        if not active:
            ttk.Label(
                self.metrics_container,
                text='Tidak ada filter yang dicentang.\nCentang minimal 1 filter di atas.',
                foreground='#C0392B', justify='center'
            ).pack(pady=16)
            self.summary_var.set('Semua filter dinonaktifkan; hanya sinyal masukan yang ditampilkan.')
            self.root.after_idle(self._refresh_sidebar_scroll)
            return

        cor_label = 'COR:' if self._last_reference is not None else 'COR (Raw):'

        for name in active:
            card = tk.LabelFrame(
                self.metrics_container,
                text=f' {name} ',
                fg=FILTER_COLORS[name],
                bg='white',
                font=('Segoe UI', 9, 'bold'),
                padx=8, pady=4
            )
            card.pack(fill='x', pady=3)
            card.columnconfigure(1, weight=1)
            card.columnconfigure(3, weight=1)

            m = self.metrics.get(name)
            if m is None:
                mse_s = prd_s = snr_s = corr_s = time_s = '-'
            else:
                mse_s = f"{m['MSE']:.6g}" if 'MSE' in m else '-'
                prd_s = f"{m['PRD (%)']:.3f}%" if 'PRD (%)' in m else '-'
                snr_s = f"{m['SNR (dB)']:.3f} dB" if 'SNR (dB)' in m else '-'
                corr_val = m.get('Korelasi', np.nan)
                corr_s = f"{corr_val:.5f}" if 'Korelasi' in m and np.isfinite(corr_val) else '-'
                time_s = f"{m['Waktu (ms)']:.3f} ms" if 'Waktu (ms)' in m else '-'

            items = [
                ('MSE:', mse_s, 0, 0),
                ('PRD:', prd_s, 0, 2),
                ('SNR:', snr_s, 1, 0),
                (cor_label, corr_s, 1, 2),
                ('Waktu:', time_s, 2, 0),
            ]
            for label_txt, val_txt, r, c in items:
                tk.Label(card, text=label_txt, bg='white', fg='#5D6D7E', font=('Segoe UI', 8)).grid(
                    row=r, column=c, sticky='w', padx=(0, 3), pady=1
                )
                tk.Label(card, text=val_txt, bg='white', fg='#1C2833', font=('Segoe UI', 8, 'bold')).grid(
                    row=r, column=c + 1, sticky='w', padx=(0, 8), pady=1
                )

        if self._last_noisy is None:
            self.summary_var.set('Muat data dan klik "Jalankan perbandingan" untuk menilai parameter.')
        elif self._last_reference is None:
            valid_cor = [
                n for n in active
                if n in self.metrics and np.isfinite(self.metrics[n].get('Korelasi', np.nan))
            ]
            valid_t = [n for n in active if n in self.metrics and 'Waktu (ms)' in self.metrics[n]]
            header_txt = (
                'Mode Data Holter (tanpa referensi bersih):'
                if self._last_mode == 'Data Holter'
                else 'Mode MIT-BIH asli (tanpa penambahan noise):'
            )
            lines = [
                header_txt,
                'MSE/PRD/SNR dinonaktifkan; COR dihitung terhadap sinyal masukan.',
            ]
            if valid_cor:
                best_cor = max(valid_cor, key=lambda n: self.metrics[n]['Korelasi'])
                lines.append(f'• COR tertinggi: {best_cor} ({self.metrics[best_cor]["Korelasi"]:.5f})')
            if valid_t:
                fastest = min(valid_t, key=lambda n: self.metrics[n]['Waktu (ms)'])
                lines.append(f'• Tercepat: {fastest} ({self.metrics[fastest]["Waktu (ms)"]:.3f} ms)')
            self.summary_var.set('\n'.join(lines))
        else:
            valid = [n for n in active if n in self.metrics and 'SNR (dB)' in self.metrics[n]]
            if valid:
                best_snr = max(valid, key=lambda n: self.metrics[n]['SNR (dB)'])
                best_mse = min(valid, key=lambda n: self.metrics[n]['MSE'])
                best_prd = min(valid, key=lambda n: self.metrics[n]['PRD (%)'])
                best_corr = max(valid, key=lambda n: self.metrics[n]['Korelasi'])
                fastest = min(valid, key=lambda n: self.metrics[n]['Waktu (ms)'])
                self.summary_var.set(
                    f'Filter Terbaik (dari {len(valid)} filter aktif):\n'
                    f'• SNR tertinggi: {best_snr} ({self.metrics[best_snr]["SNR (dB)"]:.3f} dB)\n'
                    f'• MSE terendah: {best_mse} ({self.metrics[best_mse]["MSE"]:.5g})\n'
                    f'• PRD terendah: {best_prd} ({self.metrics[best_prd]["PRD (%)"]:.3f}%)\n'
                    f'• COR tertinggi: {best_corr} ({self.metrics[best_corr]["Korelasi"]:.5f})\n'
                    f'• Tercepat: {fastest} ({self.metrics[fastest]["Waktu (ms)"]:.3f} ms)'
                )

        self.root.after_idle(self._refresh_sidebar_scroll)

    def _read_signal(self, path):
        ext = os.path.splitext(path)[1].lower()
        df = pd.read_excel(path) if ext in ('.xlsx', '.xls') else pd.read_csv(path)
        numeric = df.select_dtypes(include=[np.number])
        if numeric.empty:
            raise ValueError('Tidak ditemukan kolom numerik pada file.')
        col = next(
            (c for c in numeric.columns if any(k in str(c).lower() for k in ('ecg', 'ekg', 'signal', 'sinyal', 'raw', 'mv'))),
            numeric.columns[-1]
        )
        x = numeric[col].dropna().to_numpy(dtype=float)
        if len(x) < 100:
            raise ValueError('Data terlalu pendek; minimal 100 sampel.')
        if not np.all(np.isfinite(x)):
            raise ValueError('Sinyal mengandung nilai tidak valid.')
        return x, str(col)

    def load_reference(self):
        p = filedialog.askopenfilename(filetypes=[('Data CSV/Excel', '*.csv *.xlsx *.xls')])
        if not p:
            return
        try:
            x, col = self._read_signal(p)
            self.reference = x
            self.input_signal = None
            self.source_name = os.path.basename(p)
            self.info.set(f'Data MIT-BIH dimuat: {self.source_name} | kolom {col} | {len(x)} sampel. Noise akan ditambahkan saat pengujian.')
            self.mode_var.set('MIT-BIH + noise sintetis')
        except Exception as e:
            messagebox.showerror('Gagal memuat data', str(e))

    def load_prototype(self):
        p = filedialog.askopenfilename(filetypes=[('Data CSV/Excel', '*.csv *.xlsx *.xls')])
        if not p:
            return
        try:
            x, col = self._read_signal(p)
            self.input_signal = x
            self.reference = None
            self.source_name = os.path.basename(p)
            self.info.set(f'Data Holter dimuat: {self.source_name} | kolom {col} | {len(x)} sampel. Pengujian menghitung COR (vs sinyal Holter) & Waktu.')
            self.mode_var.set('Data Holter')
        except Exception as e:
            messagebox.showerror('Gagal memuat data', str(e))

    def run_comparison(self):
        try:
            fs = float(self.fs_var.get())
            snr = float(self.snr_var.get())
            ma = float(self.ma_var.get())
            if fs <= 0 or ma <= 0:
                raise ValueError('Sampling rate dan jendela MA harus lebih besar dari nol.')

            mode = self.mode_var.get()
            if mode.startswith('MIT-BIH'):
                if self.reference is None:
                    raise ValueError('Muat data MIT-BIH terlebih dahulu.')
                clean = self.reference.copy()
                if '+ noise sintetis' in mode:
                    noisy = add_synthetic_noise(clean, fs, self.noise_var.get(), snr)
                    reference = clean
                    test_description = f'{self.noise_var.get()} | target SNR {snr:g} dB'
                else:
                    noisy = clean.copy()
                    reference = None
                    test_description = 'MIT-BIH asli tanpa penambahan noise'
            else:
                if self.input_signal is None:
                    raise ValueError('Muat data Holter terlebih dahulu.')
                noisy = self.input_signal.copy()
                reference = None
                test_description = 'Data Holter (COR vs sinyal masukan)'

            self._last_noisy = noisy
            self._last_reference = reference
            self._last_mode = mode
            self._last_fs = fs
            self._last_ma = ma
            self.results = {}
            self.metrics = {}

            active = self._get_active_filters()
            for name in active:
                self._compute_single_filter(name, noisy, fs, ma, reference)

            self._draw(noisy, fs)
            self._update_metrics_panel()
            self.info.set(
                f'Pengujian selesai | {self.source_name} | Fs={fs:g} Hz | {len(noisy)} sampel | '
                f'{test_description} | Filter aktif: {len(active)}/3 | '
                f'Offset DC metrik: {"dihilangkan" if self.remove_dc_var.get() else "dipertahankan"}.'
            )
        except Exception as e:
            messagebox.showerror('Pengujian gagal', str(e))

    def redraw_current(self):
        if self._last_noisy is None:
            messagebox.showinfo('Belum ada hasil', 'Muat data dan jalankan perbandingan terlebih dahulu.')
            return
        try:
            fs = float(self.fs_var.get())
            self._draw(self._last_noisy, fs)
        except Exception as e:
            messagebox.showerror('Pengaturan tampilan tidak valid', str(e))

    def show_all_data(self):
        self.view_start_var.set('0')
        self.view_duration_var.set('0')
        self.redraw_current()

    def _draw(self, noisy, fs):
        self._last_noisy = np.asarray(noisy)
        total_samples = len(noisy)
        try:
            start_sec = float(self.view_start_var.get())
            duration_sec = float(self.view_duration_var.get())
        except ValueError:
            raise ValueError('Waktu mulai dan durasi grafik harus berupa angka.')
        if start_sec < 0 or duration_sec < 0:
            raise ValueError('Waktu mulai dan durasi tidak boleh negatif.')

        start = min(int(round(start_sec * fs)), total_samples - 1)
        if duration_sec == 0:
            end = total_samples
        else:
            end = min(total_samples, start + max(1, int(round(duration_sec * fs))))
        if end <= start:
            raise ValueError('Rentang waktu tampilan tidak memiliki sampel.')

        idx = np.arange(start, end)
        x = idx / fs

        active = [name for name in self._get_active_filters() if name in self.results]
        n_plots = 1 + len(active)

        self.fig.clf()
        axes = self.fig.subplots(n_plots, 1, sharex=True, squeeze=False)[:, 0]

        axes[0].plot(x, noisy[start:end], lw=.9, color='#7F8C8D')
        axes[0].set_title('Sinyal masukan (noisy / raw)', fontsize=9.5, pad=4)

        for ax, name in zip(axes[1:], active):
            y = self.results[name]
            ax.plot(x, y[start:end], lw=.9, color=FILTER_COLORS[name])
            ax.set_title(f'Hasil {name}', fontsize=9.5, pad=4)

        for ax in axes:
            ax.grid(True, alpha=.25)
            ax.set_ylabel('Amplitudo', fontsize=8.5)
            ax.tick_params(labelsize=8.5)
            ax.set_xlim(x[0], x[-1] if len(x) > 1 else x[0] + 1 / fs)

        axes[-1].set_xlabel('Waktu (detik)', fontsize=9, labelpad=4)
        self.fig.suptitle(
            f'Tampilan {x[0]:.2f}–{x[-1]:.2f} detik dari {total_samples/fs:.2f} detik data',
            y=0.975, va='top', fontsize=10, fontweight='bold'
        )
        hspace = 0.48 if n_plots <= 2 else 0.68
        self.fig.subplots_adjust(hspace=hspace, left=0.09, right=0.98, top=0.85, bottom=0.12)
        self.canvas.draw_idle()

    def _rounded_metrics(self, m):
        """Bulatkan angka hasil metrik agar konsisten dengan panel penilaian parameter."""
        out = {}
        if 'MSE' in m:
            v = m['MSE']
            out['MSE'] = float(f'{v:.6g}') if np.isfinite(v) else v
        if 'PRD (%)' in m:
            v = m['PRD (%)']
            out['PRD (%)'] = round(float(v), 3) if np.isfinite(v) else v
        if 'SNR (dB)' in m:
            v = m['SNR (dB)']
            out['SNR (dB)'] = round(float(v), 3) if np.isfinite(v) else v
        if 'Korelasi' in m:
            v = m['Korelasi']
            out['Korelasi'] = round(float(v), 5) if np.isfinite(v) else v
        if 'Waktu (ms)' in m:
            v = m['Waktu (ms)']
            out['Waktu (ms)'] = round(float(v), 3) if np.isfinite(v) else v
        return out

    def export_results(self):
        active = [n for n in self._get_active_filters() if n in self.metrics]
        if not active:
            messagebox.showwarning('Belum ada hasil', 'Jalankan perbandingan dan pilih minimal 1 filter terlebih dahulu.')
            return
        p = filedialog.asksaveasfilename(
            defaultextension='.xlsx',
            filetypes=[
                ('Excel Workbook (*.xlsx)', '*.xlsx'),
                ('CSV (*.csv)', '*.csv'),
            ],
            initialfile='hasil_perbandingan_filter.xlsx'
        )
        if not p:
            return

        rows = [{'Metode': name, **self._rounded_metrics(self.metrics[name])} for name in active]
        df = pd.DataFrame(rows)

        if p.lower().endswith('.xlsx'):
            try:
                from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

                with pd.ExcelWriter(p, engine='openpyxl') as writer:
                    df.to_excel(writer, index=False, sheet_name='Perbandingan Filter')
                    ws = writer.sheets['Perbandingan Filter']

                    thin = Side(style='thin', color='D0D7DE')
                    border = Border(left=thin, right=thin, top=thin, bottom=thin)
                    header_fill = PatternFill(start_color='2C3E50', end_color='2C3E50', fill_type='solid')
                    header_font = Font(name='Segoe UI', size=10, bold=True, color='FFFFFF')
                    body_font = Font(name='Segoe UI', size=10)
                    num_formats = {
                        'PRD (%)': '0.000',
                        'SNR (dB)': '0.000',
                        'Korelasi': '0.00000',
                        'Waktu (ms)': '0.000',
                    }

                    headers = [cell.value for cell in ws[1]]
                    for col_idx, col_name in enumerate(headers, start=1):
                        hcell = ws.cell(row=1, column=col_idx)
                        hcell.fill = header_fill
                        hcell.font = header_font
                        hcell.alignment = Alignment(horizontal='center', vertical='center')
                        hcell.border = border

                        max_len = len(str(col_name))
                        for row_idx in range(2, ws.max_row + 1):
                            cell = ws.cell(row=row_idx, column=col_idx)
                            cell.font = body_font
                            cell.border = border
                            if col_idx == 1:
                                cell.alignment = Alignment(horizontal='left', vertical='center')
                            else:
                                cell.alignment = Alignment(horizontal='right', vertical='center')
                                if col_name in num_formats:
                                    cell.number_format = num_formats[col_name]
                            max_len = max(max_len, len(str(cell.value or '')))

                        col_letter = ws.cell(row=1, column=col_idx).column_letter
                        ws.column_dimensions[col_letter].width = max(max_len + 5, 14)

                    ws.row_dimensions[1].height = 24
                    for row_idx in range(2, ws.max_row + 1):
                        ws.row_dimensions[row_idx].height = 20
            except ImportError:
                messagebox.showerror(
                    'Butuh openpyxl',
                    'Library openpyxl belum terpasang untuk format .xlsx.\n'
                    'Silakan pilih tipe file CSV atau jalankan: pip install openpyxl'
                )
                return
        else:
            df.to_csv(p, index=False)

        messagebox.showinfo('Berhasil', f'Hasil perbandingan rapi disimpan ke:\n{p}')

    def export_filter_module(self):
        if self._last_noisy is None:
            messagebox.showwarning('Belum ada hasil', 'Jalankan perbandingan terlebih dahulu.')
            return
        name = self.best_var.get()
        p = filedialog.asksaveasfilename(
            defaultextension='.py', filetypes=[('Python', '*.py')], initialfile='selected_ecg_filter.py'
        )
        if not p:
            return
        code = '''"""Modul filter EKG terpilih; dibuat dari aplikasi pengujian skripsi.

Pemakaian: from selected_ecg_filter import filter_ecg
            y = filter_ecg(ecg, fs)
"""
import numpy as np
import scipy.signal as sig
import pywt

def filter_ecg(ecg, fs, **kwargs):
    x = np.asarray(ecg, dtype=float)
'''
        if name == 'Butterworth':
            code += '''    lowcut = kwargs.get("lowcut", 0.5)
    highcut = kwargs.get("highcut", 40.0)
    order = kwargs.get("order", 4)
    if not 0 < lowcut < highcut < fs/2: raise ValueError("Cutoff tidak valid terhadap Nyquist")
    sos = sig.butter(order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    return sig.sosfiltfilt(sos, x)
'''
        elif name == 'DWT db4':
            code += '''    level = int(kwargs.get("level", 4))
    w = pywt.Wavelet("db4")
    lev = min(level, pywt.dwt_max_level(len(x), w.dec_len))
    if lev < 1: raise ValueError("Data terlalu pendek untuk DWT")
    c = pywt.wavedec(x, w, mode="symmetric", level=lev)
    d = c[-1]; sigma = np.median(np.abs(d-np.median(d))) / 0.67448975
    th = sigma * np.sqrt(2*np.log(max(len(x), 2)))
    z = [c[0]] + [pywt.threshold(v, th, mode="soft") for v in c[1:]]
    return pywt.waverec(z, w, mode="symmetric")[:len(x)]
'''
        else:
            code += '''    window_sec = float(kwargs.get("window_sec", 1.0))
    n = max(3, int(round(window_sec*fs)))
    if n % 2 == 0: n += 1
    if n >= len(x): raise ValueError("Data terlalu pendek untuk jendela MA")
    kernel = np.ones(n)/n; pad = n//2
    baseline = np.convolve(np.pad(x, (pad,pad), mode="reflect"), kernel, mode="valid")[:len(x)]
    return x-baseline
'''
        with open(p, 'w', encoding='utf-8') as f:
            f.write(code)
        messagebox.showinfo('Modul diekspor', f'Modul {name} disimpan ke:\n{p}\n\nTemanmu dapat mengimpor fungsi filter_ecg(ecg, fs).')


if __name__ == '__main__':
    _enable_hidpi()
    root = tk.Tk()
    app = ECGFilterApp(root)
    root.mainloop()