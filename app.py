"""
Aplikasi Web Interaktif Streamlit untuk Proyek Kriptografi:
Konstruksi S-Box 8-Bit (Memetic Genetic Algorithm) & Enkripsi/Dekripsi Citra
Menggunakan AES-128 Modifikasi (ECB, CBC, CTR, OFB).
"""

import io
import json
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from aes_modified import ModifiedAES
from image_crypto import ImageCrypto
from sbox_evaluator import AES_SBOX, SBoxEvaluator
from sbox_generator import GeneticSBoxGenerator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ANALYSIS_TXT_PATH = os.path.join(RESULTS_DIR, "sbox_analysis.txt")
SAMPLE_IMAGE_PATH = os.path.join(IMAGES_DIR, "input.png")
PDF_REPORT_PATH = os.path.join(
    RESULTS_DIR, "Laporan Proyek Kriptografi - Ali Alatas (2404130168).pdf"
)

ALL_MODES = ["ECB", "CBC", "CTR", "OFB"]

st.set_page_config(
    page_title="Cryptography-Streamlit | S-Box GA & AES-128",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
        color: #ffffff;
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
      }
      .hero-box h1 {
        color: #ffffff;
        font-size: 1.65rem;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
      }
      .hero-box p {
        color: #cbd5e1;
        margin: 0;
        font-size: 0.95rem;
      }
      .hero-meta {
        margin-top: 0.65rem;
        font-size: 0.85rem;
        color: #bae6fd;
        font-weight: 600;
      }
      .metric-note {
        font-size: 0.82rem;
        color: #475569;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def parse_sbox_from_report(path):
    """Baca tabel Custom S-Box 16x16 heksadesimal dari results/sbox_analysis.txt."""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    marker_idx = next(i for i, line in enumerate(lines) if "CUSTOM S-BOX (16x16):" in line)
    sbox = []
    for line in lines[marker_idx + 3: marker_idx + 19]:
        _, vals = line.split("|")
        sbox.extend(int(tok, 16) for tok in vals.split())
    if len(sbox) != 256 or sorted(sbox) != list(range(256)):
        raise ValueError("S-Box pada file laporan bukan permutasi bijektif 0..255")
    return sbox


@st.cache_data(show_spinner=False)
def load_default_sbox():
    """Muat S-Box hasil Memetic GA (precomputed) dari laporan proyek."""
    if os.path.exists(ANALYSIS_TXT_PATH):
        try:
            return parse_sbox_from_report(ANALYSIS_TXT_PATH), True
        except Exception:
            pass
    return list(AES_SBOX), False


@st.cache_data(show_spinner=False)
def evaluate_sbox_cached(sbox_tuple):
    """Evaluasi penuh properti kriptografis S-Box dengan caching."""
    sbox_list = list(sbox_tuple)
    report = SBoxEvaluator.full_analysis(sbox_list)
    sbox_arr = np.array(sbox_list, dtype=np.int64)
    comp_nls = []
    for mask in range(1, 256):
        vals = (mask & sbox_arr).astype(np.uint8)
        parity = np.zeros(256, dtype=np.int64)
        for bit in range(8):
            parity ^= (vals >> bit) & 1
        wht = SBoxEvaluator._fast_walsh_hadamard_transform(1 - 2 * parity)
        comp_nls.append(int(128 - np.max(np.abs(wht)) // 2))
    return report, comp_nls


def build_report_text(report):
    """Render hasil SBoxEvaluator.save_report ke string."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "sbox_analysis.txt")
        SBoxEvaluator.save_report(report, tmp_path)
        with open(tmp_path, "r", encoding="utf-8") as f:
            return f.read()


def sbox_to_dataframe(sbox):
    """Ubah list 256 elemen ke DataFrame 16x16 heksadesimal."""
    rows = [[f"{sbox[r * 16 + c]:02X}" for c in range(16)] for r in range(16)]
    cols = [f"{c:X}" for c in range(16)]
    idx = [f"{r:X}" for r in range(16)]
    return pd.DataFrame(rows, index=idx, columns=cols)


def plot_convergence(history):
    """Plot grafik konvergensi fitness GA."""
    fig, ax = plt.subplots(figsize=(8.0, 3.2), constrained_layout=True)
    gens = np.arange(len(history["best_fitness"]))
    ax.plot(gens, history["best_fitness"], label="Best Fitness", color="#1e3a8a", linewidth=2.0)
    ax.plot(
        gens, history["avg_fitness"], label="Average Fitness", color="#0f766e",
        linewidth=1.4, linestyle="--", alpha=0.85,
    )
    ax.set_title("Konvergensi Fitness Memetic Genetic Algorithm", fontsize=11, fontweight="bold")
    ax.set_xlabel("Generasi")
    ax.set_ylabel("Nilai Fitness")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    return fig


def plot_sbox_comparison(report, comp_nls, active_label):
    """Plot perbandingan metrik S-Box aktif vs AES standar & distribusi NL."""
    c = report["custom"]
    a = report["aes"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), constrained_layout=True)
    w = 0.34

    # 1. NL & DU
    ax = axes[0]
    x = np.arange(2)
    b1 = ax.bar(
        x - w / 2, [c["nonlinearity"], c["differential_uniformity"]],
        w, label=active_label, color="#2563eb",
    )
    b2 = ax.bar(
        x + w / 2, [a["nonlinearity"], a["differential_uniformity"]],
        w, label="AES Standar", color="#0f766e",
    )
    ax.set_title("Nonlinearity & Diff. Uniformity", fontsize=9.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Nonlinearity\n(Ideal: 112)", "Diff. Uniformity\n(Ideal: 4)"], fontsize=8.5)
    ax.set_ylim(0, 132)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 2.5, f"{int(h)}",
            ha="center", va="bottom", fontsize=8, fontweight="bold",
        )
    ax.legend(fontsize=7.5, loc="upper right")

    # 2. SAC & BIC
    ax = axes[1]
    x2 = np.arange(2)
    b1 = ax.bar(
        x2 - w / 2, [c["sac_max_deviation"], c["bic_max_correlation"]],
        w, label=active_label, color="#2563eb",
    )
    b2 = ax.bar(
        x2 + w / 2, [a["sac_max_deviation"], a["bic_max_correlation"]],
        w, label="AES Standar", color="#0f766e",
    )
    ax.set_title("SAC Max Dev & BIC Max Corr", fontsize=9.8, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(["SAC Max Dev\n(Ideal: 0)", "BIC Max Corr\n(Ideal: 0)"], fontsize=8.5)
    max_y = max(c["sac_max_deviation"], c["bic_max_correlation"], a["bic_max_correlation"], 0.1)
    ax.set_ylim(0, max_y * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + max_y * 0.025, f"{h:.4f}",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
        )

    # 3. NL Distribution
    ax = axes[2]
    unique_nl, counts_nl = np.unique(comp_nls, return_counts=True)
    ax.bar(unique_nl, counts_nl, width=1.2, color="#4f46e5", alpha=0.9)
    ax.axvline(112, color="#0f766e", linestyle="--", linewidth=1.3, label="AES (112)")
    ax.axvline(min(comp_nls), color="#dc2626", linestyle=":", linewidth=1.3,
               label=f"Min ({min(comp_nls)})")
    ax.set_title("Distribusi NL (255 Fungsi Komponen)", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Nonlinearity")
    ax.set_ylabel("Jumlah Fungsi")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="upper left")

    return fig


def plot_sac_heatmaps(custom_sac, aes_sac, active_label):
    """Plot heatmap matriks SAC 8x8 berdampingan."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    mats = [custom_sac, aes_sac]
    titles = [f"Matriks SAC — {active_label}", "Matriks SAC — AES S-Box Standar"]
    for ax, mat, title in zip(axes, mats, titles):
        im = ax.imshow(mat, cmap="coolwarm", vmin=0.42, vmax=0.58, aspect="equal")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Output Bit (j)")
        ax.set_ylabel("Input Bit (i)")
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels([f"b{j}" for j in range(8)], fontsize=8)
        ax.set_yticklabels([f"b{i}" for i in range(8)], fontsize=8)
        for i in range(8):
            for j in range(8):
                val = mat[i, j]
                color = "#0f172a" if abs(val - 0.5) < 0.045 else "#ffffff"
                ax.text(
                    j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=7.2, fontweight="bold", color=color,
                )
    cbar = fig.colorbar(im, ax=axes, shrink=0.86, pad=0.02)
    cbar.set_label("Probabilitas Perubahan Bit (Ideal = 0.500)")
    return fig


def plot_image_metrics(results_by_mode):
    """Plot perbandingan metrik Entropy, Korelasi, dan Chi-Squared."""
    modes = list(results_by_mode.keys())
    entropies = [results_by_mode[m]["metrics"]["entropy_encrypted"] for m in modes]
    corrs = [abs(results_by_mode[m]["metrics"]["correlation_encrypted"]) for m in modes]
    chi_sqs = [results_by_mode[m]["metrics"]["histogram_chi_squared"] for m in modes]
    colors = {"ECB": "#dc2626", "CBC": "#2563eb", "CTR": "#0f766e", "OFB": "#7c3aed"}
    bar_cols = [colors.get(m, "#1e3a8a") for m in modes]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0), constrained_layout=True)

    ax = axes[0]
    bars = ax.bar(modes, entropies, color=bar_cols, width=0.52)
    ax.axhline(8.0, color="#0f172a", linestyle="--", linewidth=1.0, label="Ideal (8.0)")
    min_e = min(entropies)
    ax.set_ylim(max(0.0, min(7.4, min_e - 0.2)), 8.12)
    ax.set_title("Shannon Entropy", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Bit / Piksel")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.4f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.legend(fontsize=7.3, loc="lower right")

    ax = axes[1]
    bars = ax.bar(modes, corrs, color=bar_cols, width=0.52)
    max_c = max(max(corrs), 0.005)
    ax.set_ylim(0, max_c * 1.28)
    ax.set_title("|Korelasi| Piksel Horizontal", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("|r| (Ideal ≈ 0)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + max_c * 0.03, f"{h:.5f}",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax = axes[2]
    bars = ax.bar(modes, chi_sqs, color=bar_cols, width=0.52)
    if max(chi_sqs) > max(min(chi_sqs), 1.0) * 10:
        ax.set_yscale("log")
        ax.set_ylim(max(10.0, min(chi_sqs) * 0.5), max(chi_sqs) * 2.8)
        ax.set_title("Chi-Squared (Skala Log)", fontsize=9.8, fontweight="bold")
    else:
        ax.set_ylim(0, max(chi_sqs) * 1.28)
        ax.set_title("Chi-Squared Uniformity", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("χ² (Makin Kecil Baik)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        h = b.get_height()
        y_pos = h * 1.15 if ax.get_yscale() == "log" else h + max(chi_sqs) * 0.03
        ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{h:,.1f}",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    return fig


def plot_rgb_histograms(orig_arr, results_by_mode):
    """Plot histogram intensitas kanal RGB untuk citra asli dan hasil enkripsi."""
    items = [("Citra Asli", orig_arr)] + [
        (f"Terenkripsi {m}", np.array(Image.open(io.BytesIO(res["enc_png"])).convert("RGB")))
        for m, res in results_by_mode.items()
    ]
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(2.45 * n, 2.55), constrained_layout=True)
    if n == 1:
        axes = [axes]
    bins = np.arange(257)
    channels = [("R", "#dc2626"), ("G", "#16a34a"), ("B", "#2563eb")]
    for idx, (ax, (title, arr)) in enumerate(zip(axes, items)):
        for ch, (lbl, col) in enumerate(channels):
            hist, _ = np.histogram(arr[:, :, ch].ravel(), bins=bins)
            ax.plot(range(256), hist, color=col, linewidth=0.85, alpha=0.82, label=lbl)
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        ax.set_xlim(0, 255)
        ax.set_xlabel("Intensitas", fontsize=7.5)
        ax.tick_params(labelsize=7)
        if idx == 0:
            ax.set_ylabel("Frekuensi", fontsize=7.5)
            ax.legend(fontsize=6.8, ncol=3, loc="upper center")
        ax.grid(linestyle="--", alpha=0.3)
    return fig


def parse_key_input(key_format, key_value, auto_pad=True):
    """Konversi input kunci teks atau hex menjadi tepat 16 byte."""
    if key_format == "Hex (32 karakter)":
        cleaned = key_value.replace(" ", "").replace("\n", "").strip()
        try:
            key_bytes = bytes.fromhex(cleaned)
        except ValueError as exc:
            raise ValueError("Format hex tidak valid. Gunakan karakter 0-9 / a-f.") from exc
        if len(key_bytes) != 16:
            raise ValueError(f"Kunci hex harus tepat 16 byte (32 karakter), saat ini {len(key_bytes)} byte.")
        return key_bytes

    raw = key_value.encode("utf-8")
    if len(raw) == 16:
        return raw
    if len(raw) < 16 and auto_pad:
        return raw.ljust(16, b"\x00")
    raise ValueError(
        f"Kunci teks harus tepat 16 byte (UTF-8), saat ini {len(raw)} byte."
    )


def maybe_resize_image(pil_img, max_side):
    """Resize proporsional citra jika melebihi max_side."""
    rgb = pil_img.convert("RGB")
    if max_side and max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return rgb, True
    return rgb, False


def main():
    default_sbox, loaded_from_file = load_default_sbox()

    # Inisialisasi session state
    if "crypto_key_text" not in st.session_state:
        st.session_state["crypto_key_text"] = "KunciRahasia128!"
    if "crypto_key_hex" not in st.session_state:
        st.session_state["crypto_key_hex"] = os.urandom(16).hex()

    # ================= HEADER =================
    st.markdown(
        """
        <div class="hero-box">
          <h1>🔐 Konstruksi S-Box 8-Bit (Memetic GA) &amp; Enkripsi Citra AES-128 Modifikasi</h1>
          <p>Platform interaktif optimasi S-Box evolusioner, kriptanalisis komprehensif (NL, DU, SAC, BIC, ANF), serta enkripsi/dekripsi citra RGB pada mode ECB, CBC, CTR, dan OFB.</p>
          <div class="hero-meta">Ali Alatas &bull; NIM 2404130168 &bull; Rombel 2 &bull; Teknik Informatika &bull; Mata Kuliah Kriptografi</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ================= SIDEBAR =================
    with st.sidebar:
        st.header("⚙️ Konfigurasi S-Box Aktif")
        options = []
        if loaded_from_file:
            options.append("Custom S-Box (GA — Precomputed)")
        if "ga_sbox" in st.session_state:
            options.append("Custom S-Box (Hasil Run GA Terbaru)")
        options.append("AES S-Box Standar (Rijndael)")

        if st.session_state.pop("_select_ga_sbox", False) and (
            "Custom S-Box (Hasil Run GA Terbaru)" in options
        ):
            st.session_state["active_sbox_source"] = "Custom S-Box (Hasil Run GA Terbaru)"

        selected_source = st.selectbox(
            "Pilih S-Box yang digunakan:",
            options,
            index=0,
            key="active_sbox_source",
        )

        if selected_source == "Custom S-Box (GA — Precomputed)":
            active_sbox = default_sbox
            active_label = "Custom S-Box (GA)"
        elif selected_source == "Custom S-Box (Hasil Run GA Terbaru)":
            active_sbox = st.session_state["ga_sbox"]
            active_label = "Custom S-Box (Run Baru)"
        else:
            active_sbox = list(AES_SBOX)
            active_label = "AES Standar"

        report, comp_nls = evaluate_sbox_cached(tuple(active_sbox))
        c_metrics = report["custom"]

        st.divider()
        st.subheader("Status S-Box Aktif")
        s1, s2 = st.columns(2)
        s1.metric("Nonlinearity", c_metrics["nonlinearity"])
        s2.metric("Diff. Uniformity", c_metrics["differential_uniformity"])
        s3, s4 = st.columns(2)
        s3.metric("SAC Max Dev", f"{c_metrics['sac_max_deviation']:.4f}")
        s4.metric("Alg. Degree", c_metrics["algebraic_degree"])
        bij_text = "Ya (256 unik)" if c_metrics["is_bijective"] else "Tidak"
        st.caption(f"Bijektif: **{bij_text}** | BIC Max Corr: **{c_metrics['bic_max_correlation']:.4f}**")

        st.divider()
        st.caption(
            "Ditenagai oleh Python, NumPy, Pillow, Matplotlib & Streamlit. "
            "Semua operasi enkripsi citra dijalankan secara *in-memory/tempdir*."
        )

    # ================= TABS =================
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏠 Ringkasan & Demo",
        "🧬 Konstruksi S-Box (GA)",
        "📊 Analisis Kriptografis",
        "🖼️ Enkripsi & Dekripsi Citra",
        "🔓 Dekripsi File (.enc)",
    ])

    # ---------------- TAB 1: RINGKASAN & DEMO ----------------
    with tab1:
        st.subheader("Ringkasan Hasil Proyek")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Nonlinearity (min)",
            c_metrics["nonlinearity"],
            delta=f"{c_metrics['nonlinearity'] - report['aes']['nonlinearity']} vs AES",
        )
        k2.metric(
            "Differential Uniformity",
            c_metrics["differential_uniformity"],
            delta=f"{c_metrics['differential_uniformity'] - report['aes']['differential_uniformity']} vs AES",
            delta_color="inverse",
        )
        k3.metric(
            "SAC Max Deviation",
            f"{c_metrics['sac_max_deviation']:.6f}",
            delta=f"{c_metrics['sac_max_deviation'] - report['aes']['sac_max_deviation']:.6f} vs AES",
            delta_color="inverse",
        )
        k4.metric("Algebraic Degree", c_metrics["algebraic_degree"], delta="Optimal (7)")

        st.markdown("### Galeri Perbandingan Visual Bawaan (AES-128 Modifikasi)")
        st.caption(
            "Contoh hasil pipeline penuh (`main.py`) pada citra uji 256×256 RGB. "
            "Perhatikan pola visual yang masih bocor pada mode **ECB**, dibandingkan noise seragam pada **CBC, CTR, dan OFB**."
        )
        gallery_items = [
            ("Citra Asli (input.png)", os.path.join(IMAGES_DIR, "input.png")),
            ("Terenkripsi — ECB", os.path.join(IMAGES_DIR, "encrypted_ecb.png")),
            ("Terenkripsi — CBC", os.path.join(IMAGES_DIR, "encrypted_cbc.png")),
            ("Terenkripsi — CTR", os.path.join(IMAGES_DIR, "encrypted_ctr.png")),
            ("Terenkripsi — OFB", os.path.join(IMAGES_DIR, "encrypted_ofb.png")),
            ("Hasil Dekripsi (Identik)", os.path.join(IMAGES_DIR, "decrypted_ecb.png")),
        ]
        existing_gallery = [(lbl, p) for lbl, p in gallery_items if os.path.exists(p)]
        if existing_gallery:
            cols_row1 = st.columns(3)
            for idx, (lbl, path) in enumerate(existing_gallery[:3]):
                with cols_row1[idx]:
                    st.image(path, caption=lbl, width="stretch")
            if len(existing_gallery) > 3:
                cols_row2 = st.columns(3)
                for idx, (lbl, path) in enumerate(existing_gallery[3:6]):
                    with cols_row2[idx]:
                        st.image(path, caption=lbl, width="stretch")
        else:
            st.info("Folder `images/` belum berisi gambar sampel. Gunakan Tab 4 untuk mencoba enkripsi.")

        st.markdown("### Unduh Dokumen & Laporan Proyek")
        d1, d2 = st.columns(2)
        with d1:
            if os.path.exists(ANALYSIS_TXT_PATH):
                with open(ANALYSIS_TXT_PATH, "rb") as f:
                    st.download_button(
                        "📄 Unduh Laporan Analisis S-Box (.txt)",
                        data=f.read(),
                        file_name="sbox_analysis.txt",
                        mime="text/plain",
                        width="stretch",
                    )
        with d2:
            if os.path.exists(PDF_REPORT_PATH):
                with open(PDF_REPORT_PATH, "rb") as f:
                    st.download_button(
                        "📕 Unduh Laporan Proyek Lengkap (.pdf)",
                        data=f.read(),
                        file_name="Laporan Proyek Kriptografi - Ali Alatas (2404130168).pdf",
                        mime="application/pdf",
                        width="stretch",
                    )

    # ---------------- TAB 2: KONSTRUKSI S-BOX (GA) ----------------
    with tab2:
        st.subheader("Generator S-Box 8-Bit Menggunakan Memetic Genetic Algorithm")
        st.write(
            "Jalankan optimasi S-Box bijektif baru langsung dari browser. "
            "S-Box hasil *precomputed* (200 populasi × 1.000 generasi) sudah dimuat secara default; "
            "untuk demo cepat di web, gunakan nilai default **40 populasi × 80 generasi**."
        )

        p1, p2, p3 = st.columns(3)
        with p1:
            pop_size = st.slider("Ukuran Populasi", min_value=10, max_value=200, value=40, step=10)
            generations = st.slider("Jumlah Generasi", min_value=10, max_value=1000, value=80, step=10)
        with p2:
            crossover_rate = st.slider("Crossover Rate (OX)", 0.1, 1.0, 0.8, 0.05)
            mutation_rate = st.slider("Mutation Rate (Swap)", 0.05, 1.0, 0.3, 0.05)
        with p3:
            tournament_size = st.slider("Tournament Size", 2, 10, 5, 1)
            elitism_ratio = st.slider("Elitism Ratio", 0.05, 0.3, 0.1, 0.05)

        use_seed = st.checkbox("Gunakan random seed tetap (hasil deterministik)", value=True)
        seed_val = None
        if use_seed:
            seed_val = int(st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1))

        if pop_size * generations > 40000:
            st.warning(
                "Kombinasi populasi × generasi cukup besar (> 40.000) dan dapat memakan waktu "
                "beberapa menit di CPU cloud bersama."
            )

        if st.button("🚀 Mulai Evolusi S-Box", type="primary"):
            progress_bar = st.progress(0, text="Menginisialisasi populasi...")
            status_text = st.empty()

            def _on_progress(gen, total, best_gen_f, avg_f, best_ever_f, metrics):
                frac = (gen + 1) / total
                if gen == 0 or (gen + 1) % max(1, total // 25) == 0 or gen == total - 1:
                    progress_bar.progress(
                        frac,
                        text=f"Generasi {gen + 1}/{total} — Best Ever: {best_ever_f:.2f}",
                    )
                    status_text.caption(
                        f"Best Gen: `{best_gen_f:.2f}` | Avg: `{avg_f:.2f}` | "
                        f"Best NL=`{metrics[0]}`, DU=`{metrics[1]}`, SAC Dev=`{metrics[2]:.4f}`"
                    )

            ga = GeneticSBoxGenerator(
                population_size=pop_size,
                generations=generations,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                tournament_size=tournament_size,
                elitism_ratio=elitism_ratio,
                seed=seed_val,
            )
            best_sbox, history = ga.evolve(progress_callback=_on_progress)
            progress_bar.progress(1.0, text="Evolusi selesai!")
            st.session_state["ga_sbox"] = best_sbox
            st.session_state["ga_history"] = history
            st.session_state["_select_ga_sbox"] = True
            st.rerun()

        if "ga_sbox" in st.session_state and "ga_history" in st.session_state:
            ga_hist = st.session_state["ga_history"]
            ga_sbox = st.session_state["ga_sbox"]
            st.success(
                f"S-Box terbaru ditemukan pada generasi **{ga_hist['best_gen']}** "
                f"(NL={ga_hist['best_nl']}, DU={ga_hist['best_du']}, "
                f"SAC={ga_hist['best_sac']:.4f}). Tersedia di sidebar sebagai "
                "**Custom S-Box (Hasil Run GA Terbaru)**."
            )
            fig_conv = plot_convergence(ga_hist)
            st.pyplot(fig_conv, width="stretch")
            plt.close(fig_conv)

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "💾 Unduh S-Box (.json)",
                    data=json.dumps({"sbox": ga_sbox, "history": {
                        "best_gen": ga_hist["best_gen"],
                        "best_nl": ga_hist["best_nl"],
                        "best_du": ga_hist["best_du"],
                        "best_sac": ga_hist["best_sac"],
                    }}, indent=2),
                    file_name="custom_sbox_ga.json",
                    mime="application/json",
                    width="stretch",
                )
            with dl2:
                ga_report, _ = evaluate_sbox_cached(tuple(ga_sbox))
                st.download_button(
                    "📄 Unduh Laporan Analisis S-Box Ini (.txt)",
                    data=build_report_text(ga_report),
                    file_name="custom_sbox_analysis.txt",
                    mime="text/plain",
                    width="stretch",
                )

    # ---------------- TAB 3: ANALISIS KRIPTOGRAFIS ----------------
    with tab3:
        st.subheader(f"Analisis Properti Kriptografis: {active_label} vs AES Standar")
        a_metrics = report["aes"]

        comp_df = pd.DataFrame([
            {
                "Properti Kriptografis": "Nonlinearity (min)",
                active_label: str(c_metrics["nonlinearity"]),
                "AES S-Box Standar": str(a_metrics["nonlinearity"]),
                "Ideal": "Tinggi (≤ 112)",
            },
            {
                "Properti Kriptografis": "Nonlinearity (rata-rata 255 fungsi)",
                active_label: f"{np.mean(comp_nls):.2f}",
                "AES S-Box Standar": "112.00",
                "Ideal": "112.00",
            },
            {
                "Properti Kriptografis": "Differential Uniformity (DDT)",
                active_label: str(c_metrics["differential_uniformity"]),
                "AES S-Box Standar": str(a_metrics["differential_uniformity"]),
                "Ideal": "Rendah (4)",
            },
            {
                "Properti Kriptografis": "SAC Max Deviation",
                active_label: f"{c_metrics['sac_max_deviation']:.6f}",
                "AES S-Box Standar": f"{a_metrics['sac_max_deviation']:.6f}",
                "Ideal": "0.000000",
            },
            {
                "Properti Kriptografis": "BIC Max Correlation",
                active_label: f"{c_metrics['bic_max_correlation']:.6f}",
                "AES S-Box Standar": f"{a_metrics['bic_max_correlation']:.6f}",
                "Ideal": "0.000000",
            },
            {
                "Properti Kriptografis": "Algebraic Degree (ANF)",
                active_label: str(c_metrics["algebraic_degree"]),
                "AES S-Box Standar": str(a_metrics["algebraic_degree"]),
                "Ideal": "7",
            },
            {
                "Properti Kriptografis": "Bijektif (256 nilai unik)",
                active_label: "Ya" if c_metrics["is_bijective"] else "Tidak",
                "AES S-Box Standar": "Ya",
                "Ideal": "Ya",
            },
        ])
        st.dataframe(comp_df, hide_index=True, width="stretch")

        fig_comp = plot_sbox_comparison(report, comp_nls, active_label)
        st.pyplot(fig_comp, width="stretch")
        plt.close(fig_comp)

        fig_sac = plot_sac_heatmaps(
            c_metrics["sac_matrix"], a_metrics["sac_matrix"], active_label
        )
        st.pyplot(fig_sac, width="stretch")
        plt.close(fig_sac)

        st.markdown("### Tabel Substitusi 16×16 (Heksadesimal)")
        show_inv = st.toggle("Tampilkan Inverse S-Box (untuk dekripsi)", value=False)
        if show_inv:
            inv_sbox = ModifiedAES._compute_inverse_sbox(active_sbox)
            st.caption(f"Inverse S-Box — {active_label}")
            st.dataframe(sbox_to_dataframe(inv_sbox), width="stretch")
        else:
            st.caption(f"Forward S-Box — {active_label}")
            st.dataframe(sbox_to_dataframe(active_sbox), width="stretch")

        st.download_button(
            "📄 Unduh Laporan Analisis S-Box Aktif (.txt)",
            data=build_report_text(report),
            file_name="sbox_analysis_active.txt",
            mime="text/plain",
        )

    # ---------------- TAB 4: ENKRIPSI & DEKRIPSI CITRA ----------------
    with tab4:
        st.subheader("Enkripsi & Dekripsi Citra RGB dengan AES-128 Modifikasi")
        col_src, col_cfg = st.columns([1, 1])

        with col_src:
            img_choice = st.radio(
                "Sumber citra input:",
                ["Gunakan citra sampel (input.png)", "Unggah citra sendiri (PNG/JPG/BMP)"],
                horizontal=True,
            )
            input_pil = None
            if img_choice == "Unggah citra sendiri (PNG/JPG/BMP)":
                uploaded = st.file_uploader(
                    "Pilih file citra", type=["png", "jpg", "jpeg", "bmp"]
                )
                if uploaded is not None:
                    input_pil = Image.open(uploaded)
                    max_dim = st.selectbox(
                        "Batas sisi maksimum (untuk kecepatan AES Python murni):",
                        [256, 384, 512, 0],
                        index=0,
                        format_func=lambda v: "Ukuran asli" if v == 0 else f"{v} px",
                    )
                    input_pil, was_resized = maybe_resize_image(input_pil, max_dim)
                    if was_resized:
                        st.info(f"Citra otomatis di-resize ke {input_pil.size[0]}×{input_pil.size[1]} px.")
            elif os.path.exists(SAMPLE_IMAGE_PATH):
                with Image.open(SAMPLE_IMAGE_PATH) as im:
                    input_pil = im.convert("RGB").copy()

            if input_pil is not None:
                st.image(
                    input_pil,
                    caption=f"Preview Input ({input_pil.size[0]}×{input_pil.size[1]} px RGB)",
                    width=260,
                )

        with col_cfg:
            key_format = st.radio(
                "Format kunci AES-128 (16 byte):",
                ["Teks (UTF-8)", "Hex (32 karakter)"],
                horizontal=True,
            )
            if key_format == "Teks (UTF-8)":
                key_input = st.text_input(
                    "Kunci rahasia:",
                    value=st.session_state["crypto_key_text"],
                    key="key_text_widget",
                )
                auto_pad = st.checkbox("Pad otomatis dengan null-byte jika < 16 byte", value=True)
            else:
                k_col, b_col = st.columns([3, 1])
                with b_col:
                    st.write("")
                    if st.button("Acak"):
                        st.session_state["crypto_key_hex"] = os.urandom(16).hex()
                with k_col:
                    key_input = st.text_input(
                        "Kunci hex (32 karakter):",
                        value=st.session_state["crypto_key_hex"],
                    )
                auto_pad = False

            run_mode_choice = st.selectbox(
                "Mode operasi enkripsi:",
                ["Bandingkan Semua 4 Mode (ECB, CBC, CTR, OFB)"] + ALL_MODES,
                index=0,
            )
            modes_to_run = (
                ALL_MODES if run_mode_choice.startswith("Bandingkan") else [run_mode_choice]
            )
            st.caption(f"S-Box aktif: **{active_label}**")

            run_crypto = st.button("🔒 Jalankan Enkripsi & Dekripsi", type="primary")

        if run_crypto:
            if input_pil is None:
                st.error("Silakan pilih citra sampel atau unggah citra terlebih dahulu.")
            else:
                try:
                    key_bytes = parse_key_input(key_format, key_input, auto_pad=auto_pad)
                    aes_engine = ModifiedAES(key_bytes, active_sbox)
                    crypto_engine = ImageCrypto(aes_engine)
                    orig_arr = np.array(input_pil.convert("RGB"), dtype=np.uint8)
                    results_map = {}

                    with st.spinner(f"Memproses AES-128 ({', '.join(modes_to_run)})..."):
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            in_path = os.path.join(tmp_dir, "input.png")
                            input_pil.convert("RGB").save(in_path)

                            for mode in modes_to_run:
                                enc_path = os.path.join(tmp_dir, f"encrypted_{mode.lower()}.png")
                                dec_path = os.path.join(tmp_dir, f"decrypted_{mode.lower()}.png")
                                meta = crypto_engine.encrypt_image(in_path, enc_path, mode=mode)
                                crypto_engine.decrypt_image(enc_path, dec_path, meta, mode=mode)
                                metrics = ImageCrypto.calculate_image_metrics(
                                    in_path, enc_path, dec_path
                                )
                                with Image.open(dec_path) as im_dec:
                                    dec_arr = np.array(im_dec.convert("RGB"), dtype=np.uint8)
                                identical = bool(np.array_equal(orig_arr, dec_arr))

                                with open(enc_path, "rb") as f:
                                    enc_png_bytes = f.read()
                                with open(dec_path, "rb") as f:
                                    dec_png_bytes = f.read()
                                with open(enc_path + ".enc", "rb") as f:
                                    enc_bin_bytes = f.read()
                                with open(enc_path + ".meta.json", "rb") as f:
                                    meta_json_bytes = f.read()

                                results_map[mode] = {
                                    "enc_png": enc_png_bytes,
                                    "dec_png": dec_png_bytes,
                                    "enc_bin": enc_bin_bytes,
                                    "meta_json": meta_json_bytes,
                                    "metrics": metrics,
                                    "identical": identical,
                                }

                    st.session_state["crypto_results"] = {
                        "orig_arr": orig_arr,
                        "key_hex": key_bytes.hex(),
                        "sbox_label": active_label,
                        "results": results_map,
                    }
                    st.success(
                        f"Selesai! Kunci (hex): `{key_bytes.hex()}` — "
                        "simpan kunci ini jika ingin mencoba Dekripsi Manual di Tab 5."
                    )
                except Exception as exc:
                    st.error(f"Gagal memproses citra: {exc}")

        if "crypto_results" in st.session_state:
            res_bundle = st.session_state["crypto_results"]
            results_map = res_bundle["results"]
            orig_arr = res_bundle["orig_arr"]

            st.divider()
            st.markdown(
                f"### Hasil Enkripsi & Dekripsi "
                f"(`{res_bundle['sbox_label']}` | Key hex: `{res_bundle['key_hex']}`)"
            )

            # Visual comparison
            img_cols = st.columns(min(4, len(results_map) + 1))
            with img_cols[0]:
                st.image(orig_arr, caption="Citra Asli", width="stretch")
            for idx, (mode, item) in enumerate(results_map.items(), start=1):
                col = img_cols[idx % len(img_cols)]
                with col:
                    st.image(
                        item["enc_png"],
                        caption=f"Encrypted {mode} (H={item['metrics']['entropy_encrypted']:.4f})",
                        width="stretch",
                    )

            # Table metrics
            rows = []
            for mode, item in results_map.items():
                m = item["metrics"]
                psnr_dec = "∞ (Identik)" if m["psnr_decrypted"] == float("inf") else f"{m['psnr_decrypted']:.2f}"
                rows.append({
                    "Mode": mode,
                    "Roundtrip": "IDENTIK" if item["identical"] else "BERBEDA",
                    "PSNR Dec (dB)": psnr_dec,
                    "PSNR Enc (dB)": f"{m['psnr_encrypted']:.4f}",
                    "Entropy Enc": f"{m['entropy_encrypted']:.4f}",
                    "Korelasi Enc": f"{m['correlation_encrypted']:.6f}",
                    "Chi-Squared": f"{m['histogram_chi_squared']:,.2f}",
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

            if len(results_map) > 1:
                fig_m = plot_image_metrics(results_map)
                st.pyplot(fig_m, width="stretch")
                plt.close(fig_m)

            fig_h = plot_rgb_histograms(orig_arr, results_map)
            st.pyplot(fig_h, width="stretch")
            plt.close(fig_h)

            st.markdown("### Unduh Hasil")
            dl_mode = st.selectbox(
                "Pilih mode untuk diunduh:", list(results_map.keys()), key="dl_mode_select"
            )
            dl_item = results_map[dl_mode]
            c1, c2, c3, c4 = st.columns(4)
            c1.download_button(
                f"🖼️ encrypted_{dl_mode.lower()}.png",
                data=dl_item["enc_png"],
                file_name=f"encrypted_{dl_mode.lower()}.png",
                mime="image/png",
                width="stretch",
            )
            c2.download_button(
                f"🖼️ decrypted_{dl_mode.lower()}.png",
                data=dl_item["dec_png"],
                file_name=f"decrypted_{dl_mode.lower()}.png",
                mime="image/png",
                width="stretch",
            )
            c3.download_button(
                f"📦 encrypted_{dl_mode.lower()}.enc",
                data=dl_item["enc_bin"],
                file_name=f"encrypted_{dl_mode.lower()}.png.enc",
                mime="application/octet-stream",
                width="stretch",
            )
            c4.download_button(
                f"📋 encrypted_{dl_mode.lower()}.meta.json",
                data=dl_item["meta_json"],
                file_name=f"encrypted_{dl_mode.lower()}.png.meta.json",
                mime="application/json",
                width="stretch",
            )

    # ---------------- TAB 5: DEKRIPSI MANUAL ----------------
    with tab5:
        st.subheader("Dekripsi Manual dari File `.enc` dan `.meta.json`")
        st.write(
            "Unggah pasangan file `.enc` dan `.meta.json` yang diunduh dari Tab 4, "
            "pastikan **S-Box di sidebar** dan **kunci 16-byte** sama dengan saat enkripsi."
        )
        u1, u2 = st.columns(2)
        with u1:
            enc_file = st.file_uploader("Upload file `.enc`", type=["enc"], key="manual_enc")
        with u2:
            meta_file = st.file_uploader("Upload file `.meta.json`", type=["json"], key="manual_meta")

        m_fmt = st.radio(
            "Format kunci dekripsi:",
            ["Hex (32 karakter)", "Teks (UTF-8)"],
            horizontal=True,
            key="manual_key_fmt",
        )
        m_key_val = st.text_input(
            "Kunci 16-byte:",
            value=st.session_state.get("crypto_results", {}).get("key_hex", "")
            if m_fmt.startswith("Hex")
            else "KunciRahasia128!",
            key="manual_key_input",
        )
        m_pad = m_fmt.startswith("Teks") and st.checkbox(
            "Pad null-byte jika < 16 byte", value=True, key="manual_pad"
        )

        if st.button("🔓 Dekripsi File", type="primary"):
            if enc_file is None or meta_file is None:
                st.error("Harap unggah kedua file: `.enc` dan `.meta.json`.")
            else:
                try:
                    key_bytes = parse_key_input(m_fmt, m_key_val, auto_pad=m_pad)
                    metadata = json.loads(meta_file.read().decode("utf-8"))
                    aes_engine = ModifiedAES(key_bytes, active_sbox)
                    crypto_engine = ImageCrypto(aes_engine)
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        base_path = os.path.join(tmp_dir, "uploaded.png")
                        out_path = os.path.join(tmp_dir, "restored.png")
                        with open(base_path + ".enc", "wb") as f:
                            f.write(enc_file.read())
                        with open(base_path + ".meta.json", "w", encoding="utf-8") as f:
                            json.dump(metadata, f)
                        crypto_engine.decrypt_image(base_path, out_path, metadata)
                        with open(out_path, "rb") as f:
                            restored_bytes = f.read()

                    st.success(f"Dekripsi mode **{metadata.get('mode', '?')}** berhasil!")
                    st.image(restored_bytes, caption="Citra Hasil Dekripsi", width=300)
                    st.download_button(
                        "💾 Unduh Citra Hasil Dekripsi (.png)",
                        data=restored_bytes,
                        file_name="decrypted_manual.png",
                        mime="image/png",
                    )
                except Exception as exc:
                    st.error(f"Dekripsi gagal (cek kunci, S-Box, atau kecocokan file): {exc}")


if __name__ == "__main__":
    main()
