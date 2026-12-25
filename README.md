# Cryptography-Streamlit: Konstruksi S-Box 8-Bit (Memetic GA) & AES-128 Modifikasi

Aplikasi web interaktif berbasis **Streamlit** untuk konstruksi **S-Box 8-bit** menggunakan **Memetic Genetic Algorithm**, evaluasi properti kriptografis lengkap, serta **enkripsi & dekripsi citra digital** menggunakan **AES-128 modifikasi (10 round)** pada mode operasi **ECB, CBC, CTR, dan OFB**.

> **Identitas Penyusun**
>
> - **Nama:** Ali Alatas
> - **NIM:** 2404130168
> - **Rombel:** 2
> - **Program Studi:** Teknik Informatika
> - **Mata Kuliah:** Kriptografi

**Live Demo (Streamlit Community Cloud):** _Deploy dari repo ini melalui [share.streamlit.io](https://share.streamlit.io) dengan main file `app.py`._

---

## Fitur Utama

1. **Ringkasan & Demo Cepat** — Menampilkan metrik utama S-Box hasil konstruksi, perbandingan visual citra asli vs terenkripsi (ECB/CBC/CTR/OFB) vs terdekripsi, serta tombol unduh laporan analisis & PDF.
2. **Konstruksi S-Box (Memetic Genetic Algorithm)** — Jalankan evolusi S-Box bijektif langsung dari browser (Order Crossover, Swap Mutation, Tournament Selection, Elitisme, dan local _delta-WHT_ refinement) lengkap dengan grafik konvergensi fitness.
3. **Analisis Kriptografis S-Box** — Perbandingan S-Box aktif vs **AES S-Box Standar (Rijndael)** untuk _Nonlinearity_ (FWHT 255 fungsi komponen), _Differential Uniformity_ (DDT), _SAC_ (matriks 8×8 & heatmap), _BIC_, _Algebraic Degree_ (ANF), serta tabel S-Box / Inverse S-Box 16×16.
4. **Enkripsi & Dekripsi Citra Multi-Mode** — Unggah gambar sendiri (PNG/JPG/BMP) atau gunakan citra uji bawaan, pilih mode **ECB, CBC, CTR, OFB** (atau bandingkan keempatnya sekaligus), lihat metrik (`PSNR`, `Shannon Entropy`, `Korelasi`, `Chi-Squared`) & histogram RGB, lalu unduh hasil PNG, biner `.enc`, dan `.meta.json`.
5. **Dekripsi Manual `.enc` + `.meta.json`** — Unggah kembali file ciphertext `.enc` beserta `.meta.json` dan kunci 16-byte untuk memverifikasi dekripsi _lossless_ secara end-to-end.

---

## Hasil S-Box (200 Populasi × 1.000 Generasi)

| Properti Kriptografis   | Custom S-Box (GA) | AES S-Box Standar |
| ----------------------- | ----------------: | ----------------: |
| Nonlinearity (min)      |             `100` |             `112` |
| Differential Uniformity |               `8` |               `4` |
| SAC Max Deviation       |        `0.015625` |        `0.062500` |
| BIC Max Correlation     |        `0.312653` |        `0.134125` |
| Algebraic Degree        |               `7` |               `7` |
| Bijektif                |              `Ya` |              `Ya` |

### Perbandingan Visual Enkripsi Citra

|           Input            |               ECB                |               CBC                |               CTR                |               OFB                |               Decrypted                |
| :------------------------: | :------------------------------: | :------------------------------: | :------------------------------: | :------------------------------: | :------------------------------------: |
| ![Input](images/input.png) | ![ECB](images/encrypted_ecb.png) | ![CBC](images/encrypted_cbc.png) | ![CTR](images/encrypted_ctr.png) | ![OFB](images/encrypted_ofb.png) | ![Decrypted](images/decrypted_ecb.png) |

---

## Struktur Repositori

```text
Cryptography-Streamlit/
├── app.py                   # Aplikasi web interaktif Streamlit (main entrypoint)
├── main.py                  # Pipeline CLI end-to-end (GA 200x1000 + 4 mode citra)
├── sbox_generator.py        # Memetic Genetic Algorithm dengan vektorisasi NumPy
├── sbox_evaluator.py        # Evaluasi NL, DU, SAC, BIC, ANF & perbandingan AES
├── aes_modified.py          # Implementasi penuh AES-128 (FIPS 197) + Custom S-Box
├── image_crypto.py          # Enkripsi/dekripsi citra mode ECB, CBC, CTR, OFB
├── utils.py                 # Aritmatika GF(2^8) & konversi bit
├── test_all.py              # Unit tests otomatis (46+ test, termasuk FIPS 197)
├── requirements.txt         # Dependensi Python & Streamlit Cloud
├── .streamlit/config.toml   # Tema & konfigurasi Streamlit
├── images/                  # Citra sampel & hasil enkripsi/dekripsi 4 mode
└── results/                 # Laporan analisis S-Box (.txt) & laporan PDF
```

---

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt pytest

# 1. Jalankan unit tests
python -W error -m pytest test_all.py -v

# 2. Jalankan aplikasi web Streamlit
streamlit run app.py

# 3. (Opsional) Jalankan pipeline CLI penuh (200 populasi x 1.000 generasi)
python main.py
```

---

## Deploy Permanen ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
2. Klik **New app**, lalu pilih:
   - **Repository:** `pilih Repository milik Anda`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Klik **Deploy** untuk mendapatkan URL permanen `https://<nama-app>.streamlit.app`.
