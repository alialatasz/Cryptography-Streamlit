"""
Main entry point untuk proyek kriptografi.
Orkestrasi pipeline lengkap: GA S-Box → Evaluasi → Enkripsi/Dekripsi Gambar.
"""

import os
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def generate_sample_image(output_path, width=256, height=256):
    """Buat gambar test pattern berwarna-warni.

    Mengandung:
    - Blok warna solid (penting untuk menunjukkan kelemahan ECB)
    - Gradient
    - Bentuk geometris (lingkaran, persegi, segitiga)
    - Pola berulang

    Args:
        output_path: Path file output
        width: Lebar gambar
        height: Tinggi gambar
    """
    img = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # 1. Latar belakang gradient horizontal (merah → biru)
    for x in range(width):
        r = int(255 * (1 - x / width))
        b = int(255 * (x / width))
        draw.line([(x, 0), (x, height // 4)], fill=(r, 100, b))

    # 2. Blok warna solid (quarter kiri atas sudah gradient)
    block_size = 32
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    ]
    y_start = height // 4
    for idx, color in enumerate(colors):
        col = idx % 4
        row = idx // 4
        x0 = col * (width // 4)
        y0 = y_start + row * block_size
        x1 = x0 + (width // 4)
        y1 = y0 + block_size
        draw.rectangle([x0, y0, x1, y1], fill=color)

    # 3. Lingkaran
    cx, cy = width // 2, height * 3 // 4 - 20
    r = 40
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 165, 0), outline=(0, 0, 0), width=2)

    # 4. Persegi
    draw.rectangle(
        [20, height * 3 // 4 - 40, 80, height * 3 // 4 + 20],
        fill=(75, 0, 130),
        outline=(255, 255, 255),
        width=2,
    )

    # 5. Segitiga
    draw.polygon([(width - 70, height * 3 // 4 + 20),
                   (width - 40, height * 3 // 4 - 40),
                   (width - 10, height * 3 // 4 + 20)],
                  fill=(0, 128, 128), outline=(255, 255, 255))

    # 6. Pola checkerboard di area bawah
    checker_y = height - 40
    checker_size = 10
    for cy in range(checker_y, height, checker_size):
        for cx in range(0, width, checker_size):
            if ((cx // checker_size) + (cy // checker_size)) % 2 == 0:
                draw.rectangle([cx, cy, cx + checker_size, cy + checker_size], fill=(0, 0, 0))
            else:
                draw.rectangle([cx, cy, cx + checker_size, cy + checker_size], fill=(255, 255, 255))

    # 7. Teks "KRIPTOGRAFI"
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except (IOError, OSError):
        font = ImageFont.load_default()

    text = "KRIPTOGRAFI"
    # Draw text with shadow
    draw.text((width // 2 - 55 + 1, height // 2 - 10 + 1), text, fill=(0, 0, 0), font=font)
    draw.text((width // 2 - 55, height // 2 - 10), text, fill=(255, 255, 255), font=font)

    # 8. Gradient vertikal strip di kanan
    strip_x = width - 30
    for y in range(height):
        g = int(255 * y / height)
        draw.line([(strip_x, y), (width, y)], fill=(g, 255 - g, 128))

    img.save(output_path)
    print(f"  Gambar test pattern berhasil dibuat: {output_path}")
    print(f"  Ukuran: {width}x{height} piksel")


def main():
    """Pipeline utama proyek kriptografi."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')

    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    images_dir = os.path.join(base_dir, 'images')
    results_dir = os.path.join(base_dir, 'results')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    input_img = os.path.join(images_dir, 'input.png')

    print("=" * 70)
    print("  PROYEK KRIPTOGRAFI")
    print("  S-Box Construction via Genetic Algorithm")
    print("  Modified AES-128 untuk Enkripsi Gambar")
    print("=" * 70)

    # ==========================================
    # LANGKAH 1: Buat gambar test (jika belum ada)
    # ==========================================
    print("\n" + "=" * 70)
    print("  LANGKAH 1: Pembuatan Gambar Test Pattern")
    print("=" * 70)
    if not os.path.exists(input_img):
        generate_sample_image(input_img, 256, 256)
    else:
        print(f"  Gambar test sudah ada: {input_img}")

    # ==========================================
    # LANGKAH 2: Genetic Algorithm untuk S-Box
    # ==========================================
    print("\n" + "=" * 70)
    print("  LANGKAH 2: Konstruksi S-Box dengan Genetic Algorithm")
    print("=" * 70)

    from sbox_generator import GeneticSBoxGenerator

    ga = GeneticSBoxGenerator(
        population_size=200,
        generations=1000,
        crossover_rate=0.8,
        mutation_rate=0.3,
        tournament_size=5,
        elitism_ratio=0.1,
    )

    best_sbox, history = ga.evolve()

    # Verifikasi S-Box valid
    assert sorted(best_sbox) == list(range(256)), "S-Box bukan permutasi valid!"
    print("\n  ✓ S-Box valid (permutasi 0-255)")
    print(f"  ✓ S-Box terbaik ditemukan pada generasi {history['best_gen']}")

    # ==========================================
    # LANGKAH 3: Evaluasi Properti Kriptografis
    # ==========================================
    print("\n" + "=" * 70)
    print("  LANGKAH 3: Evaluasi Properti Kriptografis S-Box")
    print("=" * 70)

    from sbox_evaluator import SBoxEvaluator

    print("  Menghitung properti kriptografis...")
    report = SBoxEvaluator.full_analysis(best_sbox)

    # ==========================================
    # LANGKAH 4: Perbandingan dengan AES S-Box
    # ==========================================
    print("\n" + "=" * 70)
    print("  LANGKAH 4: Perbandingan dengan AES S-Box Standar")
    print("=" * 70)

    SBoxEvaluator.print_comparison(report)

    # Simpan laporan
    report_path = os.path.join(results_dir, 'sbox_analysis.txt')
    SBoxEvaluator.save_report(report, report_path)
    print(f"\n  Laporan disimpan ke: {report_path}")

    # ==========================================
    # LANGKAH 5 & 6: Enkripsi & Dekripsi Gambar
    # ==========================================
    print("\n" + "=" * 70)
    print("  LANGKAH 5-6: Enkripsi & Dekripsi Gambar (4 Mode)")
    print("=" * 70)

    from aes_modified import ModifiedAES
    from image_crypto import ImageCrypto

    # Buat kunci random
    key = os.urandom(16)
    print(f"  Kunci (hex): {key.hex()}")

    aes = ModifiedAES(key, best_sbox)
    crypto = ImageCrypto(aes)

    modes = ['ECB', 'CBC', 'CTR', 'OFB']
    all_metadata = {}
    all_success = True

    for mode in modes:
        print(f"\n  --- Mode {mode} ---")

        enc_path = os.path.join(images_dir, f'encrypted_{mode.lower()}.png')
        dec_path = os.path.join(images_dir, f'decrypted_{mode.lower()}.png')

        # Enkripsi
        print(f"  Mengenkripsi gambar (mode {mode})...")
        start_t = time.time()
        metadata = crypto.encrypt_image(input_img, enc_path, mode=mode)
        enc_time = time.time() - start_t
        print(f"  Enkripsi selesai ({enc_time:.2f}s)")
        all_metadata[mode] = metadata

        # Dekripsi
        print(f"  Mendekripsi gambar (mode {mode})...")
        start_t = time.time()
        crypto.decrypt_image(enc_path, dec_path, metadata, mode=mode)
        dec_time = time.time() - start_t
        print(f"  Dekripsi selesai ({dec_time:.2f}s)")

    # ==========================================
    # LANGKAH 7: Verifikasi Roundtrip
    # ==========================================
    print("\n" + "=" * 70)
    print("  LANGKAH 7: Verifikasi Roundtrip (Original == Decrypted)")
    print("=" * 70)

    with Image.open(input_img) as im:
        orig_img = np.array(im.convert('RGB'))

    for mode in modes:
        dec_path = os.path.join(images_dir, f'decrypted_{mode.lower()}.png')
        with Image.open(dec_path) as im:
            dec_img = np.array(im.convert('RGB'))

        if np.array_equal(orig_img, dec_img):
            print(f"  ✓ Mode {mode}: IDENTIK — roundtrip berhasil!")
        else:
            diff_pixels = np.sum(orig_img != dec_img)
            print(f"  ✗ Mode {mode}: BERBEDA — {diff_pixels} piksel berbeda!")
            all_success = False

    if all_success:
        print("\n  ✓✓✓ Semua mode berhasil roundtrip sempurna! ✓✓✓")
    else:
        print("\n  ⚠ Beberapa mode gagal roundtrip!")
        raise RuntimeError("Verifikasi roundtrip dekripsi gambar gagal pada satu atau lebih mode.")

    # ==========================================
    # LANGKAH 8: Metrik Kualitas Gambar
    # ==========================================
    print("\n" + "=" * 70)
    print("  LANGKAH 8: Metrik Kualitas Enkripsi/Dekripsi")
    print("=" * 70)

    print(f"\n  {'Mode':<6} {'PSNR Dec (dB)':<15} {'PSNR Enc (dB)':<15} "
          f"{'Entropy Enc':<13} {'Corr Enc':<12} {'Chi-Sq':<12}")
    print("  " + "-" * 77)

    for mode in modes:
        enc_path = os.path.join(images_dir, f'encrypted_{mode.lower()}.png')
        dec_path = os.path.join(images_dir, f'decrypted_{mode.lower()}.png')

        metrics = ImageCrypto.calculate_image_metrics(input_img, enc_path, dec_path)

        psnr_dec = metrics['psnr_decrypted']
        psnr_enc = metrics['psnr_encrypted']
        entropy = metrics['entropy_encrypted']
        corr = metrics['correlation_encrypted']
        chi_sq = metrics['histogram_chi_squared']

        psnr_dec_str = "∞ (Identik)" if psnr_dec == float('inf') else f"{psnr_dec:.2f}"
        psnr_enc_str = f"{psnr_enc:.2f}" if psnr_enc != float('inf') else "∞"

        print(f"  {mode:<6} {psnr_dec_str:<15} {psnr_enc_str:<15} "
              f"{entropy:<13.4f} {corr:<12.6f} {chi_sq:<12.2f}")

    print("\n  Keterangan:")
    print("  - PSNR Decrypted: ∞ = gambar terdekripsi identik dengan asli (ideal)")
    print("  - PSNR Encrypted: rendah = gambar terenkripsi sangat berbeda dari asli (ideal)")
    print("  - Entropy: mendekati 8.0 = distribusi merata (ideal)")
    print("  - Korelasi: mendekati 0.0 = piksel tidak berkorelasi (ideal)")
    print("  - Chi-Squared: semakin kecil = histogram semakin uniform (ideal)")

    # ==========================================
    # LANGKAH 9: Simpan Laporan
    # ==========================================
    print("\n" + "=" * 70)
    print("  LANGKAH 9: Penyimpanan Hasil")
    print("=" * 70)
    print(f"  ✓ Laporan S-Box: {report_path}")
    print(f"  ✓ Gambar input: {input_img}")
    for mode in modes:
        enc_out = os.path.join(images_dir, f'encrypted_{mode.lower()}.png')
        dec_out = os.path.join(images_dir, f'decrypted_{mode.lower()}.png')
        print(f"  ✓ Encrypted ({mode}): {enc_out}")
        print(f"  ✓ Decrypted ({mode}): {dec_out}")

    print("\n" + "=" * 70)
    print("  PROYEK KRIPTOGRAFI SELESAI!")
    print("=" * 70)


if __name__ == '__main__':
    main()
