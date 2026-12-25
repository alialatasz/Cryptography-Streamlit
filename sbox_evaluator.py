"""
Evaluasi properti kriptografis S-Box.
Termasuk nonlinearity, differential uniformity, SAC, BIC, algebraic degree.
"""

import os
import numpy as np

# Standard AES (Rijndael) S-Box
AES_SBOX = [
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
]


class SBoxEvaluator:
    """Kelas untuk evaluasi properti kriptografis S-Box."""

    def __init__(self):
        # Pre-compute Hadamard matrix for size 256
        pass

    @staticmethod
    def _validate_sbox(sbox):
        """Validasi bahwa S-Box berisi tepat 256 integer pada rentang 0..255."""
        if len(sbox) != 256:
            raise ValueError(f"S-Box harus berisi 256 elemen, ditemukan {len(sbox)}")
        validated = []
        for val in sbox:
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                raise ValueError("Setiap elemen S-Box harus berupa integer 0..255")
            ival = int(val)
            if ival < 0 or ival > 255:
                raise ValueError(f"Elemen S-Box di luar rentang 0..255: {ival}")
            validated.append(ival)
        return validated

    @staticmethod
    def _fast_walsh_hadamard_transform(f):
        """Fast Walsh-Hadamard Transform.

        Args:
            f: Array of values (+1/-1) with length 2^n

        Returns:
            WHT coefficients
        """
        a = np.array(f, dtype=np.int64).copy()
        n = len(a)
        h = 1
        while h < n:
            for i in range(0, n, h * 2):
                for j in range(i, i + h):
                    x = a[j]
                    y = a[j + h]
                    a[j] = x + y
                    a[j + h] = x - y
            h *= 2
        return a

    @staticmethod
    def calculate_nonlinearity(sbox):
        """Hitung nonlinearity minimum dari S-Box.

        Menggunakan Fast Walsh-Hadamard Transform untuk semua 255
        component Boolean functions f_c(x) = parity(c & S(x)).

        NL(f_c) = 2^(n-1) - 0.5 * max|WHT(f_c)|

        Args:
            sbox: List of 256 integers (permutasi 0-255)

        Returns:
            Nonlinearity minimum
        """
        validated = SBoxEvaluator._validate_sbox(sbox)
        sbox_arr = np.array(validated, dtype=np.int64)
        n = 8
        min_nl = 256  # Will be minimized

        for c in range(1, 256):
            # Compute component function: f_c(x) = parity(c & S(x))
            # parity = number of 1-bits mod 2
            vals = np.array(c & sbox_arr, dtype=np.uint8)
            # Count bits using lookup
            parity = np.zeros(256, dtype=np.int64)
            for bit in range(8):
                parity ^= (vals >> bit) & 1
            # Convert 0/1 to +1/-1 for WHT
            f = 1 - 2 * parity
            # WHT
            wht = SBoxEvaluator._fast_walsh_hadamard_transform(f)
            max_wht = np.max(np.abs(wht))
            nl = (1 << (n - 1)) - max_wht // 2
            if nl < min_nl:
                min_nl = nl

        return int(min_nl)

    @staticmethod
    def calculate_differential_uniformity(sbox):
        """Hitung differential uniformity dari S-Box.

        DDT[a][b] = #{x : S(x) ^ S(x^a) = b}
        Return max DDT entry (excluding DDT[0][0]).

        Args:
            sbox: List of 256 integers

        Returns:
            Differential uniformity (max DDT entry)
        """
        validated = SBoxEvaluator._validate_sbox(sbox)
        sbox_arr = np.array(validated, dtype=np.int64)
        max_val = 0

        for delta_in in range(1, 256):
            # Compute S(x) ^ S(x ^ delta_in) for all x
            diffs = sbox_arr ^ sbox_arr[np.arange(256) ^ delta_in]
            # Count occurrences of each output difference
            counts = np.bincount(diffs, minlength=256)
            row_max = np.max(counts)
            if row_max > max_val:
                max_val = row_max

        return int(max_val)

    @staticmethod
    def calculate_sac(sbox):
        """Hitung Strict Avalanche Criterion (SAC) matrix.

        SAC[i][j] = Probabilitas output bit j berubah ketika input bit i di-flip.
        Ideal: semua elemen = 0.5

        Args:
            sbox: List of 256 integers

        Returns:
            Tuple (sac_matrix 8x8, max_deviation dari 0.5)
        """
        validated = SBoxEvaluator._validate_sbox(sbox)
        sbox_arr = np.array(validated, dtype=np.int64)
        sac_matrix = np.zeros((8, 8), dtype=np.float64)

        for i in range(8):
            mask = 1 << i
            # For each x, flip bit i and compute S(x) ^ S(x ^ mask)
            flipped_outputs = sbox_arr ^ sbox_arr[np.arange(256) ^ mask]
            for j in range(8):
                # Count how many times output bit j changes
                bit_changes = (flipped_outputs >> j) & 1
                sac_matrix[i][j] = np.sum(bit_changes) / 256.0

        max_deviation = np.max(np.abs(sac_matrix - 0.5))
        return sac_matrix, float(max_deviation)

    @staticmethod
    def calculate_bic(sbox):
        """Hitung Bit Independence Criterion (BIC).

        Korelasi antara pasangan output bit ketika input bit di-flip,
        diambil nilai maksimum absolut di seluruh 8 input bit flips.
        Ideal: korelasi = 0

        Args:
            sbox: List of 256 integers

        Returns:
            Tuple (bic_matrix 8x8, max_correlation)
        """
        validated = SBoxEvaluator._validate_sbox(sbox)
        sbox_arr = np.array(validated, dtype=np.int64)
        bic_matrix = np.zeros((8, 8), dtype=np.float64)

        for i in range(8):
            mask = 1 << i
            diff = sbox_arr ^ sbox_arr[np.arange(256) ^ mask]
            for j1 in range(8):
                for j2 in range(j1 + 1, 8):
                    bit_j1 = ((diff >> j1) & 1).astype(np.float64)
                    bit_j2 = ((diff >> j2) & 1).astype(np.float64)
                    # Pearson correlation
                    if np.std(bit_j1) == 0 or np.std(bit_j2) == 0:
                        corr = 0.0
                    else:
                        corr = float(np.abs(np.corrcoef(bit_j1, bit_j2)[0, 1]))
                    if corr > bic_matrix[j1][j2]:
                        bic_matrix[j1][j2] = corr
                        bic_matrix[j2][j1] = corr

        max_correlation = float(np.max(bic_matrix))
        return bic_matrix, max_correlation

    @staticmethod
    def calculate_algebraic_degree(sbox):
        """Hitung algebraic degree dari S-Box via Mobius transform (ANF).

        Args:
            sbox: List of 256 integers

        Returns:
            Algebraic degree (optimal = 7)
        """
        validated = SBoxEvaluator._validate_sbox(sbox)
        max_degree = 0

        for bit_pos in range(8):
            # Extract single output bit function
            truth_table = [(validated[x] >> bit_pos) & 1 for x in range(256)]
            # Mobius transform to get ANF
            anf = truth_table[:]
            for i in range(8):
                step = 1 << i
                for j in range(256):
                    if j & step:
                        anf[j] ^= anf[j ^ step]

            # Find maximum degree monomial
            for j in range(256):
                if anf[j]:
                    degree = bin(j).count('1')
                    if degree > max_degree:
                        max_degree = degree

        return max_degree

    @staticmethod
    def compare_with_aes(custom_sbox):
        """Bandingkan S-Box kustom dengan S-Box AES standar.

        Args:
            custom_sbox: List of 256 integers

        Returns:
            Dict berisi perbandingan metrik
        """
        validated = SBoxEvaluator._validate_sbox(custom_sbox)

        # Analyze custom S-Box
        custom_nl = SBoxEvaluator.calculate_nonlinearity(validated)
        custom_du = SBoxEvaluator.calculate_differential_uniformity(validated)
        custom_sac_matrix, custom_sac_dev = SBoxEvaluator.calculate_sac(validated)
        custom_bic_matrix, custom_bic_corr = SBoxEvaluator.calculate_bic(validated)
        custom_degree = SBoxEvaluator.calculate_algebraic_degree(validated)
        custom_bijective = sorted(validated) == list(range(256))

        # Analyze AES S-Box
        aes_nl = SBoxEvaluator.calculate_nonlinearity(AES_SBOX)
        aes_du = SBoxEvaluator.calculate_differential_uniformity(AES_SBOX)
        aes_sac_matrix, aes_sac_dev = SBoxEvaluator.calculate_sac(AES_SBOX)
        aes_bic_matrix, aes_bic_corr = SBoxEvaluator.calculate_bic(AES_SBOX)
        aes_degree = SBoxEvaluator.calculate_algebraic_degree(AES_SBOX)
        aes_bijective = sorted(AES_SBOX) == list(range(256))

        report = {
            'custom': {
                'nonlinearity': custom_nl,
                'differential_uniformity': custom_du,
                'sac_max_deviation': custom_sac_dev,
                'sac_matrix': custom_sac_matrix,
                'bic_max_correlation': custom_bic_corr,
                'bic_matrix': custom_bic_matrix,
                'algebraic_degree': custom_degree,
                'is_bijective': custom_bijective,
                'sbox': validated,
            },
            'aes': {
                'nonlinearity': aes_nl,
                'differential_uniformity': aes_du,
                'sac_max_deviation': aes_sac_dev,
                'sac_matrix': aes_sac_matrix,
                'bic_max_correlation': aes_bic_corr,
                'bic_matrix': aes_bic_matrix,
                'algebraic_degree': aes_degree,
                'is_bijective': aes_bijective,
                'sbox': AES_SBOX,
            }
        }
        return report

    @staticmethod
    def full_analysis(sbox):
        """Jalankan semua analisis pada S-Box.

        Args:
            sbox: List of 256 integers

        Returns:
            Dict berisi semua metrik
        """
        return SBoxEvaluator.compare_with_aes(sbox)

    @staticmethod
    def print_comparison(report):
        """Cetak tabel perbandingan S-Box kustom vs AES.

        Args:
            report: Dict dari full_analysis() atau compare_with_aes()
        """
        custom = report['custom']
        aes = report['aes']
        c_bij = "Ya" if custom.get(
            'is_bijective', sorted(custom['sbox']) == list(range(256))
        ) else "Tidak"
        a_bij = "Ya" if aes.get(
            'is_bijective', sorted(aes['sbox']) == list(range(256))
        ) else "Tidak"

        print("\n" + "=" * 70)
        print("    PERBANDINGAN PROPERTI KRIPTOGRAFIS S-BOX")
        print("=" * 70)
        print(f"{'Properti':<30} {'Custom S-Box':>15} {'AES S-Box':>15}")
        print("-" * 70)
        print(
            f"{'Nonlinearity (min)':<30} "
            f"{custom['nonlinearity']:>15} {aes['nonlinearity']:>15}"
        )
        print(
            f"{'Differential Uniformity':<30} "
            f"{custom['differential_uniformity']:>15} {aes['differential_uniformity']:>15}"
        )
        print(
            f"{'SAC Max Deviation':<30} "
            f"{custom['sac_max_deviation']:>15.6f} {aes['sac_max_deviation']:>15.6f}"
        )
        print(
            f"{'BIC Max Correlation':<30} "
            f"{custom['bic_max_correlation']:>15.6f} {aes['bic_max_correlation']:>15.6f}"
        )
        print(
            f"{'Algebraic Degree':<30} "
            f"{custom['algebraic_degree']:>15} {aes['algebraic_degree']:>15}"
        )
        print(f"{'Bijektif':<30} {c_bij:>15} {a_bij:>15}")
        print("-" * 70)

        header = "       " + "  ".join([f"Bit {j:>2}" for j in range(8)])
        print("\nMatriks SAC (Custom S-Box):")
        print(header)
        for i in range(8):
            row = "  ".join([f"{custom['sac_matrix'][i][j]:.4f}" for j in range(8)])
            print(f"Bit {i}: {row}")

        print("\nMatriks SAC (AES S-Box):")
        print(header)
        for i in range(8):
            row = "  ".join([f"{aes['sac_matrix'][i][j]:.4f}" for j in range(8)])
            print(f"Bit {i}: {row}")

        print("=" * 70)

    @staticmethod
    def save_report(report, path):
        """Simpan laporan analisis ke file teks.

        Args:
            report: Dict dari full_analysis()
            path: Path file output
        """
        custom = report['custom']
        aes = report['aes']
        c_bij = "Ya" if custom.get(
            'is_bijective', sorted(custom['sbox']) == list(range(256))
        ) else "Tidak"
        a_bij = "Ya" if aes.get(
            'is_bijective', sorted(aes['sbox']) == list(range(256))
        ) else "Tidak"

        lines = []
        lines.append("=" * 70)
        lines.append("    LAPORAN ANALISIS S-BOX KRIPTOGRAFIS")
        lines.append("=" * 70)
        lines.append("")
        lines.append("PERBANDINGAN PROPERTI KRIPTOGRAFIS")
        lines.append("-" * 70)
        lines.append(f"{'Properti':<30} {'Custom S-Box':>15} {'AES S-Box':>15}")
        lines.append("-" * 70)
        lines.append(
            f"{'Nonlinearity (min)':<30} "
            f"{custom['nonlinearity']:>15} {aes['nonlinearity']:>15}"
        )
        lines.append(
            f"{'Differential Uniformity':<30} "
            f"{custom['differential_uniformity']:>15} {aes['differential_uniformity']:>15}"
        )
        lines.append(
            f"{'SAC Max Deviation':<30} "
            f"{custom['sac_max_deviation']:>15.6f} {aes['sac_max_deviation']:>15.6f}"
        )
        lines.append(
            f"{'BIC Max Correlation':<30} "
            f"{custom['bic_max_correlation']:>15.6f} {aes['bic_max_correlation']:>15.6f}"
        )
        lines.append(
            f"{'Algebraic Degree':<30} "
            f"{custom['algebraic_degree']:>15} {aes['algebraic_degree']:>15}"
        )
        lines.append(f"{'Bijektif':<30} {c_bij:>15} {a_bij:>15}")
        lines.append("-" * 70)
        lines.append("")

        # SAC matrix custom
        lines.append("MATRIKS SAC (Custom S-Box):")
        header = "       " + "  ".join([f"Bit {j:>2}" for j in range(8)])
        lines.append(header)
        for i in range(8):
            row = "  ".join([f"{custom['sac_matrix'][i][j]:.4f}" for j in range(8)])
            lines.append(f"Bit {i}: {row}")
        lines.append("")

        # SAC matrix AES
        lines.append("MATRIKS SAC (AES S-Box):")
        lines.append(header)
        for i in range(8):
            row = "  ".join([f"{aes['sac_matrix'][i][j]:.4f}" for j in range(8)])
            lines.append(f"Bit {i}: {row}")
        lines.append("")

        # Custom S-Box values
        lines.append("CUSTOM S-BOX (16x16):")
        lines.append("     " + "  ".join([f"{j:>4X}" for j in range(16)]))
        lines.append("     " + "  ".join(["----" for _ in range(16)]))
        for i in range(16):
            row_vals = "  ".join([f"{custom['sbox'][i*16+j]:>4X}" for j in range(16)])
            lines.append(f"{i:>2X} | {row_vals}")
        lines.append("")
        lines.append("=" * 70)

        parent_dir = os.path.dirname(path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
