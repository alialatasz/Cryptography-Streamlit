"""
Unit tests untuk proyek kriptografi.
"""

import os
import random
import shutil
import unittest
import numpy as np
from PIL import Image

from utils import gf_mult, xtime, int_to_bits, bits_to_int
from sbox_evaluator import SBoxEvaluator, AES_SBOX
from sbox_generator import (
    GeneticSBoxGenerator,
    _fast_nonlinearity,
    _fast_du,
    _fast_sac_deviation,
)
from aes_modified import ModifiedAES
from image_crypto import ImageCrypto


class TestGFArithmetic(unittest.TestCase):
    """Test operasi aritmatika GF(2^8)."""

    def test_gf_mult_identity(self):
        """Perkalian dengan 1 menghasilkan nilai asli."""
        for a in range(256):
            self.assertEqual(gf_mult(a, 1), a)

    def test_gf_mult_zero(self):
        """Perkalian dengan 0 menghasilkan 0."""
        for a in range(256):
            self.assertEqual(gf_mult(a, 0), 0)

    def test_gf_mult_known_values(self):
        """Test perkalian dengan nilai yang diketahui."""
        # 0x57 * 0x83 = 0xC1 (dari contoh FIPS 197)
        self.assertEqual(gf_mult(0x57, 0x83), 0xC1)

    def test_gf_mult_commutativity(self):
        """Perkalian GF(2^8) bersifat komutatif."""
        for _ in range(100):
            a = random.randint(0, 255)
            b = random.randint(0, 255)
            self.assertEqual(gf_mult(a, b), gf_mult(b, a))

    def test_xtime_basic(self):
        """Test xtime (perkalian dengan 0x02)."""
        for a in range(256):
            self.assertEqual(xtime(a), gf_mult(a, 2))

    def test_xtime_known_values(self):
        """Test xtime dengan nilai diketahui."""
        self.assertEqual(xtime(0x57), 0xAE)
        self.assertEqual(xtime(0xAE), 0x47)
        self.assertEqual(xtime(0x80), 0x1B)

    def test_int_bits_roundtrip(self):
        """Test konversi int ↔ bits roundtrip."""
        for val in range(256):
            bits = int_to_bits(val, 8)
            self.assertEqual(len(bits), 8)
            self.assertEqual(bits_to_int(bits), val)


class TestSBoxProperties(unittest.TestCase):
    """Test properti S-Box."""

    def test_aes_sbox_bijective(self):
        """AES S-Box harus bijektif (permutasi)."""
        self.assertEqual(sorted(AES_SBOX), list(range(256)))

    def test_aes_sbox_inverse_correctness(self):
        """Test bahwa inverse S-Box benar."""
        inv_sbox = ModifiedAES._compute_inverse_sbox(AES_SBOX)
        for i in range(256):
            self.assertEqual(inv_sbox[AES_SBOX[i]], i)
            self.assertEqual(AES_SBOX[inv_sbox[i]], i)

    def test_aes_sbox_nonlinearity(self):
        """AES S-Box harus memiliki nonlinearity >= 112."""
        nl = SBoxEvaluator.calculate_nonlinearity(AES_SBOX)
        self.assertGreaterEqual(nl, 112)

    def test_random_sbox_bijective(self):
        """Random permutation S-Box harus bijektif."""
        sbox = list(range(256))
        random.shuffle(sbox)
        self.assertEqual(sorted(sbox), list(range(256)))

    def test_random_sbox_nonlinearity_range(self):
        """Random S-Box nonlinearity harus >= 0."""
        sbox = list(range(256))
        random.shuffle(sbox)
        nl = SBoxEvaluator.calculate_nonlinearity(sbox)
        self.assertGreaterEqual(nl, 0)
        self.assertLessEqual(nl, 120)

    def test_differential_uniformity_aes(self):
        """AES S-Box differential uniformity = 4."""
        du = SBoxEvaluator.calculate_differential_uniformity(AES_SBOX)
        self.assertEqual(du, 4)

    def test_algebraic_degree_aes(self):
        """AES S-Box algebraic degree = 7."""
        degree = SBoxEvaluator.calculate_algebraic_degree(AES_SBOX)
        self.assertEqual(degree, 7)

    def test_sac_aes(self):
        """AES S-Box SAC matrix shape 8x8 dan max deviation = 0.0625."""
        sac_matrix, max_dev = SBoxEvaluator.calculate_sac(AES_SBOX)
        self.assertEqual(sac_matrix.shape, (8, 8))
        self.assertTrue(np.all((sac_matrix >= 0.0) & (sac_matrix <= 1.0)))
        self.assertAlmostEqual(max_dev, 0.0625, places=6)

    def test_bic_considers_all_input_bits(self):
        """BIC harus mengevaluasi korelasi dari semua 8 bit input (bukan hanya bit 7)."""
        # Konstruksi involusi bijektif: y = x ^ (((x & 1) & ((x >> 3) & 1)) * 0b00000110)
        # Saat bit input 0 di-flip, output bit 1 dan 2 sama-sama berubah persis saat bit 3 == 1
        # (varians > 0 dan korelasi Pearson = 1.0), sedangkan saat bit input 7 di-flip,
        # korelasi = 0.0. Implementasi lama yang hanya menyisakan i=7 akan gagal (return 0.0).
        sbox = [x ^ (((x & 1) & ((x >> 3) & 1)) * 0b00000110) for x in range(256)]
        self.assertEqual(sorted(sbox), list(range(256)))
        bic_matrix, max_corr = SBoxEvaluator.calculate_bic(sbox)
        self.assertEqual(bic_matrix.shape, (8, 8))
        self.assertAlmostEqual(max_corr, 1.0, places=6)
        self.assertAlmostEqual(bic_matrix[1, 2], 1.0, places=6)

        # Pastikan juga hasil untuk AES S-Box valid dan simetris
        aes_bic, aes_max = SBoxEvaluator.calculate_bic(AES_SBOX)
        np.testing.assert_allclose(aes_bic, aes_bic.T)
        np.testing.assert_allclose(np.diag(aes_bic), 0.0)
        self.assertAlmostEqual(aes_max, float(np.max(aes_bic)), places=9)

    def test_full_analysis_and_save_report(self):
        """Test full_analysis dan save_report menghasilkan file laporan valid."""
        report = SBoxEvaluator.full_analysis(AES_SBOX)
        self.assertIn('custom', report)
        self.assertIn('aes', report)
        self.assertEqual(report['custom']['nonlinearity'], 112)
        self.assertEqual(report['aes']['differential_uniformity'], 4)
        self.assertTrue(report['custom']['is_bijective'])
        self.assertTrue(report['aes']['is_bijective'])

        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_report_tmp')
        out_path = os.path.join(out_dir, 'sbox_report.txt')
        try:
            SBoxEvaluator.save_report(report, out_path)
            self.assertTrue(os.path.exists(out_path))
            with open(out_path, 'r', encoding='utf-8') as f:
                content = f.read()
            self.assertIn('Nonlinearity (min)', content)
            self.assertIn('Differential Uniformity', content)
            self.assertIn('Bijektif', content)
            self.assertIn('CUSTOM S-BOX (16x16)', content)
        finally:
            if os.path.exists(out_dir):
                shutil.rmtree(out_dir)

    def test_identity_and_constant_sbox_metrics(self):
        """Evaluasi S-Box identitas dan konstan menghasilkan metrik teoretis tepat."""
        id_sbox = list(range(256))
        self.assertEqual(SBoxEvaluator.calculate_nonlinearity(id_sbox), 0)
        self.assertEqual(SBoxEvaluator.calculate_differential_uniformity(id_sbox), 256)
        _, sac_dev = SBoxEvaluator.calculate_sac(id_sbox)
        self.assertAlmostEqual(sac_dev, 0.5, places=9)
        _, bic_corr = SBoxEvaluator.calculate_bic(id_sbox)
        self.assertAlmostEqual(bic_corr, 0.0, places=9)
        self.assertEqual(SBoxEvaluator.calculate_algebraic_degree(id_sbox), 1)

        zero_sbox = [0] * 256
        self.assertEqual(SBoxEvaluator.calculate_nonlinearity(zero_sbox), 0)
        self.assertEqual(SBoxEvaluator.calculate_differential_uniformity(zero_sbox), 256)
        self.assertEqual(SBoxEvaluator.calculate_algebraic_degree(zero_sbox), 0)
        rep = SBoxEvaluator.compare_with_aes(zero_sbox)
        self.assertFalse(rep['custom']['is_bijective'])

    def test_invalid_sbox_raises_value_error(self):
        """S-Box tidak valid (panjang != 256, out-of-range, non-int) memicu ValueError."""
        with self.assertRaises(ValueError):
            SBoxEvaluator.calculate_nonlinearity(list(range(255)))
        bad_range = list(range(256))
        bad_range[0] = 256
        with self.assertRaises(ValueError):
            SBoxEvaluator.calculate_differential_uniformity(bad_range)
        bad_type = [float(x) for x in range(256)]
        with self.assertRaises(ValueError):
            SBoxEvaluator.calculate_sac(bad_type)


class TestAESModified(unittest.TestCase):
    """Test AES-128 modifikasi."""

    def setUp(self):
        """Setup AES instance dengan AES S-Box standar."""
        self.key = bytes(range(16))
        self.aes = ModifiedAES(self.key, AES_SBOX)

    def test_encrypt_decrypt_roundtrip(self):
        """Encrypt lalu decrypt harus menghasilkan plaintext asli."""
        for _ in range(10):
            plaintext = bytes(random.randint(0, 255) for _ in range(16))
            ciphertext = self.aes.encrypt_block(plaintext)
            decrypted = self.aes.decrypt_block(ciphertext)
            self.assertEqual(plaintext, decrypted)

    def test_key_expansion_length(self):
        """Key expansion harus menghasilkan 11 round keys."""
        self.assertEqual(len(self.aes.round_keys), 11)
        for rk in self.aes.round_keys:
            self.assertEqual(len(rk), 4)
            for row in rk:
                self.assertEqual(len(row), 4)

    def test_ciphertext_different_from_plaintext(self):
        """Ciphertext harus berbeda dari plaintext."""
        plaintext = bytes(range(16))
        ciphertext = self.aes.encrypt_block(plaintext)
        self.assertNotEqual(plaintext, ciphertext)

    def test_different_keys_produce_different_ciphertext(self):
        """Kunci berbeda menghasilkan ciphertext berbeda."""
        key2 = bytes([(i + 1) % 256 for i in range(16)])
        aes2 = ModifiedAES(key2, AES_SBOX)
        plaintext = bytes(range(16))
        ct1 = self.aes.encrypt_block(plaintext)
        ct2 = aes2.encrypt_block(plaintext)
        self.assertNotEqual(ct1, ct2)

    def test_mixcolumns_inv_mixcolumns_identity(self):
        """MixColumns lalu InvMixColumns harus menghasilkan state asli."""
        for _ in range(10):
            state = [[random.randint(0, 255) for _ in range(4)] for _ in range(4)]
            original = [row[:] for row in state]
            state = ModifiedAES._mix_columns(state)
            state = ModifiedAES._inv_mix_columns(state)
            self.assertEqual(state, original)

    def test_shiftrows_inv_shiftrows_identity(self):
        """ShiftRows lalu InvShiftRows harus menghasilkan state asli."""
        state = [[random.randint(0, 255) for _ in range(4)] for _ in range(4)]
        original = [row[:] for row in state]
        state = ModifiedAES._shift_rows(state)
        state = ModifiedAES._inv_shift_rows(state)
        self.assertEqual(state, original)

    def test_custom_sbox_roundtrip(self):
        """Roundtrip dengan custom S-Box (random permutation)."""
        sbox = list(range(256))
        random.shuffle(sbox)
        aes_custom = ModifiedAES(self.key, sbox)
        for _ in range(5):
            plaintext = bytes(random.randint(0, 255) for _ in range(16))
            ciphertext = aes_custom.encrypt_block(plaintext)
            decrypted = aes_custom.decrypt_block(ciphertext)
            self.assertEqual(plaintext, decrypted)

    def test_fips197_test_vectors(self):
        """Verifikasi kesesuaian dengan test vector resmi FIPS 197 Appendix B dan C.1."""
        vectors = [
            (
                bytes.fromhex('2b7e151628aed2a6abf7158809cf4f3c'),
                bytes.fromhex('3243f6a8885a308d313198a2e0370734'),
                bytes.fromhex('3925841d02dc09fbdc118597196a0b32'),
            ),
            (
                bytes.fromhex('000102030405060708090a0b0c0d0e0f'),
                bytes.fromhex('00112233445566778899aabbccddeeff'),
                bytes.fromhex('69c4e0d86a7b0430d8cdb78070b4c55a'),
            ),
        ]
        for key, pt, expected_ct in vectors:
            aes = ModifiedAES(key, AES_SBOX)
            ct = aes.encrypt_block(pt)
            self.assertEqual(ct, expected_ct)
            self.assertEqual(aes.decrypt_block(ct), pt)

    def test_invalid_inputs(self):
        """Input tidak valid harus memicu ValueError atau TypeError."""
        with self.assertRaises(ValueError):
            ModifiedAES(b'short', AES_SBOX)
        with self.assertRaises(TypeError):
            ModifiedAES('0123456789abcdef', AES_SBOX)
        with self.assertRaises(ValueError):
            ModifiedAES(self.key, list(range(255)))
        non_bijective = list(range(256))
        non_bijective[1] = 0
        with self.assertRaises(ValueError):
            ModifiedAES(self.key, non_bijective)
        float_sbox = [float(i) for i in range(256)]
        with self.assertRaises(ValueError):
            ModifiedAES(self.key, float_sbox)
        bool_sbox = [False, True] + list(range(2, 256))
        with self.assertRaises(ValueError):
            ModifiedAES(self.key, bool_sbox)
        with self.assertRaises(ValueError):
            self.aes.encrypt_block(b'too_short')
        with self.assertRaises(TypeError):
            self.aes.encrypt_block('0123456789abcdef')
        with self.assertRaises(ValueError):
            self.aes.decrypt_block(b'too_short')
        with self.assertRaises(TypeError):
            self.aes.decrypt_block('0123456789abcdef')


class TestGeneticSBoxGenerator(unittest.TestCase):
    """Test Genetic Algorithm S-Box Generator."""

    def test_fast_metrics_match_evaluator(self):
        """Fungsi evaluasi cepat harus sama persis dengan SBoxEvaluator."""
        rng = random.Random(123)
        rand_sbox = list(range(256))
        rng.shuffle(rand_sbox)
        identity_sbox = list(range(256))

        for sbox in (AES_SBOX, rand_sbox, identity_sbox):
            arr = np.array(sbox, dtype=np.int64)
            self.assertEqual(_fast_nonlinearity(arr), SBoxEvaluator.calculate_nonlinearity(sbox))
            self.assertEqual(_fast_du(arr), SBoxEvaluator.calculate_differential_uniformity(sbox))
            _, sac_dev = SBoxEvaluator.calculate_sac(sbox)
            self.assertAlmostEqual(_fast_sac_deviation(arr), sac_dev, places=9)

    def test_single_fitness_matches_batch_fitness(self):
        """Fitness individu tunggal harus konsisten dengan batch evaluation."""
        ga = GeneticSBoxGenerator(population_size=10, generations=2, seed=7)
        pop = ga._initialize_population()
        pop_arr = np.array(pop, dtype=np.int64)
        batch_fits, _, _, _ = ga._evaluate_batch(pop_arr)
        for ind, bfit in zip(pop, batch_fits):
            self.assertAlmostEqual(ga._fitness(ind), float(bfit), places=5)

    def test_initialize_population_bijective(self):
        """Setiap individu pada populasi awal harus permutasi valid 0-255."""
        ga = GeneticSBoxGenerator(population_size=15, generations=2, seed=42)
        pop = ga._initialize_population()
        self.assertEqual(len(pop), 15)
        expected = list(range(256))
        for ind in pop:
            self.assertEqual(sorted(ind.tolist()), expected)

    def test_order_crossover_preserves_bijection(self):
        """Order Crossover harus selalu menghasilkan permutasi valid 0-255."""
        rng = random.Random(99)
        p1 = list(range(256))
        p2 = list(range(256))
        rng.shuffle(p1)
        rng.shuffle(p2)
        expected = list(range(256))
        for _ in range(10):
            child = GeneticSBoxGenerator._order_crossover(p1, p2, rng=rng)
            self.assertEqual(sorted(child.tolist()), expected)

    def test_swap_mutation_preserves_bijection(self):
        """Swap Mutation menukar 2 posisi dan tetap bijektif."""
        rng = random.Random(55)
        ind = list(range(256))
        before = ind[:]
        mutated = GeneticSBoxGenerator._swap_mutation(ind, rng=rng)
        self.assertEqual(sorted(mutated), list(range(256)))
        diffs = sum(1 for a, b in zip(before, mutated) if a != b)
        self.assertEqual(diffs, 2)

    def test_tournament_selection_small_population(self):
        """Tournament selection aman meski tournament_size > len(population)."""
        ga = GeneticSBoxGenerator(population_size=3, generations=2, tournament_size=5, seed=1)
        pop = ga._initialize_population()
        fits = [1.0, 10.0, 2.0]
        selected = ga._tournament_selection(pop, fits)
        self.assertEqual(sorted(selected.tolist()), list(range(256)))

    def test_evolve_small_run(self):
        """GA evolve menghasilkan S-Box bijektif dan fitness tidak menurun."""
        ga = GeneticSBoxGenerator(population_size=20, generations=10, seed=42)
        best_sbox, history = ga.evolve()

        self.assertEqual(len(best_sbox), 256)
        self.assertEqual(sorted(best_sbox), list(range(256)))
        self.assertIn('best_fitness', history)
        self.assertIn('avg_fitness', history)
        self.assertIn('best_gen', history)
        self.assertEqual(len(history['best_fitness']), 10)
        self.assertEqual(len(history['avg_fitness']), 10)
        # Elitism menjamin best_fitness tidak pernah turun
        for i in range(1, len(history['best_fitness'])):
            self.assertGreaterEqual(
                history['best_fitness'][i], history['best_fitness'][i - 1] - 1e-9
            )

    def test_evolve_tiny_and_invalid_params(self):
        """Edge cases parameter populasi/generasi."""
        with self.assertRaises(ValueError):
            GeneticSBoxGenerator(population_size=0, generations=5)
        with self.assertRaises(ValueError):
            GeneticSBoxGenerator(population_size=5, generations=0)
        with self.assertRaises(ValueError):
            GeneticSBoxGenerator(crossover_rate=1.5)
        with self.assertRaises(ValueError):
            GeneticSBoxGenerator(mutation_rate=-0.1)
        with self.assertRaises(ValueError):
            GeneticSBoxGenerator(elitism_ratio=1.2)
        with self.assertRaises(ValueError):
            GeneticSBoxGenerator(tournament_size=0)

        ga = GeneticSBoxGenerator(population_size=1, generations=3, seed=11)
        best_sbox, history = ga.evolve()
        self.assertEqual(sorted(best_sbox), list(range(256)))
        self.assertEqual(len(history['best_fitness']), 3)

        ga_full_elite = GeneticSBoxGenerator(
            population_size=10, generations=3, elitism_ratio=1.0, seed=12
        )
        best_full, _ = ga_full_elite.evolve()
        self.assertEqual(sorted(best_full), list(range(256)))

    def test_deterministic_seed_and_refine_wht(self):
        """Seed tetap menghasilkan evolusi deterministik dan _refine_wht menjaga NL."""
        ga1 = GeneticSBoxGenerator(population_size=12, generations=5, seed=77)
        ga2 = GeneticSBoxGenerator(population_size=12, generations=5, seed=77)
        sbox1, hist1 = ga1.evolve()
        sbox2, hist2 = ga2.evolve()
        self.assertEqual(sbox1, sbox2)
        self.assertEqual(hist1['best_fitness'], hist2['best_fitness'])

        rng = np.random.default_rng(123)
        start = rng.permutation(256).astype(np.int64)
        nl_before = _fast_nonlinearity(start)
        refined = ga1._refine_wht(start, steps=40)
        self.assertEqual(sorted(refined.tolist()), list(range(256)))
        self.assertGreaterEqual(_fast_nonlinearity(refined), nl_before)

    def test_evolve_progress_callback(self):
        """progress_callback dipanggil setiap generasi dengan argumen lengkap."""
        calls = []

        def cb(gen, total, best_gen_f, avg_f, best_ever_f, metrics):
            calls.append((gen, total, best_gen_f, avg_f, best_ever_f, metrics))

        ga = GeneticSBoxGenerator(population_size=10, generations=4, seed=21)
        sbox, history = ga.evolve(progress_callback=cb)
        self.assertEqual(sorted(sbox), list(range(256)))
        self.assertEqual(len(calls), 4)
        self.assertEqual([c[0] for c in calls], [0, 1, 2, 3])
        self.assertTrue(all(c[1] == 4 for c in calls))
        self.assertAlmostEqual(calls[-1][4], max(history['best_fitness']), places=9)


class TestImageCrypto(unittest.TestCase):
    """Test enkripsi/dekripsi gambar."""

    @classmethod
    def setUpClass(cls):
        """Buat gambar test."""
        cls.test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_temp')
        os.makedirs(cls.test_dir, exist_ok=True)

        # Buat gambar test 32x32
        img_data = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
        cls.test_img_path = os.path.join(cls.test_dir, 'test_input.png')
        Image.fromarray(img_data).save(cls.test_img_path)

        # Setup AES
        key = bytes(range(16))
        cls.aes = ModifiedAES(key, AES_SBOX)
        cls.crypto = ImageCrypto(cls.aes)

    def _test_mode(self, mode):
        """Test enkripsi/dekripsi roundtrip untuk satu mode."""
        enc_path = os.path.join(self.test_dir, f'test_enc_{mode.lower()}.png')
        dec_path = os.path.join(self.test_dir, f'test_dec_{mode.lower()}.png')

        # Encrypt
        metadata = self.crypto.encrypt_image(self.test_img_path, enc_path, mode=mode)
        self.assertTrue(os.path.exists(enc_path))

        # Decrypt
        self.crypto.decrypt_image(enc_path, dec_path, metadata, mode=mode)
        self.assertTrue(os.path.exists(dec_path))

        # Verify pixel-perfect
        with Image.open(self.test_img_path) as im_orig:
            orig = np.array(im_orig.convert('RGB'))
        with Image.open(dec_path) as im_dec:
            dec = np.array(im_dec.convert('RGB'))
        np.testing.assert_array_equal(
            orig, dec, err_msg=f"Mode {mode}: gambar terdekripsi tidak identik dengan asli"
        )

    def test_ecb_roundtrip(self):
        """Test ECB encrypt/decrypt roundtrip."""
        self._test_mode('ECB')

    def test_cbc_roundtrip(self):
        """Test CBC encrypt/decrypt roundtrip."""
        self._test_mode('CBC')

    def test_ctr_roundtrip(self):
        """Test CTR encrypt/decrypt roundtrip."""
        self._test_mode('CTR')

    def test_ofb_roundtrip(self):
        """Test OFB encrypt/decrypt roundtrip."""
        self._test_mode('OFB')

    def test_encrypted_different_from_original(self):
        """Gambar terenkripsi harus berbeda dari asli."""
        enc_path = os.path.join(self.test_dir, 'test_enc_diff.png')
        self.crypto.encrypt_image(self.test_img_path, enc_path, mode='ECB')

        with Image.open(self.test_img_path) as im_orig:
            orig = np.array(im_orig.convert('RGB'))
        with Image.open(enc_path) as im_enc:
            enc = np.array(im_enc.convert('RGB'))
        self.assertFalse(np.array_equal(orig, enc))

    def test_non_multiple_16_image_all_modes(self):
        """Test roundtrip gambar berdimensi bukan kelipatan 16 byte (17x13x3 = 663 bytes)."""
        odd_data = np.random.randint(0, 256, (13, 17, 3), dtype=np.uint8)
        odd_path = os.path.join(self.test_dir, 'odd_input.png')
        Image.fromarray(odd_data).save(odd_path)

        for mode in ('ECB', 'CBC', 'CTR', 'OFB'):
            enc_path = os.path.join(self.test_dir, f'odd_enc_{mode.lower()}.png')
            dec_path = os.path.join(self.test_dir, f'odd_dec_{mode.lower()}.png')
            self.crypto.encrypt_image(odd_path, enc_path, mode=mode)
            # Test auto-load metadata=None dan mode=None dari .meta.json
            self.crypto.decrypt_image(enc_path, dec_path)
            with Image.open(dec_path) as im_dec:
                dec = np.array(im_dec.convert('RGB'))
            np.testing.assert_array_equal(odd_data, dec)

    def test_grayscale_rgba_and_1x1_images(self):
        """Test roundtrip gambar grayscale, RGBA, 1x1, dan nested output directory."""
        nested_dir = os.path.join(self.test_dir, 'nested', 'sub')
        gray_arr = np.random.randint(0, 256, (11, 9), dtype=np.uint8)
        gray_path = os.path.join(self.test_dir, 'gray.png')
        Image.fromarray(gray_arr).save(gray_path)

        enc_gray = os.path.join(nested_dir, 'gray_enc.png')
        dec_gray = os.path.join(nested_dir, 'gray_dec.png')
        self.crypto.encrypt_image(gray_path, enc_gray, mode='CBC')
        self.crypto.decrypt_image(enc_gray, dec_gray)
        with Image.open(gray_path) as im_g, Image.open(dec_gray) as im_dg:
            np.testing.assert_array_equal(
                np.array(im_g.convert('RGB')), np.array(im_dg.convert('RGB'))
            )

        tiny_arr = np.array([[[10, 20, 30, 128]]], dtype=np.uint8)
        tiny_path = os.path.join(self.test_dir, 'tiny_rgba.png')
        Image.fromarray(tiny_arr).save(tiny_path)
        for mode in ('ECB', 'CBC', 'CTR', 'OFB'):
            ep = os.path.join(nested_dir, f'tiny_{mode.lower()}.png')
            dp = os.path.join(nested_dir, f'tiny_dec_{mode.lower()}.png')
            self.crypto.encrypt_image(tiny_path, ep, mode=mode)
            self.crypto.decrypt_image(ep, dp)
            m = ImageCrypto.calculate_image_metrics(tiny_path, ep, dp)
            self.assertEqual(m['psnr_decrypted'], float('inf'))
            self.assertEqual(m['correlation_encrypted'], 0.0)

    def test_calculate_image_metrics(self):
        """Test perhitungan metrik kualitas enkripsi/dekripsi gambar."""
        enc_path = os.path.join(self.test_dir, 'metrics_enc.png')
        dec_path = os.path.join(self.test_dir, 'metrics_dec.png')
        meta = self.crypto.encrypt_image(self.test_img_path, enc_path, mode='CBC')
        self.crypto.decrypt_image(enc_path, dec_path, meta, mode='CBC')

        metrics = ImageCrypto.calculate_image_metrics(self.test_img_path, enc_path, dec_path)
        self.assertEqual(metrics['psnr_decrypted'], float('inf'))
        self.assertGreater(metrics['entropy_encrypted'], 7.0)
        self.assertLess(metrics['psnr_encrypted'], 20.0)
        self.assertLess(abs(metrics['correlation_encrypted']), 0.3)
        self.assertGreater(metrics['histogram_chi_squared'], 0.0)

    def test_invalid_mode_and_padding_errors(self):
        """Error handling untuk mode tidak dikenal, mismatch mode, truncated, dan padding korup."""
        enc_path = os.path.join(self.test_dir, 'err_enc.png')
        dec_path = os.path.join(self.test_dir, 'err_dec.png')
        with self.assertRaises(ValueError):
            self.crypto.encrypt_image(self.test_img_path, enc_path, mode='INVALID')

        meta = self.crypto.encrypt_image(self.test_img_path, enc_path, mode='ECB')
        with self.assertRaises(ValueError):
            self.crypto.decrypt_image(enc_path, dec_path, meta, mode='INVALID')

        cbc_enc = os.path.join(self.test_dir, 'err_cbc.png')
        cbc_meta = self.crypto.encrypt_image(self.test_img_path, cbc_enc, mode='CBC')
        with self.assertRaises(ValueError):
            self.crypto.decrypt_image(cbc_enc, dec_path, cbc_meta, mode='CTR')
        with self.assertRaises(ValueError):
            self.crypto.decrypt_image(cbc_enc, dec_path, cbc_meta, mode='OFB')

        ctr_enc = os.path.join(self.test_dir, 'err_ctr.png')
        ctr_meta = self.crypto.encrypt_image(self.test_img_path, ctr_enc, mode='CTR')
        with open(ctr_enc + '.enc', 'wb') as f:
            f.write(b'short')
        with self.assertRaises(ValueError):
            self.crypto.decrypt_image(ctr_enc, dec_path, ctr_meta, mode='CTR')

        with self.assertRaises(ValueError):
            ImageCrypto._unpad(b'')
        with self.assertRaises(ValueError):
            ImageCrypto._unpad(b'\x00' * 16)
        with self.assertRaises(ValueError):
            ImageCrypto._unpad(b'A' * 14 + b'\x02\x03')
        with self.assertRaises(ValueError):
            self.crypto._decrypt_ecb(b'short', {})
        with self.assertRaises(ValueError):
            self.crypto._decrypt_cbc(b'', {'iv': '00' * 16})
        with self.assertRaises(ValueError):
            self.crypto._decrypt_cbc(b'A' * 16, {})
        with self.assertRaises(ValueError):
            self.crypto._decrypt_cbc(b'A' * 16, {'iv': '00' * 8})
        with self.assertRaises(ValueError):
            self.crypto._decrypt_ctr(b'A' * 16, {'nonce': '00' * 4})
        with self.assertRaises(ValueError):
            self.crypto._decrypt_ofb(b'A' * 16, {'iv': 'zzzz'})

    @classmethod
    def tearDownClass(cls):
        """Bersihkan file test."""
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir)


if __name__ == '__main__':
    unittest.main()
