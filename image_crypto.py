"""
Enkripsi dan dekripsi gambar menggunakan AES-128 modifikasi.
Mendukung mode ECB, CBC, CTR, dan OFB.
"""

import os
import json
import numpy as np
from PIL import Image
from aes_modified import ModifiedAES


class ImageCrypto:
    """Kelas untuk enkripsi dan dekripsi gambar."""

    def __init__(self, aes: ModifiedAES):
        """
        Args:
            aes: Instance ModifiedAES yang sudah diinisialisasi
        """
        self.aes = aes

    @staticmethod
    def _pad(data, block_size=16):
        """PKCS7 padding."""
        pad_len = block_size - (len(data) % block_size)
        return data + bytes([pad_len] * pad_len)

    @staticmethod
    def _unpad(data):
        """Remove PKCS7 padding."""
        if not data:
            raise ValueError("Invalid padding: empty data")
        pad_len = data[-1]
        if pad_len < 1 or pad_len > 16 or len(data) < pad_len:
            raise ValueError("Invalid padding")
        # Verify padding
        for i in range(pad_len):
            if data[-(i + 1)] != pad_len:
                raise ValueError("Invalid padding")
        return data[:-pad_len]

    @staticmethod
    def _xor_bytes(a, b):
        """XOR dua byte sequences."""
        return bytes(x ^ y for x, y in zip(a, b))

    @staticmethod
    def _increment_counter(counter):
        """Increment counter block (big-endian)."""
        c = bytearray(counter)
        for i in range(15, -1, -1):
            c[i] = (c[i] + 1) & 0xFF
            if c[i] != 0:
                break
        return bytes(c)

    def _encrypt_ecb(self, data):
        """Enkripsi mode ECB."""
        padded = self._pad(data)
        result = bytearray()
        for i in range(0, len(padded), 16):
            block = padded[i:i + 16]
            encrypted = self.aes.encrypt_block(block)
            result.extend(encrypted)
        return bytes(result), {}

    def _decrypt_ecb(self, data, extra):
        """Dekripsi mode ECB."""
        if len(data) == 0 or len(data) % 16 != 0:
            raise ValueError("Panjang ciphertext ECB harus kelipatan 16 byte dan tidak kosong")
        result = bytearray()
        for i in range(0, len(data), 16):
            block = data[i:i + 16]
            decrypted = self.aes.decrypt_block(block)
            result.extend(decrypted)
        return self._unpad(bytes(result))

    def _encrypt_cbc(self, data):
        """Enkripsi mode CBC."""
        iv = os.urandom(16)
        padded = self._pad(data)
        result = bytearray()
        prev = iv
        for i in range(0, len(padded), 16):
            block = padded[i:i + 16]
            xored = self._xor_bytes(block, prev)
            encrypted = self.aes.encrypt_block(xored)
            result.extend(encrypted)
            prev = encrypted
        return bytes(result), {'iv': iv.hex()}

    def _decrypt_cbc(self, data, extra):
        """Dekripsi mode CBC."""
        if len(data) == 0 or len(data) % 16 != 0:
            raise ValueError("Panjang ciphertext CBC harus kelipatan 16 byte dan tidak kosong")
        if 'iv' not in extra:
            raise ValueError("Metadata CBC harus memiliki field 'iv'")
        try:
            iv = bytes.fromhex(extra['iv'])
        except (TypeError, ValueError) as exc:
            raise ValueError("Format IV CBC tidak valid") from exc
        if len(iv) != 16:
            raise ValueError("IV CBC harus 16 byte")
        result = bytearray()
        prev = iv
        for i in range(0, len(data), 16):
            block = data[i:i + 16]
            decrypted = self.aes.decrypt_block(block)
            plaintext = self._xor_bytes(decrypted, prev)
            result.extend(plaintext)
            prev = block
        return self._unpad(bytes(result))

    def _encrypt_ctr(self, data):
        """Enkripsi mode CTR."""
        nonce = os.urandom(8)
        counter = nonce + b'\x00' * 8
        result = bytearray()
        for i in range(0, len(data), 16):
            block = data[i:i + 16]
            keystream = self.aes.encrypt_block(counter)
            encrypted = self._xor_bytes(block, keystream[:len(block)])
            result.extend(encrypted)
            counter = self._increment_counter(counter)
        return bytes(result), {'nonce': nonce.hex()}

    def _decrypt_ctr(self, data, extra):
        """Dekripsi mode CTR (sama dengan enkripsi)."""
        if 'nonce' not in extra:
            raise ValueError("Metadata CTR harus memiliki field 'nonce'")
        try:
            nonce = bytes.fromhex(extra['nonce'])
        except (TypeError, ValueError) as exc:
            raise ValueError("Format nonce CTR tidak valid") from exc
        if len(nonce) != 8:
            raise ValueError("Nonce CTR harus 8 byte")
        counter = nonce + b'\x00' * 8
        result = bytearray()
        for i in range(0, len(data), 16):
            block = data[i:i + 16]
            keystream = self.aes.encrypt_block(counter)
            decrypted = self._xor_bytes(block, keystream[:len(block)])
            result.extend(decrypted)
            counter = self._increment_counter(counter)
        return bytes(result)

    def _encrypt_ofb(self, data):
        """Enkripsi mode OFB."""
        iv = os.urandom(16)
        result = bytearray()
        feedback = iv
        for i in range(0, len(data), 16):
            block = data[i:i + 16]
            feedback = self.aes.encrypt_block(feedback)
            encrypted = self._xor_bytes(block, feedback[:len(block)])
            result.extend(encrypted)
        return bytes(result), {'iv': iv.hex()}

    def _decrypt_ofb(self, data, extra):
        """Dekripsi mode OFB (sama dengan enkripsi)."""
        if 'iv' not in extra:
            raise ValueError("Metadata OFB harus memiliki field 'iv'")
        try:
            iv = bytes.fromhex(extra['iv'])
        except (TypeError, ValueError) as exc:
            raise ValueError("Format IV OFB tidak valid") from exc
        if len(iv) != 16:
            raise ValueError("IV OFB harus 16 byte")
        result = bytearray()
        feedback = iv
        for i in range(0, len(data), 16):
            block = data[i:i + 16]
            feedback = self.aes.encrypt_block(feedback)
            decrypted = self._xor_bytes(block, feedback[:len(block)])
            result.extend(decrypted)
        return bytes(result)

    def encrypt_image(self, input_path, output_path, mode='ECB'):
        """Enkripsi gambar.

        Args:
            input_path: Path gambar input
            output_path: Path gambar output (encrypted)
            mode: Mode enkripsi ('ECB', 'CBC', 'CTR', 'OFB')

        Returns:
            Dict metadata (height, width, channels, padding, iv/nonce)
        """
        # Baca gambar
        with Image.open(input_path) as raw_img:
            img = raw_img.convert('RGB')
        width, height = img.size
        img_data = np.array(img, dtype=np.uint8)
        channels = img_data.shape[2] if len(img_data.shape) > 2 else 1

        # Flatten ke bytes
        raw_bytes = img_data.tobytes()

        # Enkripsi
        mode = mode.upper()
        encrypt_fn = {
            'ECB': self._encrypt_ecb,
            'CBC': self._encrypt_cbc,
            'CTR': self._encrypt_ctr,
            'OFB': self._encrypt_ofb,
        }

        if mode not in encrypt_fn:
            raise ValueError(f"Mode tidak dikenal: {mode}")

        encrypted_bytes, extra = encrypt_fn[mode](raw_bytes)

        # Metadata
        metadata = {
            'height': height,
            'width': width,
            'channels': channels,
            'original_size': len(raw_bytes),
            'encrypted_size': len(encrypted_bytes),
            'mode': mode,
        }
        metadata.update(extra)

        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # Simpan encrypted data sebagai file biner
        enc_data_path = output_path + '.enc'
        with open(enc_data_path, 'wb') as f:
            f.write(encrypted_bytes)

        # Simpan metadata sebagai JSON
        meta_path = output_path + '.meta.json'
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)

        # Buat visualisasi gambar terenkripsi
        # Crop/pad encrypted bytes ke ukuran gambar asli
        vis_size = height * width * channels
        if len(encrypted_bytes) >= vis_size:
            vis_bytes = encrypted_bytes[:vis_size]
        else:
            vis_bytes = encrypted_bytes + bytes(vis_size - len(encrypted_bytes))

        enc_img = np.frombuffer(vis_bytes, dtype=np.uint8)[:vis_size]
        enc_img = enc_img.reshape((height, width, channels))
        Image.fromarray(enc_img).save(output_path)

        return metadata

    def decrypt_image(self, input_path, output_path, metadata=None, mode=None):
        """Dekripsi gambar.

        Args:
            input_path: Path gambar terenkripsi (base path, without .enc)
            output_path: Path gambar output (decrypted)
            metadata: Dict metadata dari encrypt_image (opsional; dibaca dari .meta.json jika None)
            mode: Mode dekripsi (opsional; diambil dari metadata['mode'] jika None)
        """
        if metadata is None:
            meta_path = input_path + '.meta.json'
            with open(meta_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)

        meta_mode = metadata.get('mode')
        if mode is None:
            mode = meta_mode if meta_mode is not None else 'ECB'
        mode = mode.upper()

        decrypt_fn = {
            'ECB': self._decrypt_ecb,
            'CBC': self._decrypt_cbc,
            'CTR': self._decrypt_ctr,
            'OFB': self._decrypt_ofb,
        }

        if mode not in decrypt_fn:
            raise ValueError(f"Mode tidak dikenal: {mode}")

        if meta_mode is not None and mode != str(meta_mode).upper():
            raise ValueError(
                f"Mode dekripsi tidak cocok: diminta '{mode}', "
                f"tetapi metadata mencatat '{meta_mode}'"
            )

        # Baca encrypted data dari file biner
        enc_data_path = input_path + '.enc'
        with open(enc_data_path, 'rb') as f:
            encrypted_bytes = f.read()

        decrypted_bytes = decrypt_fn[mode](encrypted_bytes, metadata)

        height = metadata['height']
        width = metadata['width']
        channels = metadata['channels']
        expected_size = height * width * channels
        original_size = metadata.get('original_size', expected_size)

        if original_size != expected_size:
            raise ValueError(
                f"Metadata tidak konsisten: original_size={original_size} "
                f"!= dimensi {height}x{width}x{channels} ({expected_size})"
            )
        if len(decrypted_bytes) < original_size:
            raise ValueError(
                f"Data terdekripsi terpotong: {len(decrypted_bytes)} byte "
                f"< {original_size} byte yang dibutuhkan"
            )

        decrypted_bytes = decrypted_bytes[:original_size]

        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        dec_img = np.frombuffer(decrypted_bytes, dtype=np.uint8)
        dec_img = dec_img.reshape((height, width, channels))
        Image.fromarray(dec_img).save(output_path)

    @staticmethod
    def calculate_image_metrics(original_path, encrypted_path, decrypted_path):
        """Hitung metrik kualitas enkripsi/dekripsi gambar.

        Args:
            original_path: Path gambar asli
            encrypted_path: Path gambar terenkripsi (visualisasi PNG)
            decrypted_path: Path gambar terdekripsi

        Returns:
            Dict berisi PSNR, entropy, correlation, histogram_uniformity
        """
        with Image.open(original_path) as im_orig:
            orig = np.array(im_orig.convert('RGB'), dtype=np.float64)
        with Image.open(encrypted_path) as im_enc:
            enc = np.array(im_enc.convert('RGB'), dtype=np.float64)
        with Image.open(decrypted_path) as im_dec:
            dec = np.array(im_dec.convert('RGB'), dtype=np.float64)

        if orig.shape != dec.shape or orig.shape != enc.shape:
            raise ValueError(
                f"Dimensi gambar tidak cocok: orig={orig.shape}, "
                f"enc={enc.shape}, dec={dec.shape}"
            )

        metrics = {}

        # 1. PSNR antara original dan decrypted
        mse = np.mean((orig - dec) ** 2)
        if mse == 0:
            metrics['psnr_decrypted'] = float('inf')
        else:
            metrics['psnr_decrypted'] = 10 * np.log10(255.0 ** 2 / mse)

        # 2. Entropy gambar terenkripsi
        enc_flat = enc.astype(np.uint8).flatten()
        hist = np.bincount(enc_flat, minlength=256).astype(np.float64)
        hist = hist / hist.sum()
        # Avoid log(0)
        mask = hist > 0
        entropy = -np.sum(hist[mask] * np.log2(hist[mask]))
        metrics['entropy_encrypted'] = entropy

        # 3. Korelasi piksel bersebelahan (horizontal) pada gambar terenkripsi
        enc_gray = np.mean(enc, axis=2) if len(enc.shape) == 3 else enc
        _, cols = enc_gray.shape
        if cols > 1:
            x = enc_gray[:, :-1].flatten()
            y = enc_gray[:, 1:].flatten()
            if np.std(x) == 0 or np.std(y) == 0:
                corr = 0.0
            else:
                corr = np.corrcoef(x, y)[0, 1]
            metrics['correlation_encrypted'] = float(corr)
        else:
            metrics['correlation_encrypted'] = 0.0

        # 4. Histogram uniformity (chi-squared test approximation)
        expected = len(enc_flat) / 256.0
        hist_counts = np.bincount(enc_flat, minlength=256).astype(np.float64)
        chi_sq = np.sum((hist_counts - expected) ** 2 / expected)
        metrics['histogram_chi_squared'] = float(chi_sq)

        # 5. PSNR antara original dan encrypted (should be low)
        mse_enc = np.mean((orig - enc) ** 2)
        if mse_enc == 0:
            metrics['psnr_encrypted'] = float('inf')
        else:
            metrics['psnr_encrypted'] = 10 * np.log10(255.0 ** 2 / mse_enc)

        return metrics
