"""
Implementasi AES-128 modifikasi dengan S-Box kustom.
Sesuai spesifikasi FIPS 197 dengan substitusi S-Box.
"""

import numpy as np
from utils import gf_mult


# AES Round Constants
RCON = [
    0x01, 0x02, 0x04, 0x08, 0x10,
    0x20, 0x40, 0x80, 0x1B, 0x36
]

# Precomputed GF(2^8) multiplication lookup tables for MixColumns / InvMixColumns
_GF_MUL2 = tuple(gf_mult(2, x) for x in range(256))
_GF_MUL3 = tuple(gf_mult(3, x) for x in range(256))
_GF_MUL9 = tuple(gf_mult(9, x) for x in range(256))
_GF_MUL11 = tuple(gf_mult(11, x) for x in range(256))
_GF_MUL13 = tuple(gf_mult(13, x) for x in range(256))
_GF_MUL14 = tuple(gf_mult(14, x) for x in range(256))


class ModifiedAES:
    """AES-128 dengan S-Box kustom.

    Mendukung enkripsi dan dekripsi blok 16-byte.
    State disimpan dalam format column-major sesuai FIPS 197:
    state[row][col] = input[row + 4*col]
    """

    def __init__(self, key: bytes, sbox: list):
        """
        Args:
            key: Kunci 16-byte (AES-128)
            sbox: Custom S-Box (list of 256 integers, permutasi 0-255)
        """
        if not isinstance(key, (bytes, bytearray, memoryview)):
            raise TypeError("Kunci harus bertipe bytes, bytearray, atau memoryview")
        key = bytes(key)
        if len(key) != 16:
            raise ValueError("Kunci harus 16 byte (AES-128)")
        if len(sbox) != 256:
            raise ValueError("S-Box harus berisi 256 elemen")

        validated_sbox = []
        for val in sbox:
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                raise ValueError("Setiap elemen S-Box harus berupa integer 0-255")
            validated_sbox.append(int(val))

        self.sbox = validated_sbox
        if sorted(self.sbox) != list(range(256)):
            raise ValueError("S-Box harus merupakan permutasi bijektif 0-255")
        self.inv_sbox = self._compute_inverse_sbox(self.sbox)
        self.round_keys = self._key_expansion(key)

    @staticmethod
    def _compute_inverse_sbox(sbox):
        """Hitung inverse S-Box.

        inv_sbox[sbox[i]] = i
        """
        inv_sbox = [0] * 256
        for i in range(256):
            inv_sbox[sbox[i]] = i
        return inv_sbox

    def _key_expansion(self, key):
        """AES-128 Key Expansion.

        Menghasilkan 11 round keys (44 words / 176 bytes).
        Menggunakan custom S-Box untuk SubWord.

        Args:
            key: 16-byte key

        Returns:
            List of 11 round keys, each 4x4 state matrix
        """
        # Key schedule words (44 words for AES-128)
        w = [0] * 44

        # Initialize first 4 words from key
        for i in range(4):
            w[i] = (key[4 * i] << 24) | (key[4 * i + 1] << 16) | \
                   (key[4 * i + 2] << 8) | key[4 * i + 3]

        for i in range(4, 44):
            temp = w[i - 1]
            if i % 4 == 0:
                # RotWord
                temp = ((temp << 8) | (temp >> 24)) & 0xFFFFFFFF
                # SubWord using custom S-Box
                temp = (self.sbox[(temp >> 24) & 0xFF] << 24) | \
                       (self.sbox[(temp >> 16) & 0xFF] << 16) | \
                       (self.sbox[(temp >> 8) & 0xFF] << 8) | \
                       self.sbox[temp & 0xFF]
                # XOR with Rcon
                temp ^= (RCON[i // 4 - 1] << 24)
            w[i] = w[i - 4] ^ temp

        # Convert words to round key state matrices
        round_keys = []
        for rk in range(11):
            state = [[0] * 4 for _ in range(4)]
            for col in range(4):
                word = w[rk * 4 + col]
                state[0][col] = (word >> 24) & 0xFF
                state[1][col] = (word >> 16) & 0xFF
                state[2][col] = (word >> 8) & 0xFF
                state[3][col] = word & 0xFF
            round_keys.append(state)

        return round_keys

    def _sub_bytes(self, state):
        """SubBytes — substitusi setiap byte menggunakan custom S-Box."""
        for i in range(4):
            for j in range(4):
                state[i][j] = self.sbox[state[i][j]]
        return state

    def _inv_sub_bytes(self, state):
        """InvSubBytes — substitusi menggunakan inverse S-Box."""
        for i in range(4):
            for j in range(4):
                state[i][j] = self.inv_sbox[state[i][j]]
        return state

    @staticmethod
    def _shift_rows(state):
        """ShiftRows — geser baris ke kiri.

        Row 0: no shift
        Row 1: shift left 1
        Row 2: shift left 2
        Row 3: shift left 3
        """
        state[1] = state[1][1:] + state[1][:1]
        state[2] = state[2][2:] + state[2][:2]
        state[3] = state[3][3:] + state[3][:3]
        return state

    @staticmethod
    def _inv_shift_rows(state):
        """InvShiftRows — geser baris ke kanan.

        Row 0: no shift
        Row 1: shift right 1
        Row 2: shift right 2
        Row 3: shift right 3
        """
        state[1] = state[1][-1:] + state[1][:-1]
        state[2] = state[2][-2:] + state[2][:-2]
        state[3] = state[3][-3:] + state[3][:-3]
        return state

    @staticmethod
    def _mix_columns(state):
        """MixColumns — perkalian matrix di GF(2^8).

        Matriks:
        [2 3 1 1]
        [1 2 3 1]
        [1 1 2 3]
        [3 1 1 2]
        """
        for col in range(4):
            s0 = state[0][col]
            s1 = state[1][col]
            s2 = state[2][col]
            s3 = state[3][col]

            state[0][col] = _GF_MUL2[s0] ^ _GF_MUL3[s1] ^ s2 ^ s3
            state[1][col] = s0 ^ _GF_MUL2[s1] ^ _GF_MUL3[s2] ^ s3
            state[2][col] = s0 ^ s1 ^ _GF_MUL2[s2] ^ _GF_MUL3[s3]
            state[3][col] = _GF_MUL3[s0] ^ s1 ^ s2 ^ _GF_MUL2[s3]

        return state

    @staticmethod
    def _inv_mix_columns(state):
        """InvMixColumns — inverse perkalian matrix di GF(2^8).

        Matriks:
        [14 11 13  9]
        [ 9 14 11 13]
        [13  9 14 11]
        [11 13  9 14]
        """
        for col in range(4):
            s0 = state[0][col]
            s1 = state[1][col]
            s2 = state[2][col]
            s3 = state[3][col]

            state[0][col] = _GF_MUL14[s0] ^ _GF_MUL11[s1] ^ _GF_MUL13[s2] ^ _GF_MUL9[s3]
            state[1][col] = _GF_MUL9[s0] ^ _GF_MUL14[s1] ^ _GF_MUL11[s2] ^ _GF_MUL13[s3]
            state[2][col] = _GF_MUL13[s0] ^ _GF_MUL9[s1] ^ _GF_MUL14[s2] ^ _GF_MUL11[s3]
            state[3][col] = _GF_MUL11[s0] ^ _GF_MUL13[s1] ^ _GF_MUL9[s2] ^ _GF_MUL14[s3]

        return state

    @staticmethod
    def _add_round_key(state, round_key):
        """AddRoundKey — XOR state dengan round key."""
        for i in range(4):
            for j in range(4):
                state[i][j] ^= round_key[i][j]
        return state

    @staticmethod
    def _bytes_to_state(data):
        """Konversi 16 bytes ke state matrix (column-major).

        state[row][col] = data[row + 4*col]
        """
        state = [[0] * 4 for _ in range(4)]
        for col in range(4):
            for row in range(4):
                state[row][col] = data[row + 4 * col]
        return state

    @staticmethod
    def _state_to_bytes(state):
        """Konversi state matrix ke 16 bytes (column-major)."""
        result = bytearray(16)
        for col in range(4):
            for row in range(4):
                result[row + 4 * col] = state[row][col]
        return bytes(result)

    def encrypt_block(self, plaintext: bytes) -> bytes:
        """Enkripsi satu blok 16 byte.

        Proses:
        1. Initial AddRoundKey (round key 0)
        2. 9 rounds: SubBytes → ShiftRows → MixColumns → AddRoundKey
        3. Final round: SubBytes → ShiftRows → AddRoundKey (tanpa MixColumns)

        Args:
            plaintext: 16 bytes plaintext

        Returns:
            16 bytes ciphertext
        """
        if not isinstance(plaintext, (bytes, bytearray, memoryview)):
            raise TypeError("Plaintext harus bertipe bytes, bytearray, atau memoryview")
        if len(plaintext) != 16:
            raise ValueError("Plaintext harus 16 byte")

        state = self._bytes_to_state(plaintext)

        # Initial AddRoundKey
        state = self._add_round_key(state, self.round_keys[0])

        # Rounds 1-9
        for rnd in range(1, 10):
            state = self._sub_bytes(state)
            state = self._shift_rows(state)
            state = self._mix_columns(state)
            state = self._add_round_key(state, self.round_keys[rnd])

        # Final round (no MixColumns)
        state = self._sub_bytes(state)
        state = self._shift_rows(state)
        state = self._add_round_key(state, self.round_keys[10])

        return self._state_to_bytes(state)

    def decrypt_block(self, ciphertext: bytes) -> bytes:
        """Dekripsi satu blok 16 byte.

        Proses:
        1. Initial AddRoundKey (round key 10)
        2. 9 rounds: InvShiftRows → InvSubBytes → AddRoundKey → InvMixColumns
        3. Final round: InvShiftRows → InvSubBytes → AddRoundKey (tanpa InvMixColumns)

        Args:
            ciphertext: 16 bytes ciphertext

        Returns:
            16 bytes plaintext
        """
        if not isinstance(ciphertext, (bytes, bytearray, memoryview)):
            raise TypeError("Ciphertext harus bertipe bytes, bytearray, atau memoryview")
        if len(ciphertext) != 16:
            raise ValueError("Ciphertext harus 16 byte")

        state = self._bytes_to_state(ciphertext)

        # Initial AddRoundKey with key 10
        state = self._add_round_key(state, self.round_keys[10])

        # Rounds 9 down to 1
        for rnd in range(9, 0, -1):
            state = self._inv_shift_rows(state)
            state = self._inv_sub_bytes(state)
            state = self._add_round_key(state, self.round_keys[rnd])
            state = self._inv_mix_columns(state)

        # Final round (no InvMixColumns)
        state = self._inv_shift_rows(state)
        state = self._inv_sub_bytes(state)
        state = self._add_round_key(state, self.round_keys[0])

        return self._state_to_bytes(state)
