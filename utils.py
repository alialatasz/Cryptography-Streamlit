"""
Utility functions untuk operasi aritmatika GF(2^8) dan konversi bit.
"""


def gf_mult(a, b, mod_poly=0x11B):
    """Perkalian di GF(2^8) dengan polynomial modular.

    Args:
        a: Operand pertama (0-255)
        b: Operand kedua (0-255)
        mod_poly: Polynomial modular (default: x^8 + x^4 + x^3 + x + 1 = 0x11B)

    Returns:
        Hasil perkalian di GF(2^8)
    """
    result = 0
    a = a & 0xFF
    b = b & 0xFF
    while b:
        if b & 1:
            result ^= a
        a <<= 1
        if a & 0x100:
            a ^= mod_poly
        b >>= 1
    return result & 0xFF


def xtime(a):
    """Perkalian dengan x (0x02) di GF(2^8).

    Equivalent to gf_mult(a, 0x02) but faster.

    Args:
        a: Nilai input (0-255)

    Returns:
        Hasil perkalian dengan 0x02 di GF(2^8)
    """
    a = a & 0xFF
    result = a << 1
    if result & 0x100:
        result ^= 0x11B
    return result & 0xFF


def int_to_bits(val, width=8):
    """Konversi integer ke list of bits.

    Args:
        val: Nilai integer
        width: Lebar bit (default: 8)

    Returns:
        List of bits (MSB first)
    """
    return [(val >> (width - 1 - i)) & 1 for i in range(width)]


def bits_to_int(bits):
    """Konversi list of bits ke integer.

    Args:
        bits: List of bits (MSB first)

    Returns:
        Nilai integer
    """
    result = 0
    for bit in bits:
        result = (result << 1) | (bit & 1)
    return result
