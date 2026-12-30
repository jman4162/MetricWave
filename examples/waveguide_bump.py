"""Hide a bump in a WR-90 waveguide, then see what is left with materials one can buy."""

from __future__ import annotations

# Process permittivity and typical loss tangent at 10 GHz, read on 2026-12-30 from
# https://rogerscorp.com/advanced-electronics-solutions/rt-duroid-laminates (5880LZ, 5880, 6002)
# https://rogerscorp.com/advanced-electronics-solutions/ro3000-series-laminates/ro3035-laminates
LAMINATES = {
    "air": 1.0 + 0j,
    "RT/duroid 5880LZ": 2.00 * (1 - 0.0021j),
    "RT/duroid 5880": 2.20 * (1 - 0.0009j),
    "RT/duroid 6002": 2.94 * (1 - 0.0012j),
    "RO3035": 3.50 * (1 - 0.0015j),
}
