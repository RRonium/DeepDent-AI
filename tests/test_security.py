import io
import struct
import zlib

import pytest
from PIL import Image

import app


def test_rejects_other_formats_even_if_renamed():
    for fmt in ("TIFF", "GIF", "BMP"):
        buf = io.BytesIO()
        Image.new("L", (800, 400)).save(buf, fmt)
        buf.seek(0)
        buf.name = "scan.png"
        with pytest.raises(ValueError):
            app.load_image(buf)


def test_rejects_decompression_bomb():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", 9000, 9000, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")
    with pytest.raises(ValueError):
        app.load_image(io.BytesIO(png))
