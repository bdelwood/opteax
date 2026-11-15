"""Embed a compiled OptiX-IR or PTX binary into a C++ header byte array."""

import sys
from pathlib import Path


def main() -> None:
    """Write the header named on the command line."""
    if len(sys.argv) != 4:
        usage = "Usage: embed_ir.py <input_bin> <output_header> <symbol>"
        raise SystemExit(usage)

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    symbol = sys.argv[3]

    data = in_path.read_bytes()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace opteax {",
        f"inline constexpr unsigned char {symbol}[] = {{",
    ]
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 16])
        lines.append(f"    {chunk},")
    lines.extend(
        [
            "};",
            f"inline constexpr std::size_t {symbol}_size = {len(data)};",
            "}  // namespace opteax",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
