<p align="center">
  <img src="assets/logo.png" alt="Tensor Scope" width="640">
</p>

# Tensor Scope

A native C# / WPF desktop viewer for `.safetensors` models. Windows only; no Python, model framework, or third-party NuGet packages required.

The application opens maximized with a **light appearance** throughout the tensor grid, hex view, JSON inspector, and title bars.

## Run

Install the **.NET 10 SDK** on Windows, then run:

```powershell
dotnet run --project src\TensorScope
```

Open a file with the toolbar, drag it onto the window, or pass its path:

```powershell
dotnet run --project src\TensorScope -- "C:\models\model.safetensors"
dotnet run --project src\TensorScope -- --demo
```

**Try a demo** creates a small synthetic model in `%LOCALAPPDATA%\TensorScope\demo.safetensors`, including float32, float16, bfloat16, boolean, integer, scalar, empty, and three-dimensional tensors.

## Inspect

- **Explorer:** hierarchical navigation using `.` and `/` name separators, with name/dtype filtering, colored vector icons, and datatype/shape labels.
- **Tensor grid:** row-major values with leading-dimension row coordinates and last-axis column coordinates. Pages contain up to 64 rows and 16 columns; use the column arrows for wider tensors, and the page arrows or page-number field for more rows. Hover over a cell for its complete coordinates and file offset. Select cells and press **Ctrl+C** to copy them.
- **Dissect a number:** right-click a numeric grid cell and choose **Dissect...**. A separate inspector shows its original bytes, a color-coded bit map with bit-position tooltips, sign/exponent/fraction fields, exponent bias, and a step-by-step value formula. Supports BF16, FP16/32/64, all listed float8 variants, signed/unsigned integers, and booleans. Special encodings (subnormals, signed zero, infinity, and NaN) are explained without converting or changing the stored bits. Multi-byte values show both conventional most-significant-bit-first order and little-endian file order. The inspector remains a snapshot if you select another tensor or open another file; press Escape to close it.
- **Hex dump:** raw bytes, tensor-relative offsets, and printable ASCII. Each page contains 512 bytes, with 16 bytes per row. Offset tooltips show absolute file positions.
- **View JSON:** the complete embedded JSON header, including tensor descriptors and `__metadata__`. This is the actual safetensors header, not a separate JSON sidecar. Copy it or save it as a `.json` file.
- **Stats:** the button immediately before **View JSON** opens a flat table of all tensors, with their full names, shapes, element counts, datatypes, and exact byte sizes. Click any column header to toggle ascending/descending order. Counts and byte sizes sort numerically; shapes compare dimensions numerically, with scalars first in ascending order. Explorer filtering does not restrict this table, and an open statistics window remains a snapshot of its original model.
- **Total values:** the status bar sums the element counts of every tensor in the file, independent of selection or search. Ten tensors with 20 values each show **200 values**. Scalars count as one value; empty tensors count as zero.
- **NumPy export:** right-click a tensor in the explorer and choose **Export numbers as NumPy (.npy)...**. The entire tensor is exported, not just the visible page, preserving its shape and row-major order. Standard NumPy boolean, integer, and floating-point datatypes retain their original bytes; bfloat16 and float8 are converted to float32 without losing numeric precision. Unknown and packed four-bit datatypes cannot be exported.

Shortcuts: **Ctrl+O** opens a file, **Ctrl+F** focuses tensor search, and **Ctrl+J** opens the JSON inspector.

Numeric decoding supports `BOOL`, signed/unsigned 8-, 16-, 32-, and 64-bit integers, `F16`, `BF16`, `F32`, `F64`, and float8 variants (`F8_E4M3`, `F8_E4M3FN`, `F8_E5M2`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ`, `F8_E8M0`). Unknown and packed four-bit types remain accessible in the hex view; the application does not guess their numeric encoding.

Only the header and requested data pages are loaded. The parser validates duplicate keys, metadata types, nonnegative shapes, arithmetic overflow, known dtype sizes, offsets, overlaps, gaps, and trailing data. The header limit is 100 MB. Unknown dtype byte ranges are validated, but their shape-to-byte-length relationship cannot be checked without knowing their encoding. Files are opened read-only and are never uploaded.

Exports stream in bounded-memory chunks and can be cancelled from the status bar. Existing destination files are replaced only after a successful export. Load an exported tensor in Python with `numpy.load("tensor.npy", allow_pickle=False)`.

## Build a distributable folder

```powershell
dotnet publish src\TensorScope -c Release --no-self-contained -o artifacts\TensorScope
```

Launch `artifacts\TensorScope\TensorScope.exe`. Keep the entire output folder together. This framework-dependent build requires the **.NET 10 Desktop Runtime** on the destination machine.

For a larger build that includes the runtime:

```powershell
dotnet publish src\TensorScope -c Release -r win-x64 --self-contained true -o artifacts\TensorScope-win-x64
```

## Checks

The dependency-free regression runner covers the parser, numeric formats, malformed files, and bounded reads:

```powershell
dotnet run --project tests\TensorScope.Tests
```

Include real WPF window/control interactions (requires an interactive Windows desktop):

```powershell
dotnet run --project tests\TensorScope.Tests -- --ui
```

## Structure

- `src\TensorScope.Core`: file parsing, tensor descriptors, random-access reads, and numeric decoding.
- `src\TensorScope`: WPF interface, vector icons, tensor navigation, demo generation, and JSON inspection.
- `tests\TensorScope.Tests`: parser regressions and opt-in WPF interaction checks.
