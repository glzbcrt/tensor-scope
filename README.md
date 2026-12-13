<p align="center">
  <img src="assets/logo.png" alt="Tensor Scope" width="640">
</p>

# Tensor Scope

A native C# / WPF desktop viewer for `.safetensors` models. Windows only; no Python, model framework, or third-party NuGet packages required.


## Features

- **Explore model tensors:** browse a hierarchical tensor tree, filter by name or datatype, and see tensor shapes at a glance.
- **Inspect numeric values:** navigate paginated tensor grids with full coordinates and file offsets, and copy selected values to the clipboard.
- **Dissect individual numbers:** examine original bytes, sign/exponent/fraction bits, and step-by-step decoding, including special floating-point values.
- **View raw bytes:** inspect tensor data as hexadecimal and ASCII, including datatypes without numeric decoding support.
- **Inspect model metadata:** view, copy, or save the complete embedded JSON header, including tensor descriptors and metadata.
- **Compare tensor statistics:** sort tensors by name, shape, element count, datatype, or byte size, and see the model's total value count.
- **Compare two tensors:** check datatype and shape, then compare every numeric element and inspect differing coordinates and values.
- **Export to NumPy:** save complete tensors as `.npy` files, preserving shapes and converting bfloat16 and float8 values to float32 without losing numeric precision.
- **Open large models efficiently:** load only the header and requested data pages rather than the entire model; exports stream in bounded-memory chunks and support cancellation.
- **Keep models local and unchanged:** files are opened read-only and never uploaded, with validation for malformed headers and invalid data ranges.
- **Start without Python:** use the self-contained Windows executable, open files through drag-and-drop or the command line, or explore a built-in synthetic demo.

## Screenshots

### Tensor explorer and numeric grid

Browse the model hierarchy on the left and inspect the selected tensor on the right. The example shows a BF16 embedding tensor with its shape, element count, byte size, and file offset above the paginated numeric grid. The status bar summarizes the whole model: 311 tensors and 751,632,384 values.

![Tensor explorer and numeric grid showing a BF16 embedding tensor](screenshots/tensor-scope01.jpg)

### Model-wide tensor statistics

Open **Stats** to compare all tensors in a single table, including their full names, shapes, element counts, datatypes, and exact byte sizes. Click a column header to sort ascending or descending and identify the largest tensors or compare layer dimensions.

![Tensor statistics table listing tensor names, shapes, element counts, datatypes, and sizes](screenshots/tensor-scope02.jpg)

### Bit-level number inspection

Right-click a numeric grid cell and choose **Dissect...** to see how its stored bits become a number. This BF16 example decodes `0xBC18` as `-0.00927734375`, with color-coded sign, exponent, and fraction fields and an explanation of the exponent bias.

![Number inspector decoding a BF16 value with color-coded bits and field explanations](screenshots/tensor-scope03.jpg)

### Embedded JSON header

Choose **View JSON** to inspect the file's embedded header, including `__metadata__` and each tensor's datatype, shape, and data offsets. Use **Copy** or **Save JSON...** to reuse the header without modifying the model. The JSON data offsets are relative to the tensor data buffer, not the start of the file.

![JSON header inspector showing model metadata and tensor descriptors with copy and save controls](screenshots/tensor-scope04.jpg)

### Raw hexadecimal data

Switch to **Hex dump** to inspect the selected tensor's original bytes alongside their ASCII representation, with 16 bytes per row and paginated navigation. Row offsets are relative to the selected tensor; hover over an offset to see its absolute file position.

![Hex dump showing tensor-relative offsets, raw bytes, ASCII, and page navigation](screenshots/tensor-scope05.jpg)

### Export a tensor to NumPy

Right-click a tensor in the explorer and choose **Export numbers as NumPy (.npy)...** to save the entire tensor, not just the visible grid page. The export preserves its shape and row-major order; BF16 and float8 values are converted to float32 without losing numeric precision.

![Tensor explorer context menu offering Export numbers as NumPy (.npy)](screenshots/tensor-scope06.jpg)

### Compare two tensors

Open **Compare**, select the left and right tensors from the current model, and click **Compare**. Datatype and shape are checked first; if both match, every element is compared using exact numeric equality, without tolerance. The large result panel is green when the tensors are equal and red when they differ.

This example compares `model.embed_tokens.weight` with itself: both selections are BF16 with shape `[151936, 1024]`, and all 155,582,464 elements match. The differences table is therefore empty. When elements differ, the result reports the total difference count, and the table lists the first 100 differences with flat indices, coordinates, and both values.

![Tensor comparison showing a green equal result for a BF16 embedding tensor with 155,582,464 matching elements and an empty differences table](screenshots/tensor-scope07.jpg)

## Run

Download `TensorScope-win-x64.exe` from [GitHub Releases](https://github.com/glzbcrt/tensor-scope/releases) and launch it on 64-bit Windows. This single-file build includes the .NET runtime; no separate installation is required. Native runtime libraries are extracted to a temporary directory on first launch.

### Run from source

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
- **Compare:** open **Compare** and select two tensors from the current model (the inspected tensor is selected on the left). Datatype and shape are checked first; either mismatch is reported without comparing elements. Otherwise, all elements are compared using exact numeric equality, without tolerance: signed zeros match, and NaNs match NaNs. The result reports the total differing element count and lists the first 100 differences with row-major coordinates and both values. Matching empty tensors are equal. Unknown and packed four-bit datatypes report that numeric comparison is unsupported. Comparison uses bounded-memory chunks, keeps the window responsive, and supports cancellation.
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

## Automated builds and releases

GitHub Actions runs the regression suite and builds a self-contained, single-file Windows x64 executable on every push and pull request. You can also start a build from the Actions tab. Each successful build provides a `TensorScope-win-x64` workflow artifact.

To publish a GitHub Release, push a version tag:

```powershell
git tag v1.0.0
git push origin v1.0.0
```

Tags beginning with `v` trigger a release after the build succeeds, attaching `TensorScope-win-x64.exe` and generating release notes automatically. Branch builds and manually triggered builds do not create releases.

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
