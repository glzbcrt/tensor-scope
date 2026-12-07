using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace TensorScope.Core;

public static class NumpyExporter
{
    public static string? GetDescriptor(string dataType) => dataType switch
    {
        "BOOL" => "|b1",
        "U8" => "|u1",
        "I8" => "|i1",
        "U16" => "<u2",
        "I16" => "<i2",
        "U32" => "<u4",
        "I32" => "<i4",
        "U64" => "<u8",
        "I64" => "<i8",
        "F16" => "<f2",
        "F32" => "<f4",
        "F64" => "<f8",
        "BF16" or "F8_E4M3" or "F8_E4M3FN" or "F8_E5M2" or "F8_E4M3FNUZ"
            or "F8_E5M2FNUZ" or "F8_E8M0" => "<f4",
        _ => null
    };

    public static void Export(SafetensorFile source, TensorInfo tensor, string path,
        IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        var descriptor = GetDescriptor(tensor.DataType)
            ?? throw new NotSupportedException($"NumPy export is not available for {tensor.DataType}.");
        _ = source.ReadBytes(tensor, 0, 0);
        var destination = Path.GetFullPath(path);
        if (string.Equals(destination, source.Path, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            throw new IOException("The export cannot replace the open safetensors model.");
        cancellationToken.ThrowIfCancellationRequested();
        var convert = tensor.DataType == "BF16" || tensor.DataType.StartsWith("F8_", StringComparison.Ordinal);
        if (convert && tensor.ElementCount > long.MaxValue / sizeof(float))
            throw new NotSupportedException("The converted tensor is too large to export as a single file.");
        var temporary = Path.Combine(Path.GetDirectoryName(destination)!, $".tensorscope-{Guid.NewGuid():N}.tmp");
        try
        {
            using (var output = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                65536, FileOptions.SequentialScan))
            {
                WriteHeader(output, tensor, descriptor);
                var inputWidth = tensor.BitsPerElement!.Value / 8;
                var converted = convert ? new byte[65536 / inputWidth * sizeof(float)] : [];
                var timer = Stopwatch.StartNew();
                progress?.Report(0);
                long offset = 0;
                while (offset < tensor.ByteLength)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var input = source.ReadBytes(tensor, offset, (int)Math.Min(65536, tensor.ByteLength - offset));
                    if (convert)
                    {
                        var count = input.Length / inputWidth;
                        for (var i = 0; i < count; i++)
                            BinaryPrimitives.WriteSingleLittleEndian(converted.AsSpan(i * sizeof(float)),
                                TensorDecoder.DecodeSingle(tensor.DataType, input.AsSpan(i * inputWidth, inputWidth)));
                        output.Write(converted.AsSpan(0, count * sizeof(float)));
                    }
                    else
                    {
                        output.Write(input);
                    }
                    offset += input.Length;
                    if (timer.ElapsedMilliseconds >= 100)
                    {
                        progress?.Report((double)offset / tensor.ByteLength);
                        timer.Restart();
                    }
                }
                cancellationToken.ThrowIfCancellationRequested();
                output.Flush(flushToDisk: true);
            }
            cancellationToken.ThrowIfCancellationRequested();
            File.Move(temporary, destination, overwrite: true);
            progress?.Report(1);
        }
        finally
        {
            if (File.Exists(temporary)) File.Delete(temporary);
        }
    }

    private static void WriteHeader(Stream output, TensorInfo tensor, string descriptor)
    {
        var dimensions = string.Join(", ", tensor.Shape.Select(d => d.ToString(CultureInfo.InvariantCulture)));
        var shape = tensor.Shape.Count == 1 ? $"({dimensions},)" : $"({dimensions})";
        var dictionary = $"{{'descr': '{descriptor}', 'fortran_order': False, 'shape': {shape}, }}";
        var headerLength = AlignedHeaderLength(dictionary.Length, 10);
        var version = headerLength <= ushort.MaxValue ? (byte)1 : (byte)2;
        if (version == 2) headerLength = AlignedHeaderLength(dictionary.Length, 12);
        output.Write([0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', version, 0]);
        Span<byte> length = stackalloc byte[4];
        if (version == 1)
            BinaryPrimitives.WriteUInt16LittleEndian(length, (ushort)headerLength);
        else
            BinaryPrimitives.WriteUInt32LittleEndian(length, (uint)headerLength);
        output.Write(length[..(version == 1 ? 2 : 4)]);
        output.Write(Encoding.ASCII.GetBytes(dictionary.PadRight(headerLength - 1) + "\n"));
    }

    private static int AlignedHeaderLength(int dictionaryLength, int prefixLength) =>
        checked((prefixLength + dictionaryLength + 1 + 63) / 64 * 64 - prefixLength);
}
