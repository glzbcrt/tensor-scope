using System.Buffers.Binary;
using System.Globalization;
using System.IO;
using System.Numerics;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using TensorScope.Core;
using static TensorScope.Tests.Program;

namespace TensorScope.Tests;

internal static class NumpyChecks
{
    public static void Run(Action<string, Action> run, string directory, string? fixtures)
    {
        if (fixtures is not null) Directory.CreateDirectory(fixtures);
        string Export(string name, string type, long[] shape, byte[] bytes)
        {
            using var source = SafetensorFile.Open(TensorFile(name, type, shape, bytes));
            var path = Path.Combine(directory, name + ".npy");
            NumpyExporter.Export(source, source.Tensors[0], path);
            if (fixtures is not null)
            {
                File.Copy(path, Path.Combine(fixtures, name + ".npy"), overwrite: true);
                File.Copy(source.Path, Path.Combine(fixtures, name + ".safetensors"), overwrite: true);
            }
            return path;
        }

        run("Totals sum all tensor values, including scalars and empty tensors", () =>
        {
            var descriptors = new Dictionary<string, object>();
            for (var i = 0; i < 10; i++)
                descriptors[$"tensor{i}"] = new { dtype = "U8", shape = new[] { 20 }, data_offsets = new[] { i * 20, (i + 1) * 20 } };
            using var file = SafetensorFile.Open(Write(JsonSerializer.Serialize(descriptors), new byte[200]));
            Equal(new BigInteger(200), file.TotalElementCount);
            descriptors["scalar"] = new { dtype = "BOOL", shape = Array.Empty<int>(), data_offsets = new[] { 200, 201 } };
            descriptors["empty"] = new { dtype = "F32", shape = new[] { 2, 0, 3 }, data_offsets = new[] { 201, 201 } };
            using var mixed = SafetensorFile.Open(Write(JsonSerializer.Serialize(descriptors), new byte[201]));
            Equal(new BigInteger(201), mixed.TotalElementCount);
            using var empty = SafetensorFile.Open(Write("{}", []));
            Equal(BigInteger.Zero, empty.TotalElementCount);
            var unknown = new { dtype = "FUTURE", shape = new[] { long.MaxValue }, data_offsets = new[] { 0, 0 } };
            var huge = JsonSerializer.Serialize(new { a = unknown, b = unknown });
            using var large = SafetensorFile.Open(Write(huge, []));
            Equal(new BigInteger(long.MaxValue) * 2, large.TotalElementCount);
        });

        run("NumPy export preserves all native dtype bytes, shapes, and integer precision", () =>
        {
            (string Type, string Descriptor, byte[] Data, int Width)[] cases =
            [
                ("BOOL", "|b1", [0, 1], 1),
                ("U8", "|u1", [0, 255], 1), ("I8", "|i1", [128, 127], 1),
                ("U16", "<u2", [0, 0, 255, 255], 2), ("I16", "<i2", [0, 128, 255, 127], 2),
                ("U32", "<u4", BitConverter.GetBytes(uint.MaxValue).Concat(BitConverter.GetBytes(0u)).ToArray(), 4),
                ("I32", "<i4", BitConverter.GetBytes(int.MinValue).Concat(BitConverter.GetBytes(int.MaxValue)).ToArray(), 4),
                ("U64", "<u8", BitConverter.GetBytes(ulong.MaxValue).Concat(BitConverter.GetBytes(0ul)).ToArray(), 8),
                ("I64", "<i8", BitConverter.GetBytes(long.MinValue).Concat(BitConverter.GetBytes(long.MaxValue)).ToArray(), 8),
                ("F16", "<f2", [0, 62, 0, 128, 0, 124, 1, 126], 2),
                ("F32", "<f4", new[] { -0f, 1.5f, float.NaN, float.PositiveInfinity }.SelectMany(BitConverter.GetBytes).ToArray(), 4),
                ("F64", "<f8", new[] { -0d, 1.5d, double.NaN, double.NegativeInfinity }.SelectMany(BitConverter.GetBytes).ToArray(), 8)
            ];
            foreach (var item in cases)
            {
                var shape = new long[] { item.Data.Length / item.Width };
                var result = Read(Export(item.Type, item.Type, shape, item.Data));
                Equal(item.Descriptor, result.Descriptor);
                True(shape.SequenceEqual(result.Shape), item.Type + " shape was not preserved.");
                True(item.Data.SequenceEqual(result.Data), item.Type + " payload was not preserved.");
            }
        });
        run("NumPy export preserves scalar, empty, and multidimensional shapes", () =>
        {
            var scalar = Read(Export("scalar", "U64", [], BitConverter.GetBytes(ulong.MaxValue)));
            Equal(0, scalar.Shape.Length);
            Equal(ulong.MaxValue, BinaryPrimitives.ReadUInt64LittleEndian(scalar.Data));
            var empty = Read(Export("empty", "F32", [0, 3], []));
            True(empty.Shape.SequenceEqual(new long[] { 0, 3 }));
            Equal(0, empty.Data.Length);
            var values = Enumerable.Range(0, 24).SelectMany(i => BitConverter.GetBytes((float)i)).ToArray();
            var volume = Read(Export("volume", "F32", [2, 3, 4], values));
            True(volume.Shape.SequenceEqual(new long[] { 2, 3, 4 }));
            True(values.SequenceEqual(volume.Data));
        });
        run("NumPy export converts bfloat16 to exact float32 bit patterns", () =>
        {
            ushort[] bits = [0x3FC0, 0xC000, 0x8000, 0x7FC1, 0x7F80, 0xFF80];
            var data = bits.SelectMany(BitConverter.GetBytes).ToArray();
            var result = Read(Export("BF16", "BF16", [bits.Length], data));
            Equal("<f4", result.Descriptor);
            for (var i = 0; i < bits.Length; i++)
                Equal((uint)bits[i] << 16, BinaryPrimitives.ReadUInt32LittleEndian(result.Data.AsSpan(i * 4)));
        });
        run("NumPy export converts float8 values, special values, and signed zero", () =>
        {
            (string Type, byte[] Data, float[] Expected)[] cases =
            [
                ("F8_E4M3", [0, 0x38, 0x7E, 0x7F, 0x80], [0, 1, 448, float.NaN, -0f]),
                ("F8_E4M3FN", [0, 0x38, 0x7E, 0x7F, 0x80], [0, 1, 448, float.NaN, -0f]),
                ("F8_E5M2", [0, 0x3C, 0x7B, 0x7C, 0x7D, 0x80, 1], [0, 1, 57344, float.PositiveInfinity, float.NaN, -0f, MathF.ScaleB(1, -16)]),
                ("F8_E4M3FNUZ", [0, 0x40, 0x7F, 0x80, 0xFF, 1], [0, 1, 240, float.NaN, -240, MathF.ScaleB(1, -10)]),
                ("F8_E5M2FNUZ", [0, 0x40, 0x7F, 0x80, 0xFF, 1], [0, 1, 57344, float.NaN, -57344, MathF.ScaleB(1, -17)]),
                ("F8_E8M0", [0, 127, 254, 255], [MathF.ScaleB(1, -127), 1, MathF.ScaleB(1, 127), float.NaN])
            ];
            foreach (var item in cases)
            {
                var result = Read(Export(item.Type, item.Type, [item.Data.Length], item.Data));
                Equal("<f4", result.Descriptor);
                for (var i = 0; i < item.Expected.Length; i++)
                {
                    var value = BinaryPrimitives.ReadSingleLittleEndian(result.Data.AsSpan(i * 4));
                    if (float.IsNaN(item.Expected[i])) True(float.IsNaN(value));
                    else Equal(BitConverter.SingleToUInt32Bits(item.Expected[i]), BitConverter.SingleToUInt32Bits(value));
                }
            }
        });
        run("NumPy export streams native and converted tensors across chunk boundaries", () =>
        {
            var data = Enumerable.Range(0, 200_000).Select(i => (byte)(i % 251)).ToArray();
            var result = Read(Export("chunked", "U8", [200, 1000], data));
            True(data.SequenceEqual(result.Data));
            var converted = Read(Export("chunked_bf16", "BF16", [40_000], Enumerable.Repeat((ushort)0x3FC0, 40_000).SelectMany(BitConverter.GetBytes).ToArray()));
            Equal(160_000, converted.Data.Length);
            for (var i = 0; i < 40_000; i++)
                Equal(1.5f, BinaryPrimitives.ReadSingleLittleEndian(converted.Data.AsSpan(i * 4)));
        });
        run("NumPy export cancellation and errors preserve existing files and clean partial data", () =>
        {
            using var source = SafetensorFile.Open(TensorFile("x", "U8", [4], [1, 2, 3, 4]));
            var path = Path.Combine(directory, "existing.npy");
            File.WriteAllBytes(path, [9, 8, 7]);
            using var cancellation = new CancellationTokenSource();
            var progress = new ImmediateProgress(_ => cancellation.Cancel());
            Throws<OperationCanceledException>(() => NumpyExporter.Export(source, source.Tensors[0], path, progress, cancellation.Token));
            True(File.ReadAllBytes(path).SequenceEqual(new byte[] { 9, 8, 7 }));
            Equal(0, Directory.GetFiles(directory, ".tensorscope-*.tmp").Length);
            Throws<OperationCanceledException>(() => NumpyExporter.Export(source, source.Tensors[0], path, cancellationToken: cancellation.Token));
            Throws<IOException>(() => NumpyExporter.Export(source, source.Tensors[0], source.Path));
            using var other = SafetensorFile.Open(TensorFile("other", "U8", [1], [0]));
            Throws<ArgumentException>(() => NumpyExporter.Export(source, other.Tensors[0], path));
            using var unsupported = SafetensorFile.Open(TensorFile("packed", "F4", [2], [0x12]));
            Throws<NotSupportedException>(() => NumpyExporter.Export(unsupported, unsupported.Tensors[0], path));
            True(File.ReadAllBytes(path).SequenceEqual(new byte[] { 9, 8, 7 }));
            NumpyExporter.Export(source, source.Tensors[0], path);
            True(Read(path).Data.SequenceEqual(new byte[] { 1, 2, 3, 4 }));
        });
        run("NumPy headers are culture-independent and support version-two lengths", () =>
        {
            var previous = CultureInfo.CurrentCulture;
            try
            {
                CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("pt-BR");
                var shape = Enumerable.Repeat(1L, 23_000).ToArray();
                var result = Read(Export("large_header", "U8", shape, [42]));
                Equal((byte)2, result.Version);
                True(shape.SequenceEqual(result.Shape));
                Equal((byte)42, result.Data[0]);
            }
            finally { CultureInfo.CurrentCulture = previous; }
        });
    }

    internal static NpyData Read(string path)
    {
        var bytes = File.ReadAllBytes(path);
        True(bytes.AsSpan(0, 6).SequenceEqual(new byte[] { 0x93, 78, 85, 77, 80, 89 }));
        var version = bytes[6];
        True(version is 1 or 2 && bytes[7] == 0);
        var prefix = version == 1 ? 10 : 12;
        var length = version == 1 ? BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8))
            : checked((int)BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(8)));
        Equal(0, (prefix + length) % 64);
        var header = Encoding.ASCII.GetString(bytes, prefix, length);
        True(header.EndsWith('\n') && header.Contains("'fortran_order': False"));
        var descriptor = Regex.Match(header, "'descr': '([^']+)'").Groups[1].Value;
        var dimensions = Regex.Match(header, "'shape': \\(([^)]*)\\)").Groups[1].Value;
        var shape = dimensions.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(d => long.Parse(d, CultureInfo.InvariantCulture)).ToArray();
        return new NpyData(version, descriptor, shape, bytes[(prefix + length)..]);
    }

    internal sealed record NpyData(byte Version, string Descriptor, long[] Shape, byte[] Data);
    private sealed class ImmediateProgress(Action<double> action) : IProgress<double>
    {
        public void Report(double value) => action(value);
    }
}
