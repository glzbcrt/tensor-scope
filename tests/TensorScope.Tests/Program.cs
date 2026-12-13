using System.Buffers.Binary;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using TensorScope.Core;

namespace TensorScope.Tests;

internal static class Program
{
    private static readonly string DirectoryPath = Path.Combine(Path.GetTempPath(), "TensorScope.Tests-" + Guid.NewGuid().ToString("N"));
    private static int passed;
    private static int failed;

    [STAThread]
    private static int Main(string[] args)
    {
        Directory.CreateDirectory(DirectoryPath);
        try
        {
            Run("Padded headers, metadata, and little-endian float pages", () =>
            {
                var path = TensorFile("weights", "F32", [2, 3], FloatBytes(1.5f, -2, 0, float.NaN, float.PositiveInfinity, 0.125f),
                    new Dictionary<string, string> { ["format"] = "pt" });
                using var file = SafetensorFile.Open(path);
                var tensor = file.Tensors.Single();
                Equal("[2, 3]", tensor.ShapeText);
                Equal(6L, tensor.ElementCount);
                Equal("pt", file.Metadata["format"]);
                Sequence(["-2", "0", "NaN", "Infinity"], file.ReadValues(tensor, 1, 4));
                Equal("[1, 2]", tensor.Coordinates(5));
                Equal(24L, tensor.ByteLength);
                True(file.HeaderJson.Contains("\"data_offsets\""));
            });
            Run("Scalars have one element and rank-zero coordinates", () =>
            {
                using var file = SafetensorFile.Open(TensorFile("scalar", "I64", [], BitConverter.GetBytes(long.MinValue)));
                Equal(1L, file.Tensors[0].ElementCount);
                Equal("[]", file.Tensors[0].Coordinates(0));
                Equal(long.MinValue.ToString(CultureInfo.InvariantCulture), file.ReadValues(file.Tensors[0], 0, 1)[0]);
            });
            Run("Empty tensors accept large shapes without multiplication overflow", () =>
            {
                using var file = SafetensorFile.Open(TensorFile("empty", "F32", [long.MaxValue, long.MaxValue, 0], []));
                Equal(0L, file.Tensors[0].ElementCount);
                Equal(0, file.ReadValues(file.Tensors[0], 0, 0).Length);
                Throws<ArgumentOutOfRangeException>(() => file.Tensors[0].Coordinates(0));
            });
            Run("Header-only models and empty metadata are valid", () =>
            {
                using var file = SafetensorFile.Open(Write("{\"__metadata__\":{}}", []));
                Equal(0, file.Tensors.Count);
            });
            Run("Unsigned 64-bit values retain all digits", () =>
            {
                using var file = SafetensorFile.Open(TensorFile("x", "U64", [1], BitConverter.GetBytes(ulong.MaxValue)));
                Equal("18446744073709551615", file.ReadValues(file.Tensors[0], 0, 1)[0]);
            });
            Run("All standard numeric decoders", () =>
            {
                (string Type, byte[] Bytes, string Expected)[] cases =
                [
                    ("BOOL", [0], "false"), ("BOOL", [1], "true"), ("U8", [255], "255"),
                    ("I8", [255], "-1"), ("U16", [255, 255], "65535"), ("I16", [0, 128], "-32768"),
                    ("U32", [255, 255, 255, 255], "4294967295"), ("I32", [255, 255, 255, 255], "-1"),
                    ("F16", [0, 62], "1.5"), ("BF16", [192, 63], "1.5"),
                    ("F32", FloatBytes(1.5f), "1.5"), ("F64", BitConverter.GetBytes(1.5), "1.5"),
                    ("F8_E4M3", [0x38], "1"), ("F8_E4M3", [0x7E], "448"), ("F8_E4M3", [0x7F], "NaN"),
                    ("F8_E4M3FN", [0xB8], "-1"), ("F8_E5M2", [0x3C], "1"),
                    ("F8_E5M2", [0x7C], "Infinity"), ("F8_E5M2", [0x7F], "NaN"),
                    ("F8_E4M3FNUZ", [0x40], "1"), ("F8_E4M3FNUZ", [0x80], "NaN"),
                    ("F8_E5M2FNUZ", [0x40], "1"), ("F8_E5M2FNUZ", [0x80], "NaN"),
                    ("F8_E8M0", [127], "1"), ("F8_E8M0", [255], "NaN")
                ];
                foreach (var item in cases)
                    Equal(item.Expected, TensorDecoder.Decode(item.Type, item.Bytes));
            });
            Run("Float8 subnormals, signed zero, and bfloat infinity", () =>
            {
                Equal("0.001953125", TensorDecoder.Decode("F8_E4M3", [1]));
                Equal("-0", TensorDecoder.Decode("F8_E4M3", [128]));
                Equal("Infinity", TensorDecoder.Decode("BF16", [128, 127]));
                Equal("Infinity", TensorDecoder.Decode("F16", [0, 124]));
            });
            Run("Numeric formatting is culture-independent", () =>
            {
                var previous = CultureInfo.CurrentCulture;
                try
                {
                    CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("pt-BR");
                    Equal("1.5", TensorDecoder.Decode("F32", FloatBytes(1.5f)));
                }
                finally { CultureInfo.CurrentCulture = previous; }
            });
            Run("Unknown data types remain inspectable as raw bytes", () =>
            {
                using var file = SafetensorFile.Open(TensorFile("x", "FUTURE_TYPE", [2], [0xAB, 0xCD]));
                True(!file.Tensors[0].CanDecode);
                True(file.ReadBytes(file.Tensors[0], 0, 2).SequenceEqual(new byte[] { 0xAB, 0xCD }));
                Throws<NotSupportedException>(() => file.ReadValues(file.Tensors[0], 0, 1));
            });
            Run("Packed four-bit tensors expose bytes without guessing nibble order", () =>
            {
                using var file = SafetensorFile.Open(TensorFile("x", "F4", [2], [0x12]));
                True(!file.Tensors[0].CanDecode);
                Equal(1L, file.Tensors[0].ByteLength);
                Invalid(Descriptor("F4", "[3]", "[0,2]"), [0x12, 0x34]);
            });
            Run("Reads cannot cross tensor boundaries or exceed the memory cap", () =>
            {
                using var file = SafetensorFile.Open(TensorFile("x", "U8", [4], [1, 2, 3, 4]));
                var tensor = file.Tensors[0];
                Throws<ArgumentOutOfRangeException>(() => file.ReadBytes(tensor, -1, 1));
                Throws<ArgumentOutOfRangeException>(() => file.ReadBytes(tensor, 3, 2));
                Throws<ArgumentOutOfRangeException>(() => file.ReadBytes(tensor, 0, SafetensorFile.MaximumReadLength + 1));
                Throws<ArgumentOutOfRangeException>(() => file.ReadValues(tensor, long.MaxValue, 1));
                using var other = SafetensorFile.Open(TensorFile("x", "U8", [1], [1]));
                Throws<ArgumentException>(() => file.ReadBytes(other.Tensors[0], 0, 1));
            });
            Run("Tensor order is independent of byte order; empty ranges can share boundaries", () =>
            {
                var json = "{\"b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]},"
                    + "\"empty\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[1,1]},"
                    + "\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
                using var file = SafetensorFile.Open(Write(json, [11, 22]));
                Equal("22", file.ReadValues(file.Tensors[0], 0, 1)[0]);
            });
            Run("Duplicate tensor, descriptor, and metadata keys are rejected", () =>
            {
                Invalid("{\"x\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]},\"x\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}}", []);
                Invalid("{\"x\":{\"dtype\":\"U8\",\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[0,1]}}", [0]);
                Invalid("{\"__metadata__\":{\"x\":\"a\",\"x\":\"b\"}}", []);
            });
            Run("Invalid metadata and malformed JSON are rejected", () =>
            {
                Invalid("{\"__metadata__\":{\"number\":5}}", []);
                Invalid("{\"__metadata__\":{\"null\":null}}", []);
                Invalid("{bad}", []);
                Invalid(" {}", []);
                Invalid("{\"x\":null}", []);
                Invalid("{\"x\":{\"dtype\":\"U8\",\"shape\":[1]}}", []);
            });
            Run("Invalid shapes and overflowing element counts are rejected", () =>
            {
                Invalid(Descriptor("F32", "[-1]", "[0,0]"), []);
                Invalid(Descriptor("F32", "[9223372036854775807,2]", "[0,0]"), []);
                Invalid(Descriptor("F32", "[1.5]", "[0,0]"), []);
                Invalid(Descriptor("F64", "[9223372036854775807]", "[0,0]"), []);
            });
            Run("Bad offsets, mismatched sizes, holes, and trailing data are rejected", () =>
            {
                Invalid(Descriptor("U8", "[1]", "[-1,0]"), [0]);
                Invalid(Descriptor("U8", "[1]", "[0,2]"), [0]);
                Invalid(Descriptor("U8", "[1]", "[0,0]"), [0]);
                Invalid(Descriptor("U8", "[1]", "[1,2]"), [0, 0]);
                Invalid(Descriptor("U8", "[1]", "[0,1]"), [0, 0]);
                Invalid(Descriptor("U8", "[1]", "[0,1,2]"), [0]);
                Invalid("{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}", [0, 0]);
            });
            Run("Truncated and oversized headers are rejected without allocation", () =>
            {
                foreach (var length in new ulong[] { 0, ulong.MaxValue, 100_000_001, 50 })
                {
                    var path = NewPath();
                    var bytes = new byte[8];
                    BinaryPrimitives.WriteUInt64LittleEndian(bytes, length);
                    File.WriteAllBytes(path, bytes);
                    Throws<InvalidDataException>(() => SafetensorFile.Open(path));
                }
                var truncated = NewPath();
                File.WriteAllBytes(truncated, [1, 2, 3]);
                Throws<InvalidDataException>(() => SafetensorFile.Open(truncated));
            });
            Run("Failed opens release their file handles", () =>
            {
                var path = Write("{bad}", []);
                Throws<InvalidDataException>(() => SafetensorFile.Open(path));
                using var exclusive = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            });

            NumpyChecks.Run(Run, DirectoryPath, args.SkipWhile(a => a != "--npy-fixtures").Skip(1).FirstOrDefault());
            DissectionChecks.Run(Run);
            ComparisonChecks.Run(Run);

            if (args.Contains("--ui"))
                Run("WPF file, tree, matrix paging, hex, search, JSON, and recovery flows", () =>
                    UiChecks.Run(DirectoryPath, args.SkipWhile(a => a != "--screenshot").Skip(1).FirstOrDefault()));
        }
        finally
        {
            Directory.Delete(DirectoryPath, recursive: true);
        }
        Console.WriteLine($"\n{passed} passed; {failed} failed.");
        return failed == 0 ? 0 : 1;
    }

    private static void Run(string name, Action action)
    {
        try { action(); passed++; Console.WriteLine($"PASS {name}"); }
        catch (Exception exception) { failed++; Console.Error.WriteLine($"FAIL {name}\n{exception}"); }
    }

    internal static void True(bool condition, string message = "Assertion failed")
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    internal static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
            throw new InvalidOperationException($"Expected '{expected}', got '{actual}'.");
    }

    private static void Sequence(string[] expected, string[] actual) => True(expected.SequenceEqual(actual), "Value sequences differ.");
    internal static void Throws<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name}.");
    }
    private static void Invalid(string json, byte[] data) => Throws<InvalidDataException>(() => { using var file = SafetensorFile.Open(Write(json, data)); });
    private static string NewPath() => Path.Combine(DirectoryPath, Guid.NewGuid().ToString("N") + ".safetensors");
    private static string Descriptor(string type, string shape, string offsets) => $"{{\"x\":{{\"dtype\":\"{type}\",\"shape\":{shape},\"data_offsets\":{offsets}}}}}";
    private static byte[] FloatBytes(params float[] values) => values.SelectMany(BitConverter.GetBytes).ToArray();

    internal static string TensorFile(string name, string dtype, long[] shape, byte[] data, Dictionary<string, string>? metadata = null)
    {
        var header = new Dictionary<string, object>
        {
            [name] = new { dtype, shape, data_offsets = new[] { 0, data.Length } }
        };
        if (metadata is not null) header["__metadata__"] = metadata;
        return Write(JsonSerializer.Serialize(header), data);
    }

    internal static string Write(string json, byte[] data)
    {
        var bytes = Encoding.UTF8.GetBytes(json);
        var length = (bytes.Length + 7) / 8 * 8;
        var path = NewPath();
        using var file = File.Create(path);
        Span<byte> prefix = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(prefix, (ulong)length);
        file.Write(prefix);
        file.Write(bytes);
        for (var i = bytes.Length; i < length; i++) file.WriteByte(0x20);
        file.Write(data);
        return path;
    }
}
