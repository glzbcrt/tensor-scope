using System.Buffers.Binary;
using System.Collections.ObjectModel;
using System.Numerics;
using System.Text.Json;

namespace TensorScope.Core;

public sealed class SafetensorFile : IDisposable
{
    public const int MaximumHeaderLength = 100_000_000;
    public const int MaximumReadLength = 1_048_576;
    private readonly FileStream stream;
    private readonly HashSet<TensorInfo> ownedTensors;

    private SafetensorFile(FileStream stream, string path, long dataStart, List<TensorInfo> tensors,
        Dictionary<string, string> metadata, string json)
    {
        this.stream = stream;
        Path = path;
        DataStart = dataStart;
        Tensors = tensors.AsReadOnly();
        TotalElementCount = tensors.Aggregate(BigInteger.Zero, (total, tensor) => total + tensor.ElementCount);
        ownedTensors = [.. tensors];
        Metadata = new ReadOnlyDictionary<string, string>(metadata);
        HeaderJson = json;
    }

    public string Path { get; }
    public long FileLength => stream.Length;
    public long DataStart { get; }
    public IReadOnlyList<TensorInfo> Tensors { get; }
    public BigInteger TotalElementCount { get; }
    public IReadOnlyDictionary<string, string> Metadata { get; }
    public string HeaderJson { get; }

    public static SafetensorFile Open(string path)
    {
        var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            4096, FileOptions.RandomAccess);
        try
        {
            Span<byte> prefix = stackalloc byte[8];
            stream.ReadExactly(prefix);
            var headerLength = BinaryPrimitives.ReadUInt64LittleEndian(prefix);
            if (headerLength == 0 || headerLength > MaximumHeaderLength || headerLength > (ulong)(stream.Length - 8))
                throw new InvalidDataException("The safetensors header length is invalid or exceeds 100 MB.");
            var header = new byte[(int)headerLength];
            stream.ReadExactly(header);
            if (header[0] != (byte)'{')
                throw new InvalidDataException("The safetensors JSON header must begin with '{'.");
            using var document = JsonDocument.Parse(header);
            var root = document.RootElement;
            RequireUniqueKeys(root);
            var tensors = new List<TensorInfo>();
            var metadata = new Dictionary<string, string>(StringComparer.Ordinal);
            var dataStart = 8 + (long)headerLength;
            var dataLength = stream.Length - dataStart;

            foreach (var entry in root.EnumerateObject())
            {
                RequireUniqueKeys(entry.Value);
                if (entry.Name == "__metadata__")
                {
                    foreach (var item in entry.Value.EnumerateObject())
                        metadata.Add(item.Name, item.Value.GetString()
                            ?? throw new InvalidDataException("Metadata values must be strings."));
                    continue;
                }

                var descriptor = entry.Value;
                var dtype = descriptor.GetProperty("dtype").GetString();
                if (string.IsNullOrWhiteSpace(dtype))
                    throw new InvalidDataException($"Tensor '{entry.Name}' has no data type.");
                var shape = descriptor.GetProperty("shape").EnumerateArray().Select(v => v.GetInt64()).ToArray();
                if (shape.Any(d => d < 0))
                    throw new InvalidDataException($"Tensor '{entry.Name}' has a negative dimension.");
                long count = 1;
                if (shape.Contains(0))
                    count = 0;
                else
                    foreach (var dimension in shape)
                        count = checked(count * dimension);
                var offsets = descriptor.GetProperty("data_offsets").EnumerateArray().Select(v => v.GetInt64()).ToArray();
                if (offsets.Length != 2 || offsets[0] < 0 || offsets[1] < offsets[0] || offsets[1] > dataLength)
                    throw new InvalidDataException($"Tensor '{entry.Name}' has invalid data offsets.");
                if (TensorDecoder.BitWidth(dtype) is int bits)
                {
                    // Divide before multiplying so valid large byte counts do not overflow in bits.
                    if (bits < 8 && count % (8 / bits) != 0)
                        throw new InvalidDataException($"Tensor '{entry.Name}' is not byte-aligned.");
                    var expected = bits < 8 ? count / (8 / bits) : checked(count * (bits / 8));
                    if (expected != offsets[1] - offsets[0])
                        throw new InvalidDataException($"Tensor '{entry.Name}' shape and data size do not match.");
                }
                tensors.Add(new TensorInfo(entry.Name, dtype, shape, offsets[0], offsets[1], count));
            }

            long cursor = 0;
            foreach (var tensor in tensors.OrderBy(t => t.Start).ThenBy(t => t.End))
            {
                if (tensor.Start != cursor)
                    throw new InvalidDataException("Tensor data contains overlapping ranges or unindexed gaps.");
                cursor = tensor.End;
            }
            if (cursor != dataLength)
                throw new InvalidDataException("The file contains unindexed trailing data.");

            return new SafetensorFile(stream, System.IO.Path.GetFullPath(path), dataStart, tensors,
                metadata, JsonSerializer.Serialize(root, new JsonSerializerOptions { WriteIndented = true }));
        }
        catch (Exception exception)
        {
            stream.Dispose();
            if (exception is JsonException or InvalidOperationException or KeyNotFoundException
                or OverflowException or FormatException or EndOfStreamException or ArgumentException)
                throw new InvalidDataException("This is not a valid safetensors file: " + exception.Message, exception);
            throw;
        }
    }

    private static void RequireUniqueKeys(JsonElement element)
    {
        var keys = new HashSet<string>(StringComparer.Ordinal);
        foreach (var property in element.EnumerateObject())
            if (!keys.Add(property.Name))
                throw new InvalidDataException($"Duplicate JSON key '{property.Name}'.");
    }

    public byte[] ReadBytes(TensorInfo tensor, long offset, int count)
    {
        if (!ownedTensors.Contains(tensor))
            throw new ArgumentException("The tensor does not belong to this file.", nameof(tensor));
        if (offset < 0 || count < 0 || count > MaximumReadLength || offset > tensor.ByteLength || count > tensor.ByteLength - offset)
            throw new ArgumentOutOfRangeException(nameof(count), "Read must stay inside the tensor and be at most 1 MB.");
        var bytes = new byte[count];
        var read = 0;
        while (read < count)
        {
            var length = RandomAccess.Read(stream.SafeFileHandle, bytes.AsSpan(read), checked(DataStart + tensor.Start + offset + read));
            if (length == 0)
                throw new EndOfStreamException("The tensor data ended unexpectedly.");
            read += length;
        }
        return bytes;
    }

    public string[] ReadValues(TensorInfo tensor, long index, int count)
    {
        if (!tensor.CanDecode)
            throw new NotSupportedException($"Use the hex view to inspect {tensor.DataType} data.");
        if (index < 0 || count < 0 || index > tensor.ElementCount || count > tensor.ElementCount - index)
            throw new ArgumentOutOfRangeException(nameof(count));
        var width = tensor.BitsPerElement!.Value / 8;
        var bytes = ReadBytes(tensor, checked(index * width), checked(count * width));
        var result = new string[count];
        for (var i = 0; i < count; i++)
            result[i] = TensorDecoder.Decode(tensor.DataType, bytes.AsSpan(i * width, width));
        return result;
    }

    public void Dispose() => stream.Dispose();
}
