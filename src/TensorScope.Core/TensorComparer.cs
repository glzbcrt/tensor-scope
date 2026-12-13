using System.Buffers.Binary;
using System.Diagnostics;

namespace TensorScope.Core;

public sealed record TensorDifference(long Index, string Coordinates, string LeftValue, string RightValue);

public sealed record TensorComparisonResult(bool DataTypesMatch, bool ShapesMatch, bool ElementsCompared,
    long DifferentElementCount, IReadOnlyList<TensorDifference> Differences);

public static class TensorComparer
{
    public const int MaximumDifferences = 100;
    private const int ChunkBytes = 65536;

    public static TensorComparisonResult Compare(SafetensorFile source, TensorInfo left, TensorInfo right,
        IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _ = source.ReadBytes(left, 0, 0);
        _ = source.ReadBytes(right, 0, 0);
        var typesMatch = left.DataType == right.DataType;
        var shapesMatch = left.Shape.SequenceEqual(right.Shape);
        if (!typesMatch || !shapesMatch || !left.CanDecode)
            return new(typesMatch, shapesMatch, false, 0, Array.Empty<TensorDifference>());

        var width = left.BitsPerElement!.Value / 8;
        var differences = new List<TensorDifference>();
        long differentCount = 0;
        long offset = 0;
        var timer = Stopwatch.StartNew();
        progress?.Report(0);
        while (offset < left.ByteLength)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var count = (int)Math.Min(ChunkBytes, left.ByteLength - offset);
            var leftBytes = source.ReadBytes(left, offset, count);
            var rightBytes = source.ReadBytes(right, offset, count);
            for (var i = 0; i < count; i += width)
            {
                var a = leftBytes.AsSpan(i, width);
                var b = rightBytes.AsSpan(i, width);
                if (ValuesEqual(left.DataType, a, b)) continue;
                differentCount++;
                if (differences.Count < MaximumDifferences)
                {
                    var index = (offset + i) / width;
                    differences.Add(new(index, left.Coordinates(index),
                        TensorDecoder.Decode(left.DataType, a), TensorDecoder.Decode(right.DataType, b)));
                }
            }
            offset += count;
            if (timer.ElapsedMilliseconds >= 100)
            {
                progress?.Report((double)offset / left.ByteLength);
                timer.Restart();
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
        progress?.Report(1);
        return new(true, true, true, differentCount, differences.AsReadOnly());
    }

    private static bool ValuesEqual(string type, ReadOnlySpan<byte> left, ReadOnlySpan<byte> right)
    {
        if (left.SequenceEqual(right)) return true;
        return type switch
        {
            "BOOL" => (left[0] != 0) == (right[0] != 0),
            "F16" => BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(left))
                .Equals(BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(right))),
            "F32" => BinaryPrimitives.ReadSingleLittleEndian(left).Equals(BinaryPrimitives.ReadSingleLittleEndian(right)),
            "F64" => BinaryPrimitives.ReadDoubleLittleEndian(left).Equals(BinaryPrimitives.ReadDoubleLittleEndian(right)),
            "BF16" or "F8_E4M3" or "F8_E4M3FN" or "F8_E5M2" or "F8_E4M3FNUZ"
                or "F8_E5M2FNUZ" or "F8_E8M0" => TensorDecoder.DecodeSingle(type, left).Equals(TensorDecoder.DecodeSingle(type, right)),
            _ => false
        };
    }
}
