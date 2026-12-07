namespace TensorScope.Core;

public sealed class TensorInfo
{
    internal TensorInfo(string name, string dataType, long[] shape, long start, long end, long count)
    {
        Name = name;
        DataType = dataType;
        Shape = Array.AsReadOnly(shape);
        Start = start;
        End = end;
        ElementCount = count;
    }

    public string Name { get; }
    public string DataType { get; }
    public IReadOnlyList<long> Shape { get; }
    public long Start { get; }
    public long End { get; }
    public long ByteLength => End - Start;
    public long ElementCount { get; }
    public int? BitsPerElement => TensorDecoder.BitWidth(DataType);
    public bool CanDecode => TensorDecoder.CanDecode(DataType);
    public string ShapeText => $"[{string.Join(", ", Shape)}]";

    public string Coordinates(long index)
    {
        if (index < 0 || index >= ElementCount)
            throw new ArgumentOutOfRangeException(nameof(index));
        var coordinates = new long[Shape.Count];
        for (var axis = Shape.Count - 1; axis >= 0; axis--)
        {
            coordinates[axis] = index % Shape[axis];
            index /= Shape[axis];
        }
        return $"[{string.Join(", ", coordinates)}]";
    }
}
