using System.Text.Json;
using TensorScope.Core;
using static TensorScope.Tests.Program;

namespace TensorScope.Tests;

internal static class ComparisonChecks
{
    internal static SafetensorFile Pair(string leftType, long[] leftShape, byte[] left,
        string rightType, long[] rightShape, byte[] right)
    {
        var header = new
        {
            left = new { dtype = leftType, shape = leftShape, data_offsets = new[] { 0, left.Length } },
            right = new { dtype = rightType, shape = rightShape, data_offsets = new[] { left.Length, left.Length + right.Length } }
        };
        return SafetensorFile.Open(Write(JsonSerializer.Serialize(header), [.. left, .. right]));
    }

    internal static TensorComparisonResult Compare(SafetensorFile file, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default) =>
        TensorComparer.Compare(file, file.Tensors[0], file.Tensors[1], progress, cancellationToken);

    public static void Run(Action<string, Action> run)
    {
        run("Comparison reports datatype and dimension mismatches before comparing elements", () =>
        {
            using var types = Pair("U8", [2], [1, 2], "I8", [2], [1, 2]);
            var result = Compare(types);
            True(!result.DataTypesMatch && result.ShapesMatch && !result.ElementsCompared);
            using var shapes = Pair("U8", [2, 1], [1, 2], "U8", [1, 2], [1, 2]);
            result = Compare(shapes);
            True(result.DataTypesMatch && !result.ShapesMatch && !result.ElementsCompared);
            using var both = Pair("U8", [], [1], "I8", [1], [1]);
            result = Compare(both);
            True(!result.DataTypesMatch && !result.ShapesMatch && !result.ElementsCompared);
            using var emptyShapes = Pair("U8", [0, 2], [], "U8", [0, 3], []);
            True(!Compare(emptyShapes).ShapesMatch);
        });
        run("Comparison finds exact integer differences without losing 64-bit precision", () =>
        {
            using var file = Pair("U64", [1, 2], BitConverter.GetBytes(ulong.MaxValue).Concat(BitConverter.GetBytes(0ul)).ToArray(),
                "U64", [1, 2], BitConverter.GetBytes(ulong.MaxValue - 1).Concat(BitConverter.GetBytes(0ul)).ToArray());
            var result = Compare(file);
            True(result.ElementsCompared);
            Equal(1L, result.DifferentElementCount);
            Equal(new TensorDifference(0, "[0, 0]", "18446744073709551615", "18446744073709551614"), result.Differences.Single());
            using var signed = Pair("I64", [], BitConverter.GetBytes(long.MinValue), "I64", [], BitConverter.GetBytes(long.MinValue + 1));
            Equal(1L, Compare(signed).DifferentElementCount);
            Equal("[]", Compare(signed).Differences.Single().Coordinates);
        });
        run("Comparison uses exact floating equality with matching NaNs and signed zeros", () =>
        {
            (string Type, byte[] Left, byte[] Right)[] cases =
            [
                ("F16", [0, 0, 1, 126], [0, 128, 2, 254]),
                ("BF16", [0, 0, 129, 127], [0, 128, 130, 255]),
                ("F32", BitConverter.GetBytes(0u).Concat(BitConverter.GetBytes(0x7FC00001u)).ToArray(),
                    BitConverter.GetBytes(0x80000000u).Concat(BitConverter.GetBytes(0xFFC00002u)).ToArray()),
                ("F64", BitConverter.GetBytes(0ul).Concat(BitConverter.GetBytes(0x7FF8000000000001ul)).ToArray(),
                    BitConverter.GetBytes(0x8000000000000000ul).Concat(BitConverter.GetBytes(0xFFF8000000000002ul)).ToArray()),
                ("F8_E4M3", [0, 0x7F], [0x80, 0xFF]),
                ("F8_E4M3FN", [0, 0x7F], [0x80, 0xFF]),
                ("F8_E5M2", [0, 0x7D], [0x80, 0xFF]),
                ("F8_E4M3FNUZ", [0, 0x80], [0, 0x80]),
                ("F8_E5M2FNUZ", [0, 0x80], [0, 0x80]),
                ("F8_E8M0", [127, 255], [127, 255]),
                ("BOOL", [0, 1], [0, 255])
            ];
            foreach (var item in cases)
            {
                using var file = Pair(item.Type, [2], item.Left, item.Type, [2], item.Right);
                var result = Compare(file);
                True(result.ElementsCompared, item.Type);
                True(result.DifferentElementCount == 0, $"{item.Type}: expected matching NaNs and signed zeros.");
            }
            using var exact = Pair("F32", [3], new[] { 1f, float.PositiveInfinity, float.NaN }.SelectMany(BitConverter.GetBytes).ToArray(),
                "F32", [3], new[] { float.BitIncrement(1f), float.NegativeInfinity, 0f }.SelectMany(BitConverter.GetBytes).ToArray());
            Equal(3L, Compare(exact).DifferentElementCount);
        });
        run("Comparison supports equal scalars, empty tensors, and self-comparison", () =>
        {
            using var empty = Pair("F32", [2, 0], [], "F32", [2, 0], []);
            True(Compare(empty).ElementsCompared);
            Equal(0L, Compare(empty).DifferentElementCount);
            using var scalar = Pair("I16", [], [42, 0], "I16", [], [42, 0]);
            Equal(0L, Compare(scalar).DifferentElementCount);
            var self = TensorComparer.Compare(scalar, scalar.Tensors[0], scalar.Tensors[0]);
            True(self.ElementsCompared && self.Differences.Count == 0);
        });
        run("Comparison counts beyond its sample cap and across bounded read chunks", () =>
        {
            var left = new byte[SafetensorFile.MaximumReadLength + 17];
            var right = new byte[left.Length];
            right.AsSpan(65530, 120).Fill(1);
            right[^1] = 2;
            using var file = Pair("U8", [left.Length], left, "U8", [right.Length], right);
            var result = Compare(file);
            Equal(121L, result.DifferentElementCount);
            Equal(TensorComparer.MaximumDifferences, result.Differences.Count);
            Equal(new TensorDifference(65530, "[65530]", "0", "1"), result.Differences[0]);
            Equal(65629L, result.Differences[^1].Index);
            True(result.Differences.All(d => d.Coordinates == $"[{d.Index}]"));
        });
        run("Comparison does not guess unknown or packed numeric encodings", () =>
        {
            foreach (var type in new[] { "FUTURE", "F4", "I4", "U4", "F4_E2M1" })
            {
                using var file = Pair(type, [2], [0x12], type, [2], [0x12]);
                var result = Compare(file);
                True(result.DataTypesMatch && result.ShapesMatch && !result.ElementsCompared);
            }
        });
        run("Comparison rejects foreign tensors and supports cancellation during streaming", () =>
        {
            using var file = Pair("U8", [131072], new byte[131072], "U8", [131072], new byte[131072]);
            using var other = Pair("U8", [1], [0], "U8", [1], [0]);
            Throws<ArgumentException>(() => TensorComparer.Compare(file, other.Tensors[0], file.Tensors[0]));
            using var cancelled = new CancellationTokenSource();
            cancelled.Cancel();
            Throws<OperationCanceledException>(() => Compare(file, cancellationToken: cancelled.Token));
            using var during = new CancellationTokenSource();
            var progress = new CancelOnProgress(during);
            Throws<OperationCanceledException>(() => Compare(file, progress, during.Token));
        });
    }

    private sealed class CancelOnProgress(CancellationTokenSource cancellation) : IProgress<double>
    {
        public void Report(double value) => cancellation.Cancel();
    }
}
