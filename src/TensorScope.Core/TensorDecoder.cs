using System.Buffers.Binary;
using System.Globalization;

namespace TensorScope.Core;

public static class TensorDecoder
{
    public static int? BitWidth(string type) => type switch
    {
        "BOOL" or "U8" or "I8" or "F8_E4M3" or "F8_E4M3FN" or "F8_E5M2"
            or "F8_E4M3FNUZ" or "F8_E5M2FNUZ" or "F8_E8M0" => 8,
        "U16" or "I16" or "F16" or "BF16" => 16,
        "U32" or "I32" or "F32" => 32,
        "U64" or "I64" or "F64" => 64,
        "U4" or "I4" or "F4" or "F4_E2M1" => 4,
        _ => null
    };

    public static bool CanDecode(string type) => BitWidth(type) is >= 8;

    public static string Decode(string type, ReadOnlySpan<byte> bytes)
    {
        var culture = CultureInfo.InvariantCulture;
        return type switch
        {
            "BOOL" => bytes[0] == 0 ? "false" : "true",
            "U8" => bytes[0].ToString(culture),
            "I8" => unchecked((sbyte)bytes[0]).ToString(culture),
            "U16" => BinaryPrimitives.ReadUInt16LittleEndian(bytes).ToString(culture),
            "I16" => BinaryPrimitives.ReadInt16LittleEndian(bytes).ToString(culture),
            "U32" => BinaryPrimitives.ReadUInt32LittleEndian(bytes).ToString(culture),
            "I32" => BinaryPrimitives.ReadInt32LittleEndian(bytes).ToString(culture),
            "U64" => BinaryPrimitives.ReadUInt64LittleEndian(bytes).ToString(culture),
            "I64" => BinaryPrimitives.ReadInt64LittleEndian(bytes).ToString(culture),
            "F16" => ((float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(bytes))).ToString("G9", culture),
            "BF16" => DecodeSingle(type, bytes).ToString("G9", culture),
            "F32" => BinaryPrimitives.ReadSingleLittleEndian(bytes).ToString("G9", culture),
            "F64" => BinaryPrimitives.ReadDoubleLittleEndian(bytes).ToString("G17", culture),
            "F8_E4M3" or "F8_E4M3FN" or "F8_E5M2" or "F8_E4M3FNUZ" or "F8_E5M2FNUZ" =>
                DecodeSingle(type, bytes).ToString("G9", culture),
            "F8_E8M0" => ((double)DecodeSingle(type, bytes)).ToString("G17", culture),
            _ => throw new NotSupportedException($"Numeric decoding is not available for {type}. Use the hex view.")
        };
    }

    internal static float DecodeSingle(string type, ReadOnlySpan<byte> bytes) => type switch
    {
        "BF16" => BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(bytes) << 16),
        "F8_E4M3" or "F8_E4M3FN" => (float)DecodeFloat8(bytes[0], 4, 3, 7, true, false),
        "F8_E5M2" => (float)DecodeFloat8(bytes[0], 5, 2, 15, false, false),
        "F8_E4M3FNUZ" => (float)DecodeFloat8(bytes[0], 4, 3, 8, true, true),
        "F8_E5M2FNUZ" => (float)DecodeFloat8(bytes[0], 5, 2, 16, true, true),
        "F8_E8M0" => bytes[0] == 255 ? float.NaN : MathF.ScaleB(1, bytes[0] - 127),
        _ => throw new NotSupportedException($"Float32 conversion is not available for {type}.")
    };

    private static double DecodeFloat8(byte bits, int exponentBits, int mantissaBits, int bias, bool finite, bool unsignedZero)
    {
        if (unsignedZero && bits == 0x80)
            return double.NaN;
        var sign = (bits & 0x80) == 0 ? 1.0 : -1.0;
        var exponentMask = (1 << exponentBits) - 1;
        var mantissaMask = (1 << mantissaBits) - 1;
        var exponent = (bits >> mantissaBits) & exponentMask;
        var mantissa = bits & mantissaMask;
        if (exponent == exponentMask && !finite)
            return mantissa == 0 ? sign * double.PositiveInfinity : double.NaN;
        if (finite && !unsignedZero && exponent == exponentMask && mantissa == mantissaMask)
            return double.NaN;
        return exponent == 0
            ? sign * Math.ScaleB((double)mantissa / (1 << mantissaBits), 1 - bias)
            : sign * Math.ScaleB(1.0 + (double)mantissa / (1 << mantissaBits), exponent - bias);
    }
}
