using System.Globalization;
using System.Numerics;

namespace TensorScope.Core;

public sealed record NumberField(string Name, string Role, int HighBit, int LowBit,
    ulong RawValue, string Bits, string Explanation);

public sealed class NumberDissection
{
    private NumberDissection(string dataType, byte[] bytes, ulong raw, List<NumberField> fields,
        string classification, string explanation, string formula)
    {
        DataType = dataType;
        Bytes = Array.AsReadOnly(bytes);
        BitWidth = bytes.Length * 8;
        Hex = $"0x{raw.ToString($"X{bytes.Length * 2}", CultureInfo.InvariantCulture)}";
        Value = TensorDecoder.Decode(dataType, bytes);
        Fields = fields.AsReadOnly();
        Classification = classification;
        Explanation = explanation;
        Formula = formula;
    }

    public string DataType { get; }
    public IReadOnlyList<byte> Bytes { get; }
    public int BitWidth { get; }
    public string Hex { get; }
    public string Value { get; }
    public IReadOnlyList<NumberField> Fields { get; }
    public string Classification { get; }
    public string Explanation { get; }
    public string Formula { get; }

    public static NumberDissection Create(string dataType, ReadOnlySpan<byte> bytes)
    {
        if (!TensorDecoder.CanDecode(dataType))
            throw new NotSupportedException($"Bit dissection is not available for {dataType}.");
        var width = TensorDecoder.BitWidth(dataType)!.Value;
        if (bytes.Length != width / 8)
            throw new ArgumentException($"A {dataType} value requires exactly {width / 8} bytes.", nameof(bytes));

        ulong raw = 0;
        for (var i = 0; i < bytes.Length; i++)
            raw |= (ulong)bytes[i] << (8 * i);
        var fields = new List<NumberField>();
        void Field(string name, string role, int high, int low, string explanation)
        {
            var count = high - low + 1;
            var value = (raw >> low) & (count == 64 ? ulong.MaxValue : (1UL << count) - 1);
            var bits = string.Concat(Enumerable.Range(0, count).Reverse().Select(bit => ((value >> bit) & 1).ToString()));
            fields.Add(new NumberField(name, role, high, low, value, bits, explanation));
        }
        // Keep the original encoding, rather than reconstructing it from the displayed decimal.
        var bytesCopy = bytes.ToArray();
        NumberDissection Result(string classification, string explanation, string formula) =>
            new(dataType, bytesCopy, raw, fields, classification, explanation, formula);

        if (dataType == "BOOL")
        {
            Field("Boolean storage", "boolean", 7, 0, "One storage byte: zero means false; any nonzero byte means true.");
            return Result("Boolean", "BOOL occupies a full byte, not a single packed bit.",
                $"{raw} {(raw == 0 ? "==" : "!=")} 0  ->  {(raw == 0 ? "false" : "true")}");
        }
        if (dataType[0] is 'I' or 'U')
        {
            if (dataType[0] == 'U')
            {
                Field("Unsigned magnitude", "integer", width - 1, 0, "Every set bit contributes its power-of-two weight, from 2^0 upward.");
                return Result("Unsigned integer", "All bits contribute to the magnitude. There is no sign or exponent.",
                    $"Sum of set-bit weights = {raw.ToString(CultureInfo.InvariantCulture)}");
            }
            var sign = raw >> (width - 1);
            var magnitude = raw & ((1UL << (width - 1)) - 1);
            Field("Sign / negative weight", "sign", width - 1, width - 1,
                $"Two's complement: this bit has weight -2^{width - 1}, not a separate sign-magnitude flag.");
            Field("Remaining value bits", "integer", width - 2, 0, "These bits retain their positive power-of-two weights.");
            var value = (BigInteger)magnitude - (sign == 1 ? BigInteger.One << (width - 1) : BigInteger.Zero);
            return Result("Signed integer (two's complement)", "The highest bit has a negative weight; all other bits have positive weights.",
                $"-{sign} * 2^{width - 1} + {magnitude.ToString(CultureInfo.InvariantCulture)} = {value.ToString(CultureInfo.InvariantCulture)}");
        }

        var (exponentBits, fractionBits, bias) = dataType switch
        {
            "F16" => (5, 10, 15),
            "BF16" => (8, 7, 127),
            "F32" => (8, 23, 127),
            "F64" => (11, 52, 1023),
            "F8_E4M3" or "F8_E4M3FN" => (4, 3, 7),
            "F8_E5M2" => (5, 2, 15),
            "F8_E4M3FNUZ" => (4, 3, 8),
            "F8_E5M2FNUZ" => (5, 2, 16),
            "F8_E8M0" => (8, 0, 127),
            _ => throw new NotSupportedException($"Bit dissection is not available for {dataType}.")
        };
        var exponentMask = (1UL << exponentBits) - 1;
        var exponent = (int)((raw >> fractionBits) & exponentMask);
        if (dataType == "F8_E8M0")
        {
            Field("Exponent", "exponent", 7, 0, "Unsigned exponent-only scale. Bias is 127; 255 is reserved for NaN.");
            return raw == 255
                ? Result("NaN", "E8M0 reserves 0xFF for NaN. It has no sign, fraction, zero, or infinity.", "Exponent = 255  ->  NaN")
                : Result("Power of two", "E8M0 stores only a biased exponent. Its implicit significand is 1, even when the stored exponent is zero.",
                    $"2^(E - 127) = 2^({exponent} - 127) = 2^{exponent - 127}");
        }

        var signBit = (int)(raw >> (width - 1));
        var fractionMask = (1UL << fractionBits) - 1;
        var fraction = raw & fractionMask;
        var unsignedZero = dataType.EndsWith("FNUZ", StringComparison.Ordinal);
        var finiteOnly = unsignedZero || dataType is "F8_E4M3" or "F8_E4M3FN";
        var subnormal = exponent == 0 && fraction != 0;
        Field("Sign", "sign", width - 1, width - 1, "0 means positive; 1 means negative. The sign factor is (-1)^s.");
        Field("Exponent", "exponent", width - 2, fractionBits,
            $"Stored exponent E = {exponent}; bias = {bias}. " +
            (exponent == 0 ? $"For zero/subnormal encodings, the effective exponent is 1 - {bias} = {1 - bias}."
                : $"For normal values, the effective exponent is E - bias = {exponent - bias}."));
        Field("Fraction / mantissa", "fraction", fractionBits - 1, 0,
            $"Stored fraction integer F = {fraction.ToString(CultureInfo.InvariantCulture)}; fractional value = F / 2^{fractionBits}. " +
            $"The leading {(exponent == 0 ? "0" : "1")} is implicit, not stored. Significand = {(exponent == 0 ? "0" : "1")} + F / 2^{fractionBits} for finite values.");

        if (unsignedZero && raw == 0x80 || finiteOnly && !unsignedZero && exponent == (int)exponentMask && fraction == fractionMask
            || !finiteOnly && exponent == (int)exponentMask && fraction != 0)
            return Result("NaN", unsignedZero
                ? "This FNUZ format reserves 0x80 for NaN instead of negative zero. Other encodings are finite."
                : finiteOnly ? "This finite-only format reserves the all-ones exponent and fraction for NaN, for either sign. It has no infinity."
                : "An all-ones exponent with a nonzero fraction encodes NaN, not a finite number.",
                "Reserved NaN encoding: the finite-value formula does not apply.");
        if (!finiteOnly && exponent == (int)exponentMask)
            return Result(signBit == 0 ? "Positive infinity" : "Negative infinity",
                "An all-ones exponent with a zero fraction encodes infinity.",
                $"(-1)^{signBit} * Infinity = {(signBit == 0 ? "+" : "-")}Infinity");
        if (exponent == 0 && fraction == 0)
            return Result(signBit == 0 ? "Positive zero" : "Negative zero",
                unsignedZero ? "FNUZ has only positive zero; 0x80 is NaN."
                    : "A zero exponent and zero fraction encode zero. The sign bit preserves positive or negative zero.",
                $"(-1)^{signBit} * 0 = {(signBit == 0 ? "+0" : "-0")}");

        var power = (exponent == 0 ? 1 : exponent) - bias;
        var leading = exponent == 0 ? 0 : 1;
        return Result(subnormal ? "Subnormal" : "Normal",
            subnormal ? "Subnormal numbers use an implicit leading 0 and the smallest normal exponent, allowing values closer to zero."
                : $"Normal numbers use an implicit leading 1. The {fractionBits} stored fraction bits give {fractionBits + 1} bits of significand precision.",
            $"(-1)^s * ({leading} + F / 2^{fractionBits}) * 2^({(subnormal ? "1" : "E")} - bias)\n" +
            $"= (-1)^{signBit} * ({leading} + {fraction.ToString(CultureInfo.InvariantCulture)} / {(1UL << fractionBits).ToString(CultureInfo.InvariantCulture)}) * 2^{power}");
    }
}
