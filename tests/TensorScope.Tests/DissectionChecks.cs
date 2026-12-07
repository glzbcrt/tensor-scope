using System.Globalization;
using System.Numerics;
using TensorScope.Core;
using static TensorScope.Tests.Program;

namespace TensorScope.Tests;

internal static class DissectionChecks
{
    public static void Run(Action<string, Action> run)
    {
        run("BF16 dissection explains the original sign, exponent, fraction, and value", () =>
        {
            var number = NumberDissection.Create("BF16", [0xC0, 0x3F]);
            Equal("1.5", number.Value);
            Equal("0x3FC0", number.Hex);
            Equal("Normal", number.Classification);
            Equal(16, number.BitWidth);
            Equal(0UL, number.Fields[0].RawValue);
            Equal(127UL, number.Fields[1].RawValue);
            Equal(64UL, number.Fields[2].RawValue);
            Equal("01111111", number.Fields[1].Bits);
            Equal("1000000", number.Fields[2].Bits);
            Equal(14, number.Fields[1].HighBit);
            Equal(7, number.Fields[1].LowBit);
            True(number.Formula.Contains("(1 + 64 / 128) * 2^0"));
            True(number.Explanation.Contains("8 bits of significand precision"));
            True(NumberDissection.Create("BF16", [0x20, 0xC0]).Formula.Contains("(-1)^1 * (1 + 32 / 128) * 2^1"));
            var original = new byte[] { 0xC0, 0x3F };
            number = NumberDissection.Create("BF16", original);
            original[0] = 0;
            Equal((byte)0xC0, number.Bytes[0]);
        });
        run("Floating-point dissection handles zeros, subnormals, infinities, and NaN payloads", () =>
        {
            (string Type, byte[] Bytes, string Classification)[] cases =
            [
                ("BF16", [0, 0], "Positive zero"), ("BF16", [0, 0x80], "Negative zero"),
                ("BF16", [1, 0], "Subnormal"), ("BF16", [0x80, 0x7F], "Positive infinity"),
                ("BF16", [0x80, 0xFF], "Negative infinity"), ("BF16", [0x81, 0x7F], "NaN"),
                ("F16", [1, 0], "Subnormal"), ("F16", [0, 0x7C], "Positive infinity"),
                ("F32", BitConverter.GetBytes(float.Epsilon), "Subnormal"),
                ("F32", [1, 0, 0x80, 0x7F], "NaN"),
                ("F64", BitConverter.GetBytes(double.Epsilon), "Subnormal"),
                ("F64", BitConverter.GetBytes(double.NegativeInfinity), "Negative infinity"),
                ("F64", [1, 0, 0, 0, 0, 0, 0xF0, 0x7F], "NaN")
            ];
            foreach (var (type, bytes, classification) in cases)
                Equal(classification, NumberDissection.Create(type, bytes).Classification);
            var smallest = NumberDissection.Create("F64", BitConverter.GetBytes(double.Epsilon));
            True(smallest.Formula.Contains("(0 + 1 / 4503599627370496) * 2^-1022"));
            var payload = NumberDissection.Create("F32", [0x34, 0x12, 0xC0, 0x7F]);
            Equal(0x401234UL, payload.Fields[2].RawValue);
            Equal("0x7FC01234", payload.Hex);
            Equal("-0", NumberDissection.Create("F16", [0, 0x80]).Value);
        });
        run("Float8 dissection respects finite-only, unsigned-zero, and exponent-only encodings", () =>
        {
            foreach (var type in new[] { "F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ", "F8_E5M2", "F8_E5M2FNUZ", "F8_E8M0" })
            {
                for (var raw = 0; raw < 256; raw++)
                {
                    var number = NumberDissection.Create(type, [(byte)raw]);
                    var expected = type switch
                    {
                        "F8_E8M0" => raw == 255 ? "NaN" : "Power of two",
                        "F8_E4M3FNUZ" or "F8_E5M2FNUZ" when raw == 128 => "NaN",
                        "F8_E4M3" or "F8_E4M3FN" when (raw & 127) == 127 => "NaN",
                        "F8_E5M2" when (raw & 127) > 124 => "NaN",
                        "F8_E5M2" when (raw & 127) == 124 => raw < 128 ? "Positive infinity" : "Negative infinity",
                        _ when (raw & 127) == 0 => raw == 0 ? "Positive zero" : "Negative zero",
                        _ => (raw & 127) < (type.Contains("E4M3") ? 8 : 4) ? "Subnormal" : "Normal"
                    };
                    Equal(expected, number.Classification);
                    Equal(raw, number.Fields.Sum(f => checked((int)(f.RawValue << f.LowBit))));
                }
            }
            Equal("448", NumberDissection.Create("F8_E4M3FN", [0x7E]).Value);
            True(NumberDissection.Create("F8_E5M2FNUZ", [0x7F]).Formula.Contains("2^15"));
            var scale = NumberDissection.Create("F8_E8M0", [0]);
            Equal(1, scale.Fields.Count);
            Equal(8, scale.Fields[0].Bits.Length);
            True(scale.Formula.Contains("2^-127"));
        });
        run("Integer and boolean dissection preserve exact values and two's-complement weights", () =>
        {
            foreach (var width in new[] { 8, 16, 32, 64 })
            {
                var bytes = Enumerable.Repeat((byte)255, width / 8).ToArray();
                var unsigned = NumberDissection.Create($"U{width}", bytes);
                var signed = NumberDissection.Create($"I{width}", bytes);
                Equal(((BigInteger.One << width) - 1).ToString(CultureInfo.InvariantCulture), unsigned.Value);
                Equal("-1", signed.Value);
                True(signed.Formula.EndsWith("= -1"));
                Equal(width, signed.Fields.Sum(f => f.Bits.Length));
                bytes.AsSpan().Clear();
                bytes[^1] = 128;
                signed = NumberDissection.Create($"I{width}", bytes);
                Equal((-(BigInteger.One << (width - 1))).ToString(CultureInfo.InvariantCulture), signed.Value);
                Equal(0UL, signed.Fields[1].RawValue);
            }
            var boolean = NumberDissection.Create("BOOL", [0x80]);
            Equal("true", boolean.Value);
            Equal(8, boolean.Fields[0].Bits.Length);
            True(boolean.Formula.Contains("128 != 0"));
            Equal("false", NumberDissection.Create("BOOL", [0]).Value);
        });
        run("All supported layouts cover original bits exactly and reject invalid inputs", () =>
        {
            string[] types = ["BOOL", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64",
                "BF16", "F16", "F32", "F64", "F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ", "F8_E5M2", "F8_E5M2FNUZ", "F8_E8M0"];
            foreach (var type in types)
            {
                var width = TensorDecoder.BitWidth(type)!.Value;
                var bytes = Enumerable.Range(0, width / 8).Select(i => (byte)(0xA5 ^ (i * 13))).ToArray();
                var number = NumberDissection.Create(type, bytes);
                Equal(width, number.Fields.Sum(f => f.Bits.Length));
                Equal(string.Concat(bytes.Reverse().Select(b => Convert.ToString(b, 2).PadLeft(8, '0'))),
                    string.Concat(number.Fields.Select(f => f.Bits)));
                Equal(width - 1, number.Fields[0].HighBit);
                Equal(0, number.Fields[^1].LowBit);
                Throws<ArgumentException>(() => NumberDissection.Create(type, []));
                Throws<ArgumentException>(() => NumberDissection.Create(type, new byte[width / 8 + 1]));
            }
            Throws<NotSupportedException>(() => NumberDissection.Create("F4", [0x12]));
            Throws<NotSupportedException>(() => NumberDissection.Create("UNKNOWN", [0x12]));
        });
    }
}
