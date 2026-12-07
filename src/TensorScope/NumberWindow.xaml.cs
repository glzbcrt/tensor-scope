using System.Globalization;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using TensorScope.Core;

namespace TensorScope;

public partial class NumberWindow : Window
{
    public NumberWindow(NumberDissection number, string tensorName, string coordinates, long index, long fileOffset)
    {
        InitializeComponent();
        TypeLabel.Text = $"{number.DataType}  /  {number.BitWidth} bits";
        LocationText.Text = $"{tensorName} {coordinates}\nFlat element {index:N0}  /  File offset 0x{fileOffset:X}";
        ValueText.Text = number.Value;
        ClassificationText.Text = number.Classification;
        EncodingText.Text = $"{number.Hex}  /  {number.Bytes.Count} byte{(number.Bytes.Count == 1 ? "" : "s")}  /  little-endian storage";
        ExplanationText.Text = number.Explanation;
        FormulaText.Text = $"{number.Formula}\nDecoded value: {number.Value}";

        var fields = number.Fields.Select(field =>
        {
            var resource = field.Role switch
            {
                "sign" => "PinkBrush",
                "exponent" => "GoldBrush",
                "fraction" => "BlueBrush",
                "boolean" => "AccentBrush",
                _ => "PurpleBrush"
            };
            var tone = (SolidColorBrush)FindResource(resource);
            var color = tone.Color;
            var soft = new SolidColorBrush(Color.FromRgb(
                (byte)(230 + color.R * 25 / 255), (byte)(230 + color.G * 25 / 255), (byte)(230 + color.B * 25 / 255)));
            return new FieldView(field, tone, soft);
        }).ToArray();
        Legend.ItemsSource = fields;
        FieldDetails.ItemsSource = fields;
        BitMap.ItemsSource = Enumerable.Range(0, number.Bytes.Count).Reverse().Select(byteIndex =>
            new ByteView($"BITS {byteIndex * 8 + 7}-{byteIndex * 8}", $"0x{number.Bytes[byteIndex]:X2}",
                Enumerable.Range(0, 8).Reverse().Select(local =>
                {
                    var bit = byteIndex * 8 + local;
                    var field = fields.Single(f => bit >= f.Field.LowBit && bit <= f.Field.HighBit);
                    var value = (number.Bytes[byteIndex] >> local) & 1;
                    var meaning = field.Field.Role switch
                    {
                        "sign" when number.DataType.StartsWith('I') => $"Two's complement weight: -2^{bit}.",
                        "sign" => "0 = positive, 1 = negative.",
                        "fraction" => $"Fraction weight: 2^{bit - field.Field.HighBit - 1}.",
                        "exponent" => $"Stored exponent weight: 2^{bit - field.Field.LowBit} (before subtracting bias).",
                        "boolean" => "Any nonzero storage byte means true.",
                        _ => $"Integer weight: 2^{bit}."
                    };
                    return new BitView(bit, value.ToString(CultureInfo.InvariantCulture), field.Tone, field.SoftTone,
                        $"Bit {bit} = {value} | {field.Field.Name}\n{meaning}");
                }).ToArray())).ToArray();
        StoredBytes.ItemsSource = number.Bytes.Select((value, offset) =>
            new { Offset = $"BYTE +{offset}", Hex = value.ToString("X2"), Address = $"0x{fileOffset + offset:X}" }).ToArray();
        SourceInitialized += (_, _) => WindowAppearance.ApplyLightTitleBar(this);
        PreviewKeyDown += (_, e) => { if (e.Key == Key.Escape) { Close(); e.Handled = true; } };
    }

    private void Close_Click(object sender, RoutedEventArgs e) => Close();

    private sealed record FieldView(NumberField Field, Brush Tone, Brush SoftTone)
    {
        public string Label => $"{Field.Name}  /  {Field.HighBit - Field.LowBit + 1} bit{(Field.HighBit == Field.LowBit ? "" : "s")}";
        public string Raw => $"bits {Field.HighBit}-{Field.LowBit}  |  {Field.Bits}  |  stored = {Field.RawValue.ToString(CultureInfo.InvariantCulture)}";
        public string Explanation => Field.Explanation;
    }

    private sealed record ByteView(string Label, string Hex, BitView[] Bits);
    private sealed record BitView(int Index, string Value, Brush Tone, Brush SoftTone, string Tooltip);
}
