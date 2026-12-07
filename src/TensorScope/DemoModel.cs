using System.Buffers.Binary;
using System.IO;
using System.Text;
using System.Text.Json;

namespace TensorScope;

internal static class DemoModel
{
    public static string Create()
    {
        var directory = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "TensorScope");
        Directory.CreateDirectory(directory);
        var path = Path.Combine(directory, "demo.safetensors");
        if (File.Exists(path)) return path;
        var header = new Dictionary<string, object>
        {
            ["__metadata__"] = new Dictionary<string, string>
            {
                ["description"] = "A small synthetic transformer for exploring Tensor Scope.",
                ["format"] = "pt",
                ["generator"] = "Tensor Scope demo (not trained weights)"
            }
        };
        using var data = new MemoryStream();
        using var writer = new BinaryWriter(data, Encoding.UTF8, leaveOpen: true);
        var random = new Random(42);
        void Add(string name, string dtype, long[] shape, Action<long> write)
        {
            var start = data.Position;
            var count = shape.Aggregate(1L, (n, d) => n * d);
            for (long i = 0; i < count; i++) write(i);
            header[name] = new { dtype, shape, data_offsets = new[] { start, data.Position } };
        }
        Add("model.embed_tokens.weight", "F32", [128, 48], i => writer.Write((float)(Math.Sin(i * 0.19) * 0.08)));
        for (var layer = 0; layer < 3; layer++)
        {
            foreach (var projection in new[] { "q_proj", "k_proj", "v_proj", "o_proj" })
                Add($"model.layers.{layer}.self_attn.{projection}.weight", "F16", [48, 48],
                    _ => writer.Write(BitConverter.HalfToUInt16Bits((Half)(random.NextDouble() * 0.2 - 0.1))));
            Add($"model.layers.{layer}.mlp.up_proj.weight", "BF16", [96, 48],
                _ => writer.Write((ushort)(BitConverter.SingleToUInt32Bits((float)(random.NextDouble() * 0.3 - 0.15)) >> 16)));
            Add($"model.layers.{layer}.input_layernorm.weight", "F32", [48], _ => writer.Write(1.0f));
        }
        Add("model.norm.weight", "F32", [48], _ => writer.Write(1.0f));
        Add("training.step", "I64", [], _ => writer.Write(12400L));
        Add("training.loss", "F32", [], _ => writer.Write(0.03125f));
        Add("training.active_mask", "BOOL", [16], i => writer.Write(i % 3 != 0));
        Add("diagnostics.empty", "F32", [0, 48], _ => { });
        Add("diagnostics.volume", "F32", [2, 3, 5], i => writer.Write((float)i / 10));
        var json = JsonSerializer.SerializeToUtf8Bytes(header);
        var paddedLength = (json.Length + 7) / 8 * 8;
        using var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        Span<byte> prefix = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(prefix, (ulong)paddedLength);
        output.Write(prefix);
        output.Write(json);
        for (var i = json.Length; i < paddedLength; i++) output.WriteByte(0x20);
        data.Position = 0;
        data.CopyTo(output);
        return path;
    }
}
