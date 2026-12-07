using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows;
using Microsoft.Win32;

namespace TensorScope;

public partial class JsonWindow : Window
{
    private readonly string sourceName;
    public JsonWindow(string json, string sourceName)
    {
        InitializeComponent();
        this.sourceName = sourceName;
        JsonEditor.Text = json;
        Subtitle.Text = $"{sourceName}  /  Complete tensor descriptors and file metadata";
        SourceInitialized += (_, _) => WindowAppearance.ApplyLightTitleBar(this);
    }

    private void Copy_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            Clipboard.SetText(JsonEditor.Text);
            JsonStatus.Text = "JSON header copied to clipboard.";
        }
        catch (COMException)
        {
            JsonStatus.Text = "The clipboard is busy. Please try again.";
        }
    }

    private async void Save_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new SaveFileDialog
        {
            Title = "Save tensor metadata as JSON",
            FileName = Path.GetFileNameWithoutExtension(sourceName) + ".json",
            Filter = "JSON files (*.json)|*.json",
            DefaultExt = ".json",
            AddExtension = true
        };
        if (dialog.ShowDialog(this) != true) return;
        try
        {
            await File.WriteAllTextAsync(dialog.FileName, JsonEditor.Text, new UTF8Encoding(false));
            JsonStatus.Text = $"Saved to {dialog.FileName}";
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            JsonStatus.Text = $"Could not save JSON: {exception.Message}";
        }
    }
}
