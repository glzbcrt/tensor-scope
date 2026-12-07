using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;

namespace TensorScope;

internal static class WindowAppearance
{
    public static void ApplyLightTitleBar(Window window)
    {
        var handle = new WindowInteropHelper(window).Handle;
        if (handle == 0) return;
        var enabled = 0;
        _ = DwmSetWindowAttribute(handle, 20, ref enabled, sizeof(int));
    }

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(nint window, int attribute, ref int value, int size);
}
