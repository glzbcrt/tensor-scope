using System.Windows;
using System.Windows.Media;

namespace TensorScope.Controls;

public enum IconKind { Cube, Folder, Open, Json, Grid, Hex, Search, Left, Right, Copy, File, Spark, Expand, Info }

public sealed class Icon : FrameworkElement
{
    public static readonly DependencyProperty KindProperty = DependencyProperty.Register(
        nameof(Kind), typeof(IconKind), typeof(Icon), new FrameworkPropertyMetadata(IconKind.Cube, FrameworkPropertyMetadataOptions.AffectsRender));
    public static readonly DependencyProperty ToneProperty = DependencyProperty.Register(
        nameof(Tone), typeof(Brush), typeof(Icon), new FrameworkPropertyMetadata(Brushes.MediumAquamarine, FrameworkPropertyMetadataOptions.AffectsRender));

    private static readonly Dictionary<IconKind, Geometry> Shapes = new()
    {
        [IconKind.Cube] = Geometry.Parse("M12,2 L22,7 22,17 12,22 2,17 2,7 Z M2,7 L12,12 22,7 M12,12 L12,22 M7,4.5 L17,9.5"),
        [IconKind.Folder] = Geometry.Parse("M2,6 L2,4 9,4 12,7 22,7 22,20 2,20 Z M2,10 L22,10"),
        [IconKind.Open] = Geometry.Parse("M3,12 L3,5 9,5 12,8 21,8 21,11 M2,12 L23,12 19,21 5,21 Z"),
        [IconKind.Json] = Geometry.Parse("M9,3 L6,3 6,9 3,12 6,15 6,21 9,21 M15,3 L18,3 18,9 21,12 18,15 18,21 15,21 M12,10 L12,10.2 M12,14 L12,14.2"),
        [IconKind.Grid] = Geometry.Parse("M3,3 L21,3 21,21 3,21 Z M3,9 L21,9 M3,15 L21,15 M9,3 L9,21 M15,3 L15,21"),
        [IconKind.Hex] = Geometry.Parse("M10,3 L6,21 M18,3 L14,21 M3,9 L22,9 M2,15 L21,15"),
        [IconKind.Search] = Geometry.Parse("M16,9 A7,7 0 1 1 2,9 A7,7 0 1 1 16,9 M14,14 L22,22"),
        [IconKind.Left] = Geometry.Parse("M15,5 L8,12 15,19"),
        [IconKind.Right] = Geometry.Parse("M9,5 L16,12 9,19"),
        [IconKind.Copy] = Geometry.Parse("M8,8 L21,8 21,22 8,22 Z M16,8 L16,2 2,2 2,16 8,16"),
        [IconKind.File] = Geometry.Parse("M5,2 L14,2 20,8 20,22 5,22 Z M14,2 L14,8 20,8 M8,13 L16,13 M8,17 L14,17"),
        [IconKind.Spark] = Geometry.Parse("M12,2 L15,9 22,12 15,15 12,22 9,15 2,12 9,9 Z"),
        [IconKind.Expand] = Geometry.Parse("M3,9 L3,3 9,3 M15,3 L21,3 21,9 M21,15 L21,21 15,21 M9,21 L3,21 3,15"),
        [IconKind.Info] = Geometry.Parse("M22,12 A10,10 0 1 1 2,12 A10,10 0 1 1 22,12 M12,11 L12,18 M12,6 L12,7")
    };

    public IconKind Kind { get => (IconKind)GetValue(KindProperty); set => SetValue(KindProperty, value); }
    public Brush Tone { get => (Brush)GetValue(ToneProperty); set => SetValue(ToneProperty, value); }

    protected override Size MeasureOverride(Size availableSize) =>
        new(Math.Min(20, availableSize.Width), Math.Min(20, availableSize.Height));

    protected override void OnRender(DrawingContext drawingContext)
    {
        base.OnRender(drawingContext);
        drawingContext.PushTransform(new ScaleTransform(ActualWidth / 24, ActualHeight / 24));
        drawingContext.DrawGeometry(null, new Pen(Tone, 1.7) { StartLineCap = PenLineCap.Round, EndLineCap = PenLineCap.Round, LineJoin = PenLineJoin.Round }, Shapes[Kind]);
        drawingContext.Pop();
    }
}
