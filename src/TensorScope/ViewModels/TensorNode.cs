using System.ComponentModel;
using System.Runtime.CompilerServices;
using TensorScope.Controls;
using TensorScope.Core;

namespace TensorScope.ViewModels;

public sealed class TensorNode : INotifyPropertyChanged
{
    private bool isExpanded;
    private bool isSelected;
    public required string Label { get; init; }
    public required string FullName { get; init; }
    public TensorInfo? Tensor { get; set; }
    public List<TensorNode> Children { get; } = [];
    public IconKind Glyph => Tensor is null ? IconKind.Folder : IconKind.Cube;
    public string ColorCategory => Tensor is null ? "Folder"
        : Tensor.DataType.StartsWith('F') || Tensor.DataType == "BF16" ? "Float"
        : Tensor.DataType == "BOOL" ? "Boolean" : "Integer";
    public string Detail => Tensor is null ? "" : $"{Tensor.DataType}  {Tensor.ShapeText}";
    public bool IsExpanded { get => isExpanded; set { isExpanded = value; Changed(); } }
    public bool IsSelected { get => isSelected; set { isSelected = value; Changed(); } }
    public event PropertyChangedEventHandler? PropertyChanged;
    private void Changed([CallerMemberName] string? name = null) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
}
