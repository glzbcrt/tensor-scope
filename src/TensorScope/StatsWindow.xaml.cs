using System.ComponentModel;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Input;
using TensorScope.Core;

namespace TensorScope;

public partial class StatsWindow : Window
{
    private readonly ListCollectionView tensors;

    public StatsWindow(SafetensorFile source)
    {
        InitializeComponent();
        Subtitle.Text = $"{Path.GetFileName(source.Path)}  /  {source.Tensors.Count:N0} tensors  /  {source.TotalElementCount:N0} values";
        tensors = new ListCollectionView(source.Tensors.ToList());
        StatisticsGrid.ItemsSource = tensors;
        Sort(StatisticsGrid.Columns[0], ListSortDirection.Ascending);
        SourceInitialized += (_, _) => WindowAppearance.ApplyLightTitleBar(this);
        PreviewKeyDown += (_, e) => { if (e.Key == Key.Escape) { Close(); e.Handled = true; } };
    }

    private void StatisticsGrid_Sorting(object sender, DataGridSortingEventArgs e)
    {
        e.Handled = true;
        Sort(e.Column, e.Column.SortDirection == ListSortDirection.Ascending
            ? ListSortDirection.Descending : ListSortDirection.Ascending);
    }

    private void Sort(DataGridColumn column, ListSortDirection direction)
    {
        tensors.CustomSort = Comparer<TensorInfo>.Create((left, right) =>
        {
            var result = column.SortMemberPath switch
            {
                nameof(TensorInfo.Name) => StringComparer.Ordinal.Compare(left.Name, right.Name),
                nameof(TensorInfo.ShapeText) => CompareShapes(left.Shape, right.Shape),
                nameof(TensorInfo.ElementCount) => left.ElementCount.CompareTo(right.ElementCount),
                nameof(TensorInfo.DataType) => StringComparer.Ordinal.Compare(left.DataType, right.DataType),
                nameof(TensorInfo.ByteLength) => left.ByteLength.CompareTo(right.ByteLength),
                _ => 0
            };
            if (result == 0) result = StringComparer.Ordinal.Compare(left.Name, right.Name);
            return direction == ListSortDirection.Ascending ? result : -result;
        });
        foreach (var other in StatisticsGrid.Columns) other.SortDirection = null;
        column.SortDirection = direction;
    }

    private static int CompareShapes(IReadOnlyList<long> left, IReadOnlyList<long> right)
    {
        for (var i = 0; i < Math.Min(left.Count, right.Count); i++)
        {
            var result = left[i].CompareTo(right[i]);
            if (result != 0) return result;
        }
        return left.Count.CompareTo(right.Count);
    }

    private void Close_Click(object sender, RoutedEventArgs e) => Close();
}
