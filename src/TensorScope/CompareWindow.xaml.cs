using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using TensorScope.Core;

namespace TensorScope;

public partial class CompareWindow : Window
{
    private readonly SafetensorFile source;
    private CancellationTokenSource? cancellation;
    private bool closeAfterComparison;

    public CompareWindow(SafetensorFile source, TensorInfo? selectedTensor = null)
    {
        this.source = source;
        InitializeComponent();
        var tensors = source.Tensors.OrderBy(t => t.Name, StringComparer.Ordinal).ToList();
        LeftTensor.ItemsSource = RightTensor.ItemsSource = tensors;
        LeftTensor.SelectedItem = selectedTensor ?? tensors.FirstOrDefault();
        RightTensor.SelectedItem = tensors.FirstOrDefault(t => t != LeftTensor.SelectedItem);
        UpdateSelection();
        SourceInitialized += (_, _) => WindowAppearance.ApplyLightTitleBar(this);
        PreviewKeyDown += (_, e) => { if (e.Key == Key.Escape) { Close(); e.Handled = true; } };
        Closing += (_, e) =>
        {
            if (cancellation is null) return;
            e.Cancel = true;
            closeAfterComparison = true;
            cancellation.Cancel();
        };
    }

    private void Tensor_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (ResultText is null) return;
        UpdateSelection();
        SetResult("Ready to compare", "Select two tensors and click Compare.");
        DifferencesGrid.ItemsSource = null;
    }

    private void SetResult(string headline, string details, bool? equal = null)
    {
        ResultText.Text = headline;
        ResultDetails.Text = details;
        ResultText.SetResourceReference(TextBlock.ForegroundProperty, equal switch
        {
            true => "ComparisonSuccessBrush",
            false => "ErrorTextBrush",
            null => "TextBrush"
        });
        ResultPanel.SetResourceReference(Border.BackgroundProperty, equal switch
        {
            true => "ComparisonSuccessBackgroundBrush",
            false => "ErrorBrush",
            null => "CardBrush"
        });
        ResultPanel.SetResourceReference(Border.BorderBrushProperty, equal switch
        {
            true => "ComparisonSuccessBorderBrush",
            false => "ErrorTextBrush",
            null => "BorderBrush"
        });
    }

    private void UpdateSelection()
    {
        static string Describe(object item) => item is TensorInfo tensor
            ? $"{tensor.DataType}  /  {tensor.ShapeText}  /  {tensor.ElementCount:N0} elements" : "";
        LeftDetails.Text = Describe(LeftTensor.SelectedItem);
        RightDetails.Text = Describe(RightTensor.SelectedItem);
        CompareButton.IsEnabled = cancellation is null
            && LeftTensor.SelectedItem is TensorInfo && RightTensor.SelectedItem is TensorInfo;
    }

    private async void Compare_Click(object sender, RoutedEventArgs e)
    {
        if (cancellation is not null || LeftTensor.SelectedItem is not TensorInfo left
            || RightTensor.SelectedItem is not TensorInfo right) return;
        using var current = new CancellationTokenSource();
        cancellation = current;
        CompareButton.IsEnabled = LeftTensor.IsEnabled = RightTensor.IsEnabled = false;
        CancelButton.IsEnabled = true;
        CancelButton.Visibility = ComparisonProgress.Visibility = Visibility.Visible;
        ComparisonProgress.Value = 0;
        DifferencesGrid.ItemsSource = null;
        SetResult("Comparing tensors...", "Checking datatype, shape, and numeric elements.");
        var progress = new Progress<double>(value =>
        {
            if (cancellation == current) ComparisonProgress.Value = value;
        });
        try
        {
            var result = await Task.Run(() => TensorComparer.Compare(source, left, right, progress, current.Token));
            current.Token.ThrowIfCancellationRequested();
            DifferencesGrid.ItemsSource = result.Differences;
            var metadata = $"Datatype: {(result.DataTypesMatch ? "match" : $"different ({left.DataType} vs {right.DataType})")}. "
                + $"Shape: {(result.ShapesMatch ? "match" : $"different ({left.ShapeText} vs {right.ShapeText})")}.";
            if (!result.DataTypesMatch || !result.ShapesMatch)
                SetResult("Tensors are different", metadata + " Elements were not compared.", equal: false);
            else if (!result.ElementsCompared)
                SetResult("Comparison unavailable",
                    metadata + $" Numeric comparison is not supported for {left.DataType}; elements were not compared.", equal: false);
            else if (result.DifferentElementCount == 0)
                SetResult("Tensors are equal", metadata + $" All {left.ElementCount:N0} elements match.", equal: true);
            else
                SetResult("Tensors are different", metadata
                    + $" {result.DifferentElementCount:N0} of {left.ElementCount:N0} elements differ. Showing the first {result.Differences.Count:N0}.", equal: false);
        }
        catch (OperationCanceledException)
        {
            SetResult("Comparison cancelled", "No complete result is available.");
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException
            or NotSupportedException or ArgumentException)
        {
            SetResult("Comparison failed", exception.Message, equal: false);
        }
        finally
        {
            cancellation = null;
            LeftTensor.IsEnabled = RightTensor.IsEnabled = true;
            CancelButton.Visibility = ComparisonProgress.Visibility = Visibility.Collapsed;
            UpdateSelection();
            if (closeAfterComparison) Close();
        }
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        cancellation?.Cancel();
        CancelButton.IsEnabled = false;
    }

    private void Close_Click(object sender, RoutedEventArgs e) => Close();
}
