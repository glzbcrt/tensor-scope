using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32;
using TensorScope.Core;
using TensorScope.ViewModels;

namespace TensorScope;

public partial class MainWindow : Window
{
    private const int RowsPerPage = 64;
    private const int HexBytesPerPage = 512;
    private const int ColumnsPerPage = 16;
    private SafetensorFile? file;
    private TensorInfo? selectedTensor;
    private long rowPage;
    private long hexPage;
    private long columnStart;
    private bool loading;
    private bool closed;
    private bool ready;
    private bool exporting;
    private bool closeAfterExport;
    private CancellationTokenSource? exportCancellation;
    private readonly DispatcherTimer searchTimer;

    public ICommand OpenCommand { get; }
    public ICommand SearchCommand { get; }
    public ICommand JsonCommand { get; }

    public MainWindow()
    {
        OpenCommand = new ActionCommand(() => Open_Click(this, new RoutedEventArgs()));
        SearchCommand = new ActionCommand(() => SearchBox.Focus());
        JsonCommand = new ActionCommand(() => Json_Click(this, new RoutedEventArgs()));
        searchTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(180) };
        searchTimer.Tick += (_, _) => { searchTimer.Stop(); RebuildTree(); };
        InitializeComponent();
        DataContext = this;
        InitializeHexColumns();
        ready = true;
        SourceInitialized += (_, _) => WindowAppearance.ApplyLightTitleBar(this);
        Closing += (_, e) =>
        {
            if (!exporting) return;
            e.Cancel = true;
            closeAfterExport = true;
            exportCancellation?.Cancel();
        };
        Closed += (_, _) =>
        {
            closed = true;
            searchTimer.Stop();
            file?.Dispose();
        };
    }

    private async void Open_Click(object sender, RoutedEventArgs e)
    {
        if (loading || exporting) return;
        var dialog = new OpenFileDialog
        {
            Title = "Open a safetensors model",
            Filter = "Safetensors files (*.safetensors)|*.safetensors|All files (*.*)|*.*",
            CheckFileExists = true
        };
        if (dialog.ShowDialog(this) == true)
            await OpenPath(dialog.FileName);
    }

    internal async Task OpenPath(string path)
    {
        if (loading || exporting || closed) return;
        loading = true;
        OpenButton.IsEnabled = DemoButton.IsEnabled = false;
        StatusText.Text = "Reading and validating the model header...";
        Mouse.OverrideCursor = Cursors.Wait;
        try
        {
            var opened = await Task.Run(() => SafetensorFile.Open(path));
            if (closed) { opened.Dispose(); return; }
            file?.Dispose();
            file = opened;
            selectedTensor = null;
            searchTimer.Stop();
            SearchBox.Text = "";
            JsonButton.IsEnabled = true;
            StatsButton.IsEnabled = true;
            CompareButton.IsEnabled = file.Tensors.Count >= 2;
            FileNameText.Text = Path.GetFileName(file.Path);
            FileNameText.ToolTip = file.Path;
            TensorCount.Text = file.Tensors.Count.ToString("N0");
            Title = $"{Path.GetFileName(file.Path)} - Tensor Scope";
            ErrorBanner.Visibility = Visibility.Collapsed;
            Inspector.Visibility = Visibility.Collapsed;
            Welcome.Visibility = Visibility.Visible;
            WelcomeHint.Text = file.Tensors.Count == 0 ? "This file contains no tensors. Its JSON header is available above." : "Select a tensor in the explorer.";
            RebuildTree(selectFirst: true);
            StatusText.Text = ModelSummary;
        }
        catch (Exception exception) when (exception is IOException or InvalidDataException
            or UnauthorizedAccessException or NotSupportedException or ArgumentException)
        {
            if (!closed)
            {
                ShowError(exception.Message);
                StatusText.Text = file is null ? "Unable to open file" : $"{ModelSummary}  |  Previous model is still open";
            }
        }
        finally
        {
            loading = false;
            Mouse.OverrideCursor = null;
            if (!closed) OpenButton.IsEnabled = DemoButton.IsEnabled = true;
        }
    }

    private async void Demo_Click(object sender, RoutedEventArgs e) => await OpenDemo();

    internal async Task OpenDemo()
    {
        if (loading || exporting) return;
        try
        {
            await OpenPath(DemoModel.Create());
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            ShowError(exception.Message);
        }
    }

    private void Search_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (SearchPlaceholder is not null)
            SearchPlaceholder.Visibility = SearchBox.Text.Length == 0 ? Visibility.Visible : Visibility.Collapsed;
        if (!ready) return;
        searchTimer.Stop();
        searchTimer.Start();
    }

    private void RebuildTree(bool selectFirst = false)
    {
        if (file is null) return;
        var filter = SearchBox.Text.Trim();
        var matches = file.Tensors.Where(t => t.Name.Contains(filter, StringComparison.OrdinalIgnoreCase)
            || t.DataType.Contains(filter, StringComparison.OrdinalIgnoreCase)).OrderBy(t => t.Name, StringComparer.OrdinalIgnoreCase).ToList();
        var roots = new List<TensorNode>();
        var lookup = new Dictionary<string, TensorNode>(StringComparer.Ordinal);
        var targetTensor = selectFirst
            ? file.Tensors.FirstOrDefault(t => t.ElementCount > 0 && t.CanDecode) ?? file.Tensors.FirstOrDefault()
            : selectedTensor;
        TensorNode? chosen = null;
        foreach (var tensor in matches)
        {
            var segments = tensor.Name.Split(['.', '/'], 12);
            var siblings = roots;
            var key = "";
            for (var i = 0; i < segments.Length; i++)
            {
                // Length-prefixed keys preserve names with empty segments and mixed separators.
                key += $"{segments[i].Length}:{segments[i]}|";
                if (!lookup.TryGetValue(key, out var node))
                {
                    node = new TensorNode
                    {
                        Label = segments[i].Length == 0 ? "(empty)" : segments[i],
                        FullName = tensor.Name,
                        IsExpanded = i == 0 || filter.Length > 0
                    };
                    siblings.Add(node);
                    lookup.Add(key, node);
                }
                if (i == segments.Length - 1)
                {
                    // A dotted and a slash-separated name can share a visual path.
                    if (node.Tensor is not null)
                    {
                        node = new TensorNode { Label = tensor.Name, FullName = tensor.Name };
                        siblings.Add(node);
                    }
                    node.Tensor = tensor;
                    if (tensor == targetTensor)
                        chosen = node;
                }
                siblings = node.Children;
            }
        }
        TensorTree.ItemsSource = roots;
        NoMatchesText.Visibility = matches.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        TensorCount.Text = filter.Length == 0 ? file.Tensors.Count.ToString("N0") : $"{matches.Count:N0} / {file.Tensors.Count:N0}";
        if (chosen is not null)
        {
            ExpandTo(roots, chosen);
            chosen.IsSelected = true;
            SelectTensor(chosen.Tensor!);
        }
    }

    private static bool ExpandTo(IEnumerable<TensorNode> nodes, TensorNode target)
    {
        foreach (var node in nodes)
        {
            if (node == target) return true;
            if (!ExpandTo(node.Children, target)) continue;
            node.IsExpanded = true;
            return true;
        }
        return false;
    }

    private void TensorTree_SelectedItemChanged(object sender, RoutedPropertyChangedEventArgs<object> e)
    {
        if (e.NewValue is TensorNode { Tensor: not null } node)
            SelectTensor(node.Tensor);
    }

    private string ModelSummary => file is null ? "Ready to explore"
        : $"{file.Tensors.Count:N0} tensors  |  {file.TotalElementCount:N0} values  |  {FormatBytes(file.FileLength)}  |  {file.Metadata.Count:N0} metadata entries";

    private static TreeViewItem? TreeItemFromSource(object source)
    {
        var element = source as DependencyObject;
        while (element is not null && element is not TreeViewItem)
            element = element is Visual ? VisualTreeHelper.GetParent(element) : LogicalTreeHelper.GetParent(element);
        return element as TreeViewItem;
    }

    private void TensorTree_RightClick(object sender, MouseButtonEventArgs e)
    {
        if (TreeItemFromSource(e.OriginalSource) is not { } item) return;
        item.IsSelected = true;
        item.Focus();
    }

    private void TensorTree_ContextMenuOpening(object sender, ContextMenuEventArgs e)
    {
        if (loading || exporting || TreeItemFromSource(e.OriginalSource)?.DataContext is not TensorNode { Tensor: not null })
            e.Handled = true;
    }

    private async void ExportNumpy_Click(object sender, RoutedEventArgs e)
    {
        if (loading || exporting || sender is not MenuItem { DataContext: TensorNode { Tensor: not null } node }) return;
        var invalid = Path.GetInvalidFileNameChars();
        var stem = new string(node.Tensor.Name.Take(160).Select(c => invalid.Contains(c) ? '_' : c).ToArray()).TrimEnd(' ', '.');
        var converted = node.Tensor.DataType == "BF16" || node.Tensor.DataType.StartsWith("F8_", StringComparison.Ordinal);
        var dialog = new SaveFileDialog
        {
            Title = converted ? "Export tensor as NumPy (converted to float32)" : "Export tensor as NumPy",
            FileName = $"tensor-{(stem.Length == 0 ? "values" : stem)}.npy",
            Filter = "NumPy binary array (*.npy)|*.npy",
            DefaultExt = ".npy",
            AddExtension = true
        };
        if (dialog.ShowDialog(this) == true)
            await ExportTensor(node.Tensor, dialog.FileName);
    }

    internal async Task ExportTensor(TensorInfo tensor, string path)
    {
        if (loading || exporting || closed || file is null) return;
        var source = file;
        using var cancellation = new CancellationTokenSource();
        exportCancellation = cancellation;
        exporting = true;
        OpenButton.IsEnabled = DemoButton.IsEnabled = false;
        CancelExportButton.IsEnabled = true;
        CancelExportButton.Visibility = Visibility.Visible;
        ErrorBanner.Visibility = Visibility.Collapsed;
        var progress = new Progress<double>(fraction =>
        {
            if (!closed && exportCancellation == cancellation)
                StatusText.Text = $"{ModelSummary}  |  Exporting {tensor.Name}: {fraction:P0}";
        });
        try
        {
            await Task.Run(() => NumpyExporter.Export(source, tensor, path, progress, cancellation.Token));
            if (!closed) StatusText.Text = $"{ModelSummary}  |  Exported {tensor.Name}";
        }
        catch (OperationCanceledException)
        {
            if (!closed) StatusText.Text = $"{ModelSummary}  |  Export cancelled";
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException
            or NotSupportedException or ArgumentException)
        {
            if (!closed)
            {
                ShowError(exception.Message);
                StatusText.Text = $"{ModelSummary}  |  Export failed";
            }
        }
        finally
        {
            exporting = false;
            exportCancellation = null;
            if (!closed)
            {
                OpenButton.IsEnabled = DemoButton.IsEnabled = true;
                CancelExportButton.Visibility = Visibility.Collapsed;
                if (closeAfterExport) Close();
            }
        }
    }

    private void CancelExport_Click(object sender, RoutedEventArgs e)
    {
        exportCancellation?.Cancel();
        CancelExportButton.IsEnabled = false;
    }

    private static DataGridCell? ValueCellFromSource(object source)
    {
        var element = source as DependencyObject;
        while (element is not null && element is not DataGridCell)
            element = element is Visual ? VisualTreeHelper.GetParent(element) : LogicalTreeHelper.GetParent(element);
        return element as DataGridCell;
    }

    private void ValuesGrid_RightClick(object sender, MouseButtonEventArgs e)
    {
        if (ValueCellFromSource(e.OriginalSource) is not { } cell || !ValuesGrid.Columns.Contains(cell.Column)) return;
        ValuesGrid.CurrentCell = new DataGridCellInfo(cell);
        if (!cell.IsSelected)
        {
            ValuesGrid.SelectedCells.Clear();
            cell.IsSelected = true;
        }
        cell.Focus();
    }

    private void ValuesGrid_ContextMenuOpening(object sender, ContextMenuEventArgs e)
    {
        var cell = ValueCellFromSource(e.OriginalSource);
        if (!PrepareDissection(cell?.DataContext ?? (e.CursorLeft == -1 ? ValuesGrid.CurrentCell.Item : null),
            cell?.Column ?? (e.CursorLeft == -1 ? ValuesGrid.CurrentCell.Column : null)))
            e.Handled = true;
    }

    internal bool PrepareDissection(object? item, DataGridColumn? column)
    {
        ValuesGrid.ContextMenu.Tag = null;
        var valueColumn = column is null ? -1 : ValuesGrid.Columns.IndexOf(column) - 1;
        if (loading || closed || file is null || selectedTensor is not { CanDecode: true } tensor
            || item is not ValueRow row || !ValuesGrid.Items.Contains(row)
            || valueColumn < 0 || valueColumn >= row.Values.Length) return false;
        try
        {
            var index = checked(row.FirstElementIndex + valueColumn);
            var byteOffset = checked(index * (tensor.BitsPerElement!.Value / 8));
            var bytes = file.ReadBytes(tensor, byteOffset, tensor.BitsPerElement.Value / 8);
            ValuesGrid.ContextMenu.Tag = new DissectionTarget(NumberDissection.Create(tensor.DataType, bytes),
                tensor.Name, tensor.Coordinates(index), index, file.DataStart + tensor.Start + byteOffset);
            return true;
        }
        catch (Exception exception) when (exception is IOException or NotSupportedException or ArgumentException)
        {
            ShowError(exception.Message);
            return false;
        }
    }

    private void Dissect_Click(object sender, RoutedEventArgs e)
    {
        if (ValuesGrid.ContextMenu.Tag is not DissectionTarget target) return;
        new NumberWindow(target.Number, target.TensorName, target.Coordinates, target.Index, target.FileOffset)
        { Owner = this }.Show();
    }

    private sealed record DissectionTarget(NumberDissection Number, string TensorName, string Coordinates, long Index, long FileOffset);

    private void SelectTensor(TensorInfo tensor)
    {
        if (selectedTensor == tensor) return;
        selectedTensor = tensor;
        rowPage = hexPage = columnStart = 0;
        TensorNameText.Text = tensor.Name.Length == 0 ? "(unnamed tensor)" : tensor.Name;
        TensorNameText.ToolTip = tensor.Name;
        DtypeText.Text = tensor.DataType;
        ShapeText.Text = tensor.ShapeText;
        ElementsText.Text = tensor.ElementCount.ToString("N0");
        SizeText.Text = FormatBytes(tensor.ByteLength);
        SizeText.ToolTip = $"{tensor.ByteLength:N0} bytes";
        OffsetText.Text = $"0x{file!.DataStart + tensor.Start:X}";
        OffsetText.ToolTip = $"Absolute file byte offset: {file.DataStart + tensor.Start:N0}\nData-relative range: [{tensor.Start}, {tensor.End})";
        Welcome.Visibility = Visibility.Collapsed;
        Inspector.Visibility = Visibility.Visible;
        RenderPage();
    }

    private bool IsHex => ViewTabs.SelectedItem == HexTab;
    private long MatrixWidth => selectedTensor is null || selectedTensor.Shape.Count == 0 ? 1 : selectedTensor.Shape[^1];
    private long MatrixRows => selectedTensor is null || selectedTensor.ElementCount == 0 ? 0 : selectedTensor.ElementCount / MatrixWidth;
    private long PageCount => IsHex ? Pages(selectedTensor?.ByteLength ?? 0, HexBytesPerPage)
        : Pages(MatrixRows, RowsPerPage);
    private static long Pages(long count, int size) => count == 0 ? 1 : (count - 1) / size + 1;

    private void RenderPage()
    {
        if (!ready || selectedTensor is null || file is null) return;
        try
        {
            if (IsHex) RenderHex(); else RenderValues();
            var page = IsHex ? hexPage : rowPage;
            PageNumber.Text = (page + 1).ToString(CultureInfo.InvariantCulture);
            PageTotal.Text = $"of {PageCount:N0}";
            PreviousPage.IsEnabled = page > 0;
            NextPage.IsEnabled = page + 1 < PageCount && (IsHex || selectedTensor.CanDecode);
            PageNumber.IsEnabled = IsHex || selectedTensor.CanDecode;
        }
        catch (Exception exception) when (exception is IOException or NotSupportedException or ArgumentException)
        {
            ValuesGrid.ItemsSource = null;
            HexGrid.ItemsSource = null;
            ShowError(exception.Message);
        }
    }

    private void RenderValues()
    {
        var tensor = selectedTensor!;
        ValuesGrid.ItemsSource = null;
        ValuesGrid.Columns.Clear();
        GridMessage.Text = tensor.ElementCount == 0 ? "This tensor is empty; it has no values."
            : !tensor.CanDecode ? $"Numeric decoding for {tensor.DataType} is not available. Open Hex dump to inspect its raw bytes." : "";
        GridMessage.Visibility = GridMessage.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        PreviousColumns.IsEnabled = columnStart > 0 && tensor.CanDecode;
        NextColumns.IsEnabled = MatrixWidth - columnStart > ColumnsPerPage && tensor.CanDecode;
        if (!tensor.CanDecode || tensor.ElementCount == 0)
        {
            GridDescription.Text = tensor.ElementCount == 0 ? "Empty tensor" : "Raw-byte inspection available";
            PageRange.Text = "No numeric values to display";
            return;
        }
        var columns = (int)Math.Min(ColumnsPerPage, MatrixWidth - columnStart);
        GridDescription.Text = tensor.Shape.Count == 0 ? "Scalar value"
            : $"Last-axis columns {columnStart:N0}-{columnStart + columns - 1:N0} of {MatrixWidth:N0}";
        ValuesGrid.Columns.Add(TextColumn("Index", "Index", 135, "SubtleBrush"));
        for (var i = 0; i < columns; i++)
        {
            var column = TextColumn(tensor.Shape.Count == 0 ? "Value" : $"[{columnStart + i}]", $"Values[{i}]", 120, "NumericBrush");
            var cellStyle = new Style(typeof(DataGridCell), (Style)FindResource(typeof(DataGridCell)));
            cellStyle.Setters.Add(new Setter(ToolTipProperty, new Binding($"Coordinates[{i}]")));
            column.CellStyle = cellStyle;
            ValuesGrid.Columns.Add(column);
        }

        var rows = new List<ValueRow>();
        var startRow = rowPage * RowsPerPage;
        var endRow = startRow + Math.Min(RowsPerPage, MatrixRows - startRow);
        for (var row = startRow; row < endRow; row++)
        {
            var index = checked(row * MatrixWidth + columnStart);
            var values = file!.ReadValues(tensor, index, columns);
            var coordinates = Enumerable.Range(0, columns)
                .Select(i => $"Index {tensor.Coordinates(index + i)}\nFlat element: {index + i:N0}\nFile offset: 0x{file.DataStart + tensor.Start + (index + i) * (tensor.BitsPerElement!.Value / 8):X}").ToArray();
            rows.Add(new ValueRow(RowCoordinates(tensor, row), values, coordinates, index));
        }
        ValuesGrid.ItemsSource = rows;
        PageRange.Text = $"Rows {startRow + 1:N0}-{endRow:N0} of {MatrixRows:N0}";
        if (rows.Count > 0) ValuesGrid.ScrollIntoView(rows[0]);
    }

    private static string RowCoordinates(TensorInfo tensor, long row)
    {
        if (tensor.Shape.Count == 0) return "scalar";
        var indices = new long[tensor.Shape.Count - 1];
        for (var i = indices.Length - 1; i >= 0; i--)
        {
            indices[i] = row % tensor.Shape[i];
            row /= tensor.Shape[i];
        }
        return $"[{string.Join(", ", indices)}]";
    }

    private static DataGridTextColumn TextColumn(string header, string binding, double width, string foreground)
    {
        var style = new Style(typeof(TextBlock));
        style.Setters.Add(new Setter(TextBlock.ForegroundProperty, new DynamicResourceExtension(foreground)));
        style.Setters.Add(new Setter(TextBlock.VerticalAlignmentProperty, VerticalAlignment.Center));
        return new DataGridTextColumn
        {
            Header = header,
            Binding = new Binding(binding),
            Width = new DataGridLength(width),
            ElementStyle = style
        };
    }

    private void InitializeHexColumns()
    {
        var offset = TextColumn("OFFSET", "Offset", 120, "PurpleBrush");
        var offsetStyle = new Style(typeof(DataGridCell), (Style)FindResource(typeof(DataGridCell)));
        offsetStyle.Setters.Add(new Setter(ToolTipProperty, new Binding("AbsoluteOffset")));
        offset.CellStyle = offsetStyle;
        HexGrid.Columns.Add(offset);
        var narrowCell = new Style(typeof(DataGridCell), (Style)FindResource(typeof(DataGridCell)));
        narrowCell.Setters.Add(new Setter(PaddingProperty, new Thickness(5, 7, 5, 7)));
        var narrowHeader = new Style(typeof(System.Windows.Controls.Primitives.DataGridColumnHeader),
            (Style)FindResource(typeof(System.Windows.Controls.Primitives.DataGridColumnHeader)));
        narrowHeader.Setters.Add(new Setter(PaddingProperty, new Thickness(5, 11, 5, 11)));
        for (var i = 0; i < 16; i++)
        {
            var column = TextColumn(i.ToString("X2"), $"Values[{i}]", 31, i < 8 ? "BlueBrush" : "NumericBrush");
            column.CellStyle = narrowCell;
            column.HeaderStyle = narrowHeader;
            HexGrid.Columns.Add(column);
        }
        HexGrid.Columns.Add(TextColumn("ASCII", "Ascii", 158, "GoldBrush"));
    }

    private void RenderHex()
    {
        var tensor = selectedTensor!;
        var start = hexPage * HexBytesPerPage;
        var bytes = file!.ReadBytes(tensor, start, (int)Math.Min(HexBytesPerPage, tensor.ByteLength - start));
        var rows = new List<HexRow>();
        for (var i = 0; i < bytes.Length; i += 16)
        {
            var count = Math.Min(16, bytes.Length - i);
            var values = new string[16];
            Array.Fill(values, "");
            var ascii = new char[count];
            for (var j = 0; j < count; j++)
            {
                var b = bytes[i + j];
                values[j] = b.ToString("X2");
                ascii[j] = b is >= 32 and <= 126 ? (char)b : '.';
            }
            rows.Add(new HexRow($"{start + i:X8}", values, new string(ascii),
                $"File offset: 0x{file.DataStart + tensor.Start + start + i:X} ({file.DataStart + tensor.Start + start + i:N0})"));
        }
        HexGrid.ItemsSource = rows;
        HexDescription.Text = tensor.ByteLength == 0 ? "Empty tensor - no bytes to display" : "Raw bytes - little-endian - 16 bytes per row";
        PageRange.Text = bytes.Length == 0 ? "0 bytes" : $"Bytes {start:N0}-{start + bytes.Length - 1:N0} of {tensor.ByteLength:N0}";
        if (rows.Count > 0) HexGrid.ScrollIntoView(rows[0]);
    }

    private void ViewTabs_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (e.Source == ViewTabs) RenderPage();
    }

    private void PreviousPage_Click(object sender, RoutedEventArgs e)
    {
        if (IsHex) hexPage = Math.Max(0, hexPage - 1);
        else rowPage = Math.Max(0, rowPage - 1);
        RenderPage();
    }

    private void NextPage_Click(object sender, RoutedEventArgs e)
    {
        if (IsHex) hexPage = Math.Min(PageCount - 1, hexPage + 1);
        else rowPage = Math.Min(PageCount - 1, rowPage + 1);
        RenderPage();
    }

    private void PageNumber_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key != Key.Enter) return;
        if (long.TryParse(PageNumber.Text, NumberStyles.Integer, CultureInfo.CurrentCulture, out var page) && page >= 1 && page <= PageCount)
        {
            if (IsHex) hexPage = page - 1; else rowPage = page - 1;
            RenderPage();
        }
        else
        {
            ShowError($"Enter a page number between 1 and {PageCount:N0}.");
        }
        e.Handled = true;
    }

    private void PreviousColumns_Click(object sender, RoutedEventArgs e)
    {
        columnStart = Math.Max(0, columnStart - ColumnsPerPage);
        RenderPage();
    }

    private void NextColumns_Click(object sender, RoutedEventArgs e)
    {
        if (MatrixWidth - columnStart > ColumnsPerPage)
            columnStart += ColumnsPerPage;
        RenderPage();
    }

    private void Compare_Click(object sender, RoutedEventArgs e)
    {
        if (loading || exporting || file is null || file.Tensors.Count < 2) return;
        new CompareWindow(file, selectedTensor) { Owner = this }.ShowDialog();
    }

    private void Json_Click(object sender, RoutedEventArgs e)
    {
        if (file is not null)
            new JsonWindow(file.HeaderJson, Path.GetFileName(file.Path)) { Owner = this }.Show();
    }

    private void Stats_Click(object sender, RoutedEventArgs e)
    {
        if (file is not null)
            new StatsWindow(file) { Owner = this }.Show();
    }

    private void CopyName_Click(object sender, RoutedEventArgs e)
    {
        if (selectedTensor is null) return;
        try { Clipboard.SetText(selectedTensor.Name); }
        catch (COMException) { ShowError("The clipboard is busy. Please try copying again."); }
    }

    private void Window_DragOver(object sender, DragEventArgs e)
    {
        if (!e.Data.GetDataPresent(DataFormats.FileDrop)) return;
        e.Effects = !loading && !exporting ? DragDropEffects.Copy : DragDropEffects.None;
        e.Handled = true;
    }

    private async void Window_Drop(object sender, DragEventArgs e)
    {
        if (!e.Data.GetDataPresent(DataFormats.FileDrop)) return;
        if (e.Data.GetData(DataFormats.FileDrop) is string[] { Length: > 0 } paths)
            await OpenPath(paths[0]);
        e.Handled = true;
    }

    private void DismissError_Click(object sender, RoutedEventArgs e) => ErrorBanner.Visibility = Visibility.Collapsed;
    private void ShowError(string message)
    {
        ErrorText.Text = message;
        ErrorBanner.Visibility = Visibility.Visible;
    }

    internal static string FormatBytes(long length)
    {
        string[] units = ["B", "KB", "MB", "GB", "TB", "PB", "EB"];
        var value = (double)length;
        var unit = 0;
        while (value >= 1024 && unit < units.Length - 1) { value /= 1024; unit++; }
        return unit == 0 ? $"{length:N0} B" : $"{value:0.##} {units[unit]}";
    }

    public sealed record ValueRow(string Index, string[] Values, string[] Coordinates, long FirstElementIndex);
    public sealed record HexRow(string Offset, string[] Values, string Ascii, string AbsoluteOffset);

    private sealed class ActionCommand(Action action) : ICommand
    {
        public event EventHandler? CanExecuteChanged { add { } remove { } }
        public bool CanExecute(object? parameter) => true;
        public void Execute(object? parameter) => action();
    }
}
