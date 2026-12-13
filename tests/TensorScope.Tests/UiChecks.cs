using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Automation.Peers;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using TensorScope.Controls;
using TensorScope.Core;
using TensorScope.ViewModels;
using static TensorScope.Tests.Program;

namespace TensorScope.Tests;

internal static class UiChecks
{
    public static void Run(string temporaryDirectory, string? screenshot)
    {
        SynchronizationContext.SetSynchronizationContext(new DispatcherSynchronizationContext(Dispatcher.CurrentDispatcher));
        var app = new App { ShutdownMode = ShutdownMode.OnExplicitShutdown };
        app.InitializeComponent();
        var window = new MainWindow();
        try
        {
            window.Show();
            PumpUntil(() => window.IsLoaded);
            Equal(WindowState.Maximized, window.WindowState);
            Equal(Colors.White, ((SolidColorBrush)window.Background).Color);
            T Find<T>(string name) where T : class => (T)window.FindName(name);
            void Click(string name) => Find<Button>(name).RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            True(window.Icon is BitmapSource { PixelWidth: > 0 }, "The application icon must be decoded from the supplied logo.");
            VerifyTaskbarIcon(window);
            var brandLogo = (BitmapImage)Find<Image>("BrandLogo").Source;
            True(brandLogo.UriSource.OriginalString.EndsWith("/Assets/logo.png", StringComparison.OrdinalIgnoreCase));
            True(!Find<Button>("StatsButton").IsEnabled, "Statistics require a loaded model.");
            True(!Find<Button>("CompareButton").IsEnabled, "Comparison requires two tensors.");
            var toolbar = (Panel)Find<Button>("StatsButton").Parent;
            Equal(toolbar.Children.IndexOf(Find<Button>("JsonButton")) - 1, toolbar.Children.IndexOf(Find<Button>("StatsButton")));
            var tree = Find<TreeView>("TensorTree");
            Click("DemoButton");
            PumpUntil(() => tree.Items.Count > 0);
            Equal("25", Find<TextBlock>("TensorCount").Text);
            Equal(Visibility.Visible, Find<Grid>("Inspector").Visibility);
            Equal("model.embed_tokens.weight", Find<TextBlock>("TensorNameText").Text);
            True(Find<TextBlock>("StatusText").Text.Contains($"{47_856:N0} values"), "The status bar must sum values across the entire model.");
            PumpUntil(() => true);
            VerifyLogoAndTree(window, tree);
            VerifyComparison(window, app);
            var values = Find<DataGrid>("ValuesGrid");
            var tabs = Find<TabControl>("ViewTabs");
            IEnumerable<AutomationPeer> AccessibleDescendants(AutomationPeer peer)
            {
                foreach (var child in peer.GetChildren() ?? [])
                {
                    yield return child;
                    foreach (var descendant in AccessibleDescendants(child)) yield return descendant;
                }
            }
            True(AccessibleDescendants(UIElementAutomationPeer.CreatePeerForElement(tabs))
                .Any(peer => peer.GetName() == "Tensor values"), "The selected grid must be exposed to accessibility tools.");

            IEnumerable<TensorNode> Flatten(IEnumerable<TensorNode> nodes) =>
                nodes.SelectMany(n => new[] { n }.Concat(Flatten(n.Children)));
            void Select(string name)
            {
                var node = Flatten(tree.Items.Cast<TensorNode>()).Single(n => n.Tensor?.Name == name);
                bool ExpandPath(TensorNode current)
                {
                    var contains = current == node;
                    foreach (var child in current.Children) contains |= ExpandPath(child);
                    current.IsExpanded = contains;
                    return contains;
                }
                foreach (var root in tree.Items.Cast<TensorNode>()) ExpandPath(root);
                window.UpdateLayout();
                node.IsSelected = true;
                PumpUntil(() => Find<TextBlock>("TensorNameText").Text == name);
                var header = VisualDescendants<TextBlock>(tree).FirstOrDefault(text =>
                    ReferenceEquals(text.DataContext, node) && text.Text.Contains(node.Tensor!.DataType)
                    && text.Text.Contains(node.Tensor.ShapeText));
                True(header is not null, $"The tree must display datatype and shape for {name}.");
            }

            ContextMenuEventArgs OpenCellMenu(UIElement source, bool keyboard = false)
            {
                var args = (ContextMenuEventArgs)Activator.CreateInstance(typeof(ContextMenuEventArgs),
                    BindingFlags.Instance | BindingFlags.NonPublic, null,
                    [source, true, keyboard ? -1d : 10d, keyboard ? -1d : 10d], null)!;
                args.RoutedEvent = ContextMenuService.ContextMenuOpeningEvent;
                source.RaiseEvent(args);
                return args;
            }
            NumberWindow Dissect(int rowIndex, int columnIndex, bool keyboard = false)
            {
                var row = (MainWindow.ValueRow)values.Items[rowIndex];
                var column = values.Columns[columnIndex];
                values.ScrollIntoView(row, column);
                window.UpdateLayout();
                var cell = VisualDescendants<DataGridCell>(values).Single(c => ReferenceEquals(c.DataContext, row) && c.Column == column);
                cell.RaiseEvent(new MouseButtonEventArgs(Mouse.PrimaryDevice, Environment.TickCount, MouseButton.Right)
                { RoutedEvent = Mouse.PreviewMouseDownEvent });
                True(ValuesEqual(values.CurrentCell, cell), "Right-click must target the clicked value, not the previously selected cell.");
                var opening = OpenCellMenu(keyboard ? values : cell, keyboard);
                True(!opening.Handled, "A numeric grid cell must offer Dissect.");
                values.ContextMenu.PlacementTarget = values;
                values.ContextMenu.IsOpen = true;
                var count = app.Windows.OfType<NumberWindow>().Count();
                ((MenuItem)values.ContextMenu.Items[0]).RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
                values.ContextMenu.IsOpen = false;
                PumpUntil(() => app.Windows.OfType<NumberWindow>().Count() == count + 1);
                var inspector = app.Windows.OfType<NumberWindow>().Last();
                inspector.UpdateLayout();
                Equal(row.Values[columnIndex - 1], ((TextBlock)inspector.FindName("ValueText")).Text);
                var map = (ItemsControl)inspector.FindName("BitMap");
                var bits = VisualDescendants<StackPanel>(map).Where(p => p.ToolTip is string text && text.StartsWith("Bit ")).ToList();
                var width = TensorDecoder.BitWidth(Find<TextBlock>("DtypeText").Text)!.Value;
                Equal(width, bits.Count);
                True(bits.All(p => p.ActualWidth >= 23 && p.ActualHeight > 35), "Every bit must be fully rendered.");
                var bitText = bits.Select(p => VisualDescendants<TextBlock>(p).Last().Text).ToArray();
                True(bitText.All(text => text is "0" or "1"), "Bit bindings must render binary values.");
                return inspector;
            }
            static bool ValuesEqual(DataGridCellInfo current, DataGridCell cell) =>
                ReferenceEquals(current.Item, cell.DataContext) && current.Column == cell.Column;

            Select("model.embed_tokens.weight");
            var diagnostics = tree.Items.Cast<TensorNode>().Single(node => node.Label == "diagnostics");
            diagnostics.IsExpanded = true;
            window.UpdateLayout();
            var rightClicked = VisualDescendants<TreeViewItem>(tree).Single(item =>
                item.DataContext is TensorNode { Tensor.Name: "diagnostics.volume" });
            rightClicked.RaiseEvent(new MouseButtonEventArgs(Mouse.PrimaryDevice, Environment.TickCount, MouseButton.Right)
            { RoutedEvent = Mouse.PreviewMouseDownEvent });
            PumpUntil(() => Find<TextBlock>("TensorNameText").Text == "diagnostics.volume");
            var menu = tree.ContextMenu;
            True(menu is not null, "Nested tensor nodes must offer the NumPy export context menu.");
            menu!.PlacementTarget = tree;
            menu.IsOpen = true;
            var exportItem = (MenuItem)menu.Items[0];
            PumpUntil(() => exportItem.DataContext is TensorNode { Tensor.Name: "diagnostics.volume" });
            True(exportItem.IsEnabled);
            Capture(menu, screenshot is null ? null : Path.ChangeExtension(screenshot, ".menu.png"));
            var tensor = ((TensorNode)exportItem.DataContext).Tensor!;
            menu.IsOpen = false;
            var exportPath = Path.Combine(temporaryDirectory, "tree-export.npy");
            var export = typeof(MainWindow).GetMethod("ExportTensor", BindingFlags.Instance | BindingFlags.NonPublic)!;
            var exportTask = (Task)export.Invoke(window, [tensor, exportPath])!;
            True(!Find<Button>("OpenButton").IsEnabled, "Opening another model must be blocked while exporting.");
            PumpUntil(() => exportTask.IsCompleted);
            exportTask.GetAwaiter().GetResult();
            var exported = NumpyChecks.Read(exportPath);
            True(exported.Shape.SequenceEqual(new long[] { 2, 3, 5 }));
            Equal(30 * sizeof(float), exported.Data.Length);
            True(Find<TextBlock>("StatusText").Text.Contains($"{47_856:N0} values"));
            True(Find<TextBlock>("StatusText").Text.Contains("Exported diagnostics.volume"));
            True(Find<Button>("OpenButton").IsEnabled);
            Equal(Visibility.Collapsed, Find<Button>("CancelExportButton").Visibility);

            Select("model.embed_tokens.weight");
            Equal(64, values.Items.Count);
            Equal(17, values.Columns.Count);
            Equal("[0]", values.Columns[1].Header.ToString());
            Click("NextColumns");
            Equal("[16]", values.Columns[1].Header.ToString());
            Click("NextPage");
            Equal("2", Find<TextBox>("PageNumber").Text);
            Equal("[64]", ((MainWindow.ValueRow)values.Items[0]).Index);
            Equal("of 2", Find<TextBlock>("PageTotal").Text);
            var pagedNumber = Dissect(1, 3);
            var pagedValue = ((TextBlock)pagedNumber.FindName("ValueText")).Text;
            var location = ((TextBlock)pagedNumber.FindName("LocationText")).Text;
            True(location.Contains("[65, 18]"));
            True(location.Contains($"Flat element {3138:N0}"));
            using (var original = SafetensorFile.Open((string)Find<TextBlock>("FileNameText").ToolTip))
            {
                var originalTensor = original.Tensors.Single(t => t.Name == "model.embed_tokens.weight");
                var expected = NumberDissection.Create("F32", original.ReadBytes(originalTensor, 3138 * 4, 4));
                True(((TextBlock)pagedNumber.FindName("EncodingText")).Text.StartsWith(expected.Hex));
                True(location.Contains($"File offset 0x{original.DataStart + originalTensor.Start + 3138 * 4:X}"));
            }
            True(OpenCellMenu(values).Handled, "Grid whitespace must not dissect a stale selection.");
            var indexCell = VisualDescendants<DataGridCell>(values).First(c => c.Column == values.Columns[0]);
            True(OpenCellMenu(indexCell).Handled, "Row-coordinate cells are not tensor numbers.");
            Select("model.layers.0.mlp.up_proj.weight");
            Equal(pagedValue, ((TextBlock)pagedNumber.FindName("ValueText")).Text);
            True(((TextBlock)pagedNumber.FindName("TypeLabel")).Text.StartsWith("F32"));
            pagedNumber.Close();
            var bf16Number = Dissect(2, 5, keyboard: true);
            True(((TextBlock)bf16Number.FindName("TypeLabel")).Text.StartsWith("BF16"));
            Equal(3, ((ItemsControl)bf16Number.FindName("FieldDetails")).Items.Count);
            var bitColors = VisualDescendants<Border>((ItemsControl)bf16Number.FindName("BitMap"))
                .Where(b => b.BorderThickness.Bottom == 3).Select(b => ((SolidColorBrush)b.BorderBrush).Color).Distinct().Count();
            Equal(3, bitColors);
            Capture(bf16Number, screenshot is null ? null : Path.ChangeExtension(screenshot, ".dissect.png"));
            VisualDescendants<ScrollViewer>(bf16Number).First().ScrollToEnd();
            bf16Number.UpdateLayout();
            Capture(bf16Number, screenshot is null ? null : Path.ChangeExtension(screenshot, ".dissect.details.png"));
            bf16Number.Width = bf16Number.MinWidth;
            bf16Number.Height = bf16Number.MinHeight;
            bf16Number.UpdateLayout();
            Equal(16, VisualDescendants<StackPanel>((ItemsControl)bf16Number.FindName("BitMap"))
                .Count(p => p.ToolTip is string text && text.StartsWith("Bit ")));
            bf16Number.RaiseEvent(new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(bf16Number), 0, Key.Escape)
            { RoutedEvent = Keyboard.PreviewKeyDownEvent });
            True(!bf16Number.IsVisible);
            Select("model.embed_tokens.weight");
            Click("NextColumns");
            Click("NextPage");
            Click("PreviousPage");
            Click("PreviousColumns");
            Equal("[0]", values.Columns[1].Header.ToString());
            void EnterPage(string number)
            {
                var input = Find<TextBox>("PageNumber");
                input.Text = number;
                input.RaiseEvent(new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(window), 0, Key.Enter)
                { RoutedEvent = Keyboard.KeyDownEvent });
            }
            EnterPage("2");
            Equal("[64]", ((MainWindow.ValueRow)values.Items[0]).Index);
            EnterPage("0");
            Equal(Visibility.Visible, Find<Border>("ErrorBanner").Visibility);
            Click("DismissErrorButton");
            EnterPage("1");

            tabs.SelectedItem = Find<TabItem>("HexTab");
            var hex = Find<DataGrid>("HexGrid");
            Equal(32, hex.Items.Count);
            var firstHex = (MainWindow.HexRow)hex.Items[0];
            Equal("00000000", firstHex.Offset);
            Equal("00", firstHex.Values[0]);
            Click("NextPage");
            Equal("00000200", ((MainWindow.HexRow)hex.Items[0]).Offset);
            tabs.SelectedItem = Find<TabItem>("GridTab");
            Equal("1", Find<TextBox>("PageNumber").Text);

            Select("diagnostics.volume");
            Equal(6, values.Items.Count);
            Equal("[0, 0]", ((MainWindow.ValueRow)values.Items[0]).Index);
            Equal("[1, 2]", ((MainWindow.ValueRow)values.Items[5]).Index);
            Equal("0", ((MainWindow.ValueRow)values.Items[0]).Values[0]);
            var volumeNumber = Dissect(5, 5);
            True(((TextBlock)volumeNumber.FindName("LocationText")).Text.Contains("[1, 2, 4]"));
            volumeNumber.Close();
            Select("training.step");
            Equal(1, values.Items.Count);
            Equal("12400", ((MainWindow.ValueRow)values.Items[0]).Values[0]);
            var integerNumber = Dissect(0, 1);
            Equal(8, ((ItemsControl)integerNumber.FindName("BitMap")).Items.Count);
            True(((TextBlock)integerNumber.FindName("ClassificationText")).Text.Contains("two's complement"));
            True(((TextBlock)integerNumber.FindName("LocationText")).Text.Contains("training.step []"));
            integerNumber.Close();
            Select("training.active_mask");
            Equal("false", ((MainWindow.ValueRow)values.Items[0]).Values[0]);
            Equal("true", ((MainWindow.ValueRow)values.Items[0]).Values[1]);
            var booleanNumber = Dissect(0, 2);
            Equal("Boolean", ((TextBlock)booleanNumber.FindName("ClassificationText")).Text);
            booleanNumber.Close();
            Select("diagnostics.empty");
            Equal(0, values.Items.Count);
            True(OpenCellMenu(values).Handled);
            True(Find<TextBlock>("GridMessage").Text.Contains("empty"));
            tabs.SelectedItem = Find<TabItem>("HexTab");
            Equal(0, hex.Items.Count);
            True(!Find<Button>("NextPage").IsEnabled);
            tabs.SelectedItem = Find<TabItem>("GridTab");

            Find<TextBox>("SearchBox").Text = "BF16";
            PumpUntil(() => Find<TextBlock>("TensorCount").Text == "3 / 25");
            True(Find<TextBlock>("StatusText").Text.Contains($"{47_856:N0} values"), "Filtering must not alter the model-wide total.");
            Equal(3, Flatten(tree.Items.Cast<TensorNode>()).Count(n => n.Tensor is not null));
            True(Find<Button>("StatsButton").IsEnabled);
            Click("StatsButton");
            var statistics = app.Windows.OfType<StatsWindow>().Single();
            using (var original = SafetensorFile.Open((string)Find<TextBlock>("FileNameText").ToolTip))
                VerifyStatistics(statistics, original.Tensors, screenshot is null ? null : Path.ChangeExtension(screenshot, ".stats.png"));
            Find<TextBox>("SearchBox").Text = "no-such-tensor";
            PumpUntil(() => Find<TextBlock>("NoMatchesText").Visibility == Visibility.Visible);
            Find<TextBox>("SearchBox").Text = "";
            PumpUntil(() => Find<TextBlock>("TensorCount").Text == "25");
            Select("model.embed_tokens.weight");

            Click("JsonButton");
            var jsonWindow = app.Windows.OfType<JsonWindow>().Single();
            var json = ((TextBox)jsonWindow.FindName("JsonEditor")).Text;
            True(json.Contains("\"__metadata__\""));
            True(json.Contains("\"model.embed_tokens.weight\""));
            True(json.Contains("\"data_offsets\""));
            Equal(Colors.White, ((SolidColorBrush)jsonWindow.Background).Color);
            Capture(jsonWindow, screenshot is null ? null : Path.ChangeExtension(screenshot, ".json.png"));
            Capture(window, screenshot);
            tabs.SelectedItem = Find<TabItem>("HexTab");
            Capture(window, screenshot is null ? null : Path.ChangeExtension(screenshot, ".hex.png"));
            tabs.SelectedItem = Find<TabItem>("GridTab");

            jsonWindow.Close();
            True(((DataGrid)statistics.FindName("StatisticsGrid")).Items.Count == 25);
            statistics.Close();
            VerifyStatisticsEdgeCases(screenshot);

            var invalid = Path.Combine(temporaryDirectory, "invalid.safetensors");
            File.WriteAllText(invalid, "not a safetensors model");
            var open = typeof(MainWindow).GetMethod("OpenPath", BindingFlags.Instance | BindingFlags.NonPublic)!;
            var task = (Task)open.Invoke(window, [invalid])!;
            PumpUntil(() => task.IsCompleted);
            task.GetAwaiter().GetResult();
            Equal(Visibility.Visible, Find<Border>("ErrorBanner").Visibility);
            Equal("model.embed_tokens.weight", Find<TextBlock>("TensorNameText").Text);
            Click("DismissErrorButton");
            var filePath = (string)Find<TextBlock>("FileNameText").ToolTip;
            var data = new DataObject(DataFormats.FileDrop, new[] { filePath });
            var drop = (DragEventArgs)Activator.CreateInstance(typeof(DragEventArgs),
                BindingFlags.Instance | BindingFlags.NonPublic, null,
                [data, DragDropKeyStates.None, DragDropEffects.Copy, window, new Point()], null)!;
            drop.RoutedEvent = DragDrop.PreviewDropEvent;
            window.RaiseEvent(drop);
            PumpUntil(() => Find<Button>("OpenButton").IsEnabled);
            Equal(Visibility.Collapsed, Find<Border>("ErrorBanner").Visibility);
            True(Find<TextBlock>("StatusText").Text.StartsWith("25 tensors"));
            window.WindowState = WindowState.Normal;
            window.Width = window.MinWidth;
            window.Height = window.MinHeight;
            window.UpdateLayout();
            True(values.ActualHeight > 100, "The data grid should remain usable at the minimum window size.");
            var logoBounds = Find<Image>("BrandLogo").TransformToAncestor(window).TransformBounds(new Rect(Find<Image>("BrandLogo").RenderSize));
            var toolbarBounds = Find<Button>("DemoButton").TransformToAncestor(window).TransformBounds(new Rect(Find<Button>("DemoButton").RenderSize));
            True(toolbarBounds.Left >= logoBounds.Right, "The additional Stats button must not overlap the logo at minimum width.");
        }
        finally
        {
            foreach (var child in app.Windows.Cast<Window>().Where(w => w != window).ToArray()) child.Close();
            window.Close();
            app.Shutdown();
        }
    }

    private static void VerifyComparison(MainWindow owner, App app)
    {
        True(((Button)owner.FindName("CompareButton")).IsEnabled);
        var state = owner.WindowState;
        var width = owner.Width;
        owner.WindowState = WindowState.Normal;
        owner.Width = owner.MinWidth;
        owner.UpdateLayout();
        var logo = (Image)owner.FindName("BrandLogo");
        var demo = (Button)owner.FindName("DemoButton");
        True(logo.TransformToAncestor(owner).TransformBounds(new Rect(logo.RenderSize)).Right
            <= demo.TransformToAncestor(owner).Transform(new Point()).X, "The added Compare button must not crowd the logo at minimum width.");
        owner.Width = width;
        owner.WindowState = state;
        owner.UpdateLayout();
        Exception? failure = null;
        owner.Dispatcher.BeginInvoke(new Action(() =>
        {
            var dialog = app.Windows.OfType<CompareWindow>().Single();
            try
            {
                True(!IsWindowEnabled(new WindowInteropHelper(owner).Handle), "The model must stay open while its comparison dialog is active.");
                Equal("model.embed_tokens.weight", ((TensorInfo)((ComboBox)dialog.FindName("LeftTensor")).SelectedItem).Name);
            }
            catch (Exception exception) { failure = exception; }
            finally { dialog.Close(); }
        }), DispatcherPriority.ApplicationIdle);
        ((Button)owner.FindName("CompareButton")).RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
        if (failure is not null) throw failure;

        using var source = ComparisonChecks.Pair("U8", [2, 2], [1, 2, 3, 4], "U8", [2, 2], [1, 9, 3, 8]);
        var window = new CompareWindow(source) { Owner = owner };
        try
        {
            window.Show();
            PumpUntil(() => window.IsLoaded);
            var left = (ComboBox)window.FindName("LeftTensor");
            var right = (ComboBox)window.FindName("RightTensor");
            var compare = (Button)window.FindName("CompareButton");
            var result = (TextBlock)window.FindName("ResultText");
            var details = (TextBlock)window.FindName("ResultDetails");
            var panel = (Border)window.FindName("ResultPanel");
            var grid = (DataGrid)window.FindName("DifferencesGrid");
            void Compare()
            {
                compare.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
                True(!left.IsEnabled && !right.IsEnabled, "Selection must not change during comparison.");
                PumpUntil(() => compare.IsEnabled);
            }
            Compare();
            Equal("Tensors are different", result.Text);
            True(details.Text.Contains("2 of 4 elements differ"));
            Equal(((SolidColorBrush)window.FindResource("ErrorTextBrush")).Color, ((SolidColorBrush)result.Foreground).Color);
            Equal(((SolidColorBrush)window.FindResource("ErrorBrush")).Color, ((SolidColorBrush)panel.Background).Color);
            True(result.FontSize >= 24, "The comparison result must be a prominent headline.");
            window.Width = window.MinWidth;
            window.Height = window.MinHeight;
            window.UpdateLayout();
            True(panel.TransformToAncestor(window).TransformBounds(new Rect(panel.RenderSize)).Bottom
                <= left.TransformToAncestor(window).Transform(new Point()).Y, "The result must appear above tensor selection.");
            True(grid.ActualHeight > 60, "The prominent result must leave space for differences at minimum window size.");
            Equal(2, grid.Items.Count);
            Equal(new TensorDifference(1, "[0, 1]", "2", "9"), (TensorDifference)grid.Items[0]);
            right.SelectedItem = left.SelectedItem;
            Equal(0, grid.Items.Count);
            Equal("Ready to compare", result.Text);
            Equal(((SolidColorBrush)window.FindResource("TextBrush")).Color, ((SolidColorBrush)result.Foreground).Color);
            Compare();
            Equal("Tensors are equal", result.Text);
            True(details.Text.Contains("All 4 elements match"));
            Equal(((SolidColorBrush)window.FindResource("ComparisonSuccessBrush")).Color, ((SolidColorBrush)result.Foreground).Color);
            Equal(((SolidColorBrush)window.FindResource("ComparisonSuccessBackgroundBrush")).Color, ((SolidColorBrush)panel.Background).Color);
            compare.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            ((Button)window.FindName("CancelButton")).RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            PumpUntil(() => compare.IsEnabled);
            True(result.Text.Contains("cancelled"));
            compare.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            window.Close();
            PumpUntil(() => !window.IsVisible);
        }
        finally { if (window.IsVisible) window.Close(); }

        using var mismatch = ComparisonChecks.Pair("U8", [2], [1, 2], "I8", [1, 2], [1, 2]);
        var mismatchWindow = new CompareWindow(mismatch) { Owner = owner };
        try
        {
            mismatchWindow.Show();
            var compare = (Button)mismatchWindow.FindName("CompareButton");
            compare.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            PumpUntil(() => compare.IsEnabled);
            var headline = (TextBlock)mismatchWindow.FindName("ResultText");
            Equal("Tensors are different", headline.Text);
            Equal(((SolidColorBrush)mismatchWindow.FindResource("ErrorTextBrush")).Color, ((SolidColorBrush)headline.Foreground).Color);
            var text = ((TextBlock)mismatchWindow.FindName("ResultDetails")).Text;
            True(text.Contains("Datatype: different") && text.Contains("Shape: different") && text.Contains("Elements were not compared"));
        }
        finally { mismatchWindow.Close(); }
    }

    private static void VerifyStatistics(StatsWindow window, IReadOnlyList<TensorInfo> expected, string? screenshot)
    {
        window.UpdateLayout();
        Equal(Colors.White, ((SolidColorBrush)window.Background).Color);
        var grid = (DataGrid)window.FindName("StatisticsGrid");
        Equal(expected.Count, grid.Items.Count);
        Equal(5, grid.Columns.Count);
        True(grid.CanUserSortColumns);
        foreach (var column in grid.Columns)
        {
            True(column.CanUserSort);
            IOrderedEnumerable<TensorInfo> sorted = column.SortMemberPath switch
            {
                nameof(TensorInfo.Name) => expected.OrderBy(t => t.Name, StringComparer.Ordinal),
                nameof(TensorInfo.ShapeText) => expected.OrderBy(t =>
                    string.Join("/", t.Shape.Select(d => d.ToString("D19", System.Globalization.CultureInfo.InvariantCulture))), StringComparer.Ordinal),
                nameof(TensorInfo.ElementCount) => expected.OrderBy(t => t.ElementCount),
                nameof(TensorInfo.DataType) => expected.OrderBy(t => t.DataType, StringComparer.Ordinal),
                nameof(TensorInfo.ByteLength) => expected.OrderBy(t => t.ByteLength),
                _ => throw new InvalidOperationException("Unexpected statistics column.")
            };
            var ascending = sorted.ThenBy(t => t.Name, StringComparer.Ordinal).Select(t => t.Name).ToArray();
            var header = VisualDescendants<DataGridColumnHeader>(grid).Single(h => h.Column == column);
            for (var i = 0; i < 2; i++)
            {
                var direction = column.SortDirection == System.ComponentModel.ListSortDirection.Ascending
                    ? System.ComponentModel.ListSortDirection.Descending : System.ComponentModel.ListSortDirection.Ascending;
                // Raising Click alone bypasses the header's built-in sorting path.
                typeof(DataGridColumnHeader).GetMethod("OnClick", BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(header, null);
                PumpUntil(() => column.SortDirection == direction);
                var expectedOrder = direction == System.ComponentModel.ListSortDirection.Ascending ? ascending : ascending.Reverse();
                True(expectedOrder.SequenceEqual(grid.Items.Cast<TensorInfo>().Select(t => t.Name)), $"Incorrect {direction} sorting for {column.Header}.");
                Equal(1, grid.Columns.Count(c => c.SortDirection is not null));
            }
        }
        foreach (var tensor in expected)
        {
            var row = grid.Items.Cast<TensorInfo>().Single(t => t.Name == tensor.Name);
            Equal(tensor.ShapeText, row.ShapeText);
            Equal(tensor.ElementCount, row.ElementCount);
            Equal(tensor.DataType, row.DataType);
            Equal(tensor.ByteLength, row.ByteLength);
        }
        Capture(window, screenshot);
    }

    private static void VerifyStatisticsEdgeCases(string? screenshot)
    {
        var path = Write("""
            {
              "z.ten": {"dtype":"U8","shape":[10],"data_offsets":[0,10]},
              "a.two": {"dtype":"F32","shape":[2],"data_offsets":[10,18]},
              "b.scalar": {"dtype":"I64","shape":[],"data_offsets":[18,26]},
              "c.empty": {"dtype":"F16","shape":[0,10],"data_offsets":[26,26]},
              "d.prefix": {"dtype":"U8","shape":[2,1],"data_offsets":[26,28]},
              "e.large": {"dtype":"FUTURE","shape":[9223372036854775807],"data_offsets":[28,28]}
            }
            """, new byte[28]);
        var source = SafetensorFile.Open(path);
        var expected = source.Tensors;
        var snapshot = new StatsWindow(source);
        source.Dispose();
        try
        {
            snapshot.Show();
            PumpUntil(() => snapshot.IsLoaded);
            VerifyStatistics(snapshot, expected, screenshot is null ? null : Path.ChangeExtension(screenshot, ".stats.edge.png"));
        }
        finally { snapshot.Close(); }
        using var empty = SafetensorFile.Open(Write("{}", []));
        var emptyWindow = new StatsWindow(empty);
        try
        {
            emptyWindow.Show();
            PumpUntil(() => emptyWindow.IsLoaded);
            VerifyStatistics(emptyWindow, empty.Tensors, null);
            emptyWindow.RaiseEvent(new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(emptyWindow), 0, Key.Escape)
            { RoutedEvent = Keyboard.PreviewKeyDownEvent });
            True(!emptyWindow.IsVisible);
        }
        finally { emptyWindow.Close(); }
    }

    private static void PumpUntil(Func<bool> condition)
    {
        var timer = Stopwatch.StartNew();
        do
        {
            var frame = new DispatcherFrame();
            Dispatcher.CurrentDispatcher.BeginInvoke(DispatcherPriority.Background, new Action(() => frame.Continue = false));
            Dispatcher.PushFrame(frame);
            if (condition()) return;
            Thread.Sleep(10);
        } while (timer.Elapsed < TimeSpan.FromSeconds(15));
        throw new TimeoutException("The WPF application did not reach the expected state.");
    }

    [DllImport("user32.dll")]
    private static extern IntPtr SendMessage(IntPtr window, int message, IntPtr parameter, IntPtr data);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool IsWindowEnabled(IntPtr window);

    private static void VerifyTaskbarIcon(Window window)
    {
        var decoder = BitmapDecoder.Create(new Uri("pack://application:,,,/TensorScope;component/Assets/logo.ico"),
            BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnLoad);
        foreach (var size in new[] { 16, 24, 32, 48, 64, 128, 256 })
            Check(decoder.Frames.Single(f => f.PixelWidth == size && f.PixelHeight == size));

        var handle = SendMessage(new WindowInteropHelper(window).Handle, 0x007F, new IntPtr(1), IntPtr.Zero);
        True(handle != IntPtr.Zero, "The native window must expose its large taskbar icon through WM_GETICON.");
        Check(Imaging.CreateBitmapSourceFromHIcon(handle, Int32Rect.Empty, BitmapSizeOptions.FromEmptyOptions()));

        static void Check(BitmapSource frame)
        {
            var size = frame.PixelWidth;
            var image = new FormatConvertedBitmap(frame, PixelFormats.Bgra32, null, 0);
            var pixels = new byte[size * size * 4];
            image.CopyPixels(pixels, size * 4, 0);
            var left = size;
            var top = size;
            var right = -1;
            var bottom = -1;
            for (var y = 0; y < size; y++)
                for (var x = 0; x < size; x++)
                    if (pixels[(y * size + x) * 4 + 3] >= 32)
                    {
                        left = Math.Min(left, x);
                        top = Math.Min(top, y);
                        right = Math.Max(right, x);
                        bottom = Math.Max(bottom, y);
                    }
            True(right - left + 1 >= size * 0.94 && bottom - top + 1 >= size * 0.78,
                $"The {size}px taskbar icon has excessive transparent padding: artwork is {right - left + 1} x {bottom - top + 1}.");
            Equal((byte)0, pixels[3]);
            if (size == 32)
                True(bottom - top + 1 >= size * 0.8, "The 32px taskbar artwork must occupy at least 80% of the icon height.");
        }
    }

    private static void VerifyLogoAndTree(Window window, TreeView tree)
    {
        var failures = new List<string>();
        var logo = (Image)window.FindName("BrandLogo");
        var source = new FormatConvertedBitmap((BitmapSource)logo.Source, PixelFormats.Bgra32, null, 0);
        var pixel = new byte[4];
        source.CopyPixels(new Int32Rect(0, 0, 1, 1), pixel, 4, 0);
        if (pixel[3] != 0) failures.Add("The logo image's corner is not transparent.");
        var screenshot = new RenderTargetBitmap((int)window.ActualWidth, (int)window.ActualHeight, 96, 96, PixelFormats.Pbgra32);
        screenshot.Render(window);
        var corner = logo.TransformToAncestor(window).Transform(new Point(1, 1));
        screenshot.CopyPixels(new Int32Rect((int)corner.X, (int)corner.Y, 1, 1), pixel, 4, 0);
        var actual = Color.FromArgb(pixel[3], pixel[2], pixel[1], pixel[0]);
        var expected = ((SolidColorBrush)window.FindResource("PanelBrush")).Color;
        if (actual != expected)
            failures.Add($"The transparent logo corner shows an opaque plate: expected header {expected}, got {actual}.");

        var icons = VisualDescendants<Icon>(tree).ToList();
        True(icons.Count > 0, "The tree must render its icons.");
        foreach (var icon in icons)
        {
            var drawing = VisualTreeHelper.GetDrawing(icon);
            var visible = new Rect(0, 0, Math.Min(icon.Width, icon.ActualWidth), Math.Min(icon.Height, icon.ActualHeight));
            if (VisualTreeHelper.GetClip(icon) is Geometry clip) visible.Intersect(clip.Bounds);
            if (drawing is not null && !visible.Contains(drawing.Bounds))
            {
                failures.Add($"The {icon.Kind} tree icon is clipped: drawing {drawing.Bounds}, visible {visible}, render size {icon.RenderSize}.");
                break;
            }
        }
        var detail = VisualDescendants<TextBlock>(tree).FirstOrDefault(text =>
            text.DataContext is TensorNode { Tensor.Name: "model.embed_tokens.weight" }
            && text.Text.Contains("F32") && text.Text.Contains("[128, 48]"));
        if (detail is null) failures.Add("The tensor tree shows no combined datatype and shape (F32 [128, 48]).");
        True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    private static IEnumerable<T> VisualDescendants<T>(DependencyObject root) where T : DependencyObject
    {
        for (var i = 0; i < VisualTreeHelper.GetChildrenCount(root); i++)
        {
            var child = VisualTreeHelper.GetChild(root, i);
            if (child is T match) yield return match;
            foreach (var descendant in VisualDescendants<T>(child)) yield return descendant;
        }
    }

    private static void Capture(FrameworkElement element, string? path)
    {
        if (path is null) return;
        element.UpdateLayout();
        var image = new RenderTargetBitmap((int)Math.Ceiling(element.ActualWidth), (int)Math.Ceiling(element.ActualHeight), 96, 96, PixelFormats.Pbgra32);
        image.Render(element);
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(image));
        using var output = File.Create(path);
        encoder.Save(output);
    }

}
