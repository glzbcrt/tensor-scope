using System.Windows;

namespace TensorScope;

public partial class App : Application
{
    protected override async void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        if (MainWindow is not null) return;
        var window = new MainWindow();
        MainWindow = window;
        window.Show();
        if (e.Args.FirstOrDefault() == "--demo")
            await window.OpenDemo();
        else if (e.Args.Length > 0)
            await window.OpenPath(e.Args[0]);
    }
}
