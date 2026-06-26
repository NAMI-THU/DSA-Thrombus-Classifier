using System;
using System.IO;
using System.Windows;
using Serilog;
using Serilog.Formatting.Compact;
using Services;
using UI.Util;
using UI.View;

namespace UI;

/// <summary>
/// Interaction logic for App.xaml
/// </summary>
public partial class App : Application
{
    private BackendService? _backend;

    public App()
    {
        this.Dispatcher.UnhandledException += OnDispatcherUnhandledException;

        var log = new LoggerConfiguration().WriteTo.Console();

        var logPath = Configuration.LogPath;
        if (Configuration.EnableEvaluationSetup) {
            if (string.IsNullOrEmpty(logPath) || !Directory.Exists(logPath)) {
                log.WriteTo.File(new CompactJsonFormatter(), "evaluation-.json", rollingInterval: RollingInterval.Day);
            }
            else {
                log.WriteTo.File(new CompactJsonFormatter(), Path.Combine(logPath, "evaluation-.json"),
                    rollingInterval: RollingInterval.Day);
            }
        }

        // Do NOT dispose the logger here (a previous `using var` disposed it
        // immediately). It is flushed in OnExit instead.
        Log.Logger = log.CreateLogger();
    }

    protected override async void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);

        // Keep the application alive while only the splash window is visible.
        ShutdownMode = ShutdownMode.OnExplicitShutdown;

        var splash = new StartupWindow();
        splash.Show();

        _backend = new BackendService();
        var progress = new Progress<string>(splash.SetStatus);

        bool ready;
        try {
            ready = await _backend.EnsureRunningAsync(TimeSpan.FromSeconds(90), progress);
        }
        catch (Exception ex) {
            Log.Error(ex, "Failed while starting the backend.");
            ready = false;
        }

        if (!ready) {
            splash.Close();
            MessageBox.Show(
                "The classification backend could not be started.\n\n" +
                "If you installed the application, try reinstalling it. In a development " +
                "setup, start the backend manually (Backend/RunServer.bat) and try again.",
                "Backend not available", MessageBoxButton.OK, MessageBoxImage.Error);
            Shutdown(1);
            return;
        }

        var main = new MainWindow();
        MainWindow = main;
        ShutdownMode = ShutdownMode.OnMainWindowClose;
        main.Show();
        splash.Close();
    }

    protected override void OnExit(ExitEventArgs e)
    {
        _backend?.Stop();
        Log.CloseAndFlush();
        base.OnExit(e);
    }

    private void OnDispatcherUnhandledException(object sender,
        System.Windows.Threading.DispatcherUnhandledExceptionEventArgs e)
    {
        // Log the full exception (type, stack, inner exceptions) so crashes in
        // published builds are diagnosable instead of "some exception".
        Log.Error(e.Exception, "Unhandled UI exception");

        var ex = e.Exception;
        var inner = ex.InnerException is not null
            ? $"\n\nInner: {ex.InnerException.GetType().Name}: {ex.InnerException.Message}"
            : "";
        MessageBox.Show(
            $"{ex.GetType().Name}: {ex.Message}{inner}",
            "Unexpected error", MessageBoxButton.OK, MessageBoxImage.Error);
        e.Handled = true;
    }
}
