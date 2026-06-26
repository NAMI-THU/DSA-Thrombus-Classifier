using System;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using Serilog;
using Services;

namespace UI.Util;

/// <summary>
/// Starts, monitors and stops the Python classification backend so the user
/// only has to launch the UI. If a backend is already running (e.g. started
/// manually during development), it is reused instead of spawning a new one.
/// </summary>
public sealed class BackendService : IDisposable
{
    private static readonly HttpClient HealthClient = new() { Timeout = TimeSpan.FromSeconds(2) };

    private Process? _process;
    private bool _startedByUs;

    private static string BaseUrl => $"http://{Configuration.AiServiceUrl}/";

    /// <summary>
    /// Ensures the backend is reachable. Returns true once it answers on its
    /// port, false if it could not be started within <paramref name="timeout"/>.
    /// </summary>
    public async Task<bool> EnsureRunningAsync(TimeSpan timeout, IProgress<string>? status = null,
        CancellationToken ct = default)
    {
        status?.Report("Connecting to backend...");
        if (await IsUpAsync(ct)) {
            Log.Information("Backend already running at {Url}, reusing it.", BaseUrl);
            return true;
        }

        var exe = ResolveBackendExe();
        if (string.IsNullOrEmpty(exe) || !File.Exists(exe)) {
            Log.Error("Bundled backend executable not found (looked for {Exe}).", exe);
            return false;
        }

        status?.Report("Starting backend...");
        Log.Information("Starting backend process: {Exe}", exe);
        try {
            _process = new Process {
                StartInfo = new ProcessStartInfo {
                    FileName = exe,
                    WorkingDirectory = Path.GetDirectoryName(exe)!,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WindowStyle = ProcessWindowStyle.Hidden
                },
                EnableRaisingEvents = true
            };
            _process.Start();
            _startedByUs = true;
        }
        catch (Exception ex) {
            Log.Error(ex, "Could not start the backend process.");
            return false;
        }

        var sw = Stopwatch.StartNew();
        while (sw.Elapsed < timeout) {
            if (ct.IsCancellationRequested) return false;
            if (_process.HasExited) {
                Log.Error("Backend exited prematurely (code {Code}).", _process.ExitCode);
                return false;
            }
            if (await IsUpAsync(ct)) {
                status?.Report("Backend ready.");
                Log.Information("Backend became ready after {Seconds:n1}s.", sw.Elapsed.TotalSeconds);
                return true;
            }
            try {
                await Task.Delay(1000, ct);
            }
            catch (TaskCanceledException) {
                return false;
            }
        }

        Log.Error("Backend did not become ready within {Timeout}.", timeout);
        return false;
    }

    /// <summary>Any HTTP reply (even a 404) means the server is listening.</summary>
    private static async Task<bool> IsUpAsync(CancellationToken ct)
    {
        try {
            using var resp = await HealthClient.GetAsync(BaseUrl, HttpCompletionOption.ResponseHeadersRead, ct);
            return true;
        }
        catch {
            return false;
        }
    }

    /// <summary>
    /// Resolves the backend executable: explicit ServiceExePath from config
    /// first, otherwise the bundled backend next to the UI install directory.
    /// </summary>
    private static string ResolveBackendExe()
    {
        var configured = Configuration.ServiceExePath;
        if (!string.IsNullOrWhiteSpace(configured) &&
            !configured.StartsWith("PATH_TO", StringComparison.OrdinalIgnoreCase)) {
            return Path.GetFullPath(configured);
        }

        // Install layout: <root>\UI\UI.exe and <root>\Backend\BackendService\BackendService.exe
        var uiDir = AppContext.BaseDirectory;
        return Path.GetFullPath(Path.Combine(
            uiDir, "..", "Backend", "BackendService", "BackendService.exe"));
    }

    /// <summary>Stops the backend, but only if this instance started it.</summary>
    public void Stop()
    {
        if (_process is null) return;
        try {
            if (_startedByUs && !_process.HasExited) {
                Log.Information("Stopping backend process.");
                _process.Kill(entireProcessTree: true);
                _process.WaitForExit(5000);
            }
        }
        catch (Exception ex) {
            Log.Warning(ex, "Failed to stop the backend cleanly.");
        }
        finally {
            _process.Dispose();
            _process = null;
        }
    }

    public void Dispose() => Stop();
}
