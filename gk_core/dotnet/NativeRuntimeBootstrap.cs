using System;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PropulsionCEM.GkCore;

/// <summary>
/// Registers native Linux OpenVDB/PicoGK shared-library resolution and manages
/// headless PicoGK sessions without spawning an interactive GLFW viewer window.
/// </summary>
public static class NativeRuntimeBootstrap
{
    private static int _initialized;
    private static readonly object SessionLock = new();

#pragma warning disable CA2255
    [ModuleInitializer]
    public static void Initialize()
    {
        EnsureRegistered();
    }
#pragma warning restore CA2255

    public static void EnsureRegistered()
    {
        if (Interlocked.Exchange(ref _initialized, 1) != 0)
        {
            return;
        }

        NativeLibrary.SetDllImportResolver(typeof(global::PicoGK.Library).Assembly, ResolvePicoGK);
    }

    public static string? FindNativeLibraryPath()
    {
        string baseDir = AppContext.BaseDirectory;
        string? envOverride = Environment.GetEnvironmentVariable("PICOGK_NATIVE_LIB");

        string[] candidates =
        {
            envOverride ?? string.Empty,
            Path.Combine(baseDir, "picogk.26.so"),
            Path.Combine(baseDir, "libpicogk.so"),
            Path.GetFullPath(Path.Combine(
                baseDir,
                "..", "..", "..", "..", "..",
                "native", "picogk_runtime_linux", "build", "artifacts", "runtimes", "linux-x64", "native",
                "picogk.26.so")),
            Path.GetFullPath(Path.Combine(
                Directory.GetCurrentDirectory(),
                "native", "picogk_runtime_linux", "build", "artifacts", "runtimes", "linux-x64", "native",
                "picogk.26.so")),
        };

        foreach (string candidate in candidates)
        {
            if (!string.IsNullOrWhiteSpace(candidate) && File.Exists(candidate))
            {
                return Path.GetFullPath(candidate);
            }
        }

        return null;
    }

    private static IntPtr ResolvePicoGK(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (!libraryName.StartsWith("picogk", StringComparison.OrdinalIgnoreCase))
        {
            return IntPtr.Zero;
        }

        string? libPath = FindNativeLibraryPath();
        if (libPath is null)
        {
            return IntPtr.Zero;
        }

        string? nativeDir = Path.GetDirectoryName(libPath);
        if (nativeDir is not null)
        {
            string tbbPath = Path.Combine(nativeDir, "libtbb.so.12");
            if (File.Exists(tbbPath))
            {
                NativeLibrary.TryLoad(tbbPath, out _);
            }
        }

        return NativeLibrary.TryLoad(libPath, out IntPtr handle) ? handle : IntPtr.Zero;
    }

    /// <summary>
    /// Executes an action under a serialized headless PicoGK global Library/Log context.
    /// </summary>
    public static T RunHeadless<T>(float voxelSizeMm, string logPath, Func<global::PicoGK.Library, T> action)
    {
        EnsureRegistered();
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(voxelSizeMm, 0.0f);
        ArgumentNullException.ThrowIfNull(action);

        string? logDir = Path.GetDirectoryName(Path.GetFullPath(logPath));
        if (!string.IsNullOrEmpty(logDir))
        {
            Directory.CreateDirectory(logDir);
        }

        lock (SessionLock)
        {
            using var log = new global::PicoGK.LogFile(logPath, bOutputToConsole: false);
            using var lib = new global::PicoGK.Library(voxelSizeMm);
            global::PicoGK.Library.RegisterGlobalLog(log);
            global::PicoGK.Library.RegisterGlobalLibrary(lib);
            try
            {
                return action(lib);
            }
            finally
            {
                global::PicoGK.Library.UnregisterGlobalLibrary();
                global::PicoGK.Library.UnregisterGlobalLog();
            }
        }
    }
}
