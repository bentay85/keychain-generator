// Stands in for uv.exe in the tests of the setup page, so that they download
// nothing: "installs" the Python and the packages that lie beside it, and
// writes down how it was called.
using System;
using System.Collections;
using System.IO;
using System.Linq;

static class FakeUv
{
    static int Main(string[] a)
    {
        string here = AppDomain.CurrentDomain.BaseDirectory;
        var env = Environment.GetEnvironmentVariables().Cast<DictionaryEntry>()
            .Where(e => ((string)e.Key).StartsWith("UV_") || ((string)e.Key).StartsWith("PYTHON") || (string)e.Key == "TEMP" || (string)e.Key == "TMP")
            .Select(e => e.Key + "=" + e.Value);
        File.AppendAllLines(Path.Combine(here, "calls.txt"), new[] { "> " + string.Join(" ", a) }.Concat(env));
        if (a[0] == "python")
            Copy(Path.Combine(here, "seed-python"), Path.Combine(
                Environment.GetEnvironmentVariable("UV_PYTHON_INSTALL_DIR"), "cpython-" + a[2] + "-windows-x86_64-none"));
        else
            Copy(Path.Combine(here, "seed-packages"), Path.Combine(
                Environment.GetEnvironmentVariable("UV_PROJECT_ENVIRONMENT"), "Lib", "site-packages"));
        return 0;
    }

    static void Copy(string from, string to)
    {
        Directory.CreateDirectory(to);
        foreach (string file in Directory.GetFiles(from)) File.Copy(file, Path.Combine(to, Path.GetFileName(file)), true);
    }
}
