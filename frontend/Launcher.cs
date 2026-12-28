// Start, setup page and downloader of Keychain Generator. Built by build.py.
// The app's own window is in AppWindow.cs.
//
// Everything is kept in folders next to the .exe:
//   app\      this app's source, unpacked from the .exe
//   template\ the 3MF template projects; users add their own here
//   logs\     what the app printed on its last run
//   uv\       uv.exe, which installs Python and the packages
//   python\   Python
//   venv\     the Python packages
//   models\   the AI models, a folder each
//   cache\    download cache, deleted when the packages are installed
// Python is started directly, not through venv\Scripts, because those stubs
// hold absolute paths: this way the folders can be moved.
//
// The compiler that ships with Windows only knows C# 5: no $"" or ?. here.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Interop;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using Path = System.IO.Path;

[assembly: AssemblyTitle("Keychain Generator")]
[assembly: AssemblyProduct("Keychain Generator")]
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]

namespace KeychainGenerator
{
    enum State { Missing, Outdated, Ready }

    sealed class License
    {
        public string Item, Name, Url;
    }

    /// <summary>One row of the setup page.</summary>
    sealed class Item
    {
        public string Id, Title, About, Version, Url, Sha256;
        public long Size;       // bytes to download
        public long Installed;  // bytes once unpacked
        public bool IsModel;
        public State State;
        public string Error;
        public List<License> Licenses = new List<License>();
        public List<Item> Files = new List<Item>();  // of a model: Id is the file name

        public CheckBox Tick;
        public Ellipse Dot;
        public TextBlock Status;
    }

    static class Program
    {
        [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
        static extern int SetCurrentProcessExplicitAppUserModelID(string id);

        [STAThread]
        static int Main(string[] arguments)
        {
            // the app uses the same id, so both share one taskbar button
            SetCurrentProcessExplicitAppUserModelID(
                Encoding.UTF8.GetString(Setup.Resource("app_id.txt")));
            ServicePointManager.SecurityProtocol |= SecurityProtocolType.Tls12;
            string home = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
            var app = new Application();
            app.DispatcherUnhandledException += delegate(object s, DispatcherUnhandledExceptionEventArgs e)
            {
                e.Handled = true;
                Show(e.Exception.Message);
            };
            // from build.py --run: use the source and the Python of a checkout
            if (arguments.Length == 3 && arguments[0] == "--source")
            {
                var backend = new Backend(Setup.Engine(arguments[1], arguments[2], arguments[2], "--log"));
                return app.Run(new AppWindow(backend).Window);
            }

            // the files inside add up to 149 characters, and Windows stops at 260
            if (home.Length > 109)
            {
                Show("This folder's path is too long for the app's files:\n\n" + home
                    + "\n\nMove the .exe to a folder with a shorter path and open it again.");
                return 1;
            }

            // two setups writing to the same folder would damage it
            string id;
            using (var sha = SHA256.Create())
                id = Setup.Hex(sha.ComputeHash(Encoding.UTF8.GetBytes(home.ToUpperInvariant())));
            bool first;
            using (var only = new Mutex(true, "KeychainGenerator-" + id, out first))
            {
                if (!first)
                {
                    Show("Keychain Generator Setup is already open.");
                    return 1;
                }
                try
                {
                    var setup = new Setup(home);
                    List<string> taken = setup.ForeignFolders();
                    if (taken.Count > 0)
                    {
                        Show("This folder already has folders that Keychain Generator would replace:\n\n"
                            + string.Join("\n", taken) + "\n\nMove the .exe to an empty folder and open it "
                            + "again. If they are left over from Keychain Generator, delete them instead.");
                        return 1;
                    }
                    setup.UnpackApp();
                    return app.Run(new SetupPage(setup, only.Close).Window);
                }
                catch (Exception e)
                {
                    if (!(e is IOException || e is UnauthorizedAccessException)) throw;
                    Show("Keychain Generator keeps its files next to the .exe, but can't write to this folder:\n\n"
                        + home + "\n\nMove the .exe to a folder of your own, such as one in Documents, "
                        + "and open it again.\n\n" + e.Message);
                    return 1;
                }
            }
        }

        static void Show(string text)
        {
            MessageBox.Show(text, "Keychain Generator", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    /// <summary>What is installed, and how to install it. No user interface.</summary>
    sealed class Setup
    {
        public readonly string Home;
        public readonly List<Item> Items = new List<Item>();
        public string AppVersion;
        const string Unpacking = "unpacking";  // app\version.txt while the app is unpacked
        string appHash, lockHash;

        public Setup(string home)
        {
            Home = home;
            foreach (string line in Encoding.UTF8.GetString(Resource("manifest.tsv")).Split('\n'))
            {
                string[] f = line.Split('\t');
                switch (f[0])
                {
                    case "app":
                        AppVersion = f[1];
                        appHash = f[2];
                        break;
                    case "uv":
                        Items.Add(new Item { Id = "uv", Title = "uv " + f[1], Version = f[1], Url = f[2],
                            Size = Number(f[3]), Installed = Number(f[3]) * 3, Sha256 = f[4],
                            About = "Installs Python and the Python packages." });
                        break;
                    case "python":
                        Items.Add(new Item { Id = "python", Title = "Python " + f[1], Version = f[1],
                            Size = Number(f[2]), Installed = Number(f[2]) * 4,
                            About = "Runs the app. Separate from any Python you already have." });
                        break;
                    case "packages":
                        Items.Add(new Item { Id = "packages", Title = "Python packages (" + f[1] + ")",
                            Size = Number(f[2]), Installed = Number(f[3]),
                            About = "The libraries the app is built on, such as SciPy and ONNX Runtime. "
                                + "Licenses lists every one." });
                        lockHash = f[4];
                        break;
                    case "model":
                        Items.Add(new Item { Id = f[1], Title = f[2], About = f[3], IsModel = true });
                        break;
                    case "file":  // of the model above
                        Item model = Items.First(i => i.Id == f[1]);
                        model.Files.Add(new Item { Id = f[2], Url = f[3], Size = Number(f[4]), Sha256 = f[5] });
                        model.Size += Number(f[4]);
                        model.Installed += Number(f[4]);
                        break;
                    case "license":
                        Items.First(i => i.Id == f[1]).Licenses.Add(
                            new License { Item = f[2], Name = f[3], Url = f[4] });
                        break;
                }
            }
        }

        static long Number(string text)
        {
            return long.Parse(text, CultureInfo.InvariantCulture);
        }

        public static byte[] Resource(string name)
        {
            using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream(name))
            using (var m = new MemoryStream())
            {
                s.CopyTo(m);
                return m.ToArray();
            }
        }

        public static string Hex(byte[] bytes)
        {
            return BitConverter.ToString(bytes).Replace("-", "").ToLowerInvariant();
        }

        string In(params string[] parts)
        {
            return Path.Combine(new[] { Home }.Concat(parts).ToArray());
        }

        string AppDir { get { return In("app"); } }
        string UvExe { get { return In("uv", "uv.exe"); } }
        string PythonDir
        {
            get { return In("python", "cpython-" + Get("python").Version + "-windows-x86_64-none"); }
        }
        string PackagesMark { get { return In("venv", "keychain-generator.txt"); } }
        public string OutputLog { get { return In("logs", "last-run.log"); } }

        Item Get(string id) { return Items.First(i => i.Id == id); }

        string ModelFile(Item model, Item file)
        {
            return In("models", model.Id, file.Id);
        }

        bool HasFile(Item model, Item file)
        {
            var info = new FileInfo(ModelFile(model, file));
            return info.Exists && info.Length == file.Size;
        }

        static string ReadMark(string path)
        {
            return File.Exists(path) ? File.ReadAllText(path).Trim() : null;
        }

        static void DeleteFolder(string path)
        {
            // the prefix lifts Windows' 260-character limit, which uv's cache can pass
            string full = path.StartsWith(@"\\") ? path : @"\\?\" + path;
            if (Directory.Exists(full)) Directory.Delete(full, true);
        }

        /// <summary>Folders with the names we use that someone else made. They
        /// would be replaced or emptied, so the setup must not run there.</summary>
        public List<string> ForeignFolders()
        {
            string mark = ReadMark(In("app", "version.txt"));
            if (mark == Unpacking || (mark != null && mark.Length == appHash.Length))
                return new List<string>();  // ours: installed here before
            return new[] { "app", "uv", "python", "venv", "cache" }.Where(name =>
                Directory.Exists(In(name)) && Directory.EnumerateFileSystemEntries(In(name)).Any()).ToList();
        }

        /// <summary>Puts the app's own source in place, after a first start or an
        /// update, and the default template if there is none.</summary>
        public void UnpackApp()
        {
            string probe = In("write-test.tmp");
            File.WriteAllText(probe, "");
            File.Delete(probe);

            string mark = In("app", "version.txt");
            bool newApp = ReadMark(mark) != appHash;
            // a template the user put there or changed is never touched
            Directory.CreateDirectory(In("template"));
            bool newTemplate = Directory.GetFiles(In("template"), "*.3mf").Length == 0;
            if (newApp)
            {
                DeleteFolder(AppDir);
                Directory.CreateDirectory(AppDir);
                File.WriteAllText(mark, Unpacking);
            }
            using (var zip = new ZipArchive(new MemoryStream(Resource("app.zip"))))
                foreach (ZipArchiveEntry entry in zip.Entries)
                {
                    bool template = entry.FullName.StartsWith("template/", StringComparison.Ordinal);
                    if (template ? !newTemplate : !newApp) continue;
                    string target = Path.Combine(template ? Home : AppDir, entry.FullName.Replace('/', '\\'));
                    Directory.CreateDirectory(Path.GetDirectoryName(target));
                    entry.ExtractToFile(target, true);
                }
            if (newApp) File.WriteAllText(mark, appHash);
        }

        public void Check()
        {
            foreach (Item item in Items)
            {
                bool ready, other;
                if (item.Id == "uv")
                {
                    string have = ReadMark(In("uv", "version.txt"));
                    ready = have == item.Version && File.Exists(UvExe);
                    other = have != null;
                }
                else if (item.Id == "python")
                {
                    ready = File.Exists(Path.Combine(PythonDir, "pythonw.exe"));
                    other = Directory.Exists(In("python"))
                        && Directory.GetDirectories(In("python"), "cpython-*").Length > 0;
                }
                else if (item.Id == "packages")
                {
                    string have = ReadMark(PackagesMark);
                    ready = have == lockHash;
                    other = have != null;
                }
                else
                {
                    // the hash was checked when it was downloaded
                    ready = item.Files.All(file => HasFile(item, file));
                    other = item.Files.Any(file => File.Exists(ModelFile(item, file)));
                }
                item.State = ready ? State.Ready : other ? State.Outdated : State.Missing;
            }
        }

        /// <summary>Downloads one item. progress gets a fraction and a detail text.</summary>
        public void Install(Item item, Action<double, string> progress, CancellationToken cancel)
        {
            if (item.Id == "uv") InstallUv(item, progress, cancel);
            else if (item.Id == "python") InstallPython(item, progress, cancel);
            else if (item.Id == "packages") InstallPackages(item, progress, cancel);
            else
            {
                long done = 0;
                foreach (Item file in item.Files)
                {
                    long before = done;
                    long size = file.Size;
                    if (!HasFile(item, file))
                        Fetch(file, ModelFile(item, file), delegate(double fraction, string detail)
                        {
                            progress((before + fraction * size) / item.Size, detail);
                        }, cancel);
                    done += size;
                }
            }
        }

        void InstallUv(Item item, Action<double, string> progress, CancellationToken cancel)
        {
            string zipPath = In("cache", "uv.zip");
            Fetch(item, zipPath, progress, cancel);
            DeleteFolder(In("uv"));
            using (ZipArchive zip = ZipFile.OpenRead(zipPath))
                zip.ExtractToDirectory(In("uv"));
            File.WriteAllText(In("uv", "version.txt"), item.Version);
            File.Delete(zipPath);
        }

        void InstallPython(Item item, Action<double, string> progress, CancellationToken cancel)
        {
            RunUv("python install " + item.Version, In("python"), item.Installed, progress, cancel);
            foreach (string dir in Directory.GetDirectories(In("python"), "cpython-*"))
            {
                // versions left from before an update, and uv's links to them
                if (string.Equals(dir, PythonDir, StringComparison.OrdinalIgnoreCase)) continue;
                bool link = (File.GetAttributes(dir) & FileAttributes.ReparsePoint) != 0;
                Directory.Delete(dir, !link);
            }
        }

        void InstallPackages(Item item, Action<double, string> progress, CancellationToken cancel)
        {
            File.Delete(PackagesMarkIfAny());
            string python = Path.Combine(PythonDir, "python.exe");
            RunUv("sync --frozen --no-dev --no-install-project --compile-bytecode --python \"" + python + "\"",
                In("cache"), item.Installed, progress, cancel);
            File.WriteAllText(PackagesMark, lockHash);
            try { DeleteFolder(In("cache")); }
            catch (IOException) { }  // only wastes space
            catch (UnauthorizedAccessException) { }
        }

        string PackagesMarkIfAny()
        {
            // File.Delete accepts a missing file, but not a missing folder
            Directory.CreateDirectory(In("venv"));
            // uv refuses a folder that is neither empty nor an environment
            if (!File.Exists(In("venv", "pyvenv.cfg")))
            {
                DeleteFolder(In("venv"));
                Directory.CreateDirectory(In("venv"));
            }
            return PackagesMark;
        }

        /// <summary>This process's environment without settings that could
        /// redirect uv or Python to files outside our folder.</summary>
        static void CleanEnvironment(ProcessStartInfo info)
        {
            string[] prefixes = { "UV_", "PYTHON", "VIRTUAL_ENV", "CONDA" };
            foreach (string key in info.EnvironmentVariables.Keys.Cast<string>().ToList())
                if (prefixes.Any(p => key.StartsWith(p, StringComparison.OrdinalIgnoreCase)))
                    info.EnvironmentVariables.Remove(key);
        }

        void RunUv(string arguments, string grows, long expected,
            Action<double, string> progress, CancellationToken cancel)
        {
            var info = new ProcessStartInfo(UvExe, arguments)
            {
                WorkingDirectory = AppDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardError = true,
                RedirectStandardOutput = true,
                StandardErrorEncoding = Encoding.UTF8,
                StandardOutputEncoding = Encoding.UTF8,
            };
            CleanEnvironment(info);
            var env = info.EnvironmentVariables;
            env["UV_CACHE_DIR"] = In("cache");
            Directory.CreateDirectory(In("cache"));
            env["TEMP"] = env["TMP"] = In("cache");  // uv leaves lock files there
            env["UV_PYTHON_INSTALL_DIR"] = In("python");
            env["UV_PYTHON_INSTALL_BIN"] = "0";
            env["UV_PYTHON_INSTALL_REGISTRY"] = "0";
            env["UV_PYTHON_PREFERENCE"] = "only-managed";
            env["UV_PROJECT_ENVIRONMENT"] = In("venv");
            env["UV_NO_CONFIG"] = "1";
            env["UV_HTTP_TIMEOUT"] = "120";
            env["NO_COLOR"] = "1";

            var lines = new List<string>();
            DataReceivedEventHandler read = delegate(object s, DataReceivedEventArgs e)
            {
                if (string.IsNullOrWhiteSpace(e.Data)) return;
                lock (lines) lines.Add(e.Data.Trim());
            };
            using (var process = new Process { StartInfo = info })
            {
                process.ErrorDataReceived += read;
                process.OutputDataReceived += read;
                process.Start();
                process.BeginErrorReadLine();
                process.BeginOutputReadLine();
                try
                {
                    // uv reports no percentage, so measure what it has written
                    while (!process.WaitForExit(700))
                    {
                        cancel.ThrowIfCancellationRequested();
                        string last;
                        lock (lines) last = lines.LastOrDefault() ?? "";
                        progress(Math.Min(0.99, (double)FolderSize(grows) / expected), last);
                    }
                }
                catch (OperationCanceledException)
                {
                    process.Kill();
                    process.WaitForExit();
                    throw;
                }
                process.WaitForExit();  // the rest of the output
                if (process.ExitCode != 0)
                    lock (lines)
                        throw new IOException(string.Join("\n", lines.Skip(Math.Max(0, lines.Count - 8))));
            }
            progress(1, "");
        }

        static long FolderSize(string path)
        {
            long total = 0;
            var todo = new Stack<string>();
            todo.Push(path);
            while (todo.Count > 0)
            {
                try
                {
                    foreach (FileSystemInfo entry in new DirectoryInfo(todo.Pop()).EnumerateFileSystemInfos())
                    {
                        if ((entry.Attributes & FileAttributes.ReparsePoint) != 0) continue;
                        var file = entry as FileInfo;
                        if (file != null) total += file.Length;
                        else todo.Push(entry.FullName);
                    }
                }
                catch (IOException) { }  // uv moves files while we look
                catch (UnauthorizedAccessException) { }
            }
            return total;
        }

        /// <summary>Downloads to target.part, resuming one that was cut short,
        /// and moves it into place once the hash matches.</summary>
        static void Fetch(Item item, string target, Action<double, string> progress, CancellationToken cancel)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(target));
            string part = target + ".part";
            for (int attempt = 1; ; attempt++)
            {
                try
                {
                    FetchRest(item, part, progress, cancel);
                    break;
                }
                catch (IOException)  // includes WebException's stream errors
                {
                    if (attempt == 4) throw;
                }
                catch (WebException e)
                {
                    if (attempt == 4 || e.Status == WebExceptionStatus.ProtocolError) throw;
                }
                if (cancel.WaitHandle.WaitOne(attempt * 2000)) cancel.ThrowIfCancellationRequested();
            }

            progress(1, "checking");
            string hash;
            using (var sha = SHA256.Create())
            using (FileStream file = File.OpenRead(part))
                hash = Hex(sha.ComputeHash(file));
            if (hash != item.Sha256)
            {
                File.Delete(part);
                throw new IOException("The downloaded file was damaged and has been removed. Try again.");
            }
            File.Delete(target);
            File.Move(part, target);
        }

        static void FetchRest(Item item, string part, Action<double, string> progress, CancellationToken cancel)
        {
            long have = File.Exists(part) ? new FileInfo(part).Length : 0;
            if (have == item.Size) return;
            if (have > item.Size)
            {
                File.Delete(part);
                have = 0;
            }
            var request = (HttpWebRequest)WebRequest.Create(item.Url);
            request.UserAgent = "KeychainGenerator-Setup";
            request.Timeout = request.ReadWriteTimeout = 30000;
            if (have > 0) request.AddRange(have);
            using (cancel.Register(request.Abort))
            {
                try
                {
                    using (var response = (HttpWebResponse)request.GetResponse())
                    using (Stream from = response.GetResponseStream())
                    {
                        bool resumed = response.StatusCode == HttpStatusCode.PartialContent;
                        if (!resumed) have = 0;
                        using (var to = new FileStream(part, resumed ? FileMode.Append : FileMode.Create))
                        {
                            var buffer = new byte[1 << 17];
                            var clock = Stopwatch.StartNew();
                            long start = have;
                            long shown = -1000;
                            int n;
                            while ((n = from.Read(buffer, 0, buffer.Length)) > 0)
                            {
                                to.Write(buffer, 0, n);
                                have += n;
                                if (have > item.Size) throw new IOException("The file is larger than expected.");
                                if (clock.ElapsedMilliseconds - shown < 200) continue;
                                shown = clock.ElapsedMilliseconds;
                                double speed = (have - start) / Math.Max(0.2, clock.Elapsed.TotalSeconds);
                                progress((double)have / item.Size, SetupPage.Bytes(have) + " of "
                                    + SetupPage.Bytes(item.Size) + ", " + SetupPage.Bytes((long)speed) + "/s");
                            }
                        }
                    }
                }
                catch (Exception)
                {
                    cancel.ThrowIfCancellationRequested();  // Abort shows up as other errors
                    throw;
                }
            }
            if (have < item.Size) throw new IOException("The connection closed early.");
        }

        /// <summary>Starts the engine, which then loads its models. It ends when this
        /// program does.</summary>
        public Backend StartEngine()
        {
            ProcessStartInfo info = Engine(Path.Combine(PythonDir, "pythonw.exe"), AppDir, Home, "");
            CleanEnvironment(info);
            var env = info.EnvironmentVariables;
            env["PYTHONPATH"] = AppDir + ";" + In("venv", "Lib", "site-packages");
            env["KEYCHAIN_GENERATOR_HOME"] = Home;
            env["KEYCHAIN_GENERATOR_OUTPUT"] = OutputLog;
            Directory.CreateDirectory(In("logs"));
            File.Delete(OutputLog);
            return new Backend(info);
        }

        public static ProcessStartInfo Engine(string python, string source, string home, string options)
        {
            var info = new ProcessStartInfo(python, "-s -P -m backend " + options)
                { WorkingDirectory = source, UseShellExecute = false };
            info.EnvironmentVariables["PYTHONPATH"] = source;
            info.EnvironmentVariables["KEYCHAIN_GENERATOR_HOME"] = home;
            return info;
        }
    }

    /// <summary>The setup window. Its look comes from Setup.xaml.</summary>
    sealed class SetupPage
    {
        const string Repository = "https://github.com/bentay85/keychain-generator";

        public readonly Window Window;
        readonly Setup setup;
        readonly TextBlock status;
        readonly ProgressBar bar;
        readonly Button download, start;
        IInputElement beforeLicenses;  // had the focus when the license box opened
        CancellationTokenSource cancel;  // set while downloading
        bool closing, closed;
        bool triedAhead;
        Backend engine;  // loads its models while this page is open
        readonly Action leaving;  // called when the app takes over

        public SetupPage(Setup setup, Action leaving)
        {
            this.setup = setup;
            this.leaving = leaving;
            Window = Ui.Load("Setup.xaml");
            Window.MaxHeight = SystemParameters.WorkArea.Height;  // the page scrolls if it is taller
            Window.MaxWidth = SystemParameters.WorkArea.Width;
            // fit the contents once, so that the license box can't resize the window
            Window.ContentRendered += delegate { Window.SizeToContent = SizeToContent.Manual; };
            status = Find<TextBlock>("Status");
            bar = Find<ProgressBar>("Progress");
            download = Find<Button>("Download");
            start = Find<Button>("Start");
            Find<TextBlock>("Version").Text = "Version " + setup.AppVersion;
            Find<Button>("Source").Click += delegate { Open(Repository); };

            foreach (Item item in setup.Items)
                Find<StackPanel>(item.IsModel ? "Models" : "Dependencies").Children.Add(Row(item));
            Find<Button>("CloseLicenses").Click += delegate { HideLicenses(); };
            Find<Border>("LicenseBackdrop").MouseLeftButtonDown += delegate { HideLicenses(); };

            download.Click += delegate { if (cancel != null) cancel.Cancel(); else Download(); };
            start.Click += delegate { Start(); };
            Window.Closing += delegate(object s, System.ComponentModel.CancelEventArgs e)
            {
                if (cancel == null) return;
                // stop the download first, so nothing keeps writing after we exit
                e.Cancel = true;
                closing = true;
                cancel.Cancel();
            };
            Window.Closed += delegate
            {
                closed = true;
                if (engine != null) engine.Kill();  // the app was not started
            };
            Refresh(null);
        }

        T Find<T>(string name) where T : class
        {
            return (T)Window.FindName(name);
        }

        Brush Colour(string name)
        {
            return (Brush)Window.FindResource(name);
        }

        public static string Bytes(long n)
        {
            if (n >= 1000000000) return (n / 1e9).ToString("0.00") + " GB";
            return (n / 1e6).ToString(n >= 10000000 ? "0" : "0.0") + " MB";
        }

        TextBlock Link(string text, string name, Action open)
        {
            var link = new Hyperlink(new Run(text)) { Foreground = Colour("Link"), TextDecorations = null };
            AutomationProperties.SetName(link, name);
            link.Click += delegate { open(); };
            return new TextBlock(link);
        }

        static void Open(string url)
        {
            Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
        }

        /// <summary>One line: name, size, license link and state.</summary>
        UIElement Row(Item item)
        {
            var row = new Grid { Margin = new Thickness(0, 9, 0, 0), ToolTip = item.About,
                Background = Brushes.Transparent };
            // fixed widths, so that the rows line up
            row.ColumnDefinitions.Add(new ColumnDefinition());
            foreach (int width in new[] { 64, 64, 118, 16 })
                row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(width) });

            FrameworkElement name;
            if (item.IsModel)
            {
                item.Tick = new CheckBox { Content = item.Title, IsChecked = true };
                item.Tick.Click += delegate { Refresh(null); };
                name = item.Tick;
            }
            else name = new TextBlock { Text = item.Title };
            TextBlock license = Link(item.Licenses.Count == 1 ? "License" : "Licenses",
                item.Title + " license", delegate { ShowLicenses(item); });
            item.Status = new TextBlock { HorizontalAlignment = HorizontalAlignment.Right };
            item.Dot = new Ellipse { Width = 8, Height = 8, Margin = new Thickness(0, 1, 0, 0),
                HorizontalAlignment = HorizontalAlignment.Right };
            FrameworkElement[] cells = { name,
                new TextBlock { Text = Bytes(item.Size), Foreground = Colour("Muted") },
                license, item.Status, item.Dot };
            for (int i = 0; i < cells.Length; i++)
            {
                cells[i].VerticalAlignment = VerticalAlignment.Center;
                Grid.SetColumn(cells[i], i);
                row.Children.Add(cells[i]);
            }
            return row;
        }

        /// <summary>Opens the license box for one item.</summary>
        void ShowLicenses(Item item)
        {
            var list = Find<StackPanel>("Licenses");
            list.Children.Clear();
            AddLicenses(list, item.Licenses);
            Find<TextBlock>("LicenseTitle").Text = item.Title
                + (item.Licenses.Count == 1 ? " license" : " licenses");
            Find<ScrollViewer>("LicenseScroll").ScrollToTop();
            beforeLicenses = System.Windows.Input.Keyboard.FocusedElement;
            Find<Grid>("LicenseBox").Visibility = Visibility.Visible;
            Find<Button>("CloseLicenses").Focus();
        }

        void HideLicenses()
        {
            var box = Find<Grid>("LicenseBox");
            if (box.Visibility != Visibility.Visible) return;
            box.Visibility = Visibility.Collapsed;
            if (beforeLicenses != null) beforeLicenses.Focus();
        }

        void AddLicenses(StackPanel list, IEnumerable<License> licenses)
        {
            foreach (var group in licenses.GroupBy(l => l.Item))
            {
                var grid = new Grid();
                grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(240) });
                grid.ColumnDefinitions.Add(new ColumnDefinition());
                grid.Children.Add(new TextBlock { Text = group.Key, Foreground = Colour("Muted"),
                    TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 5, 12, 5) });
                var links = new StackPanel { Margin = new Thickness(0, 5, 0, 5) };
                foreach (License license in group)
                {
                    string url = license.Url;
                    TextBlock link = Link(license.Name, group.Key + " " + license.Name, delegate { Open(url); });
                    link.ToolTip = url;
                    links.Children.Add(link);
                }
                Grid.SetColumn(links, 1);
                grid.Children.Add(links);
                list.Children.Add(new Border { Child = grid, BorderBrush = Colour("Border"),
                    BorderThickness = new Thickness(0, 1, 0, 0) });
            }
        }

        static bool Wanted(Item item)
        {
            return item.State != State.Ready && (!item.IsModel || item.Tick.IsChecked == true);
        }

        void Mark(Item item, string text, string colour)
        {
            item.Status.Text = text;
            item.Status.Foreground = item.Dot.Fill = Colour(colour);
        }

        /// <summary>Looks at the disk again and redraws. message replaces the usual status.</summary>
        void Refresh(string message)
        {
            setup.Check();
            foreach (Item item in setup.Items)
            {
                if (item.Tick != null) item.Tick.IsEnabled = item.State != State.Ready;
                if (item.State == State.Ready) Mark(item, "Ready", "Ok");
                else if (item.Error != null) Mark(item, "Failed", "Bad");
                else if (item.State == State.Outdated) Mark(item, "Needs an update", "Warn");
                else if (!Wanted(item)) Mark(item, "Skipped", "Disabled");
                else Mark(item, "Not downloaded", "Bad");
            }
            Count();

            List<Item> wanted = setup.Items.Where(Wanted).ToList();
            bool canStart = setup.Items.All(i => i.IsModel || i.State == State.Ready);
            bar.Value = wanted.Count == 0 ? 1 : 0;
            download.IsEnabled = wanted.Count > 0;
            download.Content = wanted.Count == 0 ? "Nothing to download"
                : "Download (" + Bytes(wanted.Sum(i => i.Size)) + ")";
            start.IsEnabled = canStart;
            start.IsDefault = canStart;
            start.Style = (Style)Window.FindResource(canStart ? "Primary" : "Button");
            download.Style = (Style)Window.FindResource(canStart ? "Button" : "Primary");
            status.Foreground = Colour(message == null ? "Muted" : "Warn");
            status.Text = message ?? (canStart ? "Ready to start."
                : "Download the missing items to use the app.");
            if (canStart && !triedAhead) LoadAhead();
        }

        /// <summary>Starts the engine now, so that Start only has to open the window.
        /// If it fails, Start tries again and says why.</summary>
        void LoadAhead()
        {
            triedAhead = true;
            try { engine = setup.StartEngine(); }
            catch (Exception) { engine = null; }
        }

        void Count()
        {
            Count("Dependency", setup.Items.Where(i => !i.IsModel).ToList());
            Count("Model", setup.Items.Where(i => i.IsModel).ToList());
        }

        /// <summary>The card's badge, green with the border when all is there.</summary>
        void Count(string card, List<Item> items)
        {
            int ready = items.Count(i => i.State == State.Ready);
            bool done = ready == items.Count;
            var badge = Find<TextBlock>(card + "Count");
            badge.Text = done ? "Done" : ready + " of " + items.Count + " ready";
            badge.Foreground = Colour(done ? "Ok" : "Muted");
            Find<Border>(card + "Card").BorderBrush = Colour(done ? "Ok" : "Border");
        }

        async void Download()
        {
            List<Item> wanted = setup.Items.Where(Wanted).ToList();
            long total = wanted.Sum(i => i.Size);
            long needed = wanted.Sum(i => i.Size + i.Installed) + 200000000;
            long free = long.MaxValue;
            try { free = new DriveInfo(Path.GetPathRoot(setup.Home)).AvailableFreeSpace; }
            catch (ArgumentException) { }  // a network path: can't tell
            catch (IOException) { }
            if (free < needed)
            {
                Refresh("Not enough disk space: about " + Bytes(needed) + " is needed and "
                    + Bytes(free) + " is free.");
                return;
            }

            cancel = new CancellationTokenSource();
            CancellationToken token = cancel.Token;
            foreach (Item item in setup.Items)
            {
                item.Error = null;
                if (item.Tick != null) item.Tick.IsEnabled = false;
            }
            start.IsEnabled = false;
            download.Content = "Cancel";
            status.Foreground = Colour("Warn");
            long done = 0;
            string message = null;
            foreach (Item item in wanted)
            {
                Item current = item;
                long before = done;
                Mark(item, "Downloading", "Warn");
                status.Text = "Downloading " + item.Title;
                Action<double, string> progress = delegate(double fraction, string detail)
                {
                    Window.Dispatcher.BeginInvoke((Action)delegate
                    {
                        if (cancel == null || cancel.IsCancellationRequested) return;
                        bar.Value = (before + fraction * current.Size) / total;
                        status.Text = "Downloading " + current.Title + (detail == "" ? "" : ": " + detail);
                    });
                };
                try
                {
                    await Task.Run(delegate { setup.Install(current, progress, token); });
                    Mark(item, "Ready", "Ok");
                    item.State = State.Ready;
                    Count();
                }
                catch (OperationCanceledException)
                {
                    message = "Cancelled. Download again to carry on where it stopped.";
                    break;
                }
                catch (Exception e)
                {
                    item.Error = e.Message;
                    message = item.Title + " could not be downloaded. " + e.Message;
                    if (!item.IsModel) break;  // the next ones need it
                }
                done += item.Size;
            }
            cancel.Dispose();
            cancel = null;
            if (closing) Window.Close();
            else Refresh(message);
        }

        async void Start()
        {
            start.IsEnabled = download.IsEnabled = false;
            status.Foreground = Colour("Warn");
            status.Text = "Starting Keychain Generator. The first start can take a minute.";
            bar.Value = 1;
            string message = null;
            try
            {
                if (engine == null || engine.HasEnded) engine = setup.StartEngine();
                while (!engine.Ready && !engine.HasEnded) await Task.Delay(50);
                if (closed) return;
                if (engine.Ready)
                {
                    var app = new AppWindow(engine);
                    engine = null;  // the app ends it
                    leaving();
                    app.Window.Show();
                    Window.Close();
                    return;
                }
                engine = null;
                string output = File.Exists(setup.OutputLog) ? File.ReadAllText(setup.OutputLog).Trim() : "";
                message = "Keychain Generator stopped while starting. " + output.Split('\n').Last()
                    + "\nDetails: " + setup.OutputLog;
            }
            catch (Exception e)
            {
                message = "Keychain Generator could not start. " + e.Message;
            }
            Refresh(message);
        }
    }
}
