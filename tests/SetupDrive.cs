// Runs the real setup page outside the screen and works it from a script:
//   KeychainGenerator.exe <home> <script.json> <results.json>
// The script is a list of steps, each a list: a name and its arguments.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Documents;

namespace KeychainGenerator
{
    static class SetupDrive
    {
        static Setup setup;
        static SetupPage page;
        static readonly List<object> results = new List<object>();

        [STAThread]
        static int Main(string[] a)
        {
            var application = new Application();
            application.DispatcherUnhandledException += (s, e) => { Finish(a[2], e.Exception.ToString()); Environment.Exit(1); };
            // what Program.Main does, without its message boxes
            setup = new Setup(a[0]);
            List<string> foreign = setup.ForeignFolders();
            if (foreign.Count > 0)
            {
                Finish(a[2], "foreign: " + string.Join(" ", foreign));
                return 1;
            }
            setup.UnpackApp();
            page = new SetupPage(setup, HideApp);
            Hide(page.Window);
            var steps = (object[])Json.Read(File.ReadAllText(a[1]));
            page.Window.ContentRendered += async delegate
            {
                string error = null;
                try { foreach (object[] step in steps) await Run(step); }
                catch (Exception e) { error = e.ToString(); }
                Finish(a[2], error);
                foreach (Window w in application.Windows.Cast<Window>().ToList()) w.Close();
            };
            application.Run(page.Window);
            return 0;
        }

        static void Finish(string path, string error)
        {
            File.WriteAllText(path, Json.Write(new Dictionary<string, object> { { "error", error }, { "results", results } }));
        }

        static void Hide(Window w)
        {
            w.WindowState = WindowState.Normal;
            w.WindowStartupLocation = WindowStartupLocation.Manual;
            w.Left = -20000; w.Top = 0;
            w.ShowActivated = false; w.ShowInTaskbar = false;
        }

        static Window App()
        {
            return Application.Current.Windows.Cast<Window>().FirstOrDefault(w => w != page.Window);
        }

        // the page calls this when the app's window is made, but not yet shown
        static void HideApp() { Hide(App()); }

        static T Find<T>(string name) { return (T)page.Window.FindName(name); }

        static async Task Until(string what, Func<bool> done)
        {
            DateTime limit = DateTime.Now.AddSeconds(60);
            while (!done())
            {
                if (DateTime.Now > limit) throw new TimeoutException(what + "; status: " + Find<TextBlock>("Status").Text);
                await Task.Delay(20);
            }
        }

        static void Press(string name)
        {
            var button = Find<Button>(name);
            if (!button.IsEnabled) throw new InvalidOperationException(name + " is disabled");
            button.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
        }

        static bool Loaded()
        {
            var engine = (Backend)typeof(SetupPage).GetField("engine", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(page);
            return engine != null && engine.Ready;
        }

        static async Task Run(object[] s)
        {
            switch ((string)s[0])
            {
                case "tick":
                    CheckBox box = setup.Items.First(i => i.Id == (string)s[1]).Tick;
                    box.IsChecked = (bool)s[2];
                    box.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
                    break;
                case "download":
                    Press("Download");
                    await Until("downloading", () => (string)Find<Button>("Download").Content != "Cancel");
                    break;
                case "cancel":  // once part of this file is there
                    Press("Download");
                    await Until("part of a file", () => File.Exists((string)s[1]) && new FileInfo((string)s[1]).Length > 0);
                    Press("Download");
                    await Until("cancelling", () => (string)Find<Button>("Download").Content != "Cancel");
                    break;
                case "loaded": await Until("the app loads behind the page", Loaded); break;
                case "start":  // ends with the app's window, or back on the page
                    Press("Start");
                    await Until("starting", () => (App() != null && App().IsVisible) || Find<Button>("Start").IsEnabled);
                    if (App() != null)
                        await Until("the app's window", () => ((TextBlock)App().FindName("PrinterNote")).Text != "");
                    break;
                case "dump": Dump((string)s[1]); break;
                default: throw new ArgumentException((string)s[0]);
            }
        }

        static void Dump(string name)
        {
            var items = new Dictionary<string, object>();
            var rows = Find<StackPanel>("Dependencies").Children.Cast<Grid>().Concat(Find<StackPanel>("Models").Children.Cast<Grid>()).ToList();
            for (int i = 0; i < rows.Count; i++)
            {
                // open the box with the row's own link, and read what it lists
                ((Hyperlink)((TextBlock)rows[i].Children[2]).Inlines.FirstInline).DoClick();
                bool open = Find<Grid>("LicenseBox").Visibility == Visibility.Visible;
                string[] links = Find<StackPanel>("Licenses").Children.Cast<Border>()
                    .SelectMany(b => ((StackPanel)((Grid)b.Child).Children[1]).Children.Cast<TextBlock>())
                    .Select(t => (string)t.ToolTip).ToArray();
                Press("CloseLicenses");
                items[setup.Items[i].Id] = new Dictionary<string, object> {
                    { "status", setup.Items[i].Status.Text }, { "licences", open ? links : null } };
            }
            results.Add(new Dictionary<string, object> {
                { "name", name }, { "items", items }, { "status", Find<TextBlock>("Status").Text },
                { "start", Find<Button>("Start").IsEnabled }, { "loaded", Loaded() },
                { "app", App() == null ? null : ((TextBlock)App().FindName("PrinterNote")).Text } });
        }
    }
}
