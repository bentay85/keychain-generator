// Runs the app's real window outside the screen and works it from a script:
//   KeychainGenerator.exe <python> <source> <home> <script.json> <results.json>
// The script is a list of steps, each a list: a name and its arguments.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace KeychainGenerator
{
    static class Drive
    {
        static AppWindow app;
        static Backend engine;
        static PictureView view;
        static bool keep;
        static int bars;  // how often the progress bar came up
        static readonly List<object> results = new List<object>();
        static readonly List<string> said = new List<string>();

        [STAThread]
        static int Main(string[] a)
        {
            var application = new Application();
            application.DispatcherUnhandledException += (s, e) => { Finish(a[4], e.Exception.ToString()); Environment.Exit(1); };
            engine = new Backend(Setup.Engine(a[0], a[1], a[2], ""));
            app = new AppWindow(engine);
            Window w = app.Window;
            w.WindowState = WindowState.Normal;
            w.WindowStartupLocation = WindowStartupLocation.Manual;
            w.Left = -20000; w.Top = 0; w.Width = 1700; w.Height = 950;
            w.ShowActivated = false; w.ShowInTaskbar = false;
            view = app.Find<PictureView>("Picture");
            view.KeepHeld = () => keep;
            app.Find<ProgressBar>("Progress").IsVisibleChanged += (s, e) => { if ((bool)e.NewValue) bars++; };
            var steps = (object[])Json.Read(File.ReadAllText(a[3]));
            w.ContentRendered += async delegate
            {
                string error = null;
                try { await Settle(); foreach (object[] step in steps) await Run(step); }
                catch (Exception e) { error = e.ToString(); }
                Finish(a[4], error);
                w.Close();
            };
            application.Run(w);
            return 0;
        }

        static void Finish(string path, string error)
        {
            File.WriteAllText(path, Json.Write(new Dictionary<string, object> { { "error", error }, { "results", results } }));
        }

        static async Task Settle()
        {
            DateTime limit = DateTime.Now.AddSeconds(45);
            while (!app.Idle)
            {
                if (DateTime.Now > limit) throw new TimeoutException("not idle");
                await Task.Delay(10);
            }
            await app.Window.Dispatcher.InvokeAsync(() => { }, DispatcherPriority.ApplicationIdle);
        }

        static Point At(object x, object y)
        {
            Rect r = view.ImageArea;
            return new Point(r.X + Json.Number(x) * r.Width, r.Y + Json.Number(y) * r.Height);
        }

        static async Task Run(object[] s)
        {
            bool wait = true;
            switch ((string)s[0])
            {
                case "load": app.AskOpen = () => (string)s[1]; app.Press("Load"); break;
                case "point": app.Find<UIElement>((string)s[1]).RaiseEvent(new MouseEventArgs(Mouse.PrimaryDevice, 0)
                    { RoutedEvent = (bool)s[2] ? Mouse.MouseEnterEvent : Mouse.MouseLeaveEvent }); break;
                case "widen":
                    var splitter = app.Find<GridSplitter>("Splitter");
                    splitter.RaiseEvent(new DragStartedEventArgs(0, 0));
                    splitter.RaiseEvent(new DragDeltaEventArgs(Json.Number(s[1]), 0));
                    splitter.RaiseEvent(new DragCompletedEventArgs(Json.Number(s[1]), 0, false));
                    break;
                case "drop": app.Offer((string)s[1]); break;
                case "save": app.AskSave = () => (string)s[1]; app.Press("Save"); break;
                case "press":
                    var toggle = app.Find<object>((string)s[1]) as ToggleButton;
                    if (toggle != null && toggle.IsEnabled) toggle.IsChecked = !toggle.IsChecked;
                    if (!app.Press((string)s[1])) throw new InvalidOperationException(s[1] + " is disabled");
                    break;
                case "start": app.Press((string)s[1]); wait = false; break;
                case "number": app.Find<NumberBox>((string)s[1]).Set(Json.Number(s[2])); break;
                case "type":
                    var text = (TextBox)app.Find<NumberBox>((string)s[1]).Template.FindName("PART_Text", app.Find<NumberBox>((string)s[1]));
                    text.Text = (string)s[2];
                    text.RaiseEvent(new KeyboardFocusChangedEventArgs(Keyboard.PrimaryDevice, 0, text, null) { RoutedEvent = Keyboard.LostKeyboardFocusEvent });
                    break;
                case "combo": app.Find<ComboBox>((string)s[1]).SelectedIndex = Convert.ToInt32(s[2]); break;
                case "tick":
                    var box = app.Find<CheckBox>((string)s[1]);
                    box.IsChecked = (bool)s[2];
                    box.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
                    break;
                case "slider": app.Find<Slider>((string)s[1]).Value = Json.Number(s[2]); wait = s.Length < 4; break;
                case "turn": app.Find<ModelView>("Model").Drag(new Vector(Json.Number(s[1]), Json.Number(s[2])), s.Length > 3); break;
                case "zoom": app.Find<ModelView>("Model").Zoom(Json.Number(s[1])); break;
                case "keep": keep = (bool)s[1]; app.ShowKeep(); break;
                case "down": view.Down(At(s[1], s[2]), s.Length > 3 ? MouseButton.Right : MouseButton.Left); break;
                case "move": view.Move(At(s[1], s[2])); break;
                case "up": view.Up(At(s[1], s[2])); break;
                case "leave": view.Leave(); break;
                case "wheel": view.Wheel(At(s[1], s[2]), Convert.ToInt32(s[3])); break;
                case "palette":
                    var row = (StackPanel)app.Find<StackPanel>("Palette").Children[Convert.ToInt32(s[1])];
                    row.Children[2 + Convert.ToInt32(s[2])].RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
                    break;
                case "answer":
                    app.Find<StackPanel>("BoxButtons").Children[Convert.ToInt32(s[1])].RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
                    break;
                case "cancel": wait = true; app.Press("Cancel"); break;
                case "pause": await Task.Delay(Convert.ToInt32(s[1])); break;
                case "size": app.Window.Width = Json.Number(s[1]); app.Window.Height = Json.Number(s[2]); break;
                case "scroll":
                    app.Find<Border>((string)s[1]).BringIntoView(); break;
                case "shot":
                    await Settle();
                    if (s.Length > 2) app.Say((string)s[2]);
                    await app.Window.Dispatcher.InvokeAsync(() => { }, DispatcherPriority.ApplicationIdle);
                    var root = (FrameworkElement)app.Window.Content;
                    var visual = new DrawingVisual();
                    using (var dc = visual.RenderOpen())
                    {
                        var r = new Rect(0, 0, root.ActualWidth, root.ActualHeight);
                        dc.DrawRectangle(app.Window.Background, null, r);
                        dc.DrawRectangle(new VisualBrush(root) { Stretch = Stretch.None }, null, r);
                    }
                    var target = new RenderTargetBitmap((int)root.ActualWidth, (int)root.ActualHeight, 96, 96, PixelFormats.Pbgra32);
                    target.Render(visual);
                    var png = new PngBitmapEncoder();
                    png.Frames.Add(BitmapFrame.Create(target));
                    using (var f = File.Create((string)s[1])) png.Save(f);
                    break;
                case "pointer":  // the eraser's pointer at a size and screen scale
                    var made = Pointer.Make(app.Window, null, Json.Number(s[2]), false, Json.Number(s[3]));
                    var handle = (System.Runtime.InteropServices.SafeHandle)typeof(Cursor).GetProperty("Handle",
                        System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance).GetValue(made, null);
                    var icon = System.Windows.Interop.Imaging.CreateBitmapSourceFromHIcon(
                        handle.DangerousGetHandle(), Int32Rect.Empty, BitmapSizeOptions.FromEmptyOptions());
                    var file = new PngBitmapEncoder();
                    file.Frames.Add(BitmapFrame.Create(icon));
                    using (var f = File.Create((string)s[1])) file.Save(f);
                    break;
                case "dump": await Settle(); Dump((string)s[1]); break;
                default: throw new ArgumentException((string)s[0]);
            }
            if (wait) await Settle();
        }

        static void Dump(string name)
        {
            var on = new List<string>();
            var seen = new List<string>();
            var ticked = new List<string>();
            var blue = new List<string>();
            var values = new Dictionary<string, object>();
            foreach (string n in new[] { "method", "threshold", "tolerance", "fill_holes", "cleanup_mm2", "height_mm", "width_mm",
                "height_auto", "width_auto", "detail", "detect_count", "thickness_mm", "raised_mm",
                "top_edge", "top_edge_mm", "bottom_edge", "bottom_edge_mm", "backing",
                "backing_mm", "backing_colour", "tab", "tab_width_mm", "tab_fillet_mm", "tab_hole_mm", "tab_angle", "tab_colour",
                "template", "Undo", "Redo", "Load", "RotateLeft", "RotateRight", "RemoveBackground", "Largest", "Wand", "Eraser",
                "BrushSize", "Crop", "Detect", "Pick", "Match", "MoveTab", "Solid", "Layer", "Model", "RaisedRow", "PauseNote", "Save", "Cancel", "Hint2", "Hint3",
                "Flat", "Advanced", "Head1", "Head2", "Head3", "Body1", "Body2", "Body3", "Body4", "DetailRow", "CleanupRow", "TopEdgeRow", "Progress" })
            {
                var c = app.Find<FrameworkElement>(n);
                if (c.IsEnabled) on.Add(n);
                if (c.IsVisible) seen.Add(n);
                if (c is Button && c.Style == app.Window.FindResource("Primary")) blue.Add(n);
                var t = c as ToggleButton;
                if (t != null && t.IsChecked == true) ticked.Add(n);
                if (c is NumberBox) values[n] = ((NumberBox)c).Value;
                if (c is Slider) values[n] = ((Slider)c).Value;
                var combo = c as ComboBox;
                if (combo != null) values[n] = new object[] { combo.Items.Count, combo.SelectedIndex };
            }
            var origin = view.TranslatePoint(new Point(), (UIElement)app.Window.Content);
            var untold = Below<FrameworkElement>(app.Window).Where(c => c.Name != "" && (c is ButtonBase || c is NumberBox || c is ComboBox || c is Slider)
                && (c.ToolTip == null || !ToolTipService.GetShowOnDisabled(c))).Select(c => c.Name).ToArray();
            bool asking = app.Find<Grid>("Box").IsVisible;
            results.Add(new Dictionary<string, object> {
                { "name", name }, { "state", app.State.Fields }, { "status", app.Find<TextBlock>("Status").Text },
                { "enabled", on }, { "visible", seen }, { "checked", ticked }, { "blue", blue }, { "values", values },
                { "palette_title", app.Find<TextBlock>("PaletteTitle").Text }, { "rows", app.Find<StackPanel>("Palette").Children.Count },
                { "note", app.Find<TextBlock>("ThinNote").Text }, { "guide", app.Find<StackPanel>("Body4").Children.Cast<object>().Select(c => c is TextBlock ? (object)((TextBlock)c).Text
                    : ((Panel)c).Children.Cast<Border>().Select(f => (f.BorderBrush == Brushes.Transparent ? "" : "*") + ((Border)f.Child).Background).ToArray()).ToArray() },
                { "card", app.Find<Border>("Card1").ActualWidth },
                { "marks", app.Find<Canvas>("PauseMarks").Children.Cast<FrameworkElement>().Select(m => (Canvas.GetLeft(m) + m.Width / 2 - 7) / (app.Find<Canvas>("PauseMarks").ActualWidth - 14)).ToArray() }, { "printer", app.Find<TextBlock>("PrinterNote").Text }, { "thin", view.HasThin },
                { "origin", new[] { origin.X, origin.Y } }, { "untold", untold }, { "bars", bars },
                { "layer_text", app.Find<TextBlock>("LayerText").Text }, { "pauses", app.Find<TextBlock>("PauseNote").Text },
                { "pose", app.Find<ModelView>("Model").Pose }, { "highlight", view.HasHighlight }, { "area", new[] { view.ImageArea.X, view.ImageArea.Y, view.ImageArea.Width, view.ImageArea.Height } },
                { "picture", view.LayerHash("picture") }, { "under", view.LayerHash("under") },
                { "box", asking ? app.Find<TextBlock>("BoxTitle").Text + ": " + app.Find<TextBlock>("BoxText").Text : null } });
        }

        static IEnumerable<T> Below<T>(DependencyObject root) where T : DependencyObject
        {
            foreach (DependencyObject child in LogicalTreeHelper.GetChildren(root).OfType<DependencyObject>())
            {
                if (child is T) yield return (T)child;
                foreach (T deeper in Below<T>(child)) yield return deeper;
            }
        }

        // The pixels that the window holds, as a hash of width x height x RGBA
        static string LayerHash(this PictureView v, string layer)
        {
            var layers = (Dictionary<string, WriteableBitmap>)typeof(PictureView).GetField("layers",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance).GetValue(v);
            WriteableBitmap b;
            if (!layers.TryGetValue(layer, out b)) return null;
            var bytes = new byte[b.PixelWidth * b.PixelHeight * 4];
            b.CopyPixels(bytes, b.PixelWidth * 4, 0);
            for (int i = 0; i < bytes.Length; i += 4) { byte t = bytes[i]; bytes[i] = bytes[i + 2]; bytes[i + 2] = t; }
            using (var sha = System.Security.Cryptography.SHA256.Create())
                return Setup.Hex(sha.ComputeHash(bytes)).Substring(0, 16);
        }
    }
}
