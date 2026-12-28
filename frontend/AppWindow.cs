// The app's window. It shows the state that the engine sends (backend/server.py)
// and sends back what the user does. Its look comes from App.xaml.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace KeychainGenerator
{
    /// <summary>What both windows need.</summary>
    static class Ui
    {
        [DllImport("dwmapi.dll")]
        static extern int DwmSetWindowAttribute(IntPtr window, int attribute, ref int value, int size);

        public static Window Load(string xaml)
        {
            var window = (Window)XamlReader.Load(new MemoryStream(Setup.Resource(xaml)));
            window.Icon = BitmapFrame.Create(new MemoryStream(Setup.Resource("icon.ico")),
                BitmapCreateOptions.None, BitmapCacheOption.OnLoad);
            window.SourceInitialized += delegate
            {
                int on = 1;  // DWMWA_USE_IMMERSIVE_DARK_MODE; older Windows ignores it
                DwmSetWindowAttribute(new WindowInteropHelper(window).Handle, 20, ref on, sizeof(int));
            };
            return window;
        }

        public static Brush Brush(object[] rgb)
        {
            return new SolidColorBrush(Color.FromRgb(
                Convert.ToByte(rgb[0]), Convert.ToByte(rgb[1]), Convert.ToByte(rgb[2])));
        }
    }

    sealed class AppWindow
    {
        public readonly Window Window;
        readonly Backend engine;
        readonly PictureView view;
        readonly TextBlock status;
        // the sliders make an undo step shortly after their last change
        readonly DispatcherTimer rest = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(300) };
        // the progress bar shows for everything that takes longer than this
        static readonly TimeSpan Patience = TimeSpan.FromMilliseconds(200);
        readonly DispatcherTimer watch = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(50) };
        DateTime? since;   // when the engine began to work on something
        // what shows with the advanced settings only
        static readonly string[] Extra = { "fill_holes", "DetailRow", "DetailNote", "CleanupRow", "RaisedRow",
            "TopEdgeRow", "BottomEdgeRow", "FilletRow" };
        readonly Dictionary<string, string> shownChoices = new Dictionary<string, string>();
        // the main buttons; the one that comes next is blue
        static readonly Dictionary<string, string> Steps = new Dictionary<string, string> {
            { "Load", "load" }, { "RemoveBackground", "remove_background" }, { "Crop", "crop" },
            { "Detect", "detect" }, { "Match", "match" }, { "Save", "save" } };
        Message state;
        string extensions = "";
        string tool = "none", shownPalette, folder;
        int step = -1;     // the step that comes next; its card is open
        bool showing;      // the widgets are being filled: nothing the user did
        int answered;      // the number of the last command that was answered
        int waitingFor;    // the number of a command whose answer has not come yet

        /// <summary>Asks for a file; tests replace these two.</summary>
        internal Func<string> AskOpen, AskSave;

        public AppWindow(Backend engine)
        {
            this.engine = engine;
            Window = Ui.Load("App.xaml");
            status = Find<TextBlock>("Status");
            view = Find<PictureView>("Picture");
            view.Send = engine.Send;
            view.Say = Say;
            view.ScaleBrush = ScaleBrush;
            AskOpen = OpenDialog;
            AskSave = SaveDialog;

            Click("Load", delegate { string path = AskOpen(); if (path != null) Offer(path); });
            Click("Undo", delegate { engine.Send("undo"); });
            Click("Redo", delegate { engine.Send("redo"); });
            Click("Cancel", delegate { Find<Button>("Cancel").IsEnabled = false; engine.Send("cancel"); });
            Click("RotateLeft", delegate { Do("rotate", "turns", 1); });
            Click("RotateRight", delegate { Do("rotate", "turns", -1); });
            Click("RemoveBackground", delegate { Do("remove_background"); });
            Click("Largest", delegate { Do("largest"); });
            Click("Crop", delegate { Busy(); Do("crop"); });
            Click("Detect", delegate { Do("detect"); });
            Click("Match", delegate { Do("match"); });
            Click("Save", delegate { string path = AskSave(); if (path != null) Do("save", "path", path); });
            foreach (var pair in Tools)
            {
                string name = pair.Value;
                Click(pair.Key, delegate { SetTool(tool == name ? "none" : name); });
            }
            Click("Flat", delegate { ShowPreview(false); });
            Click("Solid", delegate { ShowPreview(true); });
            Click("Advanced", delegate { ShowState(); });
            for (int i = 1; i <= 4; i++)
            {
                int number = i;
                Click("Head" + i, delegate { Open(number, Find<ToggleButton>("Head" + number).IsChecked == true); });
            }
            Find<Slider>("Layer").ValueChanged += delegate { ShowLayer(); };
            Find<Canvas>("PauseMarks").SizeChanged += delegate { MarkPauses(); };
            foreach (string name in new[] { "Wand", "Eraser" })
                Find<ToggleButton>(name).Content = ToolFace(name, false);
            FillDirections();
            foreach (string name in new[] { "top_edge", "bottom_edge" })
            {
                Find<ComboBox>(name).Items.Add(new ComboBoxItem { Content = "Fillet", Tag = "fillet" });
                Find<ComboBox>(name).Items.Add(new ComboBoxItem { Content = "Bevel", Tag = "bevel" });
            }

            foreach (FrameworkElement control in Settings()) Bind(control);
            foreach (HeaderedContentControl row in Children<HeaderedContentControl>(Window))
            {
                var control = row.Content as Control;
                if (control != null) AutomationProperties.SetName(control, (string)row.Header);
            }
            Slider size = Find<Slider>("BrushSize");
            size.ValueChanged += delegate { view.SetBrush(size.Value); };
            view.SetBrush(size.Value);
            var thin = Find<TextBlock>("ThinNote");
            thin.MouseEnter += delegate { view.PointOutThin(true); };
            thin.MouseLeave += delegate { view.PointOutThin(false); };
            rest.Tick += delegate { Commit(); };
            watch.Tick += delegate { ShowProgress(); };
            watch.Start();
            Explain();

            Window.PreviewKeyDown += delegate(object s, KeyEventArgs e) { e.Handled = OnKey(e); };
            Window.PreviewKeyUp += delegate(object s, KeyEventArgs e)
            {
                // alone, Alt would open the window menu
                if (e.Key == Key.System && tool != "none") e.Handled = true;
                ShowKeep();
            };
            Window.Activated += delegate { ShowKeep(); };
            Window.DragOver += delegate(object s, DragEventArgs e)
            {
                e.Effects = Dropped(e) != null ? DragDropEffects.Copy : DragDropEffects.None;
                e.Handled = true;
            };
            Window.Drop += delegate(object s, DragEventArgs e)
            {
                string path = Dropped(e);
                // after the drop has ended, so that Explorer does not wait
                if (path != null) Window.Dispatcher.BeginInvoke((Action)delegate { Offer(path); });
            };
            Window.Closed += delegate { rest.Stop(); watch.Stop(); engine.Stop(); };
            engine.Attach(Show, Ended);
        }

        /// <summary>Buttons that choose what the mouse does.</summary>
        static readonly Dictionary<string, string> Tools = new Dictionary<string, string>
        {
            { "Wand", "wand" }, { "Eraser", "eraser" }, { "Pick", "pick" }, { "MoveTab", "tab" },
        };

        /// <summary>The engine has answered everything and nothing is running.</summary>
        internal bool Idle
        {
            get { return state != null && answered >= engine.Sent && !state.Flag("busy") && !state.Flag("building") && !rest.IsEnabled; }
        }

        internal Message State { get { return state; } }

        // ---------- finding things ----------

        internal T Find<T>(string name) where T : class
        {
            return (T)Window.FindName(name);
        }

        void Click(string name, Action action)
        {
            Find<ButtonBase>(name).Click += delegate { action(); };
        }

        static IEnumerable<T> Children<T>(DependencyObject root) where T : DependencyObject
        {
            foreach (DependencyObject child in LogicalTreeHelper.GetChildren(root).OfType<DependencyObject>())
            {
                if (child is T) yield return (T)child;
                foreach (T deeper in Children<T>(child)) yield return deeper;
            }
        }

        /// <summary>The controls that are named like a setting.</summary>
        IEnumerable<FrameworkElement> Settings()
        {
            return new[] {
                "method", "threshold", "tolerance", "fill_holes", "height_mm", "width_mm",
                "height_auto", "width_auto", "detail", "detect_count", "cleanup_mm2", "thickness_mm", "raised_mm",
                "top_edge", "top_edge_mm", "bottom_edge", "bottom_edge_mm", "backing", "backing_mm", "backing_colour", "tab", "tab_width_mm", "tab_fillet_mm",
                "tab_hole_mm", "tab_angle", "tab_colour", "template",
            }.Select(Find<FrameworkElement>);
        }

        // ---------- what the user does ----------

        /// <summary>Runs an action of the engine. Another click before the answer is
        /// not a second action.</summary>
        void Do(string command, params object[] arguments)
        {
            if (state == null || answered < waitingFor) return;
            Commit();
            waitingFor = engine.Send(command, arguments);
        }

        static void Busy()
        {
            Mouse.OverrideCursor = Cursors.Wait;  // until the next state
        }

        /// <summary>Opens a picture, but asks first if there is one already.</summary>
        internal void Offer(string path)
        {
            if (state == null || state.Flag("busy")) return;
            if (!state.Flag("loaded")) { Load(path); return; }
            Ask("Replace the picture?", "You start again at step 1 with " + Path.GetFileName(path)
                + ". The printer, the size and the look of the keychain stay as they are.\n\n"
                + "Undo brings the picture that is open now back, with your work on it.",
                "Replace", (Action)delegate { Load(path); }, "Cancel", null);
        }

        void Load(string path)
        {
            if (state == null || state.Flag("busy")) return;
            Busy();
            Do("load", "path", path);
            view.ResetZoom();
        }

        void SetTool(string name)
        {
            Do("tool", "name", name);
            ShowTools();  // the button stays as it was until the engine answers
        }

        /// <summary>Reports the user's edits of a setting.</summary>
        void Bind(FrameworkElement control)
        {
            string name = control.Name;
            Action<object> change = delegate(object value)
            {
                if (!showing) engine.Send("change", "name", name, "value", value);
            };
            var number = control as NumberBox;
            var tick = control as CheckBox;
            var combo = control as ComboBox;
            var slider = control as Slider;
            if (number != null) number.Edited += delegate(double value) { change(value); };
            if (tick != null) tick.Click += delegate { change(tick.IsChecked == true); };
            if (combo != null)
            {
                combo.SelectionChanged += delegate
                {
                    if (combo.SelectedItem != null) change(((ComboBoxItem)combo.SelectedItem).Tag);
                };
                // choosing what is shown already is a choice too: it stays then
                combo.AddHandler(UIElement.PreviewMouseLeftButtonUpEvent, (MouseButtonEventHandler)
                    delegate(object s, MouseButtonEventArgs e)
                    {
                        var item = ItemsControl.ContainerFromElement(combo, (DependencyObject)e.OriginalSource) as ComboBoxItem;
                        if (item != null && item.IsSelected) change(item.Tag);
                    });
            }
            if (slider != null)
            {
                slider.ValueChanged += delegate
                {
                    if (showing) return;
                    ShowSliderLabels();
                    engine.Send("try", "name", name, "value", SliderValue(slider));
                    rest.Stop();
                    rest.Start();
                };
                slider.AddHandler(Thumb.DragCompletedEvent, (DragCompletedEventHandler)delegate { Commit(); });
            }
        }

        static object SliderValue(Slider slider)
        {
            double value = Math.Round(slider.Value);
            return Scale(slider.Name) == 1 ? (object)(int)value : value / Scale(slider.Name);
        }

        /// <summary>Steps of the slider for 1 of the setting.</summary>
        static int Scale(string slider)
        {
            return slider == "tolerance" ? 1 : 100;
        }

        bool Dragging(string slider)
        {
            return Find<Slider>(slider).IsMouseCaptureWithin;
        }

        /// <summary>A slider that has moved makes one undo step.</summary>
        internal void Commit()
        {
            if (!rest.IsEnabled || Dragging("threshold") || Dragging("tolerance") || Dragging("cleanup_mm2")) return;
            rest.Stop();
            engine.Send("commit");
        }

        void ScaleBrush(double notches)
        {
            Slider slider = Find<Slider>("BrushSize");
            double size = Math.Round(slider.Value * Math.Pow(1.15, notches));
            if (size == slider.Value) size += Math.Sign(notches);
            slider.Value = size;
        }

        bool OnKey(KeyEventArgs e)
        {
            ShowKeep();
            if (Find<Grid>("Box").Visibility == Visibility.Visible) return false;
            bool ctrl = (Keyboard.Modifiers & ModifierKeys.Control) != 0;
            bool shift = (Keyboard.Modifiers & ModifierKeys.Shift) != 0;
            if (ctrl) return (e.Key == Key.Z && Press(shift ? "Redo" : "Undo")) || (e.Key == Key.Y && Press("Redo"));
            if (e.Key == Key.System) return tool != "none" && (e.SystemKey == Key.LeftAlt || e.SystemKey == Key.RightAlt);
            if (Keyboard.FocusedElement is TextBox || Keyboard.Modifiers != ModifierKeys.None) return false;
            if (e.Key == Key.Escape && tool != "none") { SetTool("none"); return true; }
            if (e.Key == Key.W) return Press("Wand");
            if (e.Key == Key.E) return Press("Eraser");
            return false;
        }

        /// <summary>Clicks a button, if it is enabled.</summary>
        internal bool Press(string name)
        {
            var button = Find<ButtonBase>(name);
            if (button.IsEnabled) button.RaiseEvent(new RoutedEventArgs(ButtonBase.ClickEvent));
            return button.IsEnabled;
        }

        string Dropped(DragEventArgs e)
        {
            var files = e.Data.GetData(DataFormats.FileDrop) as string[];
            return files == null || files.Length == 0 || state == null || state.Flag("busy")
                || Find<Grid>("Box").IsVisible ? null : files[0];
        }

        string OpenDialog()
        {
            var dialog = new Microsoft.Win32.OpenFileDialog
            {
                Title = "Load Image", Filter = "Pictures|" + extensions + "|All files|*.*",
            };
            return dialog.ShowDialog(Window) == true ? dialog.FileName : null;
        }

        string SaveDialog()
        {
            var dialog = new Microsoft.Win32.SaveFileDialog
            {
                Title = "Save 3MF", Filter = "3MF project|*.3mf", DefaultExt = ".3mf",
                InitialDirectory = folder, FileName = state.Text("file"),
            };
            return dialog.ShowDialog(Window) == true ? dialog.FileName : null;
        }

        // ---------- the status bar ----------

        internal void Say(string text)
        {
            status.Text = text;
        }

        /// <summary>The engine is working: on a command, a job or the 3D preview.</summary>
        bool Working
        {
            get { return state == null || answered < engine.Sent || state.Flag("busy") || state.Flag("building"); }
        }

        void ShowProgress()
        {
            if (!Working) since = null;
            else if (since == null) since = DateTime.UtcNow;
            var bar = Find<ProgressBar>("Progress");
            bool show = since != null && DateTime.UtcNow - since.Value >= Patience;
            if (!show) bar.Value = 0;
            // how far it is, if the engine can tell
            Dictionary<string, object> job = state == null ? null : state.Map("job");
            bool known = job != null ? (bool)job["progress"] : state != null && state.Flag("building");
            bar.IsIndeterminate = show && !known;
            bar.Visibility = Shown(show);
        }

        // ---------- tooltips ----------

        /// <summary>The HelpText of a control is its tooltip, and that of its row.
        /// It also shows while the control is disabled.</summary>
        void Explain()
        {
            foreach (FrameworkElement control in Children<FrameworkElement>(Window).ToList())
            {
                string text = AutomationProperties.GetHelpText(control);
                if (string.IsNullOrEmpty(text)) continue;
                SetTip(control, text);
                var row = control.Parent as HeaderedContentControl;
                if (row != null) SetTip(row, text);
            }
            foreach (string name in new[] { "top_edge", "bottom_edge", "height_mm", "width_mm" })
            {
                var control = Find<FrameworkElement>(name);
                SetTip((FrameworkElement)((FrameworkElement)control.Parent).Parent, AutomationProperties.GetHelpText(control));
            }
        }

        static void SetTip(FrameworkElement control, string text)
        {
            control.ToolTip = text;
            ToolTipService.SetShowOnDisabled(control, true);
            ToolTipService.SetInitialShowDelay(control, 500);
            ToolTipService.SetShowDuration(control, 30000);
        }

        // ---------- what the engine says ----------

        void Show(Message message)
        {
            if (message.Fields.ContainsKey("n")) answered = message.Int("n");
            switch (message.Text("type"))
            {
                case "hello":
                    extensions = string.Join(";", message.List("extensions").Select(e => "*" + e));
                    break;
                case "state":
                    state = message;
                    if (answered >= waitingFor) Mouse.OverrideCursor = null;
                    ShowState();
                    break;
                case "picture":
                    view.SetLayer(message.Text("layer"), message.Int("w"), message.Int("h"), message.Pixels);
                    Find<TextBlock>("StartText").Visibility = Shown(!view.HasPicture);
                    break;
                case "patch":
                    view.Patch(message.Int("x"), message.Int("y"), message.Int("w"), message.Int("h"), message.Pixels);
                    break;
                case "hover":
                    view.OnShape(message.Int("w"), message.Int("h"), message.Pixels);
                    break;
                case "thin":
                    view.SetThin(message.Int("w"), message.Int("h"), message.Pixels);
                    break;
                case "model":
                    ShowModel(message);
                    break;
                case "say":
                    Say(message.Text("text"));
                    break;
                case "progress":
                    Find<ProgressBar>("Progress").Value = message.Int("value");
                    break;
                case "warn":
                    Mouse.OverrideCursor = null;
                    Ask(message.Text("title"), message.Text("text"), "OK", null);
                    break;
                case "loose":
                    AskLoose(message);
                    break;
            }
        }

        void Ended()
        {
            Mouse.OverrideCursor = null;
            Find<DockPanel>("Page").IsEnabled = false;
            Ask("Keychain Generator has stopped", "Something went wrong, and the app cannot go on. "
                + "Close it and start it again. Details are in the logs folder.", "Close", (Action)Window.Close);
        }

        void AskLoose(Message message)
        {
            int count = message.Int("count");
            string path = message.Text("path");
            string text = (count == 1 ? "1 part is" : count + " parts are")
                + " not connected to the keychain and will come off the print. The largest one is "
                + message.Number("largest").ToString("0.0", CultureInfo.InvariantCulture) + " mm\u00b2.\n\n"
                + "Remove them, or cancel and join them in step 1: hold Ctrl and paint with the Eraser.";
            Ask("Loose parts", text,
                "Remove and Save", (Action)delegate { Do("save", "path", path, "loose", "drop"); },
                "Save Anyway", (Action)delegate { Do("save", "path", path, "loose", "keep"); }, "Cancel", null);
        }

        /// <summary>A box over the page, with buttons: text, action, text, action...
        /// The first is the main one, Esc presses the last.</summary>
        void Ask(string title, string text, params object[] buttons)
        {
            Find<TextBlock>("BoxTitle").Text = title;
            Find<TextBlock>("BoxText").Text = text;
            var row = Find<StackPanel>("BoxButtons");
            row.Children.Clear();
            for (int i = 0; i < buttons.Length; i += 2)
            {
                var action = (Action)buttons[i + 1];
                var button = new Button { Content = buttons[i], MinWidth = 90, Margin = new Thickness(8, 0, 0, 0),
                    IsCancel = i == buttons.Length - 2,
                    Style = (Style)Window.FindResource(i == 0 ? "Primary" : "Button") };
                button.Click += delegate
                {
                    Find<Grid>("Box").Visibility = Visibility.Collapsed;
                    if (action != null) action();
                };
                row.Children.Add(button);
            }
            Find<Grid>("Box").Visibility = Visibility.Visible;
            row.UpdateLayout();
            row.Children[0].Focus();
        }

        // ---------- showing the state ----------

        static Visibility Shown(bool visible)
        {
            return visible ? Visibility.Visible : Visibility.Collapsed;
        }

        void Enable(bool on, params string[] names)
        {
            foreach (string name in names) Find<UIElement>(name).IsEnabled = on;
        }

        void ShowState()
        {
            bool idle = !state.Flag("busy");
            bool step1 = state.Flag("step1"), step2 = state.Flag("step2"), step3 = state.Flag("step3");
            Dictionary<string, object> settings = state.Map("settings");
            object[] palette = state.List("palette");
            folder = state.Text("folder");
            showing = true;
            try { ShowSettings(settings); }
            finally { showing = false; }
            ShowSliderLabels();
            ShowPalette(palette, step2, Convert.ToInt32(settings["toolheads"]));

            Enable(state.Flag("undo"), "Undo");
            Enable(state.Flag("redo"), "Redo");
            Enable(idle, "template", "Load", "method");
            Find<TextBlock>("PrinterNote").Text = state.Text("printer");
            foreach (var pair in Steps)
                Find<Button>(pair.Key).Style = (Style)Window.FindResource(pair.Value == state.Text("next") ? "Primary" : "Button");

            // step 1; each slider only works on a cut-out of its own method
            Enable(idle && state.Flag("threshold_works"), "threshold");
            Enable(idle && state.Flag("tolerance_works"), "tolerance");
            Enable(idle && state.Flag("fill_works"), "fill_holes");
            Enable(step1, "RotateLeft", "RotateRight", "RemoveBackground", "Largest", "Wand", "Eraser",
                "BrushSize", "detail", "Crop");
            bool autoHeight = (bool)settings["height_auto"], autoWidth = (bool)settings["width_auto"];
            Enable(step1 && !autoHeight, "height_mm", "width_auto");
            Enable(step1 && !autoWidth, "width_mm", "height_auto");
            string method = (string)settings["method"];
            Find<StackPanel>("ThresholdRow").Visibility = Shown(method != "flood-fill");
            Find<StackPanel>("ToleranceRow").Visibility = Shown(method == "flood-fill");
            Find<Button>("RemoveBackground").Content = method == "image-transparency" ? "Use Transparency" : "Remove Background";
            Note("ImageNote", string.Join("\n", state.List("notes")));
            Note("CutoutNote", state.Text("cutout"));
            Find<Button>("Largest").Visibility = Shown(state.Flag("loose"));
            Find<TextBlock>("DetailNote").Text = state.Text("detail");
            Note("SizeNote", state.Text("size_warning"));
            Note("ThinNote", state.Text("thin") == "" || state.Flag("solid") ? state.Text("thin")
                : state.Text("thin") + " Point here to see where.");

            // step 2
            Find<TextBlock>("Hint2").Visibility = Shown(!state.Flag("cropped"));
            Enable(step2, "detect_count", "cleanup_mm2", "Detect", "Pick");
            Enable(step2 && palette.Length > 0, "Match");

            // step 3; the options of the backing and the tab show while they are on
            Find<TextBlock>("Hint3").Visibility = Shown(!state.Flag("matched"));
            Enable(step3, "thickness_mm", "raised_mm", "top_edge", "top_edge_mm", "bottom_edge", "bottom_edge_mm",
                "backing", "BackingRows", "tab", "TabRows", "Solid");
            Find<UIElement>("RaisedRow").Visibility = Shown(state.List("places").Any(p => PauseOf(p) > 0));
            Note("PauseNote", state.Flag("matched") ? SwapPlan() : "");
            Find<StackPanel>("BackingRows").Visibility = Shown((bool)settings["backing"]);
            Find<StackPanel>("TabRows").Visibility = Shown((bool)settings["tab"]);
            Enable(step3 && palette.Length > 0 && settings["template"] != null, "Save");
            bool solid = state.Flag("solid");
            if (idle)
            {
                Find<ToggleButton>("Solid").IsChecked = solid;
                Find<ToggleButton>("Flat").IsChecked = !solid;
            }
            Find<UIElement>("SolidPanel").Visibility = Shown(solid);
            view.Visibility = Shown(!solid);
            var model = Find<ModelView>("Model");
            if (solid && !model.HasModel && state.Flag("building")) Find<TextBlock>("SolidNote").Text = "Building the 3D preview...";

            Find<TextBlock>("Hint4").Visibility = Shown(!state.Flag("saved"));
            ShowGuide(palette);

            Done(1, state.Flag("cropped"));
            Done(2, state.Flag("matched"));
            Done(3, state.Flag("saved"));

            // the step that comes next is open; the user can open and close any
            int next = state.Flag("saved") ? 4 : state.Flag("matched") ? 3 : state.Flag("cropped") ? 2 : 1;
            if (next != step)
            {
                step = next;
                for (int i = 1; i <= 4; i++) Open(i, i == step);
            }
            bool all = Find<ToggleButton>("Advanced").IsChecked == true;
            foreach (string name in Extra)
                if (!all || name != "RaisedRow") Find<UIElement>(name).Visibility = Shown(all);

            Dictionary<string, object> job = state.Map("job");
            ShowProgress();
            var cancel = Find<Button>("Cancel");
            if (job == null || cancel.Visibility != Visibility.Visible) cancel.IsEnabled = true;
            cancel.Visibility = Shown(job != null && (bool)job["cancel"]);

            tool = state.Text("tool");
            ShowTools();
            view.SetState(state);
        }

        void Open(int number, bool open)
        {
            Find<ToggleButton>("Head" + number).IsChecked = open;
            Find<UIElement>("Body" + number).Visibility = Shown(open);
        }

        void ShowPreview(bool solid)
        {
            Find<ToggleButton>("Solid").IsChecked = solid;
            Find<ToggleButton>("Flat").IsChecked = !solid;
            Do("solid", "on", solid);
        }

        void Note(string name, string text)
        {
            var note = Find<TextBlock>(name);
            note.Text = text;
            note.Visibility = Shown(text != "");
        }

        /// <summary>The card's badge, green with the border when the step is done.</summary>
        void Done(int step, bool done)
        {
            var badge = Find<TextBlock>("Badge" + step);
            badge.Text = done ? "Done" : "";
            badge.Foreground = (Brush)Window.FindResource("Ok");
            Find<Border>("Card" + step).BorderBrush = (Brush)Window.FindResource(done ? "Ok" : "Border");
        }

        void ShowSettings(Dictionary<string, object> settings)
        {
            object[] colours = state.List("colours");
            Choices("method", state.List("methods"), delegate(object c) { return ((object[])c)[0]; }, delegate(object c) { return ((object[])c)[1]; });
            Choices("template", state.List("templates"), delegate(object c) { return ((object[])c)[0]; }, delegate(object c) { return ((object[])c)[1]; });
            foreach (string name in new[] { "backing_colour", "tab_colour" })
            {
                int number = 0;
                Choices(name, colours, delegate(object c) { return ColourFace((object[])c, ++number); }, delegate(object c) { return c; });
            }
            Dictionary<string, object> limits = state.Map("limits");
            foreach (FrameworkElement control in Settings())
            {
                object value = settings[control.Name];
                if (control is NumberBox)
                {
                    var limit = (object[])limits[control.Name];
                    ((NumberBox)control).Show(Json.Number(value), Json.Number(limit[0]), Json.Number(limit[1]),
                        Convert.ToInt32(limit[2]));
                }
                else if (control is CheckBox) ((CheckBox)control).IsChecked = (bool)value;
                else if (control is ComboBox)
                {
                    string wanted = Json.Write(value);
                    var combo = (ComboBox)control;
                    combo.SelectedItem = combo.Items.Cast<ComboBoxItem>().FirstOrDefault(i => Json.Write(i.Tag) == wanted);
                }
                else if (control is Slider && !rest.IsEnabled && !Dragging(control.Name))  // not while it moves
                    ((Slider)control).Value = Math.Round(Json.Number(value) * Scale(control.Name));
            }
        }

        /// <summary>Fills a dropdown again if its choices have changed.</summary>
        void Choices(string name, object[] choices, Func<object, object> face, Func<object, object> value)
        {
            string now = Json.Write(choices), before;
            if (shownChoices.TryGetValue(name, out before) && before == now) return;
            shownChoices[name] = now;
            var combo = Find<ComboBox>(name);
            combo.Items.Clear();
            foreach (object choice in choices)
            {
                var item = new ComboBoxItem { Content = face(choice), Tag = value(choice) };
                combo.Items.Add(item);
            }
        }

        void FillDirections()
        {
            var combo = Find<ComboBox>("tab_angle");
            object[] all = { "Up", 0, "Down", 180, "Left", 270, "Right", 90, "Straight out", null };
            for (int i = 0; i < all.Length; i += 2) combo.Items.Add(new ComboBoxItem { Content = all[i], Tag = all[i + 1] });
        }

        UIElement Swatch(object[] colour)
        {
            return new Border { Width = 18, Height = 18, CornerRadius = new CornerRadius(4), Background = Ui.Brush(colour),
                BorderBrush = (Brush)Window.FindResource("Disabled"), BorderThickness = new Thickness(1) };
        }

        object ColourFace(object[] colour, int number)
        {
            var row = new StackPanel { Orientation = Orientation.Horizontal };
            row.Children.Add(Swatch(colour));
            row.Children.Add(new TextBlock { Text = "Colour " + number, Margin = new Thickness(8, 0, 0, 0) });
            return row;
        }

        void ShowSliderLabels()
        {
            Find<TextBlock>("ThresholdLabel").Text = "Confidence Threshold: "
                + (Find<Slider>("threshold").Value / 100).ToString("0.00", CultureInfo.InvariantCulture);
            double spot = Find<Slider>("cleanup_mm2").Value / 100;
            Find<TextBlock>("CleanupLabel").Text = spot == 0 ? "Clean up: off"
                : "Clean up spots under " + spot.ToString("0.00", CultureInfo.InvariantCulture) + " mm\u00b2";
            Find<TextBlock>("ToleranceLabel").Text = "Flood Fill Tolerance: " + Math.Round(Find<Slider>("tolerance").Value);
        }

        // ---------- the 3D preview ----------

        void ShowModel(Message message)
        {
            var model = Find<ModelView>("Model");
            var layer = Find<Slider>("Layer");
            bool all = !model.HasModel || layer.Value >= layer.Maximum;  // it shows the finished print
            model.SetModel(message);
            Find<TextBlock>("SolidNote").Text = message.Text("problem");
            layer.Maximum = Math.Max(1, model.Layers);
            if (all) layer.Value = layer.Maximum;
            layer.IsEnabled = model.HasModel;
            ShowLayer();
            MarkPauses();
        }

        void ShowLayer()
        {
            var model = Find<ModelView>("Model");
            int layer = (int)Math.Round(Find<Slider>("Layer").Value);
            model.CutAt(layer);
            string text = "Layer " + layer + " of " + model.Layers + " ("
                + model.TopOf(layer).ToString("0.00", CultureInfo.InvariantCulture) + " mm)";
            if (layer >= model.Layers && model.Pauses.Count > 0)
                text += ". The printer pauses before layer " + string.Join(", ", model.Pauses.Select(p => p.Key));
            foreach (var pause in model.Pauses.Where(p => p.Key == layer))
                text = "Layer " + layer + ": the printer pauses first. Put " + Swaps(pause.Value.Cast<object[]>());
            Find<TextBlock>("LayerText").Text = model.HasModel ? text : "";
        }

        /// <summary>A mark on the slider at every pause: where its layer starts, which is
        /// halfway from the one before, so the new colour shows once the dot has passed it.</summary>
        void MarkPauses()
        {
            const double Thumb = 14;
            var marks = Find<Canvas>("PauseMarks");
            var model = Find<ModelView>("Model");
            marks.Children.Clear();
            foreach (var pause in model.Pauses)
            {
                var mark = new Border { Width = 3, Height = 18, Background = (Brush)Window.FindResource("Warn") };
                double along = (pause.Key - 1.5) / Math.Max(1, model.Layers - 1);
                Canvas.SetLeft(mark, Thumb / 2 + along * (marks.ActualWidth - Thumb) - mark.Width / 2);
                Canvas.SetTop(mark, 1);
                marks.Children.Add(mark);
            }
        }

        /// <summary>"colour 5 in toolhead 1, ..." from (toolhead, colour) pairs.</summary>
        static string Swaps(IEnumerable<object[]> pairs)
        {
            return string.Join(", ", pairs.Select(p => "colour " + (Convert.ToInt32(p[1]) + 1)
                + " in toolhead " + (Convert.ToInt32(p[0]) + 1)));
        }

        /// <summary>The pause at which a colour goes in: 0 is the start, -1 never.</summary>
        static int PauseOf(object place)
        {
            return place == null ? -1 : Convert.ToInt32(((object[])place)[0]);
        }

        /// <summary>What the user has to do at each pause.</summary>
        string SwapPlan()
        {
            var lines = state.List("places").Cast<object[]>()
                .Select((p, i) => new { Pause = PauseOf(p), Pair = p == null ? null : new[] { p[1], i } })
                .Where(p => p.Pause > 0).GroupBy(p => p.Pause)
                .Select(g => "Pause " + g.Key + ": put " + Swaps(g.Select(p => p.Pair))).ToArray();
            return lines.Length == 0 ? "" : "The printer stops for you to change filament.\n" + string.Join("\n", lines);
        }

        /// <summary>One row per colour: its number, a swatch, arrows, a cross and its place.</summary>
        void ShowPalette(object[] palette, bool open, int toolheads)
        {
            object[] places = state.List("places");
            int raised = places.Count(p => PauseOf(p) > 0), pauses = places.Select(PauseOf).DefaultIfEmpty(0).Max();
            var title = Find<TextBlock>("PaletteTitle");
            title.Text = "Palette (" + palette.Length + "/" + toolheads + ")" + (raised == 0 ? ""
                : ": " + raised + (raised == 1 ? " is" : " are") + " raised and printed after "
                    + (pauses == 1 ? "a pause" : pauses + " pauses"));
            title.Foreground = (Brush)Window.FindResource(raised > 0 ? "Warn" : "Text");
            string now = Json.Write(palette) + Json.Write(places) + open;
            if (now == shownPalette) return;
            shownPalette = now;
            var list = Find<StackPanel>("Palette");
            list.Children.Clear();
            if (palette.Length == 0)
                list.Children.Add(new TextBlock { Text = "No colours yet", Foreground = (Brush)Window.FindResource("Muted") });
            for (int i = 0; i < palette.Length; i++)
            {
                int index = i;
                var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 2, 0, 0) };
                row.Children.Add(new TextBlock { Text = (i + 1) + ".", Width = 24, VerticalAlignment = VerticalAlignment.Center });
                row.Children.Add(Swatch((object[])palette[i]));
                row.Children.Add(RowButton("\u25b2", "Move colour " + (i + 1) + " up. The colours beyond the number of toolheads are raised",
                    open && i > 0, delegate { Do("move_colour", "index", index, "delta", -1); }));
                row.Children.Add(RowButton("\u25bc", "Move colour " + (i + 1) + " down. The colours beyond the number of toolheads are raised",
                    open && i < palette.Length - 1, delegate { Do("move_colour", "index", index, "delta", 1); }));
                row.Children.Add(RowButton("\u2715", "Remove colour " + (i + 1) + " from the palette",
                    open, delegate { Do("remove_colour", "index", index); }));
                int pause = PauseOf(places[i]);
                string where = pause < 0 ? "Too small to print" : "Toolhead " + (Convert.ToInt32(((object[])places[i])[1]) + 1)
                    + (pause == 0 ? "" : ", pause " + pause);
                row.Children.Add(new TextBlock { Text = where, Margin = new Thickness(10, 0, 0, 0),
                    VerticalAlignment = VerticalAlignment.Center, Foreground = (Brush)Window.FindResource(pause > 0 ? "Warn" : "Muted") });
                list.Children.Add(row);
            }
        }

        /// <summary>What to load: a box per toolhead with its colour, at the start and
        /// again after each pause. What changes there has a yellow frame.</summary>
        void ShowGuide(object[] palette)
        {
            const int Widest = 6;  // boxes beside each other
            var body = Find<StackPanel>("Body4");
            body.Children.Clear();
            object[] before = null;
            foreach (object[] load in state.List("guide"))
            {
                int layer = Convert.ToInt32(load[0]);
                var slots = (object[])load[1];
                body.Children.Add(new TextBlock { Text = layer == 0 ? "Start" : "Layer " + layer, Margin = new Thickness(0, 12, 0, 4) });
                var row = new UniformGrid { Columns = Math.Min(slots.Length, Widest), Margin = new Thickness(-3, 0, -3, 0) };
                for (int i = 0; i < slots.Length; i++)
                {
                    var colour = slots[i] == null ? null : (object[])palette[Convert.ToInt32(slots[i])];
                    bool swap = before != null && !object.Equals(slots[i], before[i]);
                    row.Children.Add(FilamentBox(i + 1, colour, swap));
                }
                body.Children.Add(row);
                before = slots;
            }
        }

        UIElement FilamentBox(int toolhead, object[] colour, bool swap)
        {
            double light = colour == null ? 0 : 0.299 * Json.Number(colour[0]) + 0.587 * Json.Number(colour[1]) + 0.114 * Json.Number(colour[2]);
            var number = new TextBlock { Text = toolhead.ToString(), FontWeight = FontWeights.SemiBold,
                HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Center,
                Foreground = colour == null ? (Brush)Window.FindResource("Disabled") : light > 140 ? Brushes.Black : Brushes.White };
            var box = new Border { Height = 48, CornerRadius = new CornerRadius(5), Child = number,
                Background = colour == null ? Brushes.Transparent : Ui.Brush(colour),
                BorderBrush = (Brush)Window.FindResource("Disabled"), BorderThickness = new Thickness(1) };
            // the frame keeps its room, so that all boxes have the same size
            var frame = new Border { Child = box, Padding = new Thickness(2), Margin = new Thickness(1), CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(2), BorderBrush = swap ? (Brush)Window.FindResource("Warn") : Brushes.Transparent };
            string text = "Toolhead " + toolhead + (colour == null ? ": nothing to load" : swap ? ": change to this colour" : "");
            AutomationProperties.SetName(frame, text);
            SetTip(frame, text);
            return frame;
        }

        Button RowButton(string text, string about, bool enabled, Action action)
        {
            var button = new Button { Content = text, IsEnabled = enabled, Margin = new Thickness(4, 0, 0, 0),
                Style = (Style)Window.FindResource("Flat") };
            AutomationProperties.SetName(button, about.Split('.')[0]);
            AutomationProperties.SetHelpText(button, about);
            SetTip(button, about);
            button.Click += delegate { action(); };
            return button;
        }

        // ---------- the tools ----------

        void ShowTools()
        {
            foreach (var pair in Tools) Find<ToggleButton>(pair.Key).IsChecked = pair.Value == tool;
        }

        /// <summary>Ctrl or Alt went down or up: the tools add back instead of erasing.</summary>
        internal void ShowKeep()
        {
            bool before = view.Keeps;
            view.KeysChanged();
            if (view.Keeps == before) return;
            foreach (string name in new[] { "Wand", "Eraser" })
                Find<ToggleButton>(name).Content = ToolFace(name, view.Keeps);
        }

        /// <summary>The icon with its minus or plus, and the name.</summary>
        UIElement ToolFace(string name, bool keep)
        {
            var picture = new DrawingGroup();
            using (DrawingContext context = picture.Open())
            {
                context.DrawRectangle(Brushes.Transparent, null, new Rect(0, 0, 24, 24));
                var pen = new Pen((Brush)Window.FindResource("Text"), 1.7) { StartLineCap = PenLineCap.Round,
                    EndLineCap = PenLineCap.Round, LineJoin = PenLineJoin.Round };
                context.DrawGeometry(null, pen, (Geometry)Window.FindResource(name + "Icon"));
                Pointer.DrawBadge(context, Window, new Point(18.6, 18.6), 4.4, keep);
            }
            var row = new StackPanel { Orientation = Orientation.Horizontal };
            var icon = new Image { Source = new DrawingImage(picture), Width = 26, Height = 26 };
            icon.Opacity = Find<UIElement>(name).IsEnabled ? 1 : 0.4;
            icon.IsEnabledChanged += delegate { icon.Opacity = icon.IsEnabled ? 1 : 0.4; };
            row.Children.Add(icon);
            row.Children.Add(new TextBlock { Text = name == "Wand" ? "Magic Wand" : name,
                Margin = new Thickness(8, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center });
            return row;
        }
    }
}
