// The picture in the middle of the window: drawing, zoom, and the tools that
// work on it with the mouse. What the tools do is decided by the engine
// (backend/engine.py); positions are sent as fractions of the picture.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32.SafeHandles;

namespace KeychainGenerator
{
    public sealed class PictureView : FrameworkElement
    {
        const double DragDistance = 6;  // a shorter mouse move is a click, not a box

        readonly Dictionary<string, WriteableBitmap> layers = new Dictionary<string, WriteableBitmap>();
        double widthMm = 1, heightMm = 1, marginMm;
        Geometry tab, hole;  // in mm
        Brush tabBrush;

        double zoom = 1;
        Vector pan;
        double scale = 1;    // pixels per mm
        Rect image;          // where the picture is

        string tool = "none";
        bool idle, keep;
        double brush = 28;
        Point mouse;
        bool inside;         // the mouse is over the picture area
        bool panning, painting, movingTab;
        Point? selectFrom;
        Rect? band;          // the box being dragged with the wand

        byte[] shape;        // what the wand would take, one byte per pixel
        int shapeWidth, shapeHeight;
        ImageSource highlight;
        ImageSource thin;    // rings around the details that are too thin
        bool pointOut;       // the mouse is on the warning about them
        bool asked;          // waiting for the shape under the mouse
        bool askAgain;
        string cursorName;

        /// <summary>Sends a command to the engine.</summary>
        internal Func<string, object[], int> Send;
        /// <summary>Shows a text in the status bar.</summary>
        internal Action<string> Say;
        /// <summary>The wheel with Ctrl changes the brush size.</summary>
        internal Action<double> ScaleBrush;
        /// <summary>Whether Ctrl or Alt is down: the tools add back.</summary>
        internal Func<bool> KeepHeld = delegate
        {
            return (Keyboard.Modifiers & (ModifierKeys.Control | ModifierKeys.Alt)) != 0;
        };

        public PictureView()
        {
            Focusable = true;  // a click on it ends typing in a number box
            FocusVisualStyle = null;
            KeyboardNavigation.SetIsTabStop(this, false);
        }

        internal bool HasPicture { get { return layers.ContainsKey("picture"); } }
        internal Rect ImageArea { get { return image; } }
        internal bool HasHighlight { get { return highlight != null; } }

        // ---------- what to show ----------

        internal void SetLayer(string name, int w, int h, byte[] pixels)
        {
            if (w == 0) layers.Remove(name);
            else
            {
                WriteableBitmap bitmap;
                if (!layers.TryGetValue(name, out bitmap) || bitmap.PixelWidth != w || bitmap.PixelHeight != h)
                    layers[name] = bitmap = new WriteableBitmap(w, h, 96, 96, PixelFormats.Bgra32, null);
                bitmap.WritePixels(new Int32Rect(0, 0, w, h), pixels, w * 4, 0);
            }
            if (name == "picture") ShowShape(0, 0, null);
            InvalidateVisual();
        }

        internal void SetThin(int w, int h, byte[] cells)
        {
            thin = w == 0 ? null : Tint(w, h, cells, "Bad");
            InvalidateVisual();
        }

        internal void PointOutThin(bool on)
        {
            pointOut = on;
            InvalidateVisual();
        }

        ImageSource Tint(int w, int h, byte[] cells, string brushName)
        {
            Color colour = ((SolidColorBrush)FindResource(brushName)).Color;
            var colours = new BitmapPalette(new[] { Color.FromArgb(0, colour.R, colour.G, colour.B), colour });
            return BitmapSource.Create(w, h, 96, 96, PixelFormats.Indexed8, colours, cells, w);
        }

        internal bool HasThin { get { return thin != null && pointOut; } }

        internal void Patch(int x, int y, int w, int h, byte[] pixels)
        {
            layers["picture"].WritePixels(new Int32Rect(x, y, w, h), pixels, w * 4, 0);
        }

        internal void ResetZoom()
        {
            zoom = 1;
            pan = new Vector();
        }

        /// <summary>The sizes in mm, the tab and the tool, from the engine's state.</summary>
        internal void SetState(Message state)
        {
            Dictionary<string, object> settings = state.Map("settings");
            object[] scene = state.List("scene");
            widthMm = Json.Number(scene[0]);
            heightMm = Json.Number(scene[1]);
            Dictionary<string, object> shapes = state.Map("tab");
            tab = shapes == null ? null : Outline(shapes["outline"]);
            hole = shapes == null ? null : Outline(shapes["hole"]);
            // room for the tab all round; nothing jumps while the hole is moved
            if (!(bool)settings["tab"] || !state.Flag("matched") || state.Flag("whole")) marginMm = 0;
            else if (!movingTab)
            {
                marginMm = Json.Number(settings["tab_width_mm"]);
                if (tab != null)
                    marginMm = Math.Max(marginMm, Math.Max(Math.Max(-tab.Bounds.Left, -tab.Bounds.Top),
                        Math.Max(tab.Bounds.Right - widthMm, tab.Bounds.Bottom - heightMm)));
            }
            var colour = settings["tab_colour"] as object[];
            tabBrush = colour == null ? (Brush)FindResource("Disabled") : Ui.Brush(colour);

            bool wasBusy = !idle;
            idle = !state.Flag("busy");
            if (tool != state.Text("tool"))
            {
                tool = state.Text("tool");
                StopDragging();
                ShowShape(0, 0, null);
            }
            ShowCursor();
            InvalidateVisual();
            if (highlight == null || wasBusy) AskForShape();
        }

        static Geometry Outline(object points)
        {
            Point[] all = ((object[])points).Cast<object[]>()
                .Select(p => new Point(Json.Number(p[0]), Json.Number(p[1]))).ToArray();
            var geometry = new StreamGeometry();
            using (StreamGeometryContext context = geometry.Open())
            {
                context.BeginFigure(all[0], true, true);
                context.PolyLineTo(all.Skip(1).ToList(), false, false);
            }
            geometry.Freeze();
            return geometry;
        }

        internal void SetBrush(double size)
        {
            brush = size;
            ShowCursor();
        }

        // ---------- drawing ----------

        /// <summary>The keychain as it prints: the tab, the picture on top of it,
        /// and the hole through both. Parts marked for removal show dimmed.</summary>
        protected override void OnRender(DrawingContext context)
        {
            // so that the mouse is noticed everywhere
            context.DrawRectangle(Brushes.Transparent, null, new Rect(RenderSize));
            WriteableBitmap picture;
            if (!layers.TryGetValue("picture", out picture) || ActualWidth <= 0 || ActualHeight <= 0) return;
            double sceneWidth = widthMm + 2 * marginMm, sceneHeight = heightMm + 2 * marginMm;
            scale = zoom * Math.Min(Math.Max(ActualWidth - 40, 1) / sceneWidth,
                Math.Max(ActualHeight - 40, 1) / sceneHeight);
            image = new Rect((ActualWidth - widthMm * scale) / 2 + pan.X,
                (ActualHeight - heightMm * scale) / 2 + pan.Y, widthMm * scale, heightMm * scale);
            // smooth when shrunk, but quick while its pixels change
            RenderOptions.SetBitmapScalingMode(this, painting ? BitmapScalingMode.LowQuality : BitmapScalingMode.HighQuality);

            var toScreen = new MatrixTransform(scale, 0, 0, scale, image.X, image.Y);
            if (hole != null)
                context.PushClip(new CombinedGeometry(GeometryCombineMode.Exclude,
                    new RectangleGeometry(new Rect(RenderSize)), Moved(hole, toScreen)));
            if (tab != null) context.DrawGeometry(tabBrush, null, Moved(tab, toScreen));
            WriteableBitmap under;
            if (layers.TryGetValue("under", out under))
            {
                context.PushOpacity(0.3);
                context.DrawImage(under, image);
                context.Pop();
            }
            context.DrawImage(picture, image);
            if (HasThin) context.DrawImage(thin, image);
            if (hole != null) context.Pop();
            if (highlight != null && band == null)
            {
                context.PushOpacity(0.45);
                context.DrawImage(highlight, image);
                context.Pop();
            }
            if (band != null)
                context.DrawRectangle(null, new Pen((Brush)FindResource(keep ? "Ok" : "Bad"), 1.5)
                    { DashStyle = DashStyles.Dash }, band.Value);
        }

        static Geometry Moved(Geometry geometry, Transform transform)
        {
            Geometry copy = geometry.Clone();
            copy.Transform = transform;
            return copy;
        }

        protected override void OnRenderSizeChanged(SizeChangedInfo info)
        {
            base.OnRenderSizeChanged(info);
            InvalidateVisual();
        }

        // ---------- the shape under the wand ----------

        void AskForShape()
        {
            if (tool != "wand" || !idle || !inside || selectFrom != null || panning) return;
            Point at = Fraction(mouse);
            if (at.X < 0 || at.Y < 0 || at.X >= 1 || at.Y >= 1)
            {
                ShowShape(0, 0, null);
                return;
            }
            askAgain = asked;
            if (asked) return;  // one at a time: the next is asked when this is answered
            asked = true;
            Send("hover", new object[] { "x", at.X, "y", at.Y });
        }

        internal void OnShape(int w, int h, byte[] pixels)
        {
            asked = false;
            ShowShape(w, h, inside && tool == "wand" ? pixels : null);
            if (askAgain) AskForShape();
        }

        void ShowShape(int w, int h, byte[] pixels)
        {
            shape = pixels;
            shapeWidth = w;
            shapeHeight = h;
            highlight = pixels == null ? null : Tint(w, h, pixels, keep ? "Ok" : "Bad");
            InvalidateVisual();
        }

        // ---------- the mouse ----------

        Point Fraction(Point p)
        {
            return new Point((p.X - image.X) / image.Width, (p.Y - image.Y) / image.Height);
        }

        protected override void OnMouseDown(MouseButtonEventArgs e)
        {
            Focus();
            CaptureMouse();
            Down(e.GetPosition(this), e.ChangedButton);
            e.Handled = true;
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            Move(e.GetPosition(this));
        }

        protected override void OnMouseUp(MouseButtonEventArgs e)
        {
            Up(e.GetPosition(this));
            ReleaseMouseCapture();
            e.Handled = true;
        }

        protected override void OnMouseWheel(MouseWheelEventArgs e)
        {
            Wheel(e.GetPosition(this), e.Delta);
            e.Handled = true;
        }

        protected override void OnMouseLeave(MouseEventArgs e)
        {
            Leave();
        }

        protected override void OnLostMouseCapture(MouseEventArgs e)
        {
            Up(mouse);  // e.g. another window came in front during a stroke
        }

        internal void Leave()
        {
            inside = askAgain = false;
            ShowShape(0, 0, null);
        }

        internal void Down(Point p, MouseButton button)
        {
            mouse = p;
            inside = true;
            if (!HasPicture || painting || movingTab || selectFrom != null) return;
            KeysChanged();
            Point at = Fraction(p);
            // the right and middle buttons always move the picture
            if (button != MouseButton.Left || tool == "none") panning = true;
            else if (!idle) return;
            else if (tool == "wand") selectFrom = p;
            else if (tool == "eraser")
            {
                painting = true;
                InvalidateVisual();
                Send("brush_down", new object[] { "x", at.X, "y", at.Y,
                    "radius", brush / 2 / image.Width, "keep", keep });
            }
            else if (tool == "pick") Send("pick", new object[] { "x", at.X, "y", at.Y });
            else if (tool == "tab")
            {
                movingTab = true;
                MoveTab(at);
            }
            ShowCursor();
        }

        internal void Move(Point p)
        {
            Vector moved = p - mouse;
            mouse = p;
            inside = true;
            if (!HasPicture) return;
            Point at = Fraction(p);
            if (panning)
            {
                pan += moved;
                InvalidateVisual();
            }
            else if (painting) Send("brush_to", new object[] { "x", at.X, "y", at.Y });
            else if (movingTab) MoveTab(at);
            else if (selectFrom != null)
            {
                if (band != null || IsBox(p)) band = new Rect(selectFrom.Value, p);
                InvalidateVisual();
            }
            else AskForShape();
        }

        internal void Up(Point p)
        {
            mouse = p;
            if (selectFrom != null)
            {
                Point from = Fraction(selectFrom.Value), to = Fraction(p);
                bool box = IsBox(p);
                StopDragging();
                if (box)
                    Send("select", new object[] { "keep", keep, "box", new[] { Math.Min(from.X, to.X),
                        Math.Min(from.Y, to.Y), Math.Max(from.X, to.X), Math.Max(from.Y, to.Y) } });
                else Send("select", new object[] { "keep", keep, "point", new[] { to.X, to.Y } });
            }
            StopDragging();
            KeysChanged();
            ShowCursor();
        }

        void StopDragging()
        {
            if (painting) Send("brush_up", new object[0]);
            panning = painting = movingTab = false;
            selectFrom = null;
            band = null;
            InvalidateVisual();
        }

        bool IsBox(Point p)
        {
            Vector d = p - selectFrom.Value;
            return Math.Abs(d.X) + Math.Abs(d.Y) > DragDistance;
        }

        void MoveTab(Point at)
        {
            Send("change", new object[] { "name", "tab_pos", "value", new[] { at.X, at.Y } });
        }

        /// <summary>The wheel zooms at the mouse; with Ctrl it changes the eraser size.</summary>
        internal void Wheel(Point p, int delta)
        {
            if (!HasPicture || delta == 0) return;
            if (tool == "eraser" && KeepHeld())
            {
                ScaleBrush(delta / 120.0);
                return;
            }
            double next = Math.Min(Math.Max(zoom * Math.Pow(1.15, delta / 120.0), 0.2), 20);
            var from = new Vector(p.X - ActualWidth / 2, p.Y - ActualHeight / 2);
            pan = from - (from - pan) * (next / zoom);  // what is under the mouse stays there
            zoom = next;
            InvalidateVisual();
        }

        /// <summary>Ctrl or Alt went down or up. A stroke or box keeps the way it began.</summary>
        internal void KeysChanged()
        {
            if (painting || selectFrom != null || keep == KeepHeld()) return;
            keep = !keep;
            ShowShape(shapeWidth, shapeHeight, shape);
            ShowCursor();
        }

        internal bool Keeps { get { return keep; } }

        // ---------- the pointer ----------

        void ShowCursor()
        {
            double dpi = 1;
            PresentationSource source = PresentationSource.FromVisual(this);
            if (source != null) dpi = source.CompositionTarget.TransformToDevice.M11;
            string name = panning ? "move" : tool + (tool == "wand" || tool == "eraser" ? " " + keep + " " + dpi : "")
                + (tool == "eraser" ? " " + Math.Round(brush) : "");
            if (name == cursorName) return;
            cursorName = name;
            Cursor = panning || tool == "tab" ? Cursors.SizeAll
                : tool == "pick" ? Cursors.Cross
                : tool == "wand" ? Pointer.Make(this, "WandIcon", 0, keep, dpi)
                : tool == "eraser" ? Pointer.Make(this, null, brush, keep, dpi)
                : Cursors.Arrow;
        }
    }

    /// <summary>Mouse pointers with a red minus (erase) or a green plus (add back).</summary>
    static class Pointer
    {
        [StructLayout(LayoutKind.Sequential)]
        struct IconInfo
        {
            public bool IsIcon;
            public int X, Y;
            public IntPtr Mask, Colour;
        }

        [DllImport("user32.dll")]
        static extern IntPtr CreateIconIndirect(ref IconInfo info);
        [DllImport("user32.dll")]
        static extern bool DestroyIcon(IntPtr icon);
        [DllImport("gdi32.dll")]
        static extern IntPtr CreateBitmap(int w, int h, uint planes, uint bits, byte[] pixels);
        [DllImport("gdi32.dll")]
        static extern bool DeleteObject(IntPtr handle);

        sealed class IconHandle : SafeHandleZeroOrMinusOneIsInvalid
        {
            public IconHandle(IntPtr icon) : base(true) { SetHandle(icon); }
            protected override bool ReleaseHandle() { return DestroyIcon(handle); }
        }

        /// <summary>The badge at a corner of an icon of 24 x 24.</summary>
        public static void DrawBadge(DrawingContext context, FrameworkElement look, Point at, double radius, bool keep)
        {
            context.DrawEllipse((Brush)look.FindResource(keep ? "Ok" : "Bad"),
                new Pen((Brush)look.FindResource("Bar"), radius / 4), at, radius, radius);
            var pen = new Pen(Brushes.White, radius * 0.4);
            double arm = radius * 0.5;
            context.DrawLine(pen, new Point(at.X - arm, at.Y), new Point(at.X + arm, at.Y));
            if (keep) context.DrawLine(pen, new Point(at.X, at.Y - arm), new Point(at.X, at.Y + arm));
        }

        /// <summary>A cross with the icon beside it, or a circle of the brush size.</summary>
        public static Cursor Make(FrameworkElement look, string icon, double brush, bool keep, double dpi)
        {
            var visual = new DrawingVisual();
            double centre = icon != null ? 8 : brush / 2 + 2;
            double badge = icon != null ? 27 : centre + brush / 2 * 0.71 + 5;
            double size = Math.Max(badge + 8, icon != null ? 0 : 2 * centre);  // a large circle ends past its badge
            using (DrawingContext context = visual.RenderOpen())
            {
                // dark below light, so that it shows on every picture
                foreach (Pen pen in new[] { new Pen(Brushes.Black, 3), new Pen(Brushes.White, 1.2) })
                {
                    if (icon == null)
                    {
                        context.DrawEllipse(null, pen, new Point(centre, centre), brush / 2, brush / 2);
                        continue;
                    }
                    context.DrawLine(pen, new Point(centre - 6, centre), new Point(centre + 6, centre));
                    context.DrawLine(pen, new Point(centre, centre - 6), new Point(centre, centre + 6));
                    context.PushTransform(new MatrixTransform(0.8, 0, 0, 0.8, 11, 11));
                    context.DrawGeometry(null, new Pen(pen.Brush, pen.Thickness * 1.5), (Geometry)look.FindResource(icon));
                    context.Pop();
                }
                DrawBadge(context, look, new Point(badge, badge), 5.5, keep);
            }
            int pixels = (int)Math.Ceiling(size * dpi);
            var bitmap = new RenderTargetBitmap(pixels, pixels, 96 * dpi, 96 * dpi, PixelFormats.Pbgra32);
            bitmap.Render(visual);
            var bytes = new byte[pixels * pixels * 4];
            new FormatConvertedBitmap(bitmap, PixelFormats.Bgra32, null, 0).CopyPixels(bytes, pixels * 4, 0);

            int hot = (int)Math.Round(centre * dpi);
            var info = new IconInfo { IsIcon = false, X = hot, Y = hot };
            info.Mask = CreateBitmap(pixels, pixels, 1, 1, new byte[(pixels + 15) / 16 * 2 * pixels]);
            info.Colour = CreateBitmap(pixels, pixels, 1, 32, bytes);
            IntPtr handle = CreateIconIndirect(ref info);
            DeleteObject(info.Mask);
            DeleteObject(info.Colour);
            return handle == IntPtr.Zero ? Cursors.Cross : CursorInteropHelper.Create(new IconHandle(handle));
        }
    }
}
