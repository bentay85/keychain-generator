// The 3D preview: the solids that go into the 3MF, which can be turned, moved
// and cut open at a layer. The engine makes them (backend/meshview.py).

using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Media3D;

namespace KeychainGenerator
{
    public sealed class ModelView : Grid
    {
        const double FieldOfView = 30;

        sealed class Piece
        {
            public Point3D[] Points;
            public Int32Collection Faces;
            public MeshGeometry3D Mesh;
            public GeometryModel3D Model;
            public double Bottom, Top;
        }

        readonly Viewport3D port = new Viewport3D { IsHitTestVisible = false };
        readonly Model3DGroup solids = new Model3DGroup();
        readonly PerspectiveCamera camera = new PerspectiveCamera { FieldOfView = FieldOfView };
        readonly DirectionalLight lamp = new DirectionalLight();
        readonly List<Piece> pieces = new List<Piece>();
        Rect3D box = Rect3D.Empty;
        double first = 1, height = 1;
        double turn, tilt, zoom;
        Vector shift;         // in mm, along the screen
        Point last;
        bool turning, moving;

        internal int Layers { get; private set; }
        /// <summary>The layers that come right after a pause, with (toolhead, colour) pairs.</summary>
        internal List<KeyValuePair<int, object[]>> Pauses { get; private set; }
        internal bool HasModel { get { return pieces.Count > 0; } }
        /// <summary>How the user looks at it: turn, tilt and zoom.</summary>
        internal double[] Pose { get { return new[] { turn, tilt, zoom }; } }

        public ModelView()
        {
            Background = Brushes.Transparent;  // takes the mouse everywhere
            Focusable = false;
            Pauses = new List<KeyValuePair<int, object[]>>();
            var all = new Model3DGroup();
            all.Children.Add(new AmbientLight(Grey(0.42)));
            all.Children.Add(lamp);
            all.Children.Add(solids);
            port.Children.Add(new ModelVisual3D { Content = all });
            port.Camera = camera;
            lamp.Color = Grey(0.62);
            Children.Add(port);
            SizeChanged += delegate { Aim(); };
            ResetPose();
        }

        static Color Grey(double brightness)
        {
            byte value = (byte)(255 * brightness);
            return Color.FromRgb(value, value, value);
        }

        internal void ResetPose()
        {
            turn = -20;
            tilt = 50;
            zoom = 1;
            shift = new Vector();
            Aim();
        }

        internal void SetModel(Message message)
        {
            pieces.Clear();
            solids.Children.Clear();
            box = Rect3D.Empty;
            first = message.Number("first");
            height = message.Number("layer");
            Layers = message.Int("layers");
            Pauses = message.List("pauses").Cast<Dictionary<string, object>>().Select(p =>
                new KeyValuePair<int, object[]>(Convert.ToInt32(p["layer"]), (object[])p["swaps"])).ToList();
            int at = 0;
            foreach (Dictionary<string, object> part in message.List("parts"))
            {
                var numbers = new float[Convert.ToInt32(part["points"]) * 3];
                Buffer.BlockCopy(message.Pixels, at, numbers, 0, numbers.Length * 4);
                at += numbers.Length * 4;
                var corners = new int[Convert.ToInt32(part["faces"]) * 3];
                Buffer.BlockCopy(message.Pixels, at, corners, 0, corners.Length * 4);
                at += corners.Length * 4;
                var piece = new Piece { Points = new Point3D[numbers.Length / 3], Faces = new Int32Collection(corners),
                    Bottom = Json.Number(part["z0"]), Top = Json.Number(part["z1"]) };
                for (int i = 0; i < piece.Points.Length; i++)
                {
                    piece.Points[i] = new Point3D(numbers[3 * i], numbers[3 * i + 1], numbers[3 * i + 2]);
                    box.Union(piece.Points[i]);
                }
                piece.Faces.Freeze();
                var look = new MaterialGroup();
                look.Children.Add(new DiffuseMaterial(Ui.Brush((object[])part["colour"])));
                // a faint shine, so that black parts have a shape too
                look.Children.Add(new SpecularMaterial(new SolidColorBrush(Grey(0.16)), 12));
                look.Freeze();
                piece.Mesh = new MeshGeometry3D { TriangleIndices = piece.Faces };
                piece.Model = new GeometryModel3D(piece.Mesh, look);
                pieces.Add(piece);
            }
            Aim();
        }

        /// <summary>The top of a layer, counted from 1, in mm.</summary>
        internal double TopOf(int layer)
        {
            return first + (layer - 1) * height;
        }

        /// <summary>Shows only what is printed up to and including this layer.</summary>
        internal void CutAt(int layer)
        {
            bool whole = layer >= Layers;
            double top = TopOf(layer);
            solids.Children.Clear();
            foreach (Piece piece in pieces)
            {
                // the slicer looks at the middle of a layer
                if (!whole && piece.Bottom >= top - height / 2) continue;
                // every solid has one top and one bottom at any place, so
                // pressing it down to a height is the same as cutting it there
                var points = piece.Points;
                if (!whole && piece.Top > top)
                    points = points.Select(p => new Point3D(p.X, p.Y, Math.Min(p.Z, top))).ToArray();
                piece.Mesh.Positions = new Point3DCollection(points);
                solids.Children.Add(piece.Model);
            }
        }

        // ---------- the camera ----------

        void Aim()
        {
            if (box.IsEmpty || ActualWidth < 1 || ActualHeight < 1) return;
            double a = turn * Math.PI / 180, b = tilt * Math.PI / 180;
            // from the model to the eye; at turn 0 the picture stands upright
            var back = new Vector3D(Math.Sin(a) * Math.Cos(b), -Math.Cos(a) * Math.Cos(b), Math.Sin(b));
            var right = new Vector3D(Math.Cos(a), Math.Sin(a), 0);
            Vector3D up = Vector3D.CrossProduct(back, right);
            double radius = new Vector3D(box.SizeX, box.SizeY, box.SizeZ).Length / 2;
            // the field of view is across the width
            double half = Math.Tan(FieldOfView / 2 * Math.PI / 180) * Math.Min(1, ActualHeight / ActualWidth);
            double distance = Math.Max(radius * 0.9 / Math.Sin(Math.Atan(half)) / zoom, 1);
            Point3D middle = new Point3D(box.X + box.SizeX / 2, box.Y + box.SizeY / 2, box.Z + box.SizeZ / 2)
                - right * shift.X + up * shift.Y;
            camera.Position = middle + back * distance;
            camera.LookDirection = -back;
            camera.UpDirection = up;
            double reach = radius * 1.05 + shift.Length;
            camera.NearPlaneDistance = Math.Max(distance - reach, distance / 100);
            camera.FarPlaneDistance = distance + reach;
            lamp.Direction = -back - up * 0.55 + right * 0.45;  // over the left shoulder
        }

        /// <summary>How many mm of the model one pixel covers.</summary>
        double PerPixel()
        {
            double distance = (camera.Position - new Point3D(box.X + box.SizeX / 2, box.Y + box.SizeY / 2, box.Z)).Length;
            return 2 * distance * Math.Tan(FieldOfView / 2 * Math.PI / 180) / Math.Max(1, ActualWidth);
        }

        // ---------- the mouse ----------

        internal void Drag(Vector by, bool move)
        {
            if (move) shift += by * PerPixel();
            else
            {
                turn = (turn - by.X * 0.4) % 360;
                tilt = Math.Min(Math.Max(tilt + by.Y * 0.4, -90), 90);
            }
            Aim();
        }

        internal void Zoom(double notches)
        {
            zoom = Math.Min(Math.Max(zoom * Math.Pow(1.15, notches), 0.5), 20);
            Aim();
        }

        protected override void OnMouseDown(MouseButtonEventArgs e)
        {
            if (e.ClickCount == 2 && e.ChangedButton == MouseButton.Left) { ResetPose(); return; }
            turning = e.ChangedButton == MouseButton.Left;
            moving = !turning;
            last = e.GetPosition(this);
            CaptureMouse();
            e.Handled = true;
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            if (!turning && !moving) return;
            Point now = e.GetPosition(this);
            Drag(now - last, moving);
            last = now;
        }

        protected override void OnMouseUp(MouseButtonEventArgs e)
        {
            ReleaseMouseCapture();
        }

        protected override void OnLostMouseCapture(MouseEventArgs e)
        {
            turning = moving = false;
        }

        protected override void OnMouseWheel(MouseWheelEventArgs e)
        {
            Zoom(e.Delta / 120.0);
            e.Handled = true;
        }
    }
}
