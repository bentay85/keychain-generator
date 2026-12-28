// A box for a number, with arrows. Used in App.xaml, which holds its look.

using System;
using System.Globalization;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;

namespace KeychainGenerator
{
    public sealed class NumberBox : Control
    {
        TextBox text;
        string shown = "";
        double low, high = 100;
        int decimals;

        public double Step { get; set; }
        public double Value { get; private set; }

        /// <summary>The user has entered another number.</summary>
        public event Action<double> Edited;

        public NumberBox() { Step = 1; }

        public override void OnApplyTemplate()
        {
            base.OnApplyTemplate();
            text = (TextBox)GetTemplateChild("PART_Text");
            text.IsUndoEnabled = false;  // Ctrl+Z belongs to the window
            text.Text = shown;
            AutomationProperties.SetName(text, AutomationProperties.GetName(this));
            text.LostKeyboardFocus += delegate { Commit(); };
            text.GotKeyboardFocus += delegate { text.SelectAll(); };
            text.PreviewKeyDown += delegate(object s, KeyEventArgs e)
            {
                e.Handled = true;
                if (e.Key == Key.Enter) { Commit(); text.SelectAll(); }
                else if (e.Key == Key.Escape && text.Text != shown) text.Text = shown;
                else if (e.Key == Key.Up) Move(1);
                else if (e.Key == Key.Down) Move(-1);
                else e.Handled = false;
            };
            // only while typing in it: otherwise the wheel scrolls the column
            text.PreviewMouseWheel += delegate(object s, MouseWheelEventArgs e)
            {
                if (!text.IsKeyboardFocused) return;
                Move(Math.Sign(e.Delta));
                e.Handled = true;
            };
            ((RepeatButton)GetTemplateChild("PART_Up")).Click += delegate { Move(1); };
            ((RepeatButton)GetTemplateChild("PART_Down")).Click += delegate { Move(-1); };
        }

        /// <summary>Shows the value of the setting. Half-typed text stays if it is the same.</summary>
        public void Show(double value, double lowest, double highest, int places)
        {
            low = lowest;
            high = highest;
            decimals = places;
            string now = value.ToString("F" + places, CultureInfo.InvariantCulture);
            Value = value;
            if (now == shown) return;
            shown = now;
            if (text != null) text.Text = now;
        }

        void Move(int steps)
        {
            Commit();
            Set(Value + steps * Step);
        }

        /// <summary>Takes over what was typed; anything that is not a number is put back.</summary>
        void Commit()
        {
            double value;
            if (text.Text == shown) return;
            if (double.TryParse(text.Text.Trim().Replace(',', '.'), NumberStyles.Float,
                    CultureInfo.InvariantCulture, out value) && !double.IsNaN(value) && !double.IsInfinity(value))
                Set(value);
            text.Text = shown;
        }

        public void Set(double value)
        {
            value = Math.Round(Math.Min(Math.Max(value, low), high), decimals);
            if (value == Value) return;
            Show(value, low, high, decimals);
            if (Edited != null) Edited(value);
        }
    }
}
