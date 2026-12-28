// The app's engine: a Python process that this program talks to over pipes.
// The messages are described in backend/server.py.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Threading;

namespace KeychainGenerator
{
    /// <summary>One answer: its fields, and pixels if it has any.</summary>
    sealed class Message
    {
        public Dictionary<string, object> Fields;
        public byte[] Pixels;

        public string Text(string name) { return (string)Fields[name]; }
        public int Int(string name) { return Convert.ToInt32(Fields[name]); }
        public bool Flag(string name) { return (bool)Fields[name]; }
        public double Number(string name) { return Json.Number(Fields[name]); }
        public object[] List(string name) { return (object[])Fields[name]; }
        public Dictionary<string, object> Map(string name) { return Fields[name] as Dictionary<string, object>; }
    }

    static class Json
    {
        static readonly JavaScriptSerializer Serializer = new JavaScriptSerializer { MaxJsonLength = int.MaxValue };

        public static string Write(object value) { return Serializer.Serialize(value); }
        public static object Read(string text) { return Serializer.DeserializeObject(text); }

        public static double Number(object value)
        {
            return Convert.ToDouble(value, System.Globalization.CultureInfo.InvariantCulture);
        }
    }

    sealed class Backend
    {
        readonly Process process;
        readonly Dispatcher dispatcher = Dispatcher.CurrentDispatcher;
        // pictures are large: read no further while the window has some to show
        readonly SemaphoreSlim room = new SemaphoreSlim(4);
        readonly List<Message> early = new List<Message>();  // before there is a window
        Action<Message> show;
        Action ended;
        bool stopped;

        /// <summary>It has loaded and answers.</summary>
        public bool Ready { get; private set; }
        public bool HasEnded { get { return process.HasExited; } }
        /// <summary>The number of the last command.</summary>
        public int Sent { get; private set; }

        public Backend(ProcessStartInfo info)
        {
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.RedirectStandardInput = info.RedirectStandardOutput = true;
            process = Process.Start(info);
            var reader = new Thread(Read) { IsBackground = true };
            reader.Start();
        }

        /// <summary>From now on, answers go to the window.</summary>
        public void Attach(Action<Message> onMessage, Action onEnded)
        {
            show = onMessage;
            ended = onEnded;
            foreach (Message message in early) show(message);
            early.Clear();
        }

        /// <summary>Sends a command with its arguments: name, value, name, value...</summary>
        public int Send(string command, params object[] arguments)
        {
            var fields = new Dictionary<string, object> { { "do", command }, { "n", ++Sent } };
            for (int i = 0; i < arguments.Length; i += 2) fields[(string)arguments[i]] = arguments[i + 1];
            byte[] line = Encoding.UTF8.GetBytes(Json.Write(fields) + "\n");
            try
            {
                process.StandardInput.BaseStream.Write(line, 0, line.Length);
                process.StandardInput.BaseStream.Flush();
            }
            catch (IOException) { }  // it has ended: Read reports that
            catch (ObjectDisposedException) { }
            return Sent;
        }

        /// <summary>Asks it to end. It finishes what it is writing and stops by itself.</summary>
        public void Stop()
        {
            stopped = true;
            try { process.StandardInput.Close(); }
            catch (IOException) { }
        }

        /// <summary>Ends it at once: nothing was done with it yet.</summary>
        public void Kill()
        {
            Stop();
            try { process.Kill(); }
            catch (InvalidOperationException) { }  // it has ended already
            catch (System.ComponentModel.Win32Exception) { }  // it is ending
        }

        void Read()
        {
            try
            {
                using (var input = new BinaryReader(process.StandardOutput.BaseStream))
                    while (true)
                    {
                        byte[] header = Exactly(input, input.ReadInt32());
                        var message = new Message
                        {
                            Fields = (Dictionary<string, object>)Json.Read(Encoding.UTF8.GetString(header))
                        };
                        bool large = message.Fields.ContainsKey("bytes");
                        if (large)
                        {
                            message.Pixels = Exactly(input, message.Int("bytes"));
                            room.Wait();
                        }
                        dispatcher.BeginInvoke((Action)delegate
                        {
                            if (large) room.Release();
                            Deliver(message);
                        });
                    }
            }
            catch (IOException) { }  // the end of the pipe
            catch (ObjectDisposedException) { }
            dispatcher.BeginInvoke((Action)delegate { if (!stopped && ended != null) ended(); });
        }

        static byte[] Exactly(BinaryReader input, int count)
        {
            byte[] bytes = input.ReadBytes(count);
            if (bytes.Length < count) throw new EndOfStreamException();
            return bytes;
        }

        void Deliver(Message message)
        {
            if (stopped) return;
            if (message.Text("type") == "state") Ready = true;
            if (show == null) early.Add(message);
            else show(message);
        }
    }
}
