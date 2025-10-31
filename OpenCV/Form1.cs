using Emgu.CV;
using Emgu.CV.Dnn;
using Emgu.CV.Structure;
using Emgu.CV.CvEnum;
using Emgu.CV.Util;
using System;
using System.Drawing;
using System.Windows.Forms;
using System.IO;
using System.Net.Http;
using System.Threading.Tasks;

namespace OpenCV
{
    public partial class Form1 : Form
    {
        private VideoCapture? _camera;
        private System.Windows.Forms.Timer? _timer;
        private Net? _net;
        private string[] _classNames;
        private readonly float _confidenceThreshold = 0.5f;
        private bool _modelLoading = false;
        private static readonly HttpClient httpClient = new HttpClient();

        public Form1()
        {
            InitializeComponent();

            _classNames = new string[] {
                "arkaplan", "ucak", "bisiklet", "kus", "tekne", "sise", "otobus", "araba",
                "kedi", "sandalye", "inek", "yemek_masasi", "kopek", "at", "motorsiklet",
                "insan", "bitki_saksisi", "koyun", "kanepe", "tren", "tv"
            };

            LoadModelAsync();
        }

        private async void LoadModelAsync()
        {
            _modelLoading = true;

            try
            {
                string modelPath = "mobilenet_ssd.caffemodel";
                string configPath = "mobilenet_ssd.prototxt";

                // Model dosyaları yoksa indir
                if (!File.Exists(modelPath))
                {
                    this.Text = "Model indiriliyor... (MobileNet ~23MB)";
                    byte[] modelData = await httpClient.GetByteArrayAsync(
                        "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel");
                    await File.WriteAllBytesAsync(modelPath, modelData);
                }

                if (!File.Exists(configPath))
                {
                    this.Text = "Config indiriliyor...";
                    string configData = await httpClient.GetStringAsync(
                        "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt");
                    await File.WriteAllTextAsync(configPath, configData);
                }

                this.Text = "Model yükleniyor...";
                _net = DnnInvoke.ReadNetFromCaffe(configPath, modelPath);
                _net.SetPreferableBackend(Emgu.CV.Dnn.Backend.OpenCV);
                _net.SetPreferableTarget(Emgu.CV.Dnn.Target.Cpu);

                this.Text = "Nesne Tanıma - Hazır";
                _modelLoading = false;
                StartCamera();
            }
            catch (Exception ex)
            {
                MessageBox.Show("Model yükleme hatası: " + ex.Message +
                    "\n\nİnternet bağlantınızı kontrol edin.");
                this.Text = "Hata!";
                _modelLoading = false;
            }
        }

        private void StartCamera()
        {
            try
            {
                _camera = new VideoCapture(0);
                _camera.Set(CapProp.FrameWidth, 640);
                _camera.Set(CapProp.FrameHeight, 480);

                _timer = new System.Windows.Forms.Timer();
                _timer.Interval = 50;
                _timer.Tick += CaptureFrame;
                _timer.Start();
            }
            catch (Exception ex)
            {
                MessageBox.Show("Kamera başlatılamadı: " + ex.Message);
            }
        }

        private void CaptureFrame(object? sender, EventArgs e)
        {
            if (_camera == null || _net == null || _modelLoading)
                return;

            using (Mat frame = _camera.QueryFrame())
            {
                if (frame == null || frame.IsEmpty)
                    return;

                Mat displayFrame = frame.Clone();

                try
                {
                    // MobileNet-SSD için görüntüyü hazırla
                    int inWidth = 300;
                    int inHeight = 300;
                    double inScaleFactor = 0.007843;
                    MCvScalar meanVal = new MCvScalar(127.5, 127.5, 127.5);

                    using (var blob = DnnInvoke.BlobFromImage(frame, inScaleFactor,
                        new Size(inWidth, inHeight), meanVal, false, false))
                    {
                        _net.SetInput(blob);

                        using (Mat detection = _net.Forward())
                        {
                            // Detection format: [1, 1, N, 7]
                            int rows = detection.SizeOfDimension[2];

                            for (int i = 0; i < rows; i++)
                            {
                                float confidence = GetDetectionValue(detection, i, 2);

                                if (confidence > _confidenceThreshold)
                                {
                                    int classId = (int)GetDetectionValue(detection, i, 1);

                                    if (classId >= 0 && classId < _classNames.Length)
                                    {
                                        float left = GetDetectionValue(detection, i, 3) * frame.Width;
                                        float top = GetDetectionValue(detection, i, 4) * frame.Height;
                                        float right = GetDetectionValue(detection, i, 5) * frame.Width;
                                        float bottom = GetDetectionValue(detection, i, 6) * frame.Height;

                                        Rectangle box = new Rectangle(
                                            (int)left,
                                            (int)top,
                                            (int)(right - left),
                                            (int)(bottom - top)
                                        );

                                        // Kutu ve etiket çiz
                                        Color color = GetClassColor(classId);
                                        string label = _classNames[classId];
                                        string text = $"{label} %{(confidence * 100):F0}";

                                        CvInvoke.Rectangle(displayFrame, box, new Bgr(color).MCvScalar, 2);

                                        // Text boyutunu hesapla
                                        int baseline = 0;
                                        Size textSize = CvInvoke.GetTextSize(text, FontFace.HersheySimplex, 0.6, 2, ref baseline);
                                        Rectangle textBox = new Rectangle(
                                            box.X,
                                            box.Y - textSize.Height - 10,
                                            textSize.Width + 10,
                                            textSize.Height + 10
                                        );

                                        if (textBox.Y >= 0)
                                        {
                                            CvInvoke.Rectangle(displayFrame, textBox, new Bgr(color).MCvScalar, -1);
                                            CvInvoke.PutText(displayFrame, text,
                                                new Point(box.X + 5, box.Y - 5),
                                                FontFace.HersheySimplex, 0.6,
                                                new Bgr(Color.White).MCvScalar, 2);
                                        }
                                        else
                                        {
                                            CvInvoke.PutText(displayFrame, text,
                                                new Point(box.X, box.Y + 20),
                                                FontFace.HersheySimplex, 0.6,
                                                new Bgr(color).MCvScalar, 2);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                catch (Exception ex)
                {
                    Console.WriteLine("Tespit hatası: " + ex.Message);
                }

                pictureBox1.Image = displayFrame.ToImage<Bgr, byte>().ToBitmap();
            }
        }

        private float GetDetectionValue(Mat detection, int row, int col)
        {
            // Mat'ten veri al - güvenli yöntem
            float[] data = new float[detection.SizeOfDimension[3]];
            System.Runtime.InteropServices.Marshal.Copy(
                detection.DataPointer + (row * detection.SizeOfDimension[3] * sizeof(float)),
                data, 0, data.Length);
            return data[col];
        }

        private Color GetClassColor(int classId)
        {
            Color[] colors = new Color[]
            {
                Color.Red, Color.Blue, Color.Green, Color.Yellow, Color.Magenta,
                Color.Cyan, Color.Orange, Color.Purple, Color.Pink, Color.Lime,
                Color.Teal, Color.Navy, Color.Maroon, Color.Olive, Color.Coral,
                Color.Salmon, Color.Gold, Color.Indigo, Color.Violet, Color.Crimson,
                Color.Turquoise
            };
            return colors[classId % colors.Length];
        }

        private void pictureBox1_Click(object? sender, EventArgs e)
        {
            MessageBox.Show("PictureBox tıklandı!");
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            _timer?.Stop();
            _camera?.Dispose();
            _net?.Dispose();
            base.OnFormClosing(e);
        }
    }
}
