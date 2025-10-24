using Emgu.CV;
using Emgu.CV.Structure;
using Emgu.CV.CvEnum;
using System;
using System.Drawing;
using System.Windows.Forms;

namespace OpenCV
{
    public partial class Form1 : Form
    {
        private VideoCapture? _camera;
        private System.Windows.Forms.Timer? _timer;

        private CascadeClassifier _faceCascade;
        private Mat? _previousFrame;

        public Form1()
        {
            InitializeComponent();
            // Haar Cascade XML dosyasını projenin çalıştırıldığı klasöre koy
            _faceCascade = new CascadeClassifier("haarcascade_frontalface_default.xml");
            StartCamera();
        }

        private void StartCamera()
        {
            try
            {
                _camera = new VideoCapture(0);
                _timer = new System.Windows.Forms.Timer();
                _timer.Interval = 30; // 30 ms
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
            if (_camera == null)
                return;

            using (Mat frame = _camera.QueryFrame())
            {
                if (frame == null)
                    return;

                Mat displayFrame = frame.Clone();

                // 1️⃣ Yüz Tespiti
                using (var gray = new Mat())
                {
                    CvInvoke.CvtColor(frame, gray, ColorConversion.Bgr2Gray);
                    var faces = _faceCascade.DetectMultiScale(gray, 1.1, 10, Size.Empty);
                    foreach (var face in faces)
                    {
                        CvInvoke.Rectangle(displayFrame, face, new Bgr(Color.Red).MCvScalar, 2);
                    }
                }

                // 2️⃣ Renkli Nesne Tespiti (kırmızı nesne örneği)
                Mat hsv = new Mat();
                CvInvoke.CvtColor(frame, hsv, ColorConversion.Bgr2Hsv);

                var lowerRed = new ScalarArray(new MCvScalar(0, 120, 70));
                var upperRed = new ScalarArray(new MCvScalar(10, 255, 255));
                Mat mask1 = new Mat();
                CvInvoke.InRange(hsv, lowerRed, upperRed, mask1);

                var lowerRed2 = new ScalarArray(new MCvScalar(170, 120, 70));
                var upperRed2 = new ScalarArray(new MCvScalar(180, 255, 255));
                Mat mask2 = new Mat();
                CvInvoke.InRange(hsv, lowerRed2, upperRed2, mask2);

                CvInvoke.BitwiseOr(mask1, mask2, mask1);

                var contours = new Emgu.CV.Util.VectorOfVectorOfPoint();
                CvInvoke.FindContours(mask1, contours, null, RetrType.External, ChainApproxMethod.ChainApproxSimple);
                for (int i = 0; i < contours.Size; i++)
                {
                    Rectangle rect = CvInvoke.BoundingRectangle(contours[i]);
                    if (rect.Width > 20 && rect.Height > 20)
                        CvInvoke.Rectangle(displayFrame, rect, new Bgr(Color.Blue).MCvScalar, 2);
                }

                // 3️⃣ Hareket Algılama
                if (_previousFrame != null)
                {
                    Mat diff = new Mat();
                    CvInvoke.AbsDiff(frame, _previousFrame, diff);
                    Mat grayDiff = new Mat();
                    CvInvoke.CvtColor(diff, grayDiff, ColorConversion.Bgr2Gray);
                    CvInvoke.Threshold(grayDiff, grayDiff, 30, 255, ThresholdType.Binary);

                    var contoursMove = new Emgu.CV.Util.VectorOfVectorOfPoint();
                    CvInvoke.FindContours(grayDiff, contoursMove, null, RetrType.External, ChainApproxMethod.ChainApproxSimple);
                    for (int i = 0; i < contoursMove.Size; i++)
                    {
                        Rectangle rect = CvInvoke.BoundingRectangle(contoursMove[i]);
                        if (rect.Width > 20 && rect.Height > 20)
                            CvInvoke.Rectangle(displayFrame, rect, new Bgr(Color.Yellow).MCvScalar, 2);
                    }
                }

                _previousFrame?.Dispose();
                _previousFrame = frame.Clone();

                pictureBox1.Image = displayFrame.ToImage<Bgr, byte>().ToBitmap();
            }
        }

        private void pictureBox1_Click(object? sender, EventArgs e)
        {
            MessageBox.Show("PictureBox tıklandı!");
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            _timer?.Stop();
            _camera?.Dispose();
            _previousFrame?.Dispose();
            base.OnFormClosing(e);
        }
    }
}
