<div align="center">

# 🎯 Gerçek Zamanlı Nesne Tespiti

**MobileNet-SSD derin öğrenme modeliyle kamera görüntüsünde canlı nesne tanıma**

![C#](https://img.shields.io/badge/C%23-239120?style=for-the-badge&logo=csharp&logoColor=white)
![.NET 8](https://img.shields.io/badge/.NET%208-512BD4?style=for-the-badge&logo=dotnet&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-MobileNet--SSD-FF6F00?style=for-the-badge)

</div>

---

## 📌 Genel Bakış

Bu uygulama, bilgisayar kamerasından alınan görüntüyü kare kare işleyerek önceden eğitilmiş **MobileNet-SSD** modeliyle nesneleri tespit eder. Tespit edilen her nesne, sınıf adı ve güven skoruyla birlikte görüntü üzerinde işaretlenir.

## ✨ Özellikler

- 📷 **Canlı kamera akışı** üzerinde gerçek zamanlı çıkarım
- 🧠 **20 farklı nesne sınıfı:** insan, araba, bisiklet, kedi, köpek, kuş, otobüs, tren ve diğerleri
- 📊 **Güven skoru** gösterimi ve ayarlanabilir eşik değeri (varsayılan %50)
- 🎨 Sınıfa göre **renklendirilmiş sınırlayıcı kutular**
- ⬇️ Model dosyalarının ilk çalıştırmada **otomatik indirilmesi** (~23 MB)

## ⚙️ Nasıl Çalışır?

```mermaid
flowchart LR
    A[📷 Kamera] --> B[Kare yakalama]
    B --> C[Blob dönüşümü<br/>300×300]
    C --> D[🧠 MobileNet-SSD<br/>DNN çıkarımı]
    D --> E{Güven ≥ 0.5?}
    E -->|Evet| F[Kutu + etiket çiz]
    E -->|Hayır| G[Atla]
    F --> H[🖥️ Ekrana yansıt]
```

## 🚀 Kurulum ve Çalıştırma

```bash
git clone https://github.com/Meryemtekeli/OpenCV.git
```

1. `OpenCV.sln` dosyasını Visual Studio ile açın.
2. NuGet paketlerini geri yükleyin (**Emgu.CV**, **Emgu.CV.runtime.windows**).
3. Projeyi çalıştırın. Model dosyaları ilk açılışta otomatik olarak indirilir.

> **Gereksinimler:** Windows, .NET 8 SDK, çalışan bir web kamerası

## 🛠️ Kullanılan Teknolojiler

- **Görüntü işleme:** Emgu.CV (OpenCV'nin .NET sarmalayıcısı)
- **Model:** MobileNet-SSD (Caffe), OpenCV DNN modülü
- **Arayüz:** Windows Forms
