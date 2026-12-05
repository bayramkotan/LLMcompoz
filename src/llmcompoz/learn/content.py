"""The teaching text behind the Öğren tab.

Plain data so the CLI can print the same notes the window shows. Each entry is
tied to the stage it explains, which is what keeps the app a course rather than
a pile of controls.
"""
from __future__ import annotations

TOPICS: list[dict] = [
    {
        "id": "tokens",
        "stage": "Tokenizer",
        "title": "Token nedir, neden harf değil?",
        "body": """Model metni harf harf değil, "token" denen parçalar halinde görür.
Karakter tokenizer en basitidir: her harf bir token. Sözlük küçük olur ama her
cümle çok uzun bir diziye döner ve model uzağı göremez.

BPE (byte-pair encoding) bunu şöyle çözer: metindeki en sık geçen harf çiftini
bulur ve onu tek bir yeni token'a birleştirir. Sonra tekrar eder, binlerce kez.
Sonunda "the", "ing", " de" gibi sık parçalar tek token olur.

Sonuç: aynı cümle çok daha az token eder. Model aynı bağlam penceresiyle daha
fazla metin görür. GPT-2'den bugüne neredeyse tüm modeller bunun bir türevini
kullanır.

Dikkat: tokenizer modelin bir parçasıdır. Farklı bir tokenizer ile eğitilmiş
ağırlıkları kullanamazsın — numaralar başka şeylere karşılık gelir.""",
    },
    {
        "id": "embedding",
        "stage": "Model",
        "title": "Embedding: sayıdan anlama",
        "body": """Token numarası tek başına anlamsızdır; 15 ile 16 arasında bir yakınlık
yoktur. Embedding tablosu her token numarasını n_embd boyutlu bir vektöre
çevirir. Bu vektörler eğitim sırasında öğrenilir.

Öğrenilen şey şudur: benzer bağlamlarda geçen token'lar birbirine yakın
vektörler alır. Model "kral" ile "kraliçe"yi kimse söylemeden yakın yerlere
koyar, çünkü benzer cümlelerde geçerler.

Pozisyon embedding'i de eklenir, çünkü dikkat mekanizması kendi başına sırayı
bilmez: "köpek adamı ısırdı" ile "adam köpeği ısırdı" ona aynı görünürdü.""",
    },
    {
        "id": "attention",
        "stage": "Model",
        "title": "Dikkat (attention) nasıl çalışır?",
        "body": """Her token üç vektör üretir: sorgu (query), anahtar (key), değer (value).

Bir token'ın sorgusu, diğer tüm token'ların anahtarlarıyla çarpılır. Çıkan
sayılar "bu token şuna ne kadar bakmalı" demektir. Softmax ile olasılığa
çevrilir, sonra değerlerin bu ağırlıklarla toplamı alınır.

Sonuç: her token, cümledeki ilgili diğer token'lardan bilgi toplar. "onu"
kelimesi hangi ismi işaret ediyorsa ona bakar.

"Causal" kısmı şu: bir token yalnızca kendinden ÖNCEKİLERE bakabilir. Maske
bunu sağlar. Yoksa model cevabı kopya çekerdi.

Multi-head: bu işlem paralel olarak birkaç kez yapılır. Her head farklı bir
ilişkiyi izleyebilir — biri sözdizimi, biri konu bütünlüğü.""",
    },
    {
        "id": "training",
        "stage": "Eğitim",
        "title": "Eğitim döngüsünde ne oluyor?",
        "body": """Her adımda şunlar olur:

1. Metinden rastgele pencereler alınır (batch_size tane, block_size uzunlukta).
2. Model her pozisyonda bir sonraki token için tahmin üretir.
3. Tahmin ile gerçek arasındaki fark ölçülür: cross-entropy loss.
4. Geri yayılım (backprop) her ağırlığın bu hataya katkısını hesaplar.
5. Optimizer (AdamW) her ağırlığı hatayı azaltacak yönde azıcık oynatır.

Loss'un anlamı: modelin doğru token'a verdiği olasılığın negatif logaritması.
Loss 0 ise model emin ve haklı. Rastgele tahmin yapan bir model için loss
ln(sözlük boyutu) civarındadır — 65 karakterlik bir sözlükte ~4.17.

Öğrenme hızı (learning rate) adım 5'teki "azıcık"ın ne kadar olduğudur. Büyük
olursa loss zıplar ve patlar, küçük olursa model yerinde sayar.""",
    },
    {
        "id": "overfit",
        "stage": "Eğitim",
        "title": "Ezberleme (overfitting)",
        "body": """Metnin %10'u eğitimden ayrılır ve modele hiç gösterilmez. Buna doğrulama
(validation) kümesi denir.

Eğitim loss'u düşerken doğrulama loss'u da düşüyorsa model gerçekten dil
öğreniyor demektir. Ama doğrulama loss'u düşmeyi bırakıp YÜKSELMEYE başlarsa,
model artık genel kurallar değil, eğitim metnini ezberliyor demektir.

Küçük veri + büyük model = hızlı ezberleme. Örnek metinle eğitirsen model
kısa sürede Shakespeare'in o beş satırını kelimesi kelimesine tekrarlamaya
başlar. Bu bir hata değil, verinin küçüklüğünün doğal sonucudur.""",
    },
    {
        "id": "sampling",
        "stage": "Üretim",
        "title": "Temperature ve top-k",
        "body": """Model her adımda tüm sözlük üzerinde bir olasılık dağılımı üretir. Üretim,
bu dağılımdan nasıl seçim yapacağındır.

Temperature: olasılıkları bölen sayı. 1.0 dağılımı olduğu gibi bırakır.
Küçültürsen (0.3) dağılım sivrilir — model hep en olası token'ı seçer, metin
tutarlı ama tekrarlayan olur. Büyütürsen (1.5) dağılım düzleşir, düşük
olasılıklı token'lar da gelir — yaratıcı ama dağınık.

Top-k: her adımda yalnızca en olası k token'ı bırakır, gerisini sıfırlar.
Modelin "saçma" kuyruğunu keser. Top-k 40 yaygın bir seçimdir.

İkisi birlikte kullanılır: top-k kuyruğu keser, temperature kalan arasındaki
dengeyi ayarlar.""",
    },
    {
        "id": "quantization",
        "stage": "Hazır modeller",
        "title": "Kuantizasyon: 8 GB model nasıl dizüstünde çalışır?",
        "body": """Eğitim sırasında ağırlıklar 16 veya 32 bit kayan noktalı sayılardır. 7
milyar parametreli bir model 16 bitte ~14 GB yer tutar — çoğu bilgisayara
sığmaz.

Kuantizasyon ağırlıkları daha az bitle saklar. Q4_K_M, parametre başına
ortalama ~4.5 bit demektir: aynı model ~4 GB'a iner ve CPU'da çalışır.

Karşılığı doğruluk kaybıdır, ama şaşırtıcı derecede azdır. 4 bit genelde
"farkı zor anlarsın" bölgesindedir; 2 bit'te model belirgin biçimde bozulur.

GGUF, llama.cpp'nin bu kuantize ağırlıkları sakladığı dosya biçimidir.
LLMcompoz bu dosyaların başlığını kendi okur — modeli yüklemeden kaç katman
olduğunu, hangi kuantizasyonu kullandığını söyleyebilmesinin sebebi budur.""",
    },
    {
        "id": "kvcache",
        "stage": "Hazır modeller",
        "title": "KV cache: asıl belleği yiyen şey",
        "body": """Model bir token üretirken tüm geçmişe bakar. Her yeni token için geçmişin
anahtar/değer vektörlerini baştan hesaplamak israf olurdu — bir kez hesaplanıp
saklanırlar. Buna KV cache denir.

Boyutu: 2 (anahtar + değer) × katman sayısı × token sayısı × head boyutu ×
KV head sayısı × 2 bayt.

Bu, bağlam uzunluğuyla DOĞRUSAL büyür ve model ağırlıklarının üstüne gelir.
32k bağlamlı bir modelde KV cache, modelin kendisinden büyük olabilir.

Grouped-query attention (GQA) tam da bunu çözmek için vardır: sorgu head'leri
çok, anahtar/değer head'leri az olur. 32 sorgu / 4 KV head, cache'i 8 katına
kadar küçültür. Hazır modeller sekmesinde bir modelde bunu görürsen, uzun
bağlamı nasıl karşılayabildiğini anlamışsın demektir.""",
    },
]


def by_stage() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for topic in TOPICS:
        out.setdefault(topic["stage"], []).append(topic)
    return out


def find(topic_id: str) -> dict | None:
    return next((t for t in TOPICS if t["id"] == topic_id), None)
