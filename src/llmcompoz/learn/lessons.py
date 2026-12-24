"""The lessons, plain data: the window, the explanations beside each page and `llmcompoz learn` all read from here.

Every lesson has two depths. `simple` needs no mathematics; `deep` is for someone who wants the real thing, with the
formula, the lines of this program that do it, and what to read next.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Lesson:
    id: str
    title: tuple[str, str]
    simple: tuple[str, str]
    deep: tuple[str, str]
    formula: tuple[str, str] | None = None
    code: str = ""                    # module:object whose source is shown
    demo: str = ""                    # an interactive picture (gui/demos.py)
    reading: list[tuple[str, str]] = field(default_factory=list)
    ask: tuple | None = None          # question, answers, index of the right one, why


ARXIV = "https://arxiv.org/abs/"

LESSONS = [
    Lesson("model", ("Dil modeli ne yapar?", "What does a language model do?"),
           ("Tek bir iş: verilen metnin ardından hangi parçanın geleceğini tahmin etmek. \"Gökyüzü bugün çok\" "
            "yazarsan \"mavi\", \"bulutlu\", \"güzel\" gibi devamların her birine bir olasılık verir. Birini seçer, "
            "metne ekler ve aynı soruyu yeniden sorar. Sohbet, çeviri, kod yazma: hepsi bu döngünün üstüne kuruludur.",
            "One thing: guess which piece comes after the text it is given. After \"The sky today is very\" it gives "
            "\"blue\", \"cloudy\" and \"clear\" a chance each. It picks one, adds it to the text and asks itself the same "
            "question again. Chatting, translating and writing code are all built on this loop."),
           ("Model, bir token dizisinden sözlükteki her token için bir olasılığa giden bir fonksiyondur. Parametreleri, "
            "eğitim metnine verdiği olasılık en büyük olacak biçimde ayarlanır. Bir metnin olasılığı, adım adım koşullu "
            "olasılıkların çarpımıdır; eğitim de üretim de bu çarpanları teker teker ele alır.",
            "The model is a function from a sequence of tokens to a probability for every token in the vocabulary. Its "
            "parameters are set so that the training text becomes as probable as possible. The probability of a text is "
            "the product of the conditional ones, step by step, and both training and writing deal with those factors "
            "one at a time."),
           ("P(x₁ … xₙ) = ∏ P(xₜ | x₁ … xₜ₋₁)",
            "P(x₁ … xₙ) = ∏ P(xₜ | x₁ … xₜ₋₁)"), "core.sampler:generate", "next",
           [("Shannon, A Mathematical Theory of Communication (1948)", "https://doi.org/10.1002/j.1538-7305.1948.tb01338.x"),
            ("Radford et al., Language Models are Unsupervised Multitask Learners (GPT-2, 2019)",
             "https://openai.com/index/better-language-models/")],
           (("Model bir cevabı nasıl oluşturur?", "How does a model put an answer together?"),
            (("Bütün cümleyi bir kerede tasarlar", "It plans the whole sentence at once"),
             ("Her seferinde bir token ekler", "It adds one token at a time"),
             ("Veritabanından hazır cevap bulur", "It looks a ready answer up")), 1,
            ("Her token, kendinden öncekilere bakılarak seçilir. Yazdığı şey bir sonraki tahminin girdisi olur.",
             "Each token is chosen by looking at those before it, and becomes part of what the next guess is based on."))),
    Lesson("tokens", ("Token: metnin parçaları", "Tokens: the pieces of a text"),
           ("Ağ harf görmez, sayı görür. Tokenizer metni parçalara ayırır ve her parçaya sözlükteki sıra numarasını "
            "verir. Harf harf bölmek basittir ama metni uzatır. BPE ise en sık yan yana gelen iki parçayı birleştirir, "
            "sonra yine en sık ikiliyi arar. Binlerce turdan sonra \" gitti\" gibi sık kelimeler tek parça olur.",
            "A network sees numbers, not letters. The tokenizer cuts the text into pieces and gives each its number in "
            "a vocabulary. Cutting letter by letter is simple but makes texts long. BPE joins the two pieces that "
            "stand side by side most often, then looks for the next most frequent pair. After thousands of rounds "
            "common words such as \" went\" are a single piece."),
           ("BPE baytlardan başlar, bu yüzden hiçbir metin sözlük dışı kalmaz: bilinmeyen bir kelime küçük parçalara "
            "düşer. Birleştirmeler kelime sınırını aşmaz. Bir modelin tokenizer'ı ağırlıklarından ayrılamaz: 312 "
            "numara başka bir sözlükte başka bir parçadır. Türkçe gibi eklemeli diller, İngilizce ağırlıklı sözlüklerde "
            "daha çok token harcar; bu hem hızı hem de bağlama sığan metni azaltır.",
            "BPE starts from bytes, so no text falls outside the vocabulary: an unknown word breaks into small pieces. "
            "Merges never cross the edge of a word. A model's tokenizer cannot be parted from its weights: number 312 "
            "is another piece in another vocabulary. Languages that build words from many endings, such as Turkish, "
            "cost more tokens in vocabularies made mostly from English, which costs both speed and room."),
           None, "core.tokenizer:BPETokenizer.train", "tokens",
           [("Sennrich et al., Neural Machine Translation of Rare Words with Subword Units (2016)", ARXIV + "1508.07909"),
            ("Kudo & Richardson, SentencePiece (2018)", ARXIV + "1808.06226")],
           (("Sözlüğü büyütmek ne yapar?", "What does a larger vocabulary do?"),
            (("Aynı metin daha az token'a sığar", "The same text takes fewer tokens"),
             ("Model daha çok dil bilir", "The model knows more languages"),
             ("Eğitim verisi büyür", "The training data grows")), 0,
            ("Parçalar uzar, dizi kısalır. Karşılığında token tablosu büyür ve her token daha seyrek görülür.",
             "Pieces get longer and sequences shorter. In exchange the token table grows and each token is seen less often."))),
    Lesson("embedding", ("Gömme: sayılar anlam kazanır", "Embedding: numbers gain meaning"),
           ("Her token'ın bir sayı dizisi vardır, haritadaki koordinatları gibi. Başta rastgeledir. Eğitim boyunca "
            "benzer yerlerde geçen token'lar birbirine yaklaşır: \"kedi\" ile \"köpek\" yan yana düşer, çünkü benzer "
            "cümlelerde geçerler. Kimse modele hayvanlar listesini vermemiştir.",
            "Each token has a row of numbers, like coordinates on a map. They start out random. During training, tokens "
            "used in similar places move closer: \"cat\" ends up beside \"dog\" because they appear in similar "
            "sentences. Nobody gave the model a list of animals."),
           ("Gömme, sözlük × genişlik boyutunda bir tablodur; token numarası satırı seçer. Çıkışta aynı tablo ters "
            "yönde kullanılabilir: son durum vektörünün her satırla iç çarpımı o token'ın puanıdır. Buna ağırlık "
            "bağlama denir; küçük modellerde parametrelerin büyük kısmını kurtarır.",
            "The embedding is a table of vocabulary × width; the token's number picks the row. The same table can be "
            "used backwards at the end: the dot product of the last state with each row is that token's score. This is "
            "weight tying, and in small models it saves a large part of the parameters."),
           ("x = E[token]        puan = E · h",
            "x = E[token]        scores = E · h"), "core.model:GPT.__init__", "",
           [("Mikolov et al., Efficient Estimation of Word Representations in Vector Space (2013)", ARXIV + "1301.3781"),
            ("Press & Wolf, Using the Output Embedding to Improve Language Models (2017)", ARXIV + "1608.05859")]),
    Lesson("position", ("Konum: sıra nasıl bilinir?", "Position: how is order known?"),
           ("Dikkat mekanizması kelimeleri bir torba gibi görür; \"köpek adamı ısırdı\" ile \"adam köpeği ısırdı\" ona "
            "aynı gelir. Bu yüzden her token'a yerini söyleyen bir işaret eklenir. GPT-2 her yer için bir satır "
            "ezberler. Yeni modeller vektörü yerine göre döndürür: iki token arasındaki açı, aralarındaki uzaklığı söyler.",
            "Attention sees words as a bag; \"dog bites man\" and \"man bites dog\" look the same to it. So each token "
            "gets a mark that says where it stands. GPT-2 memorises one row for each place. Newer models rotate the "
            "vector according to its place: the angle between two tokens then tells how far apart they are."),
           ("Öğrenilen konum tablosu bağlam uzunluğunda biter; 129. yer için satır yoktur. Dönel konumda (RoPE) sorgu "
            "ve anahtarın sayıları ikişer ikişer alınır, her ikili konumla orantılı bir açıyla döndürülür. İki dönmüş "
            "vektörün iç çarpımı yalnızca konum farkına bağlıdır. Hızlı dönen ikililer yakını, yavaş dönenler uzağı ayırt eder.",
            "A learned table ends where the context ends; there is no row for the 129th place. In rotary positions (RoPE) "
            "the numbers of a query and key are taken in pairs and each pair is turned by an angle proportional to the "
            "position. The dot product of two turned vectors depends only on the difference. Fast pairs tell near places "
            "apart, slow ones far places."),
           ("θᵢ = 10000^(−2i/d)        q'ₘ · k'ₙ = f(m − n)",
            "θᵢ = 10000^(−2i/d)        q'ₘ · k'ₙ = f(m − n)"), "core.model:Rotary", "rope",
           [("Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding (2021)", ARXIV + "2104.09864")]),
    Lesson("attention", ("Dikkat: kim kime bakıyor?", "Attention: who looks at whom?"),
           ("Her token üç şey üretir. Sorgu (Q): ne arıyorum? Anahtar (K): bende ne var? Değer (V): bakana ne veririm? "
            "Bir token'ın sorgusu, kendinden önceki herkesin anahtarıyla karşılaştırılır. Uyum ne kadar iyiyse o kadar "
            "çok bakılır ve o kadar çok değer alınır. \"Elif topu buldu, onu\" yazınca \"onu\" kelimesi \"topu\"ya bakar.",
            "Each token makes three things. A query (Q): what am I looking for? A key (K): what do I have? A value (V): "
            "what do I give to those who look? A token's query is compared with the keys of everyone before it. The "
            "better the match, the more it looks, and the more value it takes. In \"Lily found the ball and kicked it\", "
            "\"it\" looks at \"ball\"."),
           ("Puanlar √d ile bölünür; yoksa boyut büyüdükçe softmax tek bir yere yığılır ve gradyan ölür. Gelecekteki "
            "yerler −∞ ile örtülür, böylece model cevaba bakamaz. Kafalar (head) aynı işi farklı izdüşümlerde yapar: "
            "biri bir önceki token'ı, biri tekrar eden kalıpları izleyebilir. Maliyet dizi uzunluğunun karesiyle büyür.",
            "Scores are divided by √d; otherwise, as the size grows, the softmax piles up on one place and the gradient "
            "dies. Future places are covered with −∞ so the model cannot see the answer. Heads do the same in different "
            "projections: one may follow the previous token, another repeated patterns. The cost grows with the square "
            "of the length."),
           ("dikkat(Q, K, V) = softmax(Q·Kᵀ / √d) · V",
            "attention(Q, K, V) = softmax(Q·Kᵀ / √d) · V"), "core.model:Attention.forward", "attention",
           [("Vaswani et al., Attention Is All You Need (2017)", ARXIV + "1706.03762"),
            ("Olsson et al., In-context Learning and Induction Heads (2022)", ARXIV + "2209.11895")],
           (("Gelecekteki token'lar neden örtülür?", "Why are future tokens covered?"),
            (("Hesabı hızlandırmak için", "To make it faster"),
             ("Eğitimde cevabı kopya çekmesin diye", "So that it cannot copy the answer while training"),
             ("Bellek yetmediği için", "Because memory runs out")), 1,
            ("Eğitimde her yerin doğru cevabı bir sonraki token'dır. Görebilseydi tahmin etmeyi değil kopyalamayı öğrenirdi.",
             "While training, the right answer at each place is the next token. If it could see it, it would learn to copy, not to guess."))),
    Lesson("gqa", ("Çok sorgu, az anahtar", "Many queries, few keys"),
           ("Bir model yazarken önceki her token'ın anahtarını ve değerini bellekte tutar. Uzun sohbetlerde bu yer "
            "gigabaytları bulur. Yeni modeller birkaç sorguya aynı anahtar ve değeri paylaştırır: kalite neredeyse "
            "aynı kalır, bellek dörtte bire, sekizde bire iner.",
            "While writing, a model keeps the key and value of every earlier token in memory. In long conversations "
            "that reaches gigabytes. Newer models let several queries share one key and value: quality hardly changes, "
            "memory drops to a quarter or an eighth."),
           ("Saklanan yer: 2 × katman × uzunluk × K/V kafası × kafa boyutu × sayı başına bayt. Yalnızca K/V kafa "
            "sayısı kısılır; sorgular tam sayıda kalır. K/V kafası 1 olursa çok sorgulu (MQA), sorgu sayısına eşit olursa "
            "klasik dikkat elde edilir.",
            "What is kept: 2 × layers × length × K/V heads × head size × bytes per number. Only the K/V heads are cut; "
            "the queries stay as many. One K/V head gives multi-query attention, as many as the queries gives the classic one."),
           ("KV = 2 · L · T · h_kv · d_h · bayt",
            "KV = 2 · L · T · h_kv · d_h · bytes"), "core.config:ModelConfig.modern", "kv",
           [("Ainslie et al., GQA: Training Generalized Multi-Query Transformer Models (2023)", ARXIV + "2305.13245")]),
    Lesson("mlp", ("Düşünme katmanı (MLP)", "The thinking layer (MLP)"),
           ("Dikkat bilgi toplar; bu katman topladığını işler. Her token burada tek başınadır: sayıları önce "
            "genişletilir, bir eşikten geçirilir, sonra yeniden daraltılır. Modelin bildiği olguların büyük kısmının "
            "buralarda saklandığı düşünülüyor. Parametrelerin çoğu da buradadır.",
            "Attention gathers; this layer works on what was gathered. Each token is alone here: its numbers are widened, "
            "passed through a threshold and narrowed again. Much of what a model knows is thought to be kept here. "
            "Most of the parameters are here too."),
           ("GPT-2 dört kat genişletir ve GELU kullanır. SwiGLU'da iki paralel izdüşüm vardır; biri diğerine kapı olur. "
            "Üç matris olduğu için genişlik 8/3 katına indirilir, böylece parametre sayısı aynı kalır ve kayıp genellikle "
            "biraz daha düşük çıkar.",
            "GPT-2 widens four times and uses GELU. SwiGLU has two parallel projections, one acting as a gate for the "
            "other. With three matrices the width is cut to 8/3, which keeps the parameter count and usually gives a "
            "slightly lower loss."),
           ("SwiGLU(x) = W₃ ( SiLU(W₁x) ⊙ W₂x )",
            "SwiGLU(x) = W₃ ( SiLU(W₁x) ⊙ W₂x )"), "core.model:MLP", "gates",
           [("Shazeer, GLU Variants Improve Transformer (2020)", ARXIV + "2002.05202"),
            ("Hendrycks & Gimpel, Gaussian Error Linear Units (2016)", ARXIV + "1606.08415"),
            ("Geva et al., Transformer Feed-Forward Layers Are Key-Value Memories (2021)", ARXIV + "2012.14913")]),
    Lesson("residual", ("Ana yol ve normalleştirme", "The main road and normalising"),
           ("Katmanlar birbirinin yerine geçmez, birbirine ekler. Her token'ın bir vektörü baştan sona akar; her katman "
            "ona küçük bir not ekler. Böylece ilk bilgi kaybolmaz ve düzeltme sinyali en alttaki katmana kadar ulaşır. "
            "Normalleştirme de sayıların büyüyüp taşmasını önler.",
            "Layers do not replace each other's work, they add to it. Each token's vector flows from start to end and "
            "every layer adds a small note. The first information is not lost, and the correction reaches the lowest "
            "layer. Normalising keeps the numbers from growing out of hand."),
           ("Artık bağlantı x + f(x) gradyana engelsiz bir yol açar. Normalleştirmenin bloktan önce yapılması (pre-norm) "
            "derin ağların ısınma hilelerine gerek kalmadan eğitilmesini sağlar. RMSNorm ortalamayı çıkarmaz ve "
            "kaydırma öğrenmez; daha ucuzdur ve pratikte LayerNorm kadar iyidir.",
            "The residual x + f(x) gives the gradient an open road. Normalising before the block (pre-norm) lets deep "
            "networks train without delicate warm-up. RMSNorm does not subtract the mean and learns no shift; it is "
            "cheaper and in practice as good as LayerNorm."),
           ("x ← x + dikkat(norm(x))        x ← x + mlp(norm(x))",
            "x ← x + attention(norm(x))        x ← x + mlp(norm(x))"), "core.model:Block", "",
           [("He et al., Deep Residual Learning (2015)", ARXIV + "1512.03385"),
            ("Zhang & Sennrich, Root Mean Square Layer Normalization (2019)", ARXIV + "1910.07467"),
            ("Xiong et al., On Layer Normalization in the Transformer Architecture (2020)", ARXIV + "2002.04745")]),
    Lesson("loss", ("Kayıp: şaşkınlığın ölçüsü", "Loss: a measure of surprise"),
           ("Model doğru token'a yüksek olasılık verdiyse az şaşırır, düşük verdiyse çok. Kayıp bu şaşkınlığın "
            "ortalamasıdır. Hiçbir şey bilmeyen bir model 512 parçalık sözlükte 6,24 ile başlar. 0,7 demek, model doğru "
            "parçaya ortalama yarı yarıya olasılık veriyor demektir.",
            "If the model gave the right token a high chance it is little surprised, if low, very much. Loss is the "
            "average of that surprise. A model that knows nothing starts at 6.24 with a vocabulary of 512. A loss of 0.7 "
            "means it gives the right piece about an even chance on average."),
           ("Çapraz entropi: doğru token'ın olasılığının eksi logaritması. e üzeri kayıp şaşkınlık (perplexity) olur: "
            "model sanki o kadar seçenek arasında kararsızdır. Farklı tokenizer'lara sahip modellerin kayıpları "
            "karşılaştırılamaz, çünkü parçaların boyu farklıdır.",
            "Cross-entropy is minus the logarithm of the right token's probability. e to the loss is the perplexity: the "
            "model is as unsure as if it had that many options. Losses of models with different tokenizers cannot be "
            "compared, because the pieces are of different length."),
           ("L = −(1/T) Σ log P(xₜ₊₁ | x₁…xₜ)        başlangıç ≈ ln(V)",
            "L = −(1/T) Σ log P(xₜ₊₁ | x₁…xₜ)        at the start ≈ ln(V)"), "core.model:GPT.forward", "loss",
           [("Goodfellow et al., Deep Learning, 6. bölüm / chapter 6", "https://www.deeplearningbook.org/")],
           (("512 token'lık sözlükte ilk kayıp kaç olmalı?", "With 512 tokens, what should the first loss be?"),
            (("0", "0"), ("ln(512) ≈ 6,24", "ln(512) ≈ 6.24"), ("512", "512")), 1,
            ("Her token'a eşit olasılık (1/512) verir; −ln(1/512) = 6,24. Bundan çok yüksek başlayan bir ağda bir hata aranır.",
             "It gives each token the same chance, 1/512, and −ln(1/512) = 6.24. A network that starts far above that has a mistake in it."))),
    Lesson("backprop", ("Geri yayılım: hatadan öğrenmek", "Backpropagation: learning from the error"),
           ("Tahmin yanlışsa her sayıya şu sorulur: seni biraz artırsam hata azalır mı, çoğalır mı? Cevaplar sondan başa "
            "doğru, tek geçişte hesaplanır. Sonra bütün sayılar hatayı azaltan yöne küçük bir adım atar. Eğitim, bunun "
            "binlerce kez tekrarıdır.",
            "When a guess is wrong, every number is asked: if I raised you a little, would the error fall or grow? The "
            "answers are worked out from the end to the start in one sweep. Then all the numbers take a small step in "
            "the direction that lowers the error. Training is this, thousands of times."),
           ("Zincir kuralı, ara sonuçlar saklanarak tersten uygulanır; bir geri geçişin maliyeti ileri geçişin birkaç "
            "katıdır. AdamW her parametre için gradyanın ve karesinin yürüyen ortalamasını tutar, adımı ona göre "
            "ölçekler. Ağırlık çürümesi gradyana karıştırılmaz, ayrıca uygulanır. Kırpma tek bir kötü yığının ağı bozmasını önler.",
            "The chain rule is applied backwards over stored intermediate results; a backward pass costs a few times a "
            "forward one. AdamW keeps a running average of each parameter's gradient and of its square, and scales the "
            "step by them. Weight decay is applied apart from the gradient. Clipping keeps one bad batch from wrecking the network."),
           ("θ ← θ − η · m / (√v + ε) − η·λ·θ",
            "θ ← θ − η · m / (√v + ε) − η·λ·θ"), "core.trainer:Trainer.run", "descent",
           [("Rumelhart et al., Learning representations by back-propagating errors (1986)", "https://doi.org/10.1038/323533a0"),
            ("Kingma & Ba, Adam (2014)", ARXIV + "1412.6980"),
            ("Loshchilov & Hutter, Decoupled Weight Decay Regularization (2017)", ARXIV + "1711.05101")]),
    Lesson("lr", ("Öğrenme hızı", "The learning rate"),
           ("Her düzeltmede ne kadar büyük adım atılacağını söyler. Çok büyükse ağ hedefin üstünden atlayıp durur, "
            "kayıp zıplar. Çok küçükse saatlerce yerinde sayar. İyi bir düzen: birkaç adım ısınma, tam hız, sonra yavaş yavaş frenleme.",
            "It says how large a step each correction takes. Too large, and the network keeps jumping over the target and "
            "the loss leaps about. Too small, and it crawls for hours. A good plan: a short warm-up, full speed, then a "
            "slow braking."),
           ("Isınma, Adam'ın ortalamaları henüz birkaç örneğe dayanırken büyük adım atılmasını önler. Kosinüs iniş son "
            "adımlarda gürültüyü azaltır. Yığın büyürse gradyan gürültüsü azalır ve daha yüksek hız kaldırılabilir.",
            "Warm-up avoids large steps while Adam's averages rest on a handful of samples. The cosine descent lowers the "
            "noise in the last steps. A larger batch has a less noisy gradient and can bear a higher rate."),
           ("η(t) = η_min + ½(η − η_min)(1 + cos πt/T)",
            "η(t) = η_min + ½(η − η_min)(1 + cos πt/T)"), "core.trainer:learning_rate", "descent",
           [("Loshchilov & Hutter, SGDR (2016)", ARXIV + "1608.03983")]),
    Lesson("overfit", ("Ezber mi, öğrenme mi?", "Memorising or learning?"),
           ("Metnin bir kısmı modele hiç gösterilmez. Model bu saklı kısımda da iyiyse kuralı öğrenmiştir. Eğitim kaybı "
            "düşerken saklı metindeki kayıp yükselmeye başlarsa ezberliyordur. Çare: daha çok metin, daha küçük ağ ya da "
            "tam o noktada durmak.",
            "Part of the text is never shown to the model. If it does well there too, it has learned the rule. If the "
            "training loss falls while the loss on the hidden text starts to rise, it is memorising. The cure: more "
            "text, a smaller network, or stopping right there."),
           ("Dropout eğitimde bağlantıların rastgele bir kısmını kapatır. Büyük modellerde asıl düzenleyici verinin "
            "kendisidir: Chinchilla çalışması, belli bir hesap bütçesinde parametre başına yaklaşık 20 token'ın en iyi "
            "sonucu verdiğini buldu. Bu programdaki 800 bin parametrelik ağ için bu 16 milyon token eder.",
            "Dropout switches off a random part of the connections while training. In large models the data itself is the "
            "main regulariser: the Chinchilla study found that for a given compute budget about 20 tokens per parameter "
            "works best. For an 800 thousand parameter network like the ones here that is 16 million tokens."),
           None, "core.trainer:Trainer.evaluate", "",
           [("Srivastava et al., Dropout (2014)", "https://jmlr.org/papers/v15/srivastava14a.html"),
            ("Hoffmann et al., Training Compute-Optimal Large Language Models (2022)", ARXIV + "2203.15556"),
            ("Kaplan et al., Scaling Laws for Neural Language Models (2020)", ARXIV + "2001.08361")]),
    Lesson("sampling", ("Örnekleme: zar atmak", "Sampling: throwing the dice"),
           ("Model bir olasılık listesi verir; hangisinin yazılacağına zar karar verir. Sıcaklık zarı değiştirir: "
            "düşükse hep en olası seçilir ve metin tekdüze olur, yüksekse sürprizler çoğalır ve metin dağılır. Top-p, "
            "listenin saçma kuyruğunu keser.",
            "The model gives a list of chances; dice decide which one is written. Temperature changes the dice: low, and "
            "the likeliest always wins and the text is dull; high, and surprises pile up and the text falls apart. "
            "Top-p cuts off the silly tail of the list."),
           ("Puanlar sıcaklığa bölünüp softmax'tan geçer. Top-k sabit sayıda aday bırakır; top-p toplamı p'yi bulan en "
            "küçük kümeyi bırakır, yani model kararlıyken dar, kararsızken geniş davranır. Min-p eşiği en iyi adaya "
            "göre koyar. Tekrar cezası yakın geçmişte yazılanların puanını düşürür.",
            "Scores are divided by the temperature and passed through softmax. Top-k leaves a fixed number of candidates; "
            "top-p leaves the smallest set whose sum reaches p, so it is narrow when the model is sure and wide when it "
            "is not. Min-p sets the bar relative to the best one. The repeat penalty lowers what was just written."),
           ("Pᵢ = exp(zᵢ / T) / Σⱼ exp(zⱼ / T)",
            "Pᵢ = exp(zᵢ / T) / Σⱼ exp(zⱼ / T)"), "core.sampler:shape_odds", "sampling",
           [("Holtzman et al., The Curious Case of Neural Text Degeneration (2019)", ARXIV + "1904.09751"),
            ("Nguyen et al., Min-p Sampling (2024)", ARXIV + "2407.01082")],
           (("Sıcaklık 0 olursa ne olur?", "What happens at temperature 0?"),
            (("Model susar", "The model falls silent"), ("Hep en olası token seçilir", "The likeliest token always wins"),
             ("Her token eşit olasılık alır", "Every token gets the same chance")), 1,
            ("Zar atılmaz; aynı girdi hep aynı çıktıyı verir. Eşit olasılık ise sonsuz sıcaklıkta olur.",
             "No dice are thrown; the same input gives the same output. Equal chances happen at infinite temperature."))),
    Lesson("quant", ("Kuantizasyon: modeli sıkıştırmak", "Quantization: squeezing a model"),
           ("Bir modelin her sayısı normalde 16 bit tutar. Kuantizasyon bu sayıları yuvarlayıp 8, 5, hatta 4 bite "
            "indirir. 4 milyar parametreli bir model 8 GB yerine 2,3 GB olur ve sıradan bir dizüstünde çalışır. "
            "Q4_K_M çoğu kişi için iyi dengedir; 3 bitin altında bozulma belirginleşir.",
            "Each number of a model normally takes 16 bits. Quantization rounds them to 8, 5 or even 4 bits. A model of "
            "4 billion parameters becomes 2.3 GB instead of 8 and runs on an ordinary laptop. Q4_K_M is a good balance "
            "for most; below 3 bits the damage shows."),
           ("Sayılar bloklara ayrılır; her blok bir ölçek ve küçük tam sayılar tutar. K türlerinde 256'lık üst bloklar "
            "vardır, 32'lik alt blokların ölçekleri de kuantize edilir. Adındaki S, M, L hangi tensörlerin daha yüksek "
            "bitte bırakıldığını söyler. Önem matrisi (imatrix) hatayı sık kullanılan ağırlıklarda küçültür.",
            "Numbers are cut into blocks; each keeps a scale and small integers. K types have super-blocks of 256 whose "
            "inner blocks of 32 have quantized scales of their own. S, M and L in the name tell which tensors keep more "
            "bits. An importance matrix (imatrix) shrinks the error where weights matter most."),
           ("w ≈ ölçek · q + taban,   q ∈ {0 … 15}",
            "w ≈ scale · q + base,   q ∈ {0 … 15}"), "core.gguf_load:unpack", "quant",
           [("Frantar et al., GPTQ (2022)", ARXIV + "2210.17323"), ("Dettmers et al., LLM.int8() (2022)", ARXIV + "2208.07339")]),
    Lesson("cache", ("KV önbelleği ve bağlam", "The KV cache and the context"),
           ("Model her yeni token için bütün geçmişe bakar. Geçmişi her seferinde yeniden hesaplamak yerine anahtar ve "
            "değerleri saklar; bu yüzden ilk cevap biraz bekletir, sonrası akar. Bağlam, saklanabilecek en uzun "
            "geçmiştir. Dolduğunda model sohbetin başını göremez.",
            "For every new token the model looks at the whole past. Instead of working it out again it keeps the keys and "
            "values, which is why the first word takes a moment and the rest flows. The context is the longest past "
            "that can be kept. Once full, the model cannot see the beginning of the talk."),
           ("Önbelleksiz n token üretmek n² ileri geçiş işi demektir, önbellekle n. Bedeli bellek: uzunlukla doğru "
            "orantılı büyür ve ağırlıkların üstüne eklenir. Bağlamı 4 katına çıkarmak bu payı 4 katına çıkarır; "
            "belleğe sığmayan bir model çoğu zaman yalnızca daha kısa bağlam ister.",
            "Writing n tokens without a cache costs on the order of n² work, with it n. The price is memory: it grows in "
            "step with the length and comes on top of the weights. Four times the context is four times this share; a "
            "model that does not fit often only needs a shorter context."),
           ("KV = 2 · L · T · h_kv · d_h · bayt",
            "KV = 2 · L · T · h_kv · d_h · bytes"), "core.sampler:generate", "kv",
           [("Pope et al., Efficiently Scaling Transformer Inference (2022)", ARXIV + "2211.05102")]),
    Lesson("instruct", ("Tahminciden yardımcıya", "From predictor to assistant"),
           ("Ham bir model soruya cevap vermez, metni sürdürür: \"Türkiye'nin başkenti neresidir?\" yazarsan ardından "
            "başka sınav soruları dizebilir. Sohbet modelleri, milyonlarca soru-cevap örneği ve insan tercihiyle "
            "ikinci bir eğitimden geçer. Bu programda eğittiğin modeller hamdır; İnce ayar sayfasında onlara soru cevaplamayı sen öğretirsin.",
            "A raw model does not answer, it goes on: after \"What is the capital of France?\" it may write more quiz "
            "questions. Chat models go through a second training with many question-and-answer examples and human "
            "preferences. The models you train here are raw ones; on the Fine-tune page you teach them to answer."),
           ("Sohbet, özel token'larla ayrılmış tek bir metindir; hangi işaretlerin kullanılacağını modelin şablonu "
            "söyler ve GGUF dosyasında taşınır. Talimat ince ayarından sonra RLHF ya da DPO gibi bir tercih eğitimi "
            "gelir. Akıl yürüten modeller cevaptan önce kendilerine notlar yazmayı da öğrenir.",
            "A conversation is one text divided by special tokens; the model's template says which marks, and travels in "
            "the GGUF file. After instruction tuning comes preference training such as RLHF or DPO. Reasoning models "
            "also learn to write notes to themselves before the answer."),
           None, "core.tune:Tuner._table", "",
           [("Ouyang et al., Training language models to follow instructions (2022)", ARXIV + "2203.02155"),
            ("Rafailov et al., Direct Preference Optimization (2023)", ARXIV + "2305.18290")]),
    Lesson("lora", ("LoRA: az sayıyla çok şey", "LoRA: much with few numbers"),
           ("Hazır bir modelin yüz milyonlarca sayısını yeniden eğitmek pahalıdır. LoRA hiçbirine dokunmaz; her büyük "
            "tablonun yanına iki ince tablo koyar ve yalnızca onları eğitir. Sayıların yüzde birinden azı öğrenir, ama "
            "model yeni bir üslup ya da yeni bir görev kazanır. Sonunda ince tablolar çarpılıp büyüğe eklenir.",
            "Training the hundreds of millions of numbers of a finished model again is costly. LoRA touches none of them; it "
            "lays two narrow tables beside each large one and trains only those. Less than a hundredth of the numbers learn, "
            "yet the model gains a new manner or a new task. In the end the narrow tables are multiplied and added to the large one."),
           ("İnce ayarın gerektirdiği değişimin derecesi (rank) düşüktür: d×d'lik bir düzeltme, d×r ve r×d iki matrisin çarpımı "
            "olarak yazılabilir. B sıfırdan başlar, yani ilk adımda model hiç değişmemiştir. α/r ölçeği, dereceyi "
            "değiştirince öğrenme hızını yeniden ayarlama gereğini azaltır. QLoRA donmuş ağırlıkları 4 bitte tutar.",
            "The change that fine-tuning needs has a low rank: a correction of d×d can be written as the product of d×r and r×d. "
            "B starts from zero, so at the first step the model has not changed at all. The scale α/r saves retuning the "
            "learning rate when the rank changes. QLoRA keeps the frozen weights in 4 bits."),
           ("W' = W + (α/r) · B·A,   B: d×r,  A: r×d", "W' = W + (α/r) · B·A,   B: d×r,  A: r×d"), "core.tune:LoRA", "lora",
           [("Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (2021)", ARXIV + "2106.09685"),
            ("Dettmers et al., QLoRA (2023)", ARXIV + "2305.14314")],
           (("Eğitimin ilk anında LoRA'lı model nasıl davranır?", "How does a model with LoRA behave at the very start?"),
            (("Rastgele konuşur", "It talks at random"), ("Özgün modelin aynısıdır", "Exactly like the original"),
             ("Yarı yarıya karışıktır", "Half and half")), 1,
            ("B sıfır olduğu için B·A da sıfırdır; eklenen hiçbir şey yoktur.", "B is zero, so B·A is zero; nothing has been added yet."))),
    Lesson("vision", ("Resim gören modeller", "Models that see pictures"),
           ("Bir dil modeli yalnızca token vektörü anlar. Resim gören modelin yanında ikinci bir ağ vardır: resmi küçük "
            "karelere böler, her kareyi bir vektöre çevirir ve bunları kelimelerin arasına koyar. Dil modeli için bir resim, "
            "tuhaf birkaç yüz kelimeden oluşan bir cümledir.",
            "A language model understands token vectors only. Beside one that sees stands a second network: it cuts the picture into "
            "small squares, turns each into a vector and sets them among the words. To the language model a picture is a sentence of "
            "a few hundred odd words."),
           ("Görü kodlayıcı (ViT) 14×14 ya da 16×16 noktalık yamaları token gibi işler; küçük bir izdüşüm ağı çıktısını dil "
            "modelinin genişliğine taşır. GGUF dünyasında bu iki parça ayrı bir mmproj dosyasında gelir. Eğitimde çoğu zaman "
            "önce yalnızca izdüşüm öğrenir, sonra bütünü birlikte ince ayarlanır.",
            "The vision encoder (ViT) handles patches of 14×14 or 16×16 points like tokens, and a small projection carries its output to "
            "the width of the language model. In the GGUF world these two come in a separate mmproj file. In training, often the "
            "projection learns first and then the whole is tuned together."),
           ("[resim] → N yama → ViT → izdüşüm → N token vektörü", "[picture] → N patches → ViT → projection → N token vectors"),
           "core.runtime:Runtime.chat", "",
           [("Dosovitskiy et al., An Image is Worth 16x16 Words (2020)", ARXIV + "2010.11929"),
            ("Liu et al., Visual Instruction Tuning (LLaVA, 2023)", ARXIV + "2304.08485")]),
    Lesson("lens", ("Katmanların içini okumak", "Reading between the layers"),
           ("Bir modelin tahmini tek anda doğmaz. Her katmandan sonra durup \"şimdi yazsaydın ne yazardın?\" diye "
            "sorabiliriz. İlk katmanlarda cevap rastgeledir, ortalarda konuya yaklaşır, sonda netleşir. Röntgen "
            "sayfası bunu kendi modelinde de, indirdiğin modelde de gösterir.",
            "A model's guess is not born at once. After every layer we can stop and ask: if you had to write now, what "
            "would it be? In the first layers the answer is noise, in the middle it nears the subject, at the end it is "
            "clear. The X-ray page shows this in your own model and in downloaded ones."),
           ("Logit merceği, ara durumu son normalleştirme ve çıkış tablosundan geçirir. Bütün katmanlar aynı ana yola "
            "yazdığı için ara durumlar da aynı uzaydadır. Bu bir yaklaşımdır: ara katmanların kendi dili son "
            "katmanınkinden kayabilir.",
            "The logit lens passes an intermediate state through the last normalisation and the output table. All layers "
            "write to the same main road, so those states live in the same space. It is an approximation: the language "
            "of the middle layers can drift from that of the last."),
           ("lens(ℓ) = softmax(E · norm(hₗ))",
            "lens(ℓ) = softmax(E · norm(hₗ))"), "core.xray:look", "",
           [("nostalgebraist, interpreting GPT: the logit lens (2020)",
             "https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens"),
            ("Elhage et al., A Mathematical Framework for Transformer Circuits (2021)",
             "https://transformer-circuits.pub/2021/framework/index.html")]),
]


def lesson(lesson_id: str) -> Lesson:
    return next(x for x in LESSONS if x.id == lesson_id)
