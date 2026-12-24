"""Texts to learn from that come with the program.

The stories are put together from sentence patterns, thousands of different ones. The language in them is small and
regular, so a network of a few hundred thousand numbers can learn it in minutes on an ordinary processor and write
stories of its own that make sense. That is what a first model should feel like.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from importlib import resources
from typing import Callable

from .tokenizer import EOT


@dataclass(frozen=True)
class Corpus:
    id: str
    name: tuple[str, str]
    about: tuple[str, str]
    make: Callable[[], str]
    prompt: str
    tokenizer: str = "bpe"
    vocab: int = 512


# ------------------------------------------------------------------ Turkish stories: words with the forms they need
# plain, accusative, dative, genitive
_KIDS = ["Elif", "Mert", "Zeynep", "Can", "Ayşe", "Kerem", "Defne", "Emre", "Nehir", "Yusuf", "Ece", "Ali"]
_ANIMALS = [("kedi", "kediyi", "kediye", "kedinin"), ("köpek", "köpeği", "köpeğe", "köpeğin"),
            ("tavşan", "tavşanı", "tavşana", "tavşanın"), ("kuş", "kuşu", "kuşa", "kuşun"),
            ("sincap", "sincabı", "sincaba", "sincabın"), ("kaplumbağa", "kaplumbağayı", "kaplumbağaya", "kaplumbağanın"),
            ("kirpi", "kirpiyi", "kirpiye", "kirpinin"), ("ördek", "ördeği", "ördeğe", "ördeğin")]
# dative, locative, ablative
_PLACES = [("ormana", "ormanda", "ormandan"), ("bahçeye", "bahçede", "bahçeden"), ("parka", "parkta", "parktan"),
           ("göle", "gölde", "gölden"), ("köye", "köyde", "köyden"), ("tepeye", "tepede", "tepeden")]
# plain, accusative
_THINGS = [("top", "topu"), ("kitap", "kitabı"), ("şapka", "şapkayı"), ("uçurtma", "uçurtmayı"),
           ("anahtar", "anahtarı"), ("eldiven", "eldiveni")]
_FOODS = [("elma", "elmayı"), ("ekmek", "ekmeği"), ("kurabiye", "kurabiyeyi"), ("armut", "armudu"), ("havuç", "havucu")]
_COLOURS = ["kırmızı", "mavi", "sarı", "yeşil", "beyaz", "mor"]
_SIZES = ["küçük", "minik", "yaşlı", "neşeli", "sessiz", "meraklı"]


def _genitive(name: str) -> str:
    last = [c for c in name.lower() if c in "aıoueiöü"][-1]
    vowel = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[last]
    return f"{name}'{'n' if name[-1].lower() in 'aıoueiöü' else ''}{vowel}n"


def _story_tr(r: random.Random) -> str:
    kid, friend = r.sample(_KIDS, 2)
    an, an_acc, an_dat, an_gen = r.choice(_ANIMALS)
    to, at, frm = r.choice(_PLACES)
    size, colour = r.choice(_SIZES), r.choice(_COLOURS)
    opening = r.choice([f"Bir gün {kid} {to} gitti.", f"Bir sabah {kid} erkenden {to} gitti.",
                        f"Hava çok güzeldi. {kid} {to} gitti.", f"{kid} o gün {to} gitmek istedi. Annesi izin verdi."])
    meet = r.choice([f"Orada {size} bir {an} gördü.", f"{at.capitalize()} {size} bir {an} vardı.",
                     f"Yolda {size} bir {an} ile karşılaştı."])
    kind = r.randrange(6)
    if kind == 0:
        th, th_acc = r.choice(_THINGS)
        body = (f"{an.capitalize()} çok üzgündü. {kid} sordu: \"Neden üzgünsün?\" {an.capitalize()} dedi ki: "
                f"\"{colour.capitalize()} {th_acc} kaybettim.\" Birlikte aradılar. "
                + r.choice([f"{kid} {th_acc} bir ağacın altında buldu.", f"{kid} {th_acc} bir taşın arkasında buldu.",
                            f"{th.capitalize()} çalıların arasındaydı."])
                + f" {an.capitalize()} çok sevindi. \"Teşekkür ederim!\" dedi.")
    elif kind == 1:
        fo, fo_acc = r.choice(_FOODS)
        body = (f"{an.capitalize()} çok açtı. {_genitive(kid)} çantasında bir {fo} vardı. {kid} {fo_acc} ikiye böldü. "
                f"Yarısını {an_dat} verdi, yarısını kendisi yedi. {an.capitalize()} mutlu oldu. "
                + r.choice(["Paylaşmak çok güzeldi.", f"{kid} de mutlu oldu.", "İkisi de doydu."]))
    elif kind == 2:
        body = (f"Birden yağmur başladı. {an.capitalize()} ıslandı ve üşüdü. {kid} {colour} şemsiyesini açtı. "
                f"{an_acc.capitalize()} şemsiyenin altına aldı. Yağmur dinene kadar beklediler. "
                + r.choice(["Sonra gökyüzünde bir gökkuşağı çıktı.", "Sonra güneş yeniden açtı."]))
    elif kind == 3:
        body = (f"{kid} dedi ki: \"Benimle oynar mısın?\" {an.capitalize()} dedi ki: \"Evet!\" "
                + r.choice(["Saklambaç oynadılar.", "Yarış yaptılar.", "Birlikte şarkı söylediler."])
                + f" Sonra {friend} de geldi. " + r.choice(["Üçü birlikte çok güldüler.", "Üçü birlikte oynadılar."]))
    elif kind == 4:
        body = (f"{an_gen.capitalize()} ayağı acıyordu. {kid} ona yardım etti. Ayağını temizledi ve sardı. "
                + r.choice([f"{an.capitalize()} yavaşça ayağa kalktı.", f"{an.capitalize()} biraz dinlendi."])
                + f" \"Sen çok iyi bir arkadaşsın\" dedi {an}.")
    else:
        body = (f"Hava karardı. {kid} yolunu kaybetti ve korktu. {an.capitalize()} dedi ki: \"Korkma, ben yolu "
                f"biliyorum.\" {an.capitalize()} önden yürüdü, {kid} onu izledi. "
                + r.choice(["Kısa sürede evin ışığını gördüler.", "Sonunda eve vardılar."]))
    end = r.choice([f"{kid} {frm} eve mutlu döndü.", "O günden sonra çok iyi arkadaş oldular.",
                    f"Akşam {kid} her şeyi annesine anlattı.", f"{kid} o gece mutlu uyudu.",
                    f"Ertesi gün {kid} yine {to} gitti."])
    return f"{opening} {meet} {body} {end}"


# ------------------------------------------------------------------ English stories
def _story_en(r: random.Random) -> str:
    kid, friend = r.sample(["Lily", "Tom", "Anna", "Ben", "Mia", "Sam", "Rose", "Max", "Ella", "Jack"], 2)
    he = kid in ("Tom", "Ben", "Sam", "Max", "Jack")
    she, her, obj = ("he", "his", "him") if he else ("she", "her", "her")
    an = r.choice(["cat", "dog", "rabbit", "bird", "squirrel", "turtle", "duck", "fox"])
    size = r.choice(["little", "tiny", "happy", "quiet", "curious", "friendly"])
    colour = r.choice(["red", "blue", "yellow", "green", "white"])
    place = r.choice(["forest", "garden", "park", "lake", "village", "hill"])
    opening = r.choice([f"One day, {kid} went to the {place}.", f"It was a sunny morning. {kid} went to the {place}.",
                        f"{kid} wanted to go to the {place}. {her.capitalize()} mom said yes."])
    meet = r.choice([f"There {she} saw a {size} {an}.", f"On the way {she} met a {size} {an}."])
    kind = r.randrange(5)
    if kind == 0:
        thing = r.choice(["ball", "book", "hat", "kite", "key"])
        body = (f"The {an} was very sad. {kid} asked, \"Why are you sad?\" The {an} said, \"I lost my {colour} {thing}.\" "
                f"They looked for it together. {kid} found the {thing} "
                + r.choice(["under a tree.", "behind a big stone.", "in the grass."])
                + f" The {an} was so happy. \"Thank you!\" said the {an}.")
    elif kind == 1:
        food = r.choice(["cookie", "carrot", "pear", "sandwich"])
        body = (f"The {an} was hungry. {kid} had a {food} in {her} bag. {she.capitalize()} cut the {food} in two. "
                f"One half was for the {an} and one half was for {obj}. " + r.choice(["Sharing was fun.", "They were both full."]))
    elif kind == 2:
        body = (f"Then it started to rain. The {an} was wet and cold. {kid} opened {her} {colour} umbrella. "
                f"They waited under it until the rain stopped. " + r.choice(["Then they saw a rainbow.", "Then the sun came out."]))
    elif kind == 3:
        body = (f"{kid} said, \"Do you want to play with me?\" The {an} said, \"Yes!\" "
                + r.choice(["They played hide and seek.", "They ran a race.", "They sang a song."])
                + f" Then {friend} came too. All three of them laughed.")
    else:
        body = (f"It got dark. {kid} lost {her} way and was scared. The {an} said, \"Do not be scared, I know the way.\" "
                f"The {an} walked in front and {kid} followed. " + r.choice(["Soon they saw the lights of the house.", "At last they were home."]))
    end = r.choice([f"{kid} went home with a smile.", "From that day on they were good friends.",
                    f"That night {kid} told {her} mom everything.", f"{kid} slept well that night."])
    return f"{opening} {meet} {body} {end}"


def _stories(one: Callable[[random.Random], str], count: int) -> str:
    r = random.Random(42)
    return EOT.join(one(r) for _ in range(count))


_NAMES = """ada adem adil ahmet akif alara ali alihan alp alper altan anıl arda arif arzu asel asena aslan aslı asya ata
atakan ateş atilla ayaz aybars ayberk aybüke aycan ayça ayda aydan aydın ayfer aygül ayhan ayla aylin ayşe ayşegül
ayşenur aytaç aytekin azra bahadır bahar banu baran barış başak batuhan belgin bengisu bengü beren berfin beril berk
berkay berke berna beste betül beyza bilal bilge birgül birol bora burak burcu burçin burhan buse büşra cahit can
canan caner cansu celal cem cemal cemile cemre cenk ceren cevdet ceyda ceyhan ceylan cihan coşkun çağan çağatay çağla
çağlar çetin çiğdem çınar damla defne demet demir derin derya didem dilan dilara dilek doğa doğan doğukan doruk duru
duygu ebru ece eda edip efe ege ekin ekrem ela elif elvan emel emin emine emir emrah emre enes engin enver eray ercan
erdal erdem eren ergin erhan erkan erol ersin ertan ertuğrul esin esma esra eylül eymen eyüp ezgi fadime fahri faruk
fatih fatma ferda ferdi ferhat ferit fidan figen fikret filiz funda furkan gamze gizem gökay gökçe gökhan göksel gönül
görkem gül gülay gülcan gülden gülhan gülizar gülnur gülsüm gülşah gülşen gürkan güven hakan haldun hale halil halime
haluk hamza handan hande harun hasan hatice haydar hayri hazal hikmet hilal hülya hüseyin ibrahim ilayda ilhan ilkay
ilker inci ipek irem irfan ismail işıl jale kaan kadir kağan kamil kaya kayra kemal kenan kerem kerim koray korkut
kubilay kumsal kübra lale latif levent leyla mahir mahmut mehmet melek meltem melih melis melisa meral merih mert merve
mesut metehan metin mina miraç miray mithat muhammet murat musa mustafa muzaffer mücahit müge mustafa nalan narin nazan
nazım nazlı necati necla nehir neriman neslihan nesrin nevin nihal nihat nil nilay nilgün nilüfer niyazi nur nuran
nuray nurcan nurhan nuri nursel okan oktay olcay onur orhan ozan ömer önder övünç özcan özge özgür özkan özlem pelin
perihan pınar poyraz rabia ramazan recep refik remzi reyhan rıza rukiye rüya rüzgar sabri sadık salih salim samet sanem
savaş seçil seda sedat seher selami selcan selçuk selda selim selin selma sema semih semra sena serap serdar serhan
serhat serkan serpil sevda sevgi sevil sevim seyhan sezen sezer sibel simge sinan sinem soner songül suat sude sultan
süleyman şaban şahin şebnem şener şenol şerife şevket şeyda şeyma şirin şule taha tahir tamer taner tarık taylan tekin
tolga toprak tuba tufan tugay tuğba tuğçe tuna tuncay turan turgay turgut tülay tülin ufuk uğur ulaş umut utku ümit
ünal vahit vedat veli vildan volkan yağız yağmur yakup yalçın yaman yaren yasemin yasin yaşar yavuz yeliz yeşim yiğit
yıldız yılmaz yunus yusuf yücel zafer zehra zeki zeliha zerrin zeynep ziya zuhal zümra""".split()


def _names() -> str:
    r, rows = random.Random(1), []
    for _ in range(24):
        order = sorted(set(_NAMES))
        r.shuffle(order)
        rows += order
    return EOT.join(rows)


def _sums() -> str:
    r = random.Random(3)
    return EOT.join(f"{a}+{b}={a + b}" for a, b in ((r.randrange(100), r.randrange(100)) for _ in range(60_000)))


def _shakespeare() -> str:
    return (resources.files("llmcompoz") / "assets" / "corpora" / "shakespeare.txt").read_text(encoding="utf-8")


CORPORA = [
    Corpus("stories-tr", ("Küçük hikâyeler, Türkçe", "Little stories, Turkish"),
           ("Kalıplardan üretilmiş 6 000 kısa hikâye. Küçük bir ağ birkaç dakikada kendi hikâyelerini yazar.",
            "6,000 short tales put together from patterns. A small network writes its own within minutes."),
           lambda: _stories(_story_tr, 6000), "Bir gün Elif"),
    Corpus("stories-en", ("Küçük hikâyeler, İngilizce", "Little stories, English"),
           ("Aynı düzenin İngilizcesi.", "The same idea in English."), lambda: _stories(_story_en, 6000), "One day, Lily"),
    Corpus("names", ("Türkçe adlar", "Turkish first names"),
           ("Harf harf öğrenir ve kulağa Türkçe gelen, var olmayan adlar uydurur.",
            "Learns letter by letter and makes up names that sound Turkish and do not exist."),
           _names, "", "char"),
    Corpus("sums", ("Toplama işlemleri", "Sums"),
           ("60 000 örnek: 27+58=85. Ağ toplamayı ezberliyor mu, öğreniyor mu?",
            "60,000 examples: 27+58=85. Does the network memorise adding, or learn it?"),
           _sums, "27+58=", "char"),
    Corpus("shakespeare", ("Shakespeare", "Shakespeare"),
           ("Oyunlarından 420 KB. Gerçek dil zordur: aynı ağın burada ne kadar zorlandığına bak.",
            "420 KB of the plays. Real language is hard: see how much more the same network struggles."),
           _shakespeare, "ROMEO:", "bpe", 1024),
]


def corpus(corpus_id: str) -> Corpus:
    return next(c for c in CORPORA if c.id == corpus_id)
