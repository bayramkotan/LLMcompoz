"""The academy, and two networks side by side."""
from __future__ import annotations

import importlib
import inspect
import textwrap

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QComboBox, QHeaderView, QLabel, QListWidget, QListWidgetItem, QTreeWidget, QTreeWidgetItem

from ...core import gguf, library
from ...core.config import ModelConfig
from ...core.paths import L, human_bytes, human_count, settings
from ...learn.lessons import LESSONS, lesson
from .. import theme
from ..demos import DEMOS
from ..dialogs import tell
from ..widgets import Choice, Code, button, card, clear, column, hold, prose, row, scroll, text
from .base import Page


def source_of(where: str) -> str:
    """The very lines of this program that do what a lesson talks about."""
    module, name = where.split(":")
    try:
        thing = importlib.import_module("llmcompoz." + module)
        for part in name.split("."):
            thing = getattr(thing, part)
        return textwrap.dedent(inspect.getsource(thing)).strip()
    except ImportError:
        return L("# Bu satırları görmek için PyTorch kurulu olmalı (Araçlar menüsü).", "# These lines can be shown once PyTorch is installed (Tools menu).")
    except OSError:
        return L("# Kaynak bu kurulumda yok: ", "# The source is not part of this installation: ") + "github.com/bayramkotan/LLMcompoz"


class AcademyPage(Page):
    key = "academy"

    def __init__(self, state):
        super().__init__(state)
        self.list = QListWidget()
        self.list.setFixedWidth(theme.px(248))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for one in LESSONS:
            item = QListWidgetItem(L(*one.title))
            item.setData(Qt.ItemDataRole.UserRole, one.id)
            item.setSizeHint(QSize(10, theme.px(27)))
            self.list.addItem(item)
        self.list.currentItemChanged.connect(lambda now, _b: now and self._show(now.data(Qt.ItemDataRole.UserRole)))
        self.level = Choice([("simple", L("Sade", "Plain")), ("deep", L("Derin", "In depth"))], settings()["level"])
        self.level.changed.connect(lambda v: (settings().__setitem__("level", v), self._show(self.shown)))
        self.space = column(spacing=16, margins=(2, 0, 16, 20))
        inner = hold(self.space)
        inner.setMaximumWidth(theme.px(720))
        line = row(inner, None)
        line.setStretch(0, 1000)
        self.area = scroll(hold(line))
        body = row(self.list, self.area, spacing=24)
        body.setStretch(1, 1)
        self.frame(L("Akademi", "Academy"),
                   L("Bir dil modelinin bütün parçaları, sırayla. Her derste bir deneme, bu programın o işi yapan satırları ve asıl makaleler var.",
                     "Every part of a language model, in order. Each lesson has something to try, the lines of this program that do it, and the original papers."), row(self.level, None), body)
        self.layout().setStretch(2, 1)
        self.shown = ""
        self.list.setCurrentRow(0)

    def open(self, lesson_id: str) -> None:
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == lesson_id:
                self.list.setCurrentRow(i)

    def enter(self) -> None:
        if self.level.value != settings()["level"]:
            self.level.set(settings()["level"])
            self._show(self.shown)

    def _show(self, lesson_id: str) -> None:
        one, self.shown, deep = lesson(lesson_id), lesson_id, settings()["level"] == "deep"
        clear(self.space)
        add = self.space.addWidget
        title = text(L(*one.title), "title")
        add(title)
        add(prose(L(*one.simple), 11.5))
        if deep:
            add(prose(L(*one.deep), 11.5))
        if one.formula:
            f = text(L(*one.formula), "mono")
            f.setFont(theme.mono(12))
            f.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            add(hold(column(f, margins=(16, 12, 16, 12)), "sheet"))
        if one.demo:
            add(text(L("Dene", "Try it"), "head"))
            add(card(DEMOS[one.demo]()))
        if one.ask:
            self._ask(one.ask)
        if deep and one.code:
            add(text(L("Bu programda", "In this program"), "head"))
            add(text(f"{one.code.split(':')[0].replace('.', '/')}.py", "small"))
            add(Code(source_of(one.code)))
        add(text(L("Asıl kaynaklar", "The original papers"), "head"))
        links = QLabel("<br>".join(f'<a style="color:{theme.p.cyan}" href="{url}">{name}</a>' for name, url in one.reading))
        links.setWordWrap(True)
        links.setOpenExternalLinks(True)
        add(links)
        at = [x.id for x in LESSONS].index(lesson_id)
        if at + 1 < len(LESSONS):
            self.space.addLayout(row(button(L("Sıradaki: ", "Next: ") + L(*LESSONS[at + 1].title), lambda: self.list.setCurrentRow(at + 1)), None))
        self.space.addStretch(1)
        self.area.verticalScrollBar().setValue(0)
        self.notes_changed.emit()

    def _ask(self, ask) -> None:
        question, options, right, why = ask
        said = text("", "soft")
        said.hide()
        buttons = []

        def answer(i: int) -> None:
            for n, b in enumerate(buttons):
                b.setEnabled(n != i or i == right)
            said.setText((L("Doğru. ", "Right. ") if i == right else L("Hayır. ", "No. ")) + (L(*why) if i == right else L("Bir daha düşün.", "Think again.")))
            said.show()
            if i != right:
                buttons[right].setEnabled(True)

        for i, option in enumerate(options):
            buttons.append(button(L(*option), lambda i=i: answer(i)))
        self.space.addWidget(hold(column(text(L(*question), "head"), *[row(b, None) for b in buttons], said, spacing=8, margins=(16, 14, 16, 14)), "sheet"))


# ------------------------------------------------------------------ side by side
def recipe(cfg: ModelConfig) -> dict[str, str]:
    return {
        "position": "RoPE" if cfg.position == "rope" else L("öğrenilen tablo", "learned table"),
        "norm": "RMSNorm" if cfg.norm == "rmsnorm" else "LayerNorm",
        "mlp": "SwiGLU" if cfg.mlp == "swiglu" else "GELU",
        "heads": f"{cfg.n_head}, K/V {cfg.kv_heads}",
        "bias": L("var", "yes") if cfg.bias else L("yalnızca Q, K, V", "only in Q, K, V") if cfg.qkv_bias else L("yok", "no"),
        "qk": L("var", "yes") if cfg.qk_norm else L("yok", "no"),
        "tie": L("aynı tablo", "same table") if cfg.tie else L("ayrı tablo", "its own table"),
    }


def tree_of(cfg: ModelConfig) -> list[tuple[str, list[tuple[str, str, int]]]]:
    """The weights of a network, group by group: (group, [(name, shape, count)])."""
    d, q, kv, b = cfg.n_embd, cfg.n_head * cfg.d_head, cfg.kv_heads * cfg.d_head, cfg.bias
    qb = b or cfg.qkv_bias
    norm = d * (2 if cfg.norm == "layernorm" else 1)
    name = "RMSNorm" if cfg.norm == "rmsnorm" else "LayerNorm"
    line = lambda n, i, o, bias: (n, f"{o} × {i}" + (" + b" if bias else ""), i * o + (o if bias else 0))
    block = [(f"norm1  {name}", str(d), norm), line("attn.q", d, q, qb), line("attn.k", d, kv, qb), line("attn.v", d, kv, qb)]
    if cfg.qk_norm:
        block += [("attn.q_norm", str(cfg.d_head), cfg.d_head), ("attn.k_norm", str(cfg.d_head), cfg.d_head)]
    block += [line("attn.out", q, d, b), (f"norm2  {name}", str(d), norm), line("mlp.up", d, cfg.d_ff, b)]
    if cfg.mlp == "swiglu":
        block.append(line("mlp.gate", d, cfg.d_ff, b))
    block.append(line("mlp.down", cfg.d_ff, d, b))
    start = [("tokens", f"{cfg.vocab_size} × {d}", cfg.vocab_size * d)]
    if cfg.position == "learned":
        start.append(("positions", f"{cfg.block_size} × {d}", cfg.block_size * d))
    end = [(f"norm  {name}", str(d), norm)] + ([] if cfg.tie else [("head", f"{cfg.vocab_size} × {d}", cfg.vocab_size * d)])
    return [(L("Giriş", "Input"), start), (L(f"Blok, {cfg.n_layer} kez", f"Block, {cfg.n_layer} times"), block), (L("Çıkış", "Output"), end)]


class ComparePage(Page):
    key, lessons = "compare", ["gqa", "mlp", "residual"]
    THEIRS = {"tokens": "token_embd", "positions": "position_embd", "norm1": "blk.0.attn_norm", "attn.q": "blk.0.attn_q", "attn.k": "blk.0.attn_k",
              "attn.v": "blk.0.attn_v", "attn.q_norm": "blk.0.attn_q_norm", "attn.k_norm": "blk.0.attn_k_norm", "attn.out": "blk.0.attn_output", "norm2": "blk.0.ffn_norm",
              "mlp.up": "blk.0.ffn_up", "mlp.gate": "blk.0.ffn_gate", "mlp.down": "blk.0.ffn_down", "norm": "output_norm", "head": "output"}

    def __init__(self, state):
        super().__init__(state)
        self.pick = QComboBox()
        self.pick.setMinimumWidth(theme.px(320))
        self.pick.activated.connect(lambda _i: self._chosen())
        self.build = button(L("Bu tarifle küçük bir ağ kur", "Build a small network by this recipe"), self._build, "primary")
        self.said = text("", "soft")
        self.tree = QTreeWidget()
        self.tree.setColumnCount(5)
        self.tree.setAlternatingRowColors(False)
        self.tree.setFont(theme.mono(9.5))
        self.tree.setUniformRowHeights(True)
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setStretchLastSection(True)
        self.tree.currentItemChanged.connect(self._part)
        whole = card(self.tree, pad=10)
        self.frame(L("Yan yana", "Side by side"),
                   L("Solda senin ağın, sağda indirdiğin model. Parçalar aynıdır; değişen sayıları ve birkaç tercihtir.",
                     "Your network on the left, a downloaded model on the right. The parts are the same; what differs is their size and a few choices."),
                   row(self.pick, self.build, None, spacing=12), self.said, whole)
        self.layout().setStretch(3, 1)
        self.item: library.Item | None = None
        self.visitor: library.Item | None = None
        self.config: ModelConfig | None = None
        state.project_changed.connect(lambda: self.isVisible() and self._show())
        state.library_changed.connect(lambda: self.isVisible() and self._fill())

    def enter(self) -> None:
        self._fill()

    def open(self, item: library.Item) -> None:
        self.item = item
        self.visitor = item if not item.path.exists() else None
        self._fill()

    def _fill(self) -> None:
        self.pick.clear()
        options = [i for i in self.state.items() if i.info]
        if self.visitor:
            options.insert(0, self.visitor)
        for i in options:
            self.pick.addItem(i.name + (L("  (indirilmedi)", "  (not downloaded)") if i is self.visitor else ""), i)
        at = next((n for n, i in enumerate(options) if self.item and i.id == self.item.id), 0)
        self.pick.setCurrentIndex(at if options else -1)
        self.item = options[at] if options else None
        self._show()

    def _chosen(self) -> None:
        self.item = self.pick.currentData()
        self._show()

    def _theirs(self, f: gguf.ModelFile) -> ModelConfig | None:
        """The nearest description of a file as one of our networks, read from which weights are in it."""
        names = {t.name for t in f.tensors}
        if not (f.n_layer and f.n_embd and f.n_head and f.n_vocab) or f.n_experts:
            return None
        return ModelConfig(vocab_size=f.n_vocab, block_size=f.n_ctx or 0, n_layer=f.n_layer, n_head=f.n_head, n_embd=f.n_embd, n_kv_head=f.n_kv_head or 0,
                           position="learned" if "position_embd.weight" in names else "rope",
                           norm="layernorm" if "output_norm.bias" in names else "rmsnorm", mlp="swiglu" if "blk.0.ffn_gate.weight" in names else "gelu",
                           n_ff=f._int("feed_forward_length") or 0, tie="output.weight" not in names, bias="blk.0.ffn_down.bias" in names,
                           qkv_bias="blk.0.attn_q.bias" in names, qk_norm="blk.0.attn_q_norm.weight" in names, head_dim=f.d_head or 0,
                           rope_halves=f.arch.startswith("qwen"))

    def _show(self) -> None:
        self.tree.clear()
        mine = self.state.project.config
        f = self.item.info if self.item else None
        theirs = self._theirs(f) if f else None
        self.config = theirs
        self.build.setEnabled(theirs is not None and not self.state.training.running)
        name = self.item.name if self.item else L("indirilmiş model yok", "no downloaded model")
        own = self.state.project.name or L("Kurduğun ağ", "The network you are making")
        self.tree.setHeaderLabels([L("Parça", "Part"), own, "", name, ""])
        bold = theme.mono(9.5, True)

        def add(parent, cells, differs=False):
            item = QTreeWidgetItem(parent, [str(c) for c in cells])
            if differs:
                for c in (1, 3):
                    item.setForeground(c, theme.color(theme.p.magenta))
            return item

        def group(words, cells=("", "", "", "")):
            item = add(self.tree, [words, *cells])
            for c in range(5):
                item.setFont(c, bold)
            item.setExpanded(True)
            return item

        head = group(L("Tarif", "Recipe"))
        a, b = recipe(mine), recipe(theirs) if theirs else {}
        labels = {"position": L("Konum", "Position"), "norm": L("Normalleştirme", "Normalising"), "mlp": L("Düşünme katmanı", "Thinking layer"), "heads": L("Kafa", "Heads"),
                  "bias": L("Sabit terim (bias)", "Bias"), "qk": L("Q ve K normalleştirme", "Q and K normalising"), "tie": L("Çıkış tablosu", "Output table")}
        for k, words in labels.items():
            item = add(head, [words, a[k], "", b.get(k, "?" if f else ""), ""], bool(b) and k != "heads" and a[k] != b[k])
            item.setData(0, Qt.ItemDataRole.UserRole, k)
        for words, x, y in ((L("Katman", "Layers"), mine.n_layer, f.n_layer if f else ""), (L("Genişlik", "Width"), mine.n_embd, f.n_embd if f else ""),
                            (L("Bağlam", "Context"), mine.block_size, f.n_ctx if f else ""), (L("Sözlük", "Vocabulary"), mine.vocab_size, f.n_vocab if f else "")):
            add(head, [words, x, "", y, ""])
        if theirs:
            table = {t.name.rsplit(".", 1)[0]: t for t in f.tensors if t.name.endswith(".weight")}
            left, right = tree_of(mine), tree_of(theirs)
            for (g1, rows1), (g2, rows2) in zip(left, right):
                top = group(g1.split(",")[0], (g1.split(",")[1].strip() if "," in g1 else "", human_count(sum(r[2] for r in rows1)),
                                               g2.split(",")[1].strip() if "," in g2 else "", human_count(sum(r[2] for r in rows2))))
                ours, others = {r[0].split("  ")[0]: r for r in rows1}, {r[0].split("  ")[0]: r for r in rows2}
                for key in dict.fromkeys([*[r[0].split("  ")[0] for r in rows2], *ours]):
                    x, y = ours.get(key), others.get(key)
                    stored = table.get(self.THEIRS.get(key, ""))
                    kind = f"  {stored.type_name}" if stored else ""
                    item = add(top, [key, x[1] if x else "–", human_count(x[2]) if x else "", y[1] if y else "–", (human_count(y[2]) if y else "") + kind], (x is None) != (y is None))
                    item.setData(0, Qt.ItemDataRole.UserRole, {"attn": "heads", "mlp": "mlp", "norm": "norm", "toke": "tie", "head": "tie", "posi": "position"}.get(key[:4], ""))
                    if stored:
                        item.setToolTip(3, stored.name)
            total = group(L("Toplam", "Total"), ("", human_count(mine.n_params()), "", human_count(f.n_params)))
            total.setExpanded(True)
            times = f.n_params / max(1, mine.n_params())
            exact = theirs.n_params() == f.n_params
            self.said.setText(L(f"{name} seninkinin {times:,.0f} katı büyüklükte; dosyası {human_bytes(self.item.size)}. Pembe satırlar iki ağın ayrı tercihleri." + ("" if exact else " Bu mimaride burada görünmeyen ek parçalar da var."),
                                f"{name} is {times:,.0f} times yours; its file is {human_bytes(self.item.size)}. Pink rows are choices the two make differently." + ("" if exact else " This architecture also has parts not shown here.")))
        elif f:
            whole = group(L("Dosyadaki ağırlıklar", "Weights in the file"))
            for t in [t for t in f.tensors if not t.name.startswith("blk.") or t.name.startswith("blk.0.")]:
                add(whole, [t.name, "", "", " × ".join(map(str, t.shape)), f"{human_count(t.count)}  {t.type_name}"])
            self.said.setText(L("Bu mimari bizimkinden farklı kurulmuş; ilk bloğunun ağırlıkları aşağıda.", "This architecture is built differently from ours; the weights of its first block are below."))
        else:
            for g1, rows1 in tree_of(mine):
                top = group(g1)
                for r in rows1:
                    add(top, [r[0], r[1], human_count(r[2]), "", ""])
            self.said.setText(L("Karşılaştırmak için Keşfet sayfasından bir model indir ya da indirmeden içine bak.", "To compare, download a model on the Discover page, or look inside one there without downloading."))
        self.tree.expandAll()
        self.notes_changed.emit()

    def _part(self, item, _before) -> None:
        key = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        chosen = {"position": ["position"], "norm": ["residual"], "mlp": ["mlp"], "heads": ["attention", "gqa"], "qk": ["attention"], "tie": ["embedding"]}.get(key)
        if chosen:
            self.lessons = chosen
            self.notes_changed.emit()

    def _build(self) -> None:
        if self.state.training.running:
            return tell(self.window(), L("Eğitim sürüyor.", "Training is under way."))
        t, vocab = self.config, self.state.project.config.vocab_size
        self.state.fresh()
        ratio = max(1, t.n_head // t.kv_heads)
        heads = 4
        self.state.project.config = ModelConfig(vocab_size=vocab, block_size=128, n_layer=4, n_head=heads, n_embd=128, n_kv_head=max(1, heads // ratio), position=t.position,
                                                norm=t.norm, mlp=t.mlp, tie=t.tie, bias=t.bias, qkv_bias=t.qkv_bias and not t.bias, qk_norm=t.qk_norm)
        self.state.project_changed.emit()
        self.go.emit("network")

    def code(self):
        if not self.item:
            return []
        where = self.item.id if self.item is not self.visitor else self.item.info.source if hasattr(self.item.info, "source") else self.item.id
        return [(L("Terminalde", "In the terminal"), f"llmcompoz models --inspect {where}"),
                (L("Python'da", "In Python"), "from llmcompoz.core import gguf, library\n\n"
                 f"f = gguf.read(library.find(\"{self.item.id}\").path)\nfor t in f.tensors[:12]:\n    print(t.name, t.shape, t.type_name)")]
